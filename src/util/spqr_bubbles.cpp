// Finds snarls, superbubbles and ultrabubbles with the SPQR tree of each block, and the cycle checks this needs.
// Haplobubbles are not searched here. They are bubble pairs found here, sorted later with the haplotype paths.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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
#include "util/spqr_partition_views.hpp"
#include "util/haplobubble.hpp"
#include "util/all_topology.hpp"
#include "util/query_memory_profile.hpp"

// Finds snarls on the SPQR tree and emits the factors for each cut.
namespace haplobubble::spqr_topology
{
#if defined(BF_SNARL_LOOP_CACHE_TESTING)
    void observe_snarl_loop_cache_scan_for_test(bool complete);
#endif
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

        // Plus and minus degree of each block node, as 32 bit values
        // Switches all rows to 16 bytes (two 64 bit values) on overflow
        class LiveDegreeColumn
        {
          public:
            void assign(std::size_t count)
            {
                narrow_ = std::getenv("BF_DISABLE_SNARL_NARROW_LIVE_DEGREES") == nullptr;
                if (narrow_)
                {
                    narrow_rows_.assign(count, {0u, 0u});
                    std::vector<Counts>().swap(wide_rows_);
                }
                else
                {
                    wide_rows_.assign(count, {});
                    std::vector<std::array<std::uint32_t, 2>>().swap(narrow_rows_);
                }
            }
            void release() noexcept
            {
                std::vector<std::array<std::uint32_t, 2>>().swap(narrow_rows_);
                std::vector<Counts>().swap(wide_rows_);
            }
            void clear() noexcept
            {
                narrow_rows_.clear();
                wide_rows_.clear();
            }
            bool empty() const noexcept
            {
                return narrow_ ? narrow_rows_.empty() : wide_rows_.empty();
            }
            Counts at(std::size_t index) const
            {
                if (!narrow_)
                    return wide_rows_.at(index);
                const auto &row = narrow_rows_.at(index);
                return {row[0], row[1]};
            }
            void increment(std::size_t index, Sign sign)
            {
                if (narrow_)
                {
                    if (sign != Sign::plus && sign != Sign::minus)
                        return;
                    auto &cell = narrow_rows_[index][sign == Sign::plus ? 0u : 1u];
                    if (cell != std::numeric_limits<std::uint32_t>::max())
                    {
                        ++cell;
                        return;
                    }
                    promote();
                }
                add(wide_rows_[index], sign);
            }
            std::uint64_t capacity_bytes() const noexcept
            {
                return static_cast<std::uint64_t>(narrow_rows_.capacity()) *
                           sizeof(narrow_rows_[0]) +
                       static_cast<std::uint64_t>(wide_rows_.capacity()) * sizeof(Counts);
            }

          private:
            void promote()
            {
                wide_rows_.resize(narrow_rows_.size());
                for (std::size_t i = 0; i < narrow_rows_.size(); ++i)
                    wide_rows_[i] = {narrow_rows_[i][0], narrow_rows_[i][1]};
                std::vector<std::array<std::uint32_t, 2>>().swap(narrow_rows_);
                narrow_ = false;
            }
            std::vector<std::array<std::uint32_t, 2>> narrow_rows_;
            std::vector<Counts> wide_rows_;
            bool narrow_ = false;
        };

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
            const spqrv::BorrowedSpqrTree *tree = nullptr;
            const topov::MappedTopologyView *topology = nullptr;
            const SpqrTraversalPlan *plan = nullptr;
            topov::TopologyBlockRecord block{};

            topov::MappedColumn<topov::TopologyNodeRecord> nodes{};
            topov::MappedTopologyEdgeColumn edges{};
            topov::MappedTopologyCsrOffsetColumn csr_offsets{};
            topov::MappedTopologyArcColumn csr_arcs{};
            topov::MappedColumn<std::uint32_t> block_nodes{};
            topov::MappedColumn<std::uint8_t> degree_codes{};
            topov::MappedColumn<std::uint8_t> input_orientations{};
            topov::MappedColumn<topov::TopologyEndpointRecord> input_endpoints{};
            // Shared and read only after setup. The id catches use of old data after the topology changes
            std::unordered_map<std::uint32_t, topov::TopologyNodeRecord> loop_records;
            std::uint64_t loop_records_binding_id = 0u;

            std::vector<SnarlNodeState> states;
            // Index into states. A small S leaf under a P node keeps its two signs and cut bit here
            std::vector<std::uint32_t> state_slots;
            std::vector<BoundaryState> legacy_up;
            topov::MappedExactBlockDegrees exact_degrees{};
            // Live queries have no stored degrees, so count them during the input scan
            LiveDegreeColumn live_degrees;
            bool has_self_loops = false;
            bool derive_outside = false;
            bool verify_outside = false;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> s_memberships;
            std::vector<std::uint32_t> virtual_edge_to_parent;
            std::vector<std::uint32_t> virtual_edge_from_parent;
            // Set once before the workers start, then only read
            bool pack_rigid_leaves = true;
            std::uint64_t packed_p_leaves = 0u;
            std::uint64_t packed_r_leaves = 0u;
            // One byte per tree node of the current block, only built when asked for
            std::vector<std::uint8_t> side_table;
            bool side_table_requested = false;
            bool side_table_complete = false;
            std::uint64_t side_table_block = ~std::uint64_t{0};
        };
        std::shared_ptr<Shared> shared;
        Impl() : shared(std::make_shared<Shared>()) {}
        explicit Impl(std::shared_ptr<Shared> backing) : shared(std::move(backing))
        {
            if (shared->tree)
                bind_reader(*shared->tree);
        }
        spqrv::BorrowedSpqrTree reader_view;
        const spqrv::BorrowedSpqrTree *tree = nullptr;
        void bind_reader(const spqrv::BorrowedSpqrTree &source)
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
        decltype(Shared::side_table) &side_table = shared->side_table;
        decltype(Shared::side_table_requested) &side_table_requested = shared->side_table_requested;
        std::vector<std::uint32_t> p_pending_s_neighbors;
        std::vector<std::uint8_t> p_status;
        std::vector<Counts> local_counts;
        std::unordered_map<std::uint64_t, std::uint32_t> unique_neighbors;
        // Only for the one big block run by a single worker. Others use the map above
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
        // Each worker keeps only the last P node, not one array for the whole tree
        std::uint32_t cached_p_owner = invalid32;
        std::uint8_t cached_p_signatures = 0u;
        std::uint32_t cached_p_projection_owner = invalid32;
        std::uint64_t cached_p_projection_lo = 0u, cached_p_projection_hi = 0u;
        static constexpr std::uint32_t packed_leaf = std::uint32_t{1} << 31u;
        static constexpr std::uint32_t packed_down_ready = 4u;
        static constexpr std::uint32_t packed_cuts_ready = 8u;
        static constexpr std::uint32_t packed_foreign_cut = 16u;
        // Marks an S3 leaf under an R node. Its poles are stored as {pole_b, pole_a}
        static constexpr std::uint32_t packed_r_parent = std::uint32_t{1} << 30u;
        // P nodes never use S cuts, so the same 12 bytes hold their signature counts
        static constexpr std::uint8_t p_signature_ready = 254u;
        static constexpr std::uint8_t p_signature_rejected = 255u;
        mutable std::uint32_t cached_boundary_parent = invalid32;
        mutable std::array<std::uint32_t, 2> cached_boundary_poles{};
        mutable std::uint32_t cached_r_leaf = invalid32;
        mutable std::array<std::uint32_t, 2> cached_r_leaf_poles{};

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

        // Same pole order that compute_down gives, which is {pole_b, pole_a}
        std::array<std::uint32_t, 2> rigid_leaf_poles(std::uint32_t node) const
        {
            if (node != cached_r_leaf)
            {
                std::array<std::uint32_t, 7> recipe;
                if (!tree->leaf_triangle(node, recipe))
                    throw std::logic_error("packed snarl R leaf lost its recipe");
                cached_r_leaf_poles = {{recipe[2], recipe[0]}};
                cached_r_leaf = node;
            }
            return cached_r_leaf_poles;
        }

        std::array<std::uint32_t, 2> packed_poles(std::uint32_t node, std::uint32_t slot) const
        {
            return (slot & packed_r_parent) ? rigid_leaf_poles(node) : parent_poles(node);
        }

        BoundaryState down_state(std::uint32_t node) const
        {
            const auto slot = state_slot(node);
            if (state_slots.empty() || !(slot & packed_leaf))
                return states[slot].down;
            if (!(slot & packed_down_ready))
                throw std::runtime_error("packed snarl down state not ready");
            BoundaryState result;
            result.pole = packed_poles(node, slot);
            for (unsigned i = 0; i < 2u; ++i)
                add(result.counts[i], (slot & (1u << i)) ? Sign::minus : Sign::plus);
            return result;
        }

        static std::uint8_t side_set(const Counts &counts) noexcept
        {
            return static_cast<std::uint8_t>(
                (counts.plus ? haplobubble::signed_endpoints::side_plus : 0u) |
                (counts.minus ? haplobubble::signed_endpoints::side_minus : 0u));
        }

        Counts total_degree(std::uint32_t block_local) const
        {
            if (!live_degrees.empty())
                return live_degrees.at(block_local);
            const auto degree = exact_degrees.at(block.node_begin + block_local);
            return {degree[0], degree[1]};
        }

        // Save one node's down sides in the side table (lo = smaller id)
        void record_down_sides(std::uint32_t node, const BoundaryState &value)
        {
            const unsigned lo = value.pole[1] < value.pole[0] ? 1u : 0u, hi = 1u - lo;
            std::uint8_t byte = haplobubble::signed_endpoints::table_sides(
                side_set(value.counts[lo]), side_set(value.counts[hi]));
            if (derive_outside)
                byte = static_cast<std::uint8_t>(
                    byte | (haplobubble::signed_endpoints::table_sides(
                                side_set(subtract(total_degree(value.pole[lo]), value.counts[lo])),
                                side_set(subtract(total_degree(value.pole[hi]), value.counts[hi])))
                            << 4u));
            else
                byte = static_cast<std::uint8_t>(byte | (side_table.at(node) & 0xf0u));
            side_table.at(node) = byte;
        }

        void record_outside_sides(std::uint32_t node, const BoundaryState &value)
        {
            const unsigned lo = value.pole[1] < value.pole[0] ? 1u : 0u, hi = 1u - lo;
            auto &byte = side_table.at(node);
            byte = static_cast<std::uint8_t>(
                (byte & 15u) | (haplobubble::signed_endpoints::table_sides(
                                    side_set(value.counts[lo]), side_set(value.counts[hi]))
                                << 4u));
        }

        // For a P node, each edge except the parent edge is one part. The sign combinations replace the low 4 bits
        void record_p_combos(std::uint32_t node, std::uint32_t pole0, std::uint32_t pole1,
                             std::uint8_t combos_01)
        {
            if (pole1 < pole0)
                combos_01 = haplobubble::signed_endpoints::transpose_combo_set(combos_01);
            auto &byte = side_table.at(node);
            byte = static_cast<std::uint8_t>((byte & 0xf0u) | combos_01);
        }

        // A root P node has no compute_down call, so each of its edges is a part
        void record_root_p_sides(std::uint32_t node)
        {
            const auto skeleton = tree->skeleton(node);
            if (skeleton.node_count() != 2u)
                throw std::runtime_error("signed sides: root P poles");
            const std::array<std::uint32_t, 2> poles{
                {skeleton.original(0u), skeleton.original(1u)}};
            std::uint8_t combos = 0u;
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                std::array<Counts, 2> part{};
                if (!skeleton.is_virtual(edge))
                {
                    for (unsigned p = 0; p < 2u; ++p)
                        part[p] = input_counts_at(skeleton.real_edge(edge), poles[p]);
                }
                else
                {
                    const auto down = down_state(skeleton.virtual_twin(edge).tree_node);
                    for (unsigned p = 0; p < 2u; ++p)
                    {
                        const auto *count = counts_at(down, poles[p]);
                        if (!down.valid() || count == nullptr)
                            throw std::runtime_error("signed sides: root P child pole");
                        part[p] = *count;
                    }
                }
                combos |= haplobubble::signed_endpoints::cross_sides(side_set(part[0]),
                                                                     side_set(part[1]));
            }
            side_table.at(node) = 0u;
            record_p_combos(node, poles[0], poles[1], combos);
        }

        void store_down(std::uint32_t node, const BoundaryState &value)
        {
            if (side_table_requested)
                record_down_sides(node, value);
            const auto slot = state_slot(node);
            if (state_slots.empty() || !(slot & packed_leaf))
            {
                states[slot].down = value;
                return;
            }
            const auto poles = packed_poles(node, slot);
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
            const auto poles = packed_poles(node, slot);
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
            include(live_degrees.capacity_bytes());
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

        void profile_columns(const char *stage) const
        {
            using bfcore::capacity_bytes;
            bfcore::profile_query_columns(
                stage,
                {{"states", capacity_bytes(states)},
                 {"state_slots", capacity_bytes(state_slots)},
                 {"legacy_up", capacity_bytes(legacy_up)},
                 {"live_degrees", live_degrees.capacity_bytes()},
                 {"dense_unique_neighbors", capacity_bytes(dense_unique_neighbors)},
                 {"known_p_signatures", capacity_bytes(known_p_signatures)},
                 {"p_pending_s_neighbors", capacity_bytes(p_pending_s_neighbors)},
                 {"p_status", capacity_bytes(p_status)},
                 {"s_memberships", capacity_bytes(s_memberships)},
                 {"local_counts", capacity_bytes(local_counts)},
                 {"virtual_edge_to_parent", capacity_bytes(virtual_edge_to_parent)},
                 {"virtual_edge_from_parent", capacity_bytes(virtual_edge_from_parent)},
                 {"side_table", capacity_bytes(side_table)},
                 {"s_cycle_nodes", capacity_bytes(s_cycle_nodes)},
                 {"s_cycle_edges", capacity_bytes(s_cycle_edges)},
                 {"s_cuts", capacity_bytes(s_cuts)},
                 {"cut_oriented", capacity_bytes(cut_oriented)},
                 {"clique_endpoints", capacity_bytes(clique_endpoints)},
                 {"oriented_raw", capacity_bytes(oriented_raw)},
                 {"candidate_index_pairs", capacity_bytes(candidate_index_pairs)},
                 {"component_state", capacity_bytes(component_state)},
                 {"dfs_stack", capacity_bytes(dfs_stack)},
                 {"side_masks", capacity_bytes(side_masks)},
                 {"unique_neighbors_entries", static_cast<std::uint64_t>(unique_neighbors.size())},
                 {"total", scratch_bytes()}});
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

        // Snarls ignore same side self loops, and a loop between the two sides makes u a bad cut
        // The topology data still has the loops, so give loop nodes a fake record here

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
            // Set the key only after the full scan, so a failed run leaves no half built cache
            loop_records_binding_id = 0u;
            if ((view.header().flags & topov::has_self_loop_incidences_flag) == 0u)
            {
                loop_records_binding_id = key;
                return;
            }
            std::unordered_map<std::uint32_t, std::uint8_t> kinds;
#if defined(BF_SNARL_LOOP_CACHE_TESTING)
            observe_snarl_loop_cache_scan_for_test(false);
#endif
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
                    // class 1, where the only bad block is the loop's own fake block
                    record.reserved = topov::node_snarl_ready_valid_mask |
                                      (next << topov::node_snarl_ready_bad_class_shift) |
                                      (next == 1u ? topov::node_snarl_ready_last_bad_mask : 0u);
                }
                loop_records.emplace(node, record);
            }
#if defined(BF_SNARL_LOOP_CACHE_TESTING)
            observe_snarl_loop_cache_scan_for_test(true);
#endif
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
            // Not needed when the tree already gives the parent edge indices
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
            {
                if (side_table_requested && tree->node_type(node) == node_type_p)
                    record_root_p_sides(node);
                return;
            }
            // Packed leaf, already filled during setup, no need to decode again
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
                // The leaf is just these two real edges, so no child lookup or merge is needed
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
                // Only edges at the two poles count, so avoid scanning a big S/R skeleton
                const std::array<std::uint32_t, 2> local_poles{
                    {boundary_edge.target, boundary_edge.source}};
                if (skeleton.edges().native_rigid_backed())
                {
                    // One pass over the edges is enough for two degrees, so no full CSR is needed
                    std::array<unsigned, 2> parent_occurrences{};
                    for (std::uint32_t edge_id = 0; edge_id < skeleton.edge_count(); ++edge_id)
                    {
                        const auto edge = skeleton.edge(edge_id);
                        for (unsigned p = 0; p < 2u; ++p)
                        {
                            const unsigned occurrences = unsigned(edge.source == local_poles[p]) +
                                                         unsigned(edge.target == local_poles[p]);
                            for (unsigned occurrence = 0; occurrence < occurrences; ++occurrence)
                            {
                                if (edge_id == parent_edge)
                                {
                                    ++parent_occurrences[p];
                                    continue;
                                }
                                if (edge.real_edge != invalid32)
                                {
                                    add(state.counts[p],
                                        input_counts_at(edge.real_edge, state.pole[p]));
                                }
                                else
                                {
                                    const auto neighbor = edge.twin_tree_node;
                                    if (neighbor == parent || plan->parent(neighbor) != node)
                                        throw std::runtime_error("snarl boundary child binding");
                                    const auto down = down_state(neighbor);
                                    const auto *count = counts_at(down, state.pole[p]);
                                    if (!down.valid() || count == nullptr)
                                        throw std::runtime_error("snarl boundary child pole");
                                    add(state.counts[p], *count);
                                }
                            }
                        }
                    }
                    if (parent_occurrences[0] != 1u || parent_occurrences[1] != 1u)
                        throw std::runtime_error("snarl boundary parent incidence");
                }
                else
                {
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
                }
                store_down(node, state);
                return;
            }
            const bool capture_p = local_s3_enabled && derive_outside && tree->compact_backed() &&
                                   tree->node_type(node) == node_type_p &&
                                   skeleton.node_count() == 2u && skeleton.edge_count() <= 7u &&
                                   plan->children(node).size() <= 4u;
            // At most six branches, so each count fits in one byte (in the unused S cut space)
            // The parent part is added later, once all S cut summaries exist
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

            const bool side_p = side_table_requested && tree->node_type(node) == node_type_p;
            std::uint8_t side_p_combos = 0u;
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint32_t input = skeleton.real_edge(edge);
                    BoundaryState real;
                    real.pole = state.pole;
                    std::array<std::uint8_t, 2> sides{};
                    for (std::size_t pole = 0; pole < state.pole.size(); ++pole)
                    {
                        const auto count = input_counts_at(input, state.pole[pole]);
                        add(state.counts[pole], count);
                        if (capture_p)
                            real.counts[pole] = count;
                        sides[pole] = side_set(count);
                    }
                    if (side_p)
                        side_p_combos |=
                            haplobubble::signed_endpoints::cross_sides(sides[0], sides[1]);
                    capture_branch(real, invalid32);
                    continue;
                }
                const std::uint32_t neighbor = skeleton.virtual_twin(edge).tree_node;
                if (neighbor == parent)
                    continue;
                const auto down = down_state(neighbor);
                capture_branch(down, neighbor);
                merge_boundary(state, down);
                if (side_p)
                {
                    const auto *a = counts_at(down, state.pole[0]);
                    const auto *b = counts_at(down, state.pole[1]);
                    if (a == nullptr || b == nullptr)
                        throw std::runtime_error("signed sides: P child pole");
                    side_p_combos |=
                        haplobubble::signed_endpoints::cross_sides(side_set(*a), side_set(*b));
                }
            }
            store_down(node, state);
            if (side_p)
                record_p_combos(node, state.pole[0], state.pole[1], side_p_combos);
            if (capture_p)
            {
                auto &stored = states.at(state_slot(node));
                stored.s_cuts = signatures;
                stored.s_cut_count = rejected_p ? p_signature_rejected : p_signature_ready;
            }
        }

        void build_local_counts_for_parent_skeleton(std::uint32_t parent,
                                                    const spqrv::BorrowedSpqrSkeleton &skeleton,
                                                    std::vector<Counts> &out)
        {
            out.assign(skeleton.node_count(), Counts{});
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                const auto &record = skeleton.edge(edge);
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint32_t input = skeleton.real_edge(edge);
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

        // Add up the skeleton once, then take away each child. Workers share no counters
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
                if (side_table_requested && !derive_outside)
                    record_outside_sides(child, result);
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
                if (arc.neighbor == node)
                    continue;
                if (legacy_signed_loop_triviality && arc.neighbor == node)
                {
                    // Split self loops only lead back here. Count them only when a loop is seen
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
                // The writer with end sides uses the source side for both ends of a self loop,
                // so do the same here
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

        // Where node sides go for the ALL output. Set once per output, not per pair
        const RawTopologySink *side_sink = nullptr;
        bool side_capture = false;
        bool signed_factors(const RawTopologySink &sink) noexcept
        {
            if (&sink != side_sink)
            {
                side_sink = &sink;
                side_capture = signed_sink == nullptr && sink.wants_signed_endpoints();
            }
            return side_capture;
        }

        static std::uint8_t signed_pair_code(const OrientedEndpoint &first,
                                             const OrientedEndpoint &second,
                                             std::uint64_t first_raw, std::uint64_t second_raw)
        {
            if (first.sign == Sign::none || second.sign == Sign::none)
                throw std::runtime_error("signed endpoints: snarl endpoint has no side");
            const bool first_minus = first.sign == Sign::minus;
            const bool second_minus = second.sign == Sign::minus;
            return first_raw < second_raw
                       ? haplobubble::signed_endpoints::pair_code(first_minus, second_minus)
                       : haplobubble::signed_endpoints::pair_code(second_minus, first_minus);
        }

        // Pairs of two sides of one node are not reported, only counted in signed mode
        void count_same_node_pair(const OrientedEndpoint &first,
                                  const OrientedEndpoint &second) const noexcept
        {
            if (first.node != invalid32 && second.node != invalid32 && first.sign != second.sign &&
                first.sign != Sign::none && second.sign != Sign::none &&
                (first.node == second.node || raw_node(first.node) == raw_node(second.node)))
                haplobubble::signed_endpoints::counters().same_raw_pairs.fetch_add(
                    1u, std::memory_order_relaxed);
        }

        void push_pair(RawTopologySink &sink, const OrientedEndpoint &first,
                       const OrientedEndpoint &second)
        {
            if (first.node == invalid32 || second.node == invalid32 || first.node == second.node ||
                trash(first.node) || trash(second.node))
            {
                if (signed_factors(sink))
                    count_same_node_pair(first, second);
                return;
            }
            const std::uint64_t first_raw = raw_node(first.node);
            const std::uint64_t second_raw = raw_node(second.node);
            if (first_raw == second_raw)
            {
                if (signed_factors(sink))
                    count_same_node_pair(first, second);
                return;
            }
            const bool known = matches_known_p(first_raw, second_raw);
            const bool nontrivial = known ? known_nontrivial(first, second, first_raw, second_raw)
                                          : oriented_pair_nontrivial(first, second);
            if (signed_sink)
                signed_sink->push_snarl(first_raw, static_cast<std::uint8_t>(first.sign),
                                        second_raw, static_cast<std::uint8_t>(second.sign),
                                        nontrivial, first.node, second.node);
            auto pair = make_raw_topology_pair(first_raw, second_raw, snarl_mask(),
                                               nontrivial ? snarl_mask() : 0u);
            if (signed_factors(sink))
                pair.reserved[0] = signed_pair_code(first, second, first_raw, second_raw);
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
                if (signed_factors(sink))
                    count_same_node_pair(first, second);
                return;
            }
            clique_endpoints.clear();
            clique_endpoints.push_back(raw_node(first.node));
            clique_endpoints.push_back(raw_node(second.node));
            if (clique_endpoints[0] == clique_endpoints[1])
            {
                if (signed_factors(sink))
                    count_same_node_pair(first, second);
                return;
            }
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
            auto clique = make_raw_topology_clique_view(clique_endpoints.data(),
                                                        clique_endpoints.size(), snarl_mask(),
                                                        nontrivial ? snarl_mask() : 0u, factor_id);
            if (signed_factors(sink))
                clique.endpoint_signs =
                    signed_pair_code(first, second, raw_node(first.node), raw_node(second.node));
            if (known)
                sink.push_known_p_clique(known_p_owner, clique);
            else
                sink.push_clique(clique);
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
            // A proper loop makes its node a bad cut, so no S merge across it is needed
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
                // Leaf already fully handled on first read. Its cut bit is still there for P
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

        bool emit_local_s3(std::uint32_t node, const spqrv::BorrowedSpqrSkeleton &sk,
                           RawTopologySink &sink, SnarlNodeState &result,
                           const std::uint32_t *native_series = nullptr)
        {
            if (!local_s3_enabled || !derive_outside)
                return false;
            const auto parent = plan->parent(node);
            if (!native_series && !sk.has_cyclic_order())
                return false;
            std::array<std::uint32_t, 3> local{}, mapped{};
            std::array<Sign, 3> previous{}, next{};
            previous.fill(Sign::none);
            next.fill(Sign::none);
            if (const auto *series = native_series ? native_series : sk.leaf_series_recipe())
            {
                // The stored cycle is x, z, y, x, so get the three cut sides from it directly
                if (series[5] != parent)
                    throw std::runtime_error("snarl S3 recipe parent");
                for (unsigned i = 0; i < 3u; ++i)
                {
                    local[i] = series[i];
                    mapped[i] = topology_node(local[i]);
                }
                if (local[0] == local[1] || local[0] == local[2] || local[1] == local[2])
                    throw std::runtime_error("snarl S3 recipe repeated vertex");
                const auto sides = [&](std::uint32_t edge, std::uint32_t a, std::uint32_t b)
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
                const auto first = sides(series[3], local[0], local[1]);
                const auto second = sides(series[4], local[1], local[2]);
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
                    if (edge.real_edge != invalid32)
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
            // Keep the cycle order of events, because emit_p() must still run after all S cuts are ready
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

        void emit_s_body(std::uint32_t node, const spqrv::BorrowedSpqrSkeleton &skeleton,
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

        void mark_side_table_complete() noexcept
        {
            if (!side_table_requested)
                return;
            shared->side_table_complete = true;
            shared->side_table_block = block.block;
        }

        static std::uint8_t real_side_of(const void *state, std::uint64_t edge,
                                         std::uint32_t block_local)
        {
            const auto &impl = *static_cast<const Impl *>(state);
            if (edge > std::numeric_limits<std::uint32_t>::max())
                throw std::out_of_range("signed sides: block input edge");
            const Sign sign = impl.input_sign_at(static_cast<std::uint32_t>(edge), block_local);
            return sign == Sign::plus    ? haplobubble::signed_endpoints::side_plus
                   : sign == Sign::minus ? haplobubble::signed_endpoints::side_minus
                                         : std::uint8_t{0u};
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
            mark_side_table_complete();
            reader_view = {};
            tree = nullptr;
            if (plan && plan->tree_node_count() >= 100000u)
            {
                std::vector<SnarlNodeState>().swap(states);
                std::vector<std::uint32_t>().swap(state_slots);
                std::vector<BoundaryState>().swap(legacy_up);
                live_degrees.release();
            }
        }

        void validate_and_prepare(const spqrv::BorrowedSpqrTree &borrowed_tree,
                                  const topov::MappedTopologyView &mapped_topology,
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
            cached_r_leaf = invalid32;
            // Read once, since this runs for every block. On unless the env var is set
            static const bool pack_rigid_leaves_enabled =
                std::getenv("BF_DISABLE_SNARL_PACKED_R_LEAVES") == nullptr;
            shared->pack_rigid_leaves = pack_rigid_leaves_enabled;
            shared->packed_p_leaves = shared->packed_r_leaves = 0u;
            local_s3_enabled = phase_barriers && std::getenv("BF_EXPERIMENTAL_J1_PIPELINE") &&
                               !std::getenv("BF_DISABLE_LOCAL_SNARL_S3");
            profile_local_s3 = false;
            local_s3_nodes = 0u;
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

            shared->tree = &borrowed_tree;
            bind_reader(borrowed_tree);
            topology = &mapped_topology;
            plan = &traversal_plan;
            block = topology_block;
            nodes = topology->nodes();
            edges = topology->edges();
            csr_offsets = topology->csr_offsets();
            csr_arcs = topology->csr_arcs();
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
            if (block_node_count() > std::numeric_limits<std::uint32_t>::max() ||
                input_edge_count() > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::length_error("snarl block exceeds local id width");
            }
            const bool build_live_degrees = tree->compact_backed() && exact_degrees.empty() &&
                                            !(disable_outside && disable_outside[0] == '1');
            if (build_live_degrees)
            {
                live_degrees.assign(block_node_count());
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
                    live_degrees.increment(endpoint.source, source_sign(orientation));
                    live_degrees.increment(endpoint.target, endpoint.source == endpoint.target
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
            shared->side_table_complete = false;
            if (side_table_requested)
                side_table.assign(state_count, 0u);
            else if (side_table.capacity() != 0u)
                std::vector<std::uint8_t>().swap(side_table);
            std::uint64_t pack_minimum = 100000u;
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            if (const char *forced = std::getenv("BF_DIAGNOSTIC_SNARL_PACK_MIN_TREE_NODES"))
                pack_minimum = std::strtoull(forced, nullptr, 10);
#endif
            const bool pack_states = phase_barriers && tree->compact_backed() &&
                                     state_count >= pack_minimum && state_count < packed_leaf;
            const bool summarize_empty_s3 = pack_states && derive_outside &&
                                            std::getenv("BF_DISABLE_LOCAL_SNARL_S3") == nullptr;
            // Only when query output runs on one thread. These leaf cuts do not need the parent DP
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
                side_sink = nullptr;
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
                    bool leaf = false, rigid_leaf = false;
                    bool silent = false, foreign = false;
                    BoundaryState leaf_down;
                    std::array<std::uint32_t, 7> prepared_leaf;
                    if (type == node_type_s && node != plan->root() &&
                        plan->children(node).empty() &&
                        tree->node_type(plan->parent(node)) == node_type_p)
                    {
                        if (tree->leaf_triangle(node, prepared_leaf))
                        {
                            const auto *r = prepared_leaf.data();
                            leaf = r[5] == plan->parent(node) && r[0] != r[1] && r[0] != r[2] &&
                                   r[1] != r[2];
                            if (leaf)
                            {
                                leaf_down.pole = {{r[2], r[0]}};
                                leaf_down.counts[0] = input_counts_at(r[4], r[2]);
                                leaf_down.counts[1] = input_counts_at(r[3], r[0]);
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
                                        const auto first = unique_sign(input_counts_at(r[3], r[1]));
                                        const auto second =
                                            unique_sign(input_counts_at(r[4], r[1]));
                                        const auto record = node_record(topology_node(r[1]));
                                        foreign = (!(record.flags & topov::node_cut_flag) ||
                                                   bad_class(record) == 1u) &&
                                                  first != Sign::none && second != Sign::none &&
                                                  first != second;
                                    }
                                }
                            }
                        }
                    }
                    else if (shared->pack_rigid_leaves && type == node_type_s &&
                             node != plan->root() && plan->children(node).empty() &&
                             tree->node_type(plan->parent(node)) == node_type_r &&
                             tree->leaf_triangle(node, prepared_leaf))
                    {
                        // Same checks as the R and S3 leaf shortcut in the ultrabubble code. Others use the general path
                        // The leaf data is pole_a, middle, pole_b, first, second, neighbor, twin
                        const auto *r = prepared_leaf.data();
                        const auto parent = plan->parent(node);
                        if (r[5] == parent && r[6] != invalid32 &&
                            tree->transient_parent_edge(node) == 2u &&
                            tree->transient_parent_twin_edge(node) == r[6] && r[0] != r[1] &&
                            r[0] != r[2] && r[1] != r[2] && r[3] < input_edge_count() &&
                            r[4] < input_edge_count())
                        {
                            // the same two real edges that compute_down reads
                            BoundaryState candidate;
                            candidate.pole = {{r[2], r[0]}};
                            candidate.counts[0] = input_counts_at(r[4], r[2]);
                            candidate.counts[1] = input_counts_at(r[3], r[0]);
                            const auto unit = [](const Counts &c) {
                                return (c.plus == 1u && c.minus == 0u) ||
                                       (c.plus == 0u && c.minus == 1u);
                            };
                            if (unit(candidate.counts[0]) && unit(candidate.counts[1]))
                            {
                                leaf = rigid_leaf = true;
                                leaf_down = candidate;
                            }
                        }
                    }
                    state_slots[node] =
                        leaf ? packed_leaf | (rigid_leaf ? packed_r_parent : 0u) : dense_states++;
                    if (leaf)
                    {
                        if (rigid_leaf)
                            ++shared->packed_r_leaves;
                        else
                            ++shared->packed_p_leaves;
                    }
                    if (leaf)
                        store_down(node, leaf_down);
                    if (silent)
                        state_slots[node] |=
                            packed_cuts_ready | (foreign ? packed_foreign_cut : 0u);
                    else if (leaf && !rigid_leaf && emit_native_s3)
                    {
                        SnarlNodeState cuts;
                        with_known_p(plan->parent(node),
                                     [&]
                                     {
                                         if (!emit_local_s3(node, {}, *early_leaf_output, cuts,
                                                            prepared_leaf.data()))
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

        // Signed form of a cut clique, where each node side is one endpoint (node << 1 | minus).
        // The two sides of the same node never form a pair
        void make_signed_clique_factor(const std::vector<OrientedEndpoint> &oriented,
                                       std::uint64_t factor_id, RawTopologySink &sink)
        {
            oriented_raw.clear();
            oriented_raw.reserve(oriented.size());
            for (const auto &endpoint : oriented)
            {
                if (endpoint.node == invalid32 || endpoint.sign == Sign::none ||
                    trash(endpoint.node))
                    continue;
                const std::uint64_t raw = raw_node(endpoint.node);
                if (raw > (std::numeric_limits<std::uint64_t>::max() >> 1u))
                    throw std::overflow_error("signed clique raw endpoint width");
                oriented_raw.emplace_back((raw << 1u) | (endpoint.sign == Sign::minus ? 1u : 0u),
                                          endpoint.node, endpoint.sign);
            }
            std::sort(oriented_raw.begin(), oriented_raw.end());
            oriented_raw.erase(std::unique(oriented_raw.begin(), oriented_raw.end()),
                               oriented_raw.end());
            clique_endpoints.clear();
            clique_group_offsets.clear();
            clique_single_nodes.clear();
            std::uint64_t raws = 0u, double_sided = 0u;
            for (std::size_t i = 0; i < oriented_raw.size(); ++i)
            {
                const auto &item = oriented_raw[i];
                const std::uint64_t key = std::get<0>(item);
                if (clique_endpoints.empty() || clique_endpoints.back() != key)
                {
                    if (clique_endpoints.empty() || (clique_endpoints.back() >> 1u) != (key >> 1u))
                        ++raws;
                    else
                        ++double_sided;
                    clique_endpoints.push_back(key);
                    clique_group_offsets.push_back(static_cast<std::uint64_t>(i));
                    clique_single_nodes.push_back(std::get<1>(item));
                }
                else if (clique_single_nodes.back() != std::get<1>(item))
                {
                    clique_single_nodes.back() = invalid32;
                }
            }
            clique_group_offsets.push_back(static_cast<std::uint64_t>(oriented_raw.size()));
            if (double_sided)
                haplobubble::signed_endpoints::counters().clique_double_sided.fetch_add(
                    double_sided, std::memory_order_relaxed);
            if (raws < 2u)
                return;

            candidate_index_pairs.clear();
            for (std::size_t g = 0; g + 1u < clique_group_offsets.size(); ++g)
            {
                for (auto i = clique_group_offsets[g]; i < clique_group_offsets[g + 1u]; ++i)
                {
                    const std::uint32_t node = std::get<1>(oriented_raw[i]);
                    const std::uint32_t neighbor =
                        unique_neighbor(node, std::get<2>(oriented_raw[i]));
                    if (neighbor == invalid32)
                        continue;
                    const std::uint64_t neighbor_raw = raw_node(neighbor);
                    if (neighbor_raw == (clique_endpoints[g] >> 1u))
                        continue;
                    for (std::uint64_t side = 0u; side < 2u; ++side)
                    {
                        const auto found =
                            std::lower_bound(clique_endpoints.begin(), clique_endpoints.end(),
                                             (neighbor_raw << 1u) | side);
                        if (found == clique_endpoints.end() ||
                            *found != ((neighbor_raw << 1u) | side))
                            continue;
                        const std::uint64_t other =
                            static_cast<std::uint64_t>(found - clique_endpoints.begin());
                        candidate_index_pairs.push_back(
                            g < other ? std::make_pair(std::uint64_t(g), other)
                                      : std::make_pair(other, std::uint64_t(g)));
                    }
                }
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
                const auto check_group = [&](std::uint64_t group, std::uint32_t expected)
                {
                    for (auto i = clique_group_offsets.at(group);
                         i < clique_group_offsets.at(group + 1u); ++i)
                        if (unique_neighbor(std::get<1>(oriented_raw[i]),
                                            std::get<2>(oriented_raw[i])) != expected)
                            return false;
                    return true;
                };
                if (check_group(candidate.first, second_node) &&
                    check_group(candidate.second, first_node))
                    clique_exceptions.push_back({candidate.first, candidate.second, 0u, {}});
            }
            auto view = make_raw_topology_clique_view(
                clique_endpoints.data(), clique_endpoints.size(), snarl_mask(), snarl_mask(),
                factor_id, clique_exceptions.empty() ? nullptr : clique_exceptions.data(),
                clique_exceptions.size());
            view.endpoint_signs = haplobubble::signed_endpoints::signed_raw_clique_flag;
            sink.push_clique(view);
        }

        void make_clique_factor(const std::vector<OrientedEndpoint> &oriented,
                                std::uint64_t factor_id, RawTopologySink &sink)
        {
            if (signed_factors(sink))
            {
                make_signed_clique_factor(oriented, factor_id, sink);
                return;
            }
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

            // The standalone output needs each pair with its sides,
            // so save the sides before they are dropped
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
    void SnarlWorkspace::bind_native_factors(const topov::MappedTopologyView &topology,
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
        s.edges = topology.edges();
        s.csr_offsets = topology.csr_offsets();
        s.csr_arcs = topology.csr_arcs();
        s.bind_loop_records(topology);
        // No tree walk here. Drop the borrowed pointers before the worker is reused
        s.shared->tree = nullptr;
        s.tree = nullptr;
        s.plan = nullptr;
        s.is_prepared = false;
        s.is_finished = false;
        s.cached_p_projection_owner = invalid32;
        s.cached_boundary_parent = invalid32;
        s.cached_r_leaf = invalid32;
        s.known_p_enabled = false;
        s.known_p_owner = invalid32;
        s.known_p_lo = s.known_p_hi = 0u;
        // P ids are per block, so clear signature bits when a worker is reused
        s.known_p_signatures.clear();
        s.cached_p_owner = invalid32;
        s.cached_p_signatures = 0u;
        // clear() zeroes every bucket, so if an earlier block grew the map, free it instead
        const auto neighbor_budget = std::max<std::uint64_t>(
            64u, 4u * static_cast<std::uint64_t>(block.node_end - block.node_begin));
        if (s.unique_neighbors.bucket_count() > neighbor_budget)
        {
            decltype(s.unique_neighbors) empty;
            s.unique_neighbors.swap(empty);
        }
        else if (!s.unique_neighbors.empty())
            s.unique_neighbors.clear();
        // clear marks left by an interrupted check
        for (const auto node : s.touched_nodes)
            s.side_masks[node] = 0u;
        s.touched_nodes.clear();
        s.side_stack.clear();
        if (dense_cache && block.node_end - block.node_begin >= 100000u &&
            s.nodes.size <= std::uint64_t{invalid32} - 1u &&
            s.nodes.size <= 2u * (block.node_end - block.node_begin))
            s.dense_unique_neighbors.assign(2u * s.nodes.size, invalid32);
        else
            s.dense_unique_neighbors.clear();
        s.signed_sink = nullptr;
        s.side_sink = nullptr;
        s.legacy_signed_loop_triviality = false;
    }
    void SnarlWorkspace::emit_native_pair(std::uint32_t first, bool first_minus,
                                          std::uint32_t second, bool second_minus, bool p_factor,
                                          std::uint64_t factor_id, RawTopologySink &output)
    {
        const OrientedEndpoint a{first, first_minus ? Sign::minus : Sign::plus};
        const OrientedEndpoint b{second, second_minus ? Sign::minus : Sign::plus};
        impl_->signed_sink = output.signed_snarl_sink();
        impl_->side_sink = nullptr;
        if (p_factor)
            impl_->push_p_factor(output, a, b, factor_id);
        else
            impl_->push_pair(output, a, b);
    }
    void SnarlWorkspace::emit_native_two_pole_block(const topov::MappedTopologyView &topology,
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
        s.side_sink = nullptr;
        s.legacy_signed_loop_triviality = s.signed_sink && s.signed_sink->legacy_loop_triviality();
        // A repeated self loop makes this pole a cut, and a mixed one adds a bad block there
        // Count each loop once, not once per CSR entry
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
            // Same counts as emit_p_body(). Parallel links each count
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
                    return;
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
    bool SnarlWorkspace::native_mixed_self_loop(std::uint32_t node)
    {
        return impl_->mixed_self_loop(node);
    }
    const topov::TopologyNodeRecord &SnarlWorkspace::native_node_record(std::uint32_t node) const
    {
        return impl_->node_record(node);
    }
    void SnarlWorkspace::bind_native_p_owner(std::uint32_t owner, std::uint32_t first,
                                             std::uint32_t second)
    {
        impl_->known_p_owner = owner;
        if (owner != invalid32)
        {
            auto a = impl_->raw_node(first), b = impl_->raw_node(second);
            if (b < a)
                std::swap(a, b);
            impl_->known_p_lo = a;
            impl_->known_p_hi = b;
        }
    }
    bool SnarlWorkspace::native_verify_small_component(std::uint32_t first, bool first_minus,
                                                       std::uint32_t second, bool second_minus)
    {
        return impl_->verify_small_component({first, first_minus ? Sign::minus : Sign::plus},
                                             {second, second_minus ? Sign::minus : Sign::plus});
    }
    SnarlWorkspace::SnarlWorkspace(SnarlWorkspace &&) noexcept = default;
    SnarlWorkspace &SnarlWorkspace::operator=(SnarlWorkspace &&) noexcept = default;

    void SnarlWorkspace::request_side_table(bool enabled) noexcept
    {
        impl_->side_table_requested = enabled;
    }

    SideTableView SnarlWorkspace::side_table(std::uint64_t block,
                                             std::uint64_t tree_nodes) const noexcept
    {
        const auto &shared = *impl_->shared;
        if (!shared.side_table_requested || !shared.side_table_complete ||
            shared.side_table_block != block || shared.side_table.size() != tree_nodes)
            return {};
        return {shared.side_table.data(), shared.side_table.size(), impl_.get(),
                &Impl::real_side_of};
    }

    void SnarlWorkspace::compute_side_table(const spqrv::BorrowedSpqrTree &tree,
                                            const topov::MappedTopologyView &topology,
                                            const topov::TopologyBlockRecord &block,
                                            const SpqrTraversalPlan &plan)
    {
        auto &impl = *impl_;
        if (!impl.side_table_requested)
            throw std::logic_error("signed sides: side table was not requested");
        impl.signed_sink = nullptr;
        impl.side_sink = nullptr;
        impl.validate_and_prepare(tree, topology, block, plan);
        for (const auto node : plan.postorder())
            impl.compute_down(node);
        if (!impl.derive_outside)
        {
            const auto order = plan.postorder();
            for (auto it = order.end(); it != order.begin();)
                impl.compute_all_up(*--it);
        }
        impl.p_remaining = 0u;
        impl.is_finished = true;
        impl.mark_side_table_complete();
        impl.reader_view = {};
        impl.tree = nullptr;
        if (plan.tree_node_count() >= 100000u)
        {
            std::vector<SnarlNodeState>().swap(impl.states);
            std::vector<std::uint32_t>().swap(impl.state_slots);
            std::vector<BoundaryState>().swap(impl.legacy_up);
            impl.live_degrees.release();
        }
    }

    void SnarlWorkspace::release_side_table() noexcept
    {
        auto &shared = *impl_->shared;
        shared.side_table_complete = false;
        if (shared.side_table.capacity() >= (std::size_t{1} << 20u))
            std::vector<std::uint8_t>().swap(shared.side_table);
    }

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
        if (!impl.is_prepared || impl.shared->tree != &tree || impl.plan != &plan)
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
        impl.side_sink = nullptr;
        impl.legacy_signed_loop_triviality =
            impl.signed_sink && impl.signed_sink->legacy_loop_triviality();
        impl.compute_all_up(root);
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
        impl.signed_sink = sink.signed_snarl_sink();
        impl.side_sink = nullptr;
        impl.legacy_signed_loop_triviality =
            impl.signed_sink && impl.signed_sink->legacy_loop_triviality();
        impl.nodes = topology.nodes();
        impl.edges = topology.edges();
        impl.csr_offsets = topology.csr_offsets();
        impl.csr_arcs = topology.csr_arcs();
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

        // Cut output repeats neighbour lookups. Use the dense cache for big components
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

    SpqrTopologyCertificate run_parallel_spqr_snarl_kernel(
        const spqrv::BorrowedSpqrTree &tree, const topov::MappedTopologyView &topology,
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
        // Optional memory markers for big blocks, written to stderr
        const bool profile_memory = plan.tree_node_count() >= 100000u &&
                                    block.input_edge_end - block.input_edge_begin >= (1u << 20u) &&
                                    bfcore::profile_query_memory_enabled();
        const auto mark = [&](const char *stage)
        {
            if (!profile_memory)
                return;
            bfcore::profile_query_memory(stage, plan.tree_node_count(),
                                         block.input_edge_end - block.input_edge_begin);
            state.profile_columns(stage);
        };
        mark("snarl_kernel_begin");
        state.validate_and_prepare(tree, topology, block, plan, true,
                                   early_leaf_output ? sinks[0].get() : nullptr);
        mark("snarl_kernel_prepared");
        if (serial && tree.compact_backed() && plan.tree_node_count() >= 100000u &&
            state.nodes.size <= std::uint64_t{invalid32} - 1u &&
            state.nodes.size <= 2u * state.block_node_count())
        {
            // Two values are reserved (unseen, ambiguous). The size check above avoids clashes
            if (state.dense_unique_neighbors.empty())
                state.dense_unique_neighbors.assign(2u * state.nodes.size, invalid32);
        }
        state.known_p_enabled = serial && outputs[0] && outputs[0]->accepts_known_p();
        if (serial && tree.compact_backed() && state.known_p_enabled)
            state.local_s3_enabled = std::getenv("BF_DISABLE_LOCAL_SNARL_S3") == nullptr;
        state.known_p_owner = invalid32;
        if (state.known_p_enabled)
            state.known_p_signatures.resize(plan.tree_node_count());
        // Not needed, because all S summaries finish before any P output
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
            contexts[lane]->side_sink = nullptr;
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
        mark("snarl_kernel_scratch_ready");
        std::vector<std::uint64_t> post(outputs.size()), pre(outputs.size());
        schedule.postorder(
            [&](auto lane, auto node)
            {
                contexts[lane]->compute_down(node);
                ++post[lane];
            });
        mark("snarl_kernel_postorder_done");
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
                // In serial mode, S nodes and tree edges are emitted right away while still in cache. P nodes wait
                if (serial)
                    emit_s_rr(lane, node);
            });
        if (!serial)
            schedule.independent(plan.tree_node_count(), emit_s_rr);
        mark("snarl_kernel_preorder_done");
        // All S summaries are done before any P node reads them
        schedule.independent(plan.tree_node_count(),
                             [&](auto lane, auto id)
                             {
                                 if (tree.node_type(id) == node_type_p)
                                     contexts[lane]->emit_p(id, *sinks[lane]);
                             });
        mark("snarl_kernel_p_done");
        // Work in chunks to avoid one atomic operation per input edge
        constexpr std::uint64_t chunk = 16384;
        const auto chunks = (state.input_edge_count() + chunk - 1u) / chunk;
        schedule.batches(chunks, [&](auto lane, auto i)
                         { contexts[lane]->emit_e(*sinks[lane], i * chunk, (i + 1u) * chunk); });
        state.p_remaining = 0;
        state.is_finished = true;
        state.mark_side_table_complete();
        mark("snarl_kernel_e_done");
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
        if (plan.tree_node_count() >= 100000u && std::getenv("BF_PROFILE_QUERY_MEMORY"))
        {
            std::cerr << "[query-memory-counters] stage=snarl block=" << block.block
                      << " tree_nodes=" << plan.tree_node_count()
                      << " dense_states=" << state.states.size() << " state_bytes="
                      << saturating_size_bytes(state.states.size(), sizeof(SnarlNodeState))
                      << " packed_p_leaves=" << state.shared->packed_p_leaves
                      << " packed_r_leaves=" << state.shared->packed_r_leaves
                      << " pair_factors=" << certificate.pair_factors << '\n';
        }
        // Free a big block's states early. Nothing reads them after output
        if (plan.tree_node_count() >= 100000u)
        {
            std::vector<SnarlNodeState>().swap(state.states);
            std::vector<std::uint32_t>().swap(state.state_slots);
            std::vector<BoundaryState>().swap(state.legacy_up);
            state.live_degrees.release();
            std::vector<std::uint32_t>().swap(state.dense_unique_neighbors);
            std::vector<std::uint8_t>().swap(state.known_p_signatures);
        }
        mark("snarl_kernel_released");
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
            std::uint32_t s;
            std::uint32_t t;
            // u32 is enough, because degrees can't exceed a block's arc count. Sums below use u64
            std::uint32_t local_out_s;
            std::uint32_t local_in_t;
            std::uint32_t local_out_t;
            std::uint32_t local_in_s;
            // Packed into bits to save space, and the size checks below fail if packing changes
            bool global_source_sink : 1;
            bool direct_st : 1;
            bool direct_ts : 1;
            bool leakage : 1;
            bool acyclic : 1;
            // Set only at query time and stored in spare bits. same_edge_state() ignores it
            bool validated_s3_leaf : 1;

            // C++17 has no default values for bit fields, so set them here
            EdgeState() noexcept
                : s(invalid_id), t(invalid_id), local_out_s(0u), local_in_t(0u), local_out_t(0u),
                  local_in_s(0u), global_source_sink(false), direct_st(false), direct_ts(false),
                  leakage(false), acyclic(true), validated_s3_leaf(false)
            {
            }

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
        static_assert(std::is_trivially_copyable<EdgeState>::value);
        static_assert(sizeof(EdgeState) == 28u);
        static_assert(sizeof(TreeNodeState) == 56u);

        std::uint32_t checked_local_degree(std::uint64_t value)
        {
            if (value > std::numeric_limits<std::uint32_t>::max())
                fail("SPQR expansion degree exceeds local arc-id width");
            return static_cast<std::uint32_t>(value);
        }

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

        // Parallel workers store results here, and the caller sorts and writes them in tree order
        struct DeferredCandidateRecord
        {
            std::uint32_t tree_node = invalid_id;
            std::uint32_t source = invalid_id;
            std::uint32_t sink = invalid_id;
            std::uint8_t phase = 0u;   // 0 is edge, 1 is P node
            std::uint8_t ordinal = 0u; // order inside one slot
        };
        static_assert(sizeof(DeferredCandidateRecord) == 16u);

        void radix_sort_deferred_candidates(std::vector<DeferredCandidateRecord> &values)
        {
            if (values.size() < 2u)
                return;
            constexpr std::size_t radix = 1u << 16u;
            constexpr std::uint32_t mask = 0xffffu;
            std::vector<std::size_t> positions(radix);
            std::vector<DeferredCandidateRecord> scratch(values.size());
            for (std::uint32_t pass = 0u; pass != 2u; ++pass)
            {
                const std::uint32_t shift = pass * 16u;
                std::fill(positions.begin(), positions.end(), 0u);
                for (const auto &value : values)
                {
                    ++positions[(value.tree_node >> shift) & mask];
                }
                std::size_t begin = 0u;
                for (std::size_t bucket = 0u; bucket != radix; ++bucket)
                {
                    const std::size_t count = positions[bucket];
                    positions[bucket] = begin;
                    begin += count;
                }
                for (const auto &value : values)
                {
                    scratch[positions[(value.tree_node >> shift) & mask]++] = value;
                }
                values.swap(scratch);
            }
        }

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

        // Most S/P skeletons are tiny, so use a small fixed workspace (no maps, no CSR)
        constexpr std::uint32_t small_sp_capacity = 16u;

        struct SmallSpEdge
        {
            std::uint32_t source = invalid_id;
            std::uint32_t target = invalid_id;
            std::uint32_t block_source = invalid_id;
            std::uint32_t block_target = invalid_id;
            std::uint32_t local_source = invalid_id;
            std::uint32_t local_target = invalid_id;
            std::uint32_t neighbor = invalid_id;
            bool virtual_edge = false;
        };

        struct SmallSpBranch
        {
            std::uint32_t graph_edge = invalid_id;
            std::uint32_t neighbor = invalid_id;
            const EdgeState *incoming = nullptr;
            EdgeState *outgoing = nullptr;
            EdgeState before{};
            EdgeState proposed{};
        };

        struct SmallSpScratch
        {
            std::uint32_t tree_node = invalid_id;
            std::uint32_t node_count = 0u;
            std::uint32_t edge_count = 0u;
            std::uint32_t graph_edge_count = 0u;
            std::uint32_t branch_count = 0u;
            std::uint32_t p_direct_01 = 0u;
            std::uint32_t p_direct_10 = 0u;
            bool p_summary_ready = false;
            std::array<std::uint32_t, small_sp_capacity> originals;
            std::array<split_view::SplitVertexDegreeRecord, small_sp_capacity> global_degrees;
            std::array<SmallSpEdge, small_sp_capacity> edges;
            std::array<std::uint64_t, small_sp_capacity> local_in;
            std::array<std::uint64_t, small_sp_capacity> local_out;
            std::array<std::uint8_t, small_sp_capacity> local_source_sink;
            std::array<std::uint8_t, small_sp_capacity> local_leakage;
            std::array<std::uint32_t, small_sp_capacity> graph_sources;
            std::array<std::uint32_t, small_sp_capacity> graph_targets;
            std::array<std::uint32_t, small_sp_capacity> indegree;
            std::array<std::uint32_t, small_sp_capacity> queue;
            std::array<SmallSpBranch, small_sp_capacity> branches;

            void reset(std::uint32_t node, std::uint32_t nodes, std::uint32_t edges_size) noexcept
            {
                tree_node = node;
                node_count = nodes;
                edge_count = edges_size;
                graph_edge_count = 0u;
                branch_count = 0u;
                p_direct_01 = 0u;
                p_direct_10 = 0u;
                p_summary_ready = false;
                for (std::uint32_t local = 0u; local != nodes; ++local)
                {
                    local_in[local] = 0u;
                    local_out[local] = 0u;
                    local_source_sink[local] = 0u;
                    local_leakage[local] = 0u;
                }
            }

            std::uint32_t find_local(std::uint32_t block_local) const noexcept
            {
                for (std::uint32_t local = 0u; local != node_count; ++local)
                {
                    if (originals[local] == block_local)
                        return local;
                }
                return invalid_id;
            }

            std::uint32_t add_graph_edge(std::uint32_t source, std::uint32_t target)
            {
                if (source >= node_count || target >= node_count ||
                    graph_edge_count >= small_sp_capacity)
                {
                    fail("small S/P contracted skeleton edge");
                }
                const std::uint32_t edge = graph_edge_count++;
                graph_sources[edge] = source;
                graph_targets[edge] = target;
                return edge;
            }

            // Same result as FlatGraphScratch::acyclic. At this size a plain edge scan is faster
            bool acyclic(std::uint32_t skipped_edge = invalid_id) noexcept
            {
                for (std::uint32_t local = 0u; local != node_count; ++local)
                {
                    indegree[local] = 0u;
                }
                for (std::uint32_t edge = 0u; edge != graph_edge_count; ++edge)
                {
                    if (edge != skipped_edge)
                        ++indegree[graph_targets[edge]];
                }
                std::uint32_t head = 0u;
                std::uint32_t tail = 0u;
                for (std::uint32_t local = 0u; local != node_count; ++local)
                {
                    if (indegree[local] == 0u)
                        queue[tail++] = local;
                }
                std::uint32_t seen = 0u;
                while (head != tail)
                {
                    const std::uint32_t source = queue[head++];
                    ++seen;
                    for (std::uint32_t edge = 0u; edge != graph_edge_count; ++edge)
                    {
                        if (edge == skipped_edge || graph_sources[edge] != source)
                        {
                            continue;
                        }
                        const std::uint32_t target = graph_targets[edge];
                        if (--indegree[target] == 0u)
                            queue[tail++] = target;
                    }
                }
                return seen == node_count;
            }
        };

        struct PoleProjection
        {
            std::uint32_t block_local;
            std::uint32_t split_vertex;
            split_view::SplitVertexDegreeRecord degree;
        };

        // At most four poles per tree edge, and filled only when asked for
        struct PoleProjectionCache
        {
            std::array<PoleProjection, 4u> entries;
            split_view::SplitBlockVertexColumn vertices;
            std::uint32_t size = 0u;
            bool vertices_bound = false;
        };

        bool environment_switch_enabled(const char *name) noexcept
        {
            const char *value = std::getenv(name);
            return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
        }

        bool same_edge_state(const EdgeState &first, const EdgeState &second) noexcept
        {
            return first.s == second.s && first.t == second.t &&
                   first.local_out_s == second.local_out_s &&
                   first.local_in_t == second.local_in_t &&
                   first.local_out_t == second.local_out_t &&
                   first.local_in_s == second.local_in_s &&
                   first.global_source_sink == second.global_source_sink &&
                   first.direct_st == second.direct_st && first.direct_ts == second.direct_ts &&
                   first.leakage == second.leakage && first.acyclic == second.acyclic;
        }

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
        DirectedSpqrCandidateProbeSink *candidate_probe = nullptr;
        const std::uint8_t *probe_split_vertex_mask = nullptr;
        std::uint64_t probe_split_vertex_count = 0u;
        std::vector<split_view::SplitVertexDegreeRecord> probe_global_degrees;
        // The query keeps only its own component, not the whole part of the index
        std::uint32_t probe_global_degrees_begin = 0u;

        // Read once per thread, never in the hot loops
        bool small_kernel_enabled = !environment_switch_enabled("BF_SB_DISABLE_SMALL_KERNEL");
        bool small_kernel_verify = environment_switch_enabled("BF_SB_VERIFY_SMALL_KERNEL");
        bool pole_cache_enabled = !environment_switch_enabled("BF_SB_DISABLE_POLE_CACHE");
        std::uint32_t small_candidate_node = invalid_id;
        std::uint64_t small_verified_down = 0u;
        std::uint64_t small_verified_node = 0u;
        std::uint64_t small_verified_s3_leaf_skip = 0u;
        SmallSpScratch small_sp;

        SpqrRerootWorkspace<TreeNodeState> reroot;
        std::vector<std::uint32_t> block_to_skeleton;
        std::vector<std::uint32_t> mapped_block_vertices;
        // Map only the current skeleton. Once the flat array mapping is chosen,
        // it stays until the block ends
        bool bounded_block_mapping = false;
        std::uint64_t mapping_block_count = 0u;
        std::vector<std::uint64_t> sparse_block_mapping;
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
        std::vector<DeferredCandidateRecord> deferred_candidates;
        bool defer_candidates = false;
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
        // May point to the shared degree table. Never copy it for each worker
        const std::vector<split_view::SplitVertexDegreeRecord> *borrowed_global_degrees = nullptr;
        std::uint32_t borrowed_global_degrees_begin = 0u;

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
            if (defer_candidates)
            {
                if (node >= active_tree_nodes)
                {
                    fail("deferred superbubble candidate identity");
                }
                const std::uint8_t phase = edge_phase ? 0u : 1u;
                std::uint8_t ordinal = 0u;
                for (auto current = deferred_candidates.rbegin();
                     current != deferred_candidates.rend() && current->tree_node == node &&
                     current->phase == phase;
                     ++current)
                {
                    if (ordinal == std::numeric_limits<std::uint8_t>::max())
                    {
                        fail("deferred superbubble candidate ordinal");
                    }
                    ++ordinal;
                }
                const std::uint8_t capacity = edge_phase ? 8u : 2u;
                if (ordinal >= capacity)
                {
                    fail(edge_phase ? "edge superbubble candidate slot overflow"
                                    : "P superbubble candidate slot overflow");
                }
                deferred_candidates.push_back({node, source, sink, phase, ordinal});
                return;
            }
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
                    const SuperbubbleRawProjection &raw_projection, std::uint32_t source,
                    std::uint32_t target, bool nontrivial, CandidateOrigin origin,
                    DirectedRawSuperbubbleKind kind, SuperbubbleKernelCertificate &certificate,
                    RawTopologySink &sink)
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
            const auto commit_probe_kind = kind == DirectedRawSuperbubbleKind::spqr_p_node
                                               ? DirectedSpqrCandidateProbeKind::p_node
                                               : DirectedSpqrCandidateProbeKind::edge;
            const auto probe_commit_rejection = [&](std::uint32_t mask)
            { probe_candidate(source, target, invalid_id, commit_probe_kind, mask); };
            const split_view::RawProjection source_raw = split.projection(source);
            const split_view::RawProjection target_raw = split.projection(target);
            const split_view::SplitViewHeaderDisk &split_header = split.header();
            if (source_raw.raw_ordinal >= split_header.raw_node_count ||
                target_raw.raw_ordinal >= split_header.raw_node_count)
            {
                fail("candidate raw projection");
            }
            const bool trash = ((raw_projection.node_flags(source_raw.raw_ordinal) |
                                 raw_projection.node_flags(target_raw.raw_ordinal)) &
                                topology_view::node_trash_flag) != 0u;
            // Trash nodes are helper nodes the program added. They have no global id, so skip the lookup
            const std::uint64_t source_global =
                trash ? 0u : raw_projection.global_node(source_raw.raw_ordinal);
            const std::uint64_t target_global =
                trash ? 0u : raw_projection.global_node(target_raw.raw_ordinal);
            using CommitOutcome = superbubble_commit::Outcome;
            switch (superbubble_commit::commit(trash, source_global == target_global,
                                               entry_used[source_index], exit_used[target_index]))
            {
            case CommitOutcome::trash:
                probe_commit_rejection(probe_reject_commit_trash);
                return false;
            case CommitOutcome::entry_exit_used:
                checked_add(certificate.rejected_entry_exit, 1u,
                            "entry/exit rejection counter overflow");
                probe_commit_rejection(probe_reject_commit_entry_exit);
                return false;
            case CommitOutcome::self_collapsed:
                checked_add(certificate.self_collapsed, 1u, "raw self-collapse counter overflow");
                probe_commit_rejection(probe_reject_commit_self_collapsed);
                return false;
            case CommitOutcome::accepted:
                break;
            }

            if (directed_sink != nullptr)
            {
                directed_sink->push({source_raw.raw_ordinal, target_raw.raw_ordinal, source_global,
                                     target_global, source_raw.reverse, target_raw.reverse,
                                     nontrivial, origin, kind});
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
                        const SuperbubbleRawProjection &raw_projection,
                        SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            for (const OrientedCandidate &candidate : mini_pending)
            {
                commit(split, raw_projection, candidate.source, candidate.sink, false,
                       CandidateOrigin::mini, DirectedRawSuperbubbleKind::mini, certificate, sink);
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
            const auto graph_arcs = split.arcs();
            for (std::uint64_t local = 0; local < block_arcs.size; ++local)
            {
                const auto block_arc = block_arcs.at(local);
                if (block_arc.source >= vertices.size || block_arc.target >= vertices.size ||
                    block_arc.arc < component.arc_begin || block_arc.arc >= component.arc_end)
                {
                    fail("block arc range");
                }
                if (!graph_arcs.empty())
                {
                    if (block_arc.arc >= graph_arcs.size)
                    {
                        fail("block arc provenance range");
                    }
                    const std::uint32_t global_source = component_arc_sources.at(
                        static_cast<std::size_t>(block_arc.arc - component.arc_begin));
                    const auto global_arc = graph_arcs.at(block_arc.arc);
                    if (global_source != vertices.at(block_arc.source).split_vertex ||
                        global_arc.target != vertices.at(block_arc.target).split_vertex)
                    {
                        fail("block arc provenance");
                    }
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
            const std::uint32_t split_vertex = block_vertex(block, local_vertex).split_vertex;
            if (!probe_global_degrees.empty())
            {
                if (split_vertex < probe_global_degrees_begin ||
                    split_vertex - probe_global_degrees_begin >= probe_global_degrees.size())
                {
                    fail("probe split degree index");
                }
                return probe_global_degrees[split_vertex - probe_global_degrees_begin];
            }
            if (borrowed_global_degrees != nullptr)
            {
                if (split_vertex < borrowed_global_degrees_begin ||
                    split_vertex - borrowed_global_degrees_begin >= borrowed_global_degrees->size())
                {
                    fail("borrowed standalone split degree index");
                }
                return borrowed_global_degrees->at(split_vertex - borrowed_global_degrees_begin);
            }
            return split.vertex_degrees().at(split_vertex);
        }

        split_view::SplitVertexDegreeRecord
        global_degree_by_split(const split_view::SplitView &split, std::uint32_t split_vertex) const
        {
            if (!probe_global_degrees.empty())
            {
                if (split_vertex < probe_global_degrees_begin ||
                    split_vertex - probe_global_degrees_begin >= probe_global_degrees.size())
                {
                    fail("probe split degree index");
                }
                return probe_global_degrees[split_vertex - probe_global_degrees_begin];
            }
            if (borrowed_global_degrees != nullptr)
            {
                if (split_vertex < borrowed_global_degrees_begin ||
                    split_vertex - borrowed_global_degrees_begin >= borrowed_global_degrees->size())
                {
                    fail("borrowed standalone split degree index");
                }
                return borrowed_global_degrees->at(split_vertex - borrowed_global_degrees_begin);
            }
            return split.vertex_degrees().at(split_vertex);
        }

        const PoleProjection &resolve_pole_projection(const split_view::SplitView &split,
                                                      const split_view::SplitBlockView &block,
                                                      PoleProjectionCache &cache,
                                                      std::uint32_t block_local) const
        {
            for (std::uint32_t index = 0u; index != cache.size; ++index)
            {
                if (cache.entries[index].block_local == block_local)
                {
                    return cache.entries[index];
                }
            }
            if (cache.size == cache.entries.size())
            {
                throw std::logic_error("SPQR edge exposes more than four poles");
            }
            if (!cache.vertices_bound)
            {
                cache.vertices = block.vertices();
                cache.vertices_bound = true;
            }
            PoleProjection &projection = cache.entries[cache.size];
            projection.block_local = block_local;
            projection.split_vertex = cache.vertices.split_vertex_at(block_local);
            projection.degree = global_degree_by_split(split, projection.split_vertex);
            ++cache.size;
            return projection;
        }

        bool probe_candidate_enabled(std::uint32_t source_split, std::uint32_t target_split) const
        {
            return candidate_probe != nullptr && source_split < probe_split_vertex_count &&
                   target_split < probe_split_vertex_count &&
                   (probe_split_vertex_mask == nullptr ||
                    (probe_split_vertex_mask[source_split] != 0u &&
                     probe_split_vertex_mask[target_split] != 0u));
        }

        static std::uint8_t probe_state_flags(const EdgeState &state) noexcept
        {
            return static_cast<std::uint8_t>(state.acyclic) |
                   (static_cast<std::uint8_t>(state.leakage) << 1u) |
                   (static_cast<std::uint8_t>(state.global_source_sink) << 2u) |
                   (static_cast<std::uint8_t>(state.direct_st) << 3u) |
                   (static_cast<std::uint8_t>(state.direct_ts) << 4u);
        }

        void probe_candidate(std::uint32_t source_split, std::uint32_t target_split,
                             std::uint32_t tree_node, DirectedSpqrCandidateProbeKind kind,
                             std::uint32_t rejection_mask,
                             const DirectedSpqrCandidateProbeDetails *details = nullptr)
        {
            if (candidate_probe == nullptr)
                return;
            if (source_split >= probe_split_vertex_count ||
                target_split >= probe_split_vertex_count)
            {
                fail("candidate probe split vertex range");
            }
            if (probe_split_vertex_mask != nullptr &&
                (probe_split_vertex_mask[source_split] == 0u ||
                 probe_split_vertex_mask[target_split] == 0u))
            {
                return;
            }
            const DirectedSpqrCandidateProbeRecord record{source_split, target_split, tree_node,
                                                          rejection_mask, kind};
            if (details != nullptr)
                candidate_probe->push_with_details(record, *details);
            else
                candidate_probe->push(record);
        }

        static std::size_t mapping_slot(std::uint32_t key, std::size_t mask)
        {
            key ^= key >> 16u;
            key *= 0x7feb352du;
            key ^= key >> 15u;
            key *= 0x846ca68bu;
            key ^= key >> 16u;
            return static_cast<std::size_t>(key) & mask;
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
            mapping_block_count = block.vertices().size;
            if (bounded_block_mapping && block_to_skeleton.empty())
            {
                if (static_cast<std::uint64_t>(nodes) * 8u < mapping_block_count)
                {
                    std::size_t slots = 1u;
                    while (slots < static_cast<std::uint64_t>(nodes) * 2u)
                        slots *= 2u;
                    // Free first, then grow, so two big arrays are never alive at once
                    if (sparse_block_mapping.capacity() < slots)
                        std::vector<std::uint64_t>().swap(sparse_block_mapping);
                    sparse_block_mapping.resize(slots);
                    if (sparse_block_mapping.capacity() <= mapping_block_count / 2u)
                    {
                        std::fill(sparse_block_mapping.begin(), sparse_block_mapping.end(),
                                  ~std::uint64_t{0});
                    }
                    else
                    {
                        std::vector<std::uint64_t>().swap(sparse_block_mapping);
                        block_to_skeleton.assign(mapping_block_count, invalid_id);
                    }
                }
                else
                {
                    std::vector<std::uint64_t>().swap(sparse_block_mapping);
                    block_to_skeleton.assign(mapping_block_count, invalid_id);
                }
            }
            const bool sparse = !sparse_block_mapping.empty();
            if (!sparse && block_to_skeleton.size() != mapping_block_count)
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
            if (!sparse)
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
                if (block_local >= mapping_block_count)
                {
                    fail("SPQR skeleton references missing block vertex");
                }
                if (sparse)
                {
                    const auto mask = sparse_block_mapping.size() - 1u;
                    auto slot = mapping_slot(block_local, mask);
                    std::size_t probes = 0u;
                    for (; probes != sparse_block_mapping.size(); ++probes)
                    {
                        const auto key =
                            static_cast<std::uint32_t>(sparse_block_mapping[slot] >> 32u);
                        if (key == block_local)
                            fail("duplicate SPQR skeleton mapping");
                        if (key == invalid_id)
                            break;
                        slot = (slot + 1u) & mask;
                    }
                    if (probes == sparse_block_mapping.size())
                        fail("full SPQR skeleton mapping table");
                    sparse_block_mapping[slot] =
                        (static_cast<std::uint64_t>(block_local) << 32u) | local;
                    continue;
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
            if (!sparse_block_mapping.empty())
            {
                if (block_local >= mapping_block_count)
                    fail("SPQR pole is absent from owning skeleton");
                const auto mask = sparse_block_mapping.size() - 1u;
                auto slot = mapping_slot(block_local, mask);
                for (std::size_t probes = 0u; probes != sparse_block_mapping.size(); ++probes)
                {
                    const auto value = sparse_block_mapping[slot];
                    const auto key = static_cast<std::uint32_t>(value >> 32u);
                    if (key == block_local)
                        return static_cast<std::uint32_t>(value);
                    if (key == invalid_id)
                        break;
                    slot = (slot + 1u) & mask;
                }
                fail("SPQR pole is absent from owning skeleton");
            }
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

        template <class SkeletonEdge>
        DirectedRealEdge directed_real_edge(const split_view::SplitBlockView &block,
                                            const SkeletonEdge &incidence) const
        {
            if (incidence.real_edge == invalid_id)
            {
                fail("virtual SPQR edge has no directed real arc");
            }
            const auto arcs = block.arcs();
            if (incidence.real_edge >= arcs.size)
            {
                fail("SPQR real edge is outside split block arcs");
            }
            const auto &arc = arcs.at(incidence.real_edge);
            const std::uint32_t source = skeleton_vertex(arc.source);
            const std::uint32_t target = skeleton_vertex(arc.target);
            const bool same_incidence =
                (incidence.source == source && incidence.target == target) ||
                (incidence.source == target && incidence.target == source);
            if (!same_incidence)
            {
                fail("SPQR real edge incidence disagrees with split block arc");
            }
            return {arc.source, arc.target, source, target};
        }

        template <class Tree> static bool has_compact_skeletons(const Tree &tree)
        {
            if constexpr (std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
            {
                return true;
            }
            else
            {
                return tree.compact_backed();
            }
        }

        template <class Tree, class Skeleton>
        static bool supports_small_cycle(const Tree &tree, const Skeleton &skeleton)
        {
            // Compact skeletons keep edge ids but not their cycle order, so only triangles are allowed
            if (has_compact_skeletons(tree))
            {
                return skeleton.node_count() == 3u && skeleton.edges().size() == 3u;
            }
            if constexpr (std::is_same_v<Tree, spqr_view::BorrowedSpqrTree>)
            {
                return skeleton.has_cyclic_order();
            }
            return false;
        }

        template <class Tree, class Skeleton>
        bool prepare_small_skeleton(const split_view::SplitView &split,
                                    const split_view::SplitBlockView &block, const Tree &tree,
                                    const Skeleton &skeleton, std::uint32_t node)
        {
            if (!small_kernel_enabled || candidate_probe != nullptr)
            {
                return false;
            }
            const std::uint8_t type = tree.node_type(node);
            const std::uint32_t nodes = skeleton.node_count();
            const std::uint64_t edge_count = skeleton.edges().size();
            if (nodes > small_sp_capacity || edge_count > small_sp_capacity)
            {
                return false;
            }
            if (type == s_node_type)
            {
                // edge i joins nodes i and (i+1)%n, and other S nodes use the general path
                if (!supports_small_cycle(tree, skeleton) || nodes < 3u || edge_count != nodes)
                {
                    return false;
                }
            }
            else if (type == p_node_type)
            {
                if (nodes != 2u || edge_count == 0u)
                    return false;
            }
            else
            {
                return false;
            }
            if (skeleton.mapping().size() != nodes)
                return false;

            small_sp.reset(node, nodes, static_cast<std::uint32_t>(edge_count));
            const auto vertices = block.vertices();
            for (std::uint32_t local = 0u; local != nodes; ++local)
            {
                const std::uint32_t block_local = skeleton.original(local);
                if (block_local >= vertices.size)
                    return false;
                for (std::uint32_t previous = 0u; previous != local; ++previous)
                {
                    if (small_sp.originals[previous] == block_local)
                        return false;
                }
                small_sp.originals[local] = block_local;
                const std::uint32_t split_vertex = vertices.split_vertex_at(block_local);
                if (!probe_global_degrees.empty())
                {
                    if (split_vertex < probe_global_degrees_begin ||
                        split_vertex - probe_global_degrees_begin >= probe_global_degrees.size())
                    {
                        return false;
                    }
                    small_sp.global_degrees[local] =
                        probe_global_degrees[split_vertex - probe_global_degrees_begin];
                }
                else if (borrowed_global_degrees != nullptr)
                {
                    if (split_vertex < borrowed_global_degrees_begin ||
                        split_vertex - borrowed_global_degrees_begin >=
                            borrowed_global_degrees->size())
                    {
                        return false;
                    }
                    small_sp.global_degrees[local] =
                        borrowed_global_degrees->at(split_vertex - borrowed_global_degrees_begin);
                }
                else
                {
                    const auto global_degrees = split.vertex_degrees();
                    if (split_vertex >= global_degrees.size)
                        return false;
                    small_sp.global_degrees[local] = global_degrees.at(split_vertex);
                }
            }

            const bool unordered_triangle = type == s_node_type && has_compact_skeletons(tree);
            std::uint32_t triangle_pairs = 0u;
            const auto arcs = block.arcs();
            for (std::uint32_t edge_id = 0u; edge_id != small_sp.edge_count; ++edge_id)
            {
                const auto record = skeleton.edge(edge_id);
                if (record.source >= nodes || record.target >= nodes)
                    return false;
                const std::uint32_t expected_first = type == s_node_type ? edge_id : 0u;
                const std::uint32_t expected_second =
                    type == s_node_type ? (edge_id + 1u == nodes ? 0u : edge_id + 1u) : 1u;
                if (unordered_triangle)
                {
                    if (record.source == record.target)
                        return false;
                    const std::uint32_t pair = 1u << (record.source + record.target);
                    if ((triangle_pairs & pair) != 0u)
                        return false;
                    triangle_pairs |= pair;
                }
                else if (!((record.source == expected_first && record.target == expected_second) ||
                           (record.source == expected_second && record.target == expected_first)))
                {
                    return false;
                }

                SmallSpEdge &edge = small_sp.edges[edge_id];
                edge = SmallSpEdge{};
                edge.source = record.source;
                edge.target = record.target;
                if (record.real_edge == invalid_id)
                {
                    const auto twin = skeleton.twin(edge_id);
                    if (!twin.valid() || twin.tree_node >= tree.tree_node_count())
                    {
                        return false;
                    }
                    edge.virtual_edge = true;
                    edge.neighbor = twin.tree_node;
                    continue;
                }

                if (record.real_edge >= arcs.size)
                    return false;
                const auto arc = arcs.at(record.real_edge);
                const std::uint32_t source = small_sp.find_local(arc.source);
                const std::uint32_t target = small_sp.find_local(arc.target);
                if (source == invalid_id || target == invalid_id ||
                    !((record.source == source && record.target == target) ||
                      (record.source == target && record.target == source)))
                {
                    return false;
                }
                edge.block_source = arc.source;
                edge.block_target = arc.target;
                edge.local_source = source;
                edge.local_target = target;
                if (type == p_node_type)
                {
                    const std::uint32_t pole0 = small_sp.originals[0u];
                    const std::uint32_t pole1 = small_sp.originals[1u];
                    if (arc.source == pole0 && arc.target == pole1)
                    {
                        ++small_sp.p_direct_01;
                    }
                    else if (arc.source == pole1 && arc.target == pole0)
                    {
                        ++small_sp.p_direct_10;
                    }
                    else
                    {
                        return false;
                    }
                }
            }
            if (unordered_triangle && triangle_pairs != 0x0eu)
                return false;
            small_sp.p_summary_ready = type == p_node_type;
            return true;
        }

        DirectedRealEdge small_directed_real_edge(std::uint32_t node, std::uint32_t edge_id) const
        {
            if (small_sp.tree_node != node || edge_id >= small_sp.edge_count)
            {
                throw std::logic_error("stale small S/P skeleton cache");
            }
            const SmallSpEdge &edge = small_sp.edges[edge_id];
            if (edge.virtual_edge || edge.local_source == invalid_id ||
                edge.local_target == invalid_id)
            {
                fail("virtual SPQR edge has no directed real arc");
            }
            return {edge.block_source, edge.block_target, edge.local_source, edge.local_target};
        }

        static void add_small_branch_degrees(const EdgeState &state, std::uint32_t s,
                                             std::uint32_t t, SmallSpScratch &scratch)
        {
            scratch.local_out[s] += state.local_out_s;
            scratch.local_in[s] += state.local_in_s;
            scratch.local_out[t] += state.local_out_t;
            scratch.local_in[t] += state.local_in_t;
        }

        // A non root triangle S leaf is the parent edge plus two real edges, so it has no cycle.
        // Only the third (non pole) node needs its global degree
        template <class Tree, class Skeleton>
        bool try_process_down_s3_leaf(const split_view::SplitView &split,
                                      const split_view::SplitBlockView &block, const Tree &tree,
                                      const SpqrTraversalPlan &plan, const Skeleton &skeleton,
                                      std::uint32_t node,
                                      SpqrRerootWorkspace<TreeNodeState> &states)
        {
            // No need to read child offsets. The triangle check below already shows this is a leaf
            if (node == plan.root() || tree.node_type(node) != s_node_type ||
                !supports_small_cycle(tree, skeleton) || skeleton.node_count() != 3u ||
                skeleton.edges().size() != 3u || skeleton.mapping().size() != 3u)
            {
                return false;
            }

            std::array<std::uint32_t, 3u> originals{};
            const auto vertices = block.vertices();
            for (std::uint32_t local = 0u; local != originals.size(); ++local)
            {
                const std::uint32_t block_local = skeleton.original(local);
                if (block_local >= vertices.size)
                    return false;
                for (std::uint32_t previous = 0u; previous != local; ++previous)
                {
                    if (originals[previous] == block_local)
                        return false;
                }
                originals[local] = block_local;
            }
            const auto find_local = [&](std::uint32_t block_local) noexcept
            {
                for (std::uint32_t local = 0u; local != originals.size(); ++local)
                {
                    if (originals[local] == block_local)
                        return local;
                }
                return invalid_id;
            };

            std::array<std::uint64_t, 3u> local_in{};
            std::array<std::uint64_t, 3u> local_out{};
            std::uint32_t parent_edge = invalid_id;
            std::uint32_t parent_source = invalid_id;
            std::uint32_t parent_target = invalid_id;
            const std::uint32_t parent = plan.parent(node);
            const bool unordered_triangle = has_compact_skeletons(tree);
            std::uint32_t triangle_pairs = 0u;
            const auto arcs = block.arcs();
            for (std::uint32_t edge_id = 0u; edge_id != 3u; ++edge_id)
            {
                const auto edge = skeleton.edge(edge_id);
                if (edge.source >= 3u || edge.target >= 3u)
                    return false;
                const std::uint32_t next = edge_id + 1u == 3u ? 0u : edge_id + 1u;
                if (unordered_triangle)
                {
                    if (edge.source == edge.target)
                        return false;
                    const std::uint32_t pair = 1u << (edge.source + edge.target);
                    if ((triangle_pairs & pair) != 0u)
                        return false;
                    triangle_pairs |= pair;
                }
                else if (!((edge.source == edge_id && edge.target == next) ||
                           (edge.source == next && edge.target == edge_id)))
                {
                    return false;
                }
                if (edge.real_edge == invalid_id)
                {
                    const auto twin = skeleton.twin(edge_id);
                    if (!twin.valid() || twin.tree_node >= tree.tree_node_count() ||
                        twin.tree_node != parent || parent_edge != invalid_id)
                    {
                        return false;
                    }
                    parent_edge = edge_id;
                    parent_source = edge.source;
                    parent_target = edge.target;
                    continue;
                }

                if (edge.real_edge >= arcs.size)
                    return false;
                const auto arc = arcs.at(edge.real_edge);
                const std::uint32_t source = find_local(arc.source);
                const std::uint32_t target = find_local(arc.target);
                if (source == invalid_id || target == invalid_id ||
                    !((edge.source == source && edge.target == target) ||
                      (edge.source == target && edge.target == source)))
                {
                    return false;
                }
                ++local_out[source];
                ++local_in[target];
            }
            if (parent_edge == invalid_id || (unordered_triangle && triangle_pairs != 0x0eu))
                return false;

            const std::uint32_t s = parent_target;
            const std::uint32_t t = parent_source;
            std::uint32_t internal = invalid_id;
            for (std::uint32_t local = 0u; local != 3u; ++local)
            {
                if (local != s && local != t)
                    internal = local;
            }
            if (s == t || internal == invalid_id)
                return false;

            EdgeState down{};
            EdgeState up{};
            down.s = up.s = originals[s];
            down.t = up.t = originals[t];
            const std::uint32_t internal_split = vertices.split_vertex_at(originals[internal]);
            const auto internal_degree = global_degree_by_split(split, internal_split);
            if (local_in[internal] != internal_degree.global_in ||
                local_out[internal] != internal_degree.global_out)
            {
                down.leakage = true;
            }
            if (internal_degree.global_in == 0u || internal_degree.global_out == 0u)
            {
                down.global_source_sink = true;
            }
            down.local_in_s = checked_local_degree(local_in[s]);
            down.local_out_s = checked_local_degree(local_out[s]);
            down.local_in_t = checked_local_degree(local_in[t]);
            down.local_out_t = checked_local_degree(local_out[t]);
            down.validated_s3_leaf = true;
            states[node].down = down;
            states[node].up = up;
            return true;
        }

        template <class Tree, class Skeleton>
        bool try_process_down_small(const split_view::SplitView &split,
                                    const split_view::SplitBlockView &block, const Tree &tree,
                                    const SpqrTraversalPlan &plan, const Skeleton &skeleton,
                                    std::uint32_t node, SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (!prepare_small_skeleton(split, block, tree, skeleton, node))
            {
                return false;
            }
            const std::uint32_t parent = plan.parent(node);
            EdgeState down{};
            EdgeState up{};
            std::uint32_t parent_edge = invalid_id;
            for (std::uint32_t edge_id = 0u; edge_id != small_sp.edge_count; ++edge_id)
            {
                const SmallSpEdge &edge = small_sp.edges[edge_id];
                if (!edge.virtual_edge || edge.neighbor != parent)
                    continue;
                if (parent_edge != invalid_id)
                    return false;
                parent_edge = edge_id;
                down.s = up.s = small_sp.originals[edge.target];
                down.t = up.t = small_sp.originals[edge.source];
            }
            if (parent_edge == invalid_id || down.s == down.t)
                return false;

            for (std::uint32_t edge_id = 0u; edge_id != small_sp.edge_count; ++edge_id)
            {
                const SmallSpEdge &edge = small_sp.edges[edge_id];
                if (!edge.virtual_edge)
                {
                    small_sp.add_graph_edge(edge.local_source, edge.local_target);
                    ++small_sp.local_out[edge.local_source];
                    ++small_sp.local_in[edge.local_target];
                    continue;
                }
                if (edge_id == parent_edge)
                    continue;
                const std::uint32_t child_node = edge.neighbor;
                if (plan.parent(child_node) != node)
                    return false;
                const EdgeState &child = states[child_node].down;
                if (child.s == invalid_id || child.t == invalid_id)
                    return false;
                const std::uint32_t s = small_sp.find_local(child.s);
                const std::uint32_t t = small_sp.find_local(child.t);
                if (s == invalid_id || t == invalid_id)
                    return false;
                const int direction = child.direction();
                if (direction > 0)
                    small_sp.add_graph_edge(s, t);
                else if (direction < 0)
                    small_sp.add_graph_edge(t, s);
                add_small_branch_degrees(child, s, t, small_sp);
                down.acyclic = down.acyclic && child.acyclic;
                down.global_source_sink = down.global_source_sink || child.global_source_sink;
                down.leakage = down.leakage || child.leakage;
            }

            if (tree.node_type(node) == p_node_type)
            {
                if (!small_sp.p_summary_ready)
                    return false;
                const std::uint32_t pole0 = small_sp.originals[0u];
                const std::uint32_t pole1 = small_sp.originals[1u];
                if (down.s == pole0 && down.t == pole1)
                {
                    down.direct_st = small_sp.p_direct_01 != 0u;
                    down.direct_ts = small_sp.p_direct_10 != 0u;
                }
                else if (down.s == pole1 && down.t == pole0)
                {
                    down.direct_st = small_sp.p_direct_10 != 0u;
                    down.direct_ts = small_sp.p_direct_01 != 0u;
                }
                else
                {
                    return false;
                }
            }

            for (std::uint32_t local = 0u; local != small_sp.node_count; ++local)
            {
                const std::uint32_t block_local = small_sp.originals[local];
                if (block_local == down.s || block_local == down.t)
                    continue;
                const auto &degree = small_sp.global_degrees[local];
                if (small_sp.local_in[local] != degree.global_in ||
                    small_sp.local_out[local] != degree.global_out)
                {
                    down.leakage = true;
                }
                if (degree.global_in == 0u || degree.global_out == 0u)
                {
                    down.global_source_sink = true;
                }
            }

            const std::uint32_t s = small_sp.find_local(down.s);
            const std::uint32_t t = small_sp.find_local(down.t);
            if (s == invalid_id || t == invalid_id)
                return false;
            down.local_in_s = checked_local_degree(small_sp.local_in[s]);
            down.local_out_s = checked_local_degree(small_sp.local_out[s]);
            down.local_in_t = checked_local_degree(small_sp.local_in[t]);
            down.local_out_t = checked_local_degree(small_sp.local_out[t]);
            if (down.acyclic)
                down.acyclic = small_sp.acyclic();

            states[node].down = down;
            states[node].up = up;
            return true;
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
        void process_down_general(const split_view::SplitView &split,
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
                const auto incidence = skeleton.edge(edge_id);
                if (incidence.real_edge != invalid_id)
                    continue;
                const auto twin = skeleton.twin(edge_id);
                if (twin.tree_node != parent)
                    continue;
                if (parent_edge != invalid_id)
                {
                    fail("multiple parent virtual edges in SPQR skeleton");
                }
                parent_edge = edge_id;
                state.s = node_state.up.s = skeleton.original(incidence.target);
                state.t = node_state.up.t = skeleton.original(incidence.source);
            }
            if (parent_edge == invalid_id || state.s == state.t)
            {
                fail("missing or degenerate parent SPQR poles");
            }

            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                const auto incidence = skeleton.edge(edge_id);
                if (incidence.real_edge != invalid_id)
                {
                    const DirectedRealEdge directed = directed_real_edge(block, incidence);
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
                    const auto incidence = skeleton.edge(edge_id);
                    if (incidence.real_edge == invalid_id)
                        continue;
                    const DirectedRealEdge directed = directed_real_edge(block, incidence);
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
            state.local_in_s = checked_local_degree(local_in[s]);
            state.local_out_s = checked_local_degree(local_out[s]);
            state.local_in_t = checked_local_degree(local_in[t]);
            state.local_out_t = checked_local_degree(local_out[t]);
            if (state.acyclic)
            {
                const DirectedCsrView view = graph.materialize_csr();
                checked_add(contracted_csr_materialization_count, 1u,
                            "contracted CSR materialization counter overflow");
                state.acyclic = graph.acyclic(view);
            }
        }

        template <class Tree>
        void process_down(const split_view::SplitView &split,
                          const split_view::SplitBlockView &block, const Tree &tree,
                          const SpqrTraversalPlan &plan, std::uint32_t node,
                          SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (node == plan.root())
                return;
            if constexpr (std::is_same_v<Tree, spqr_view::BorrowedSpqrTree> ||
                          std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
            {
                if (small_kernel_enabled && candidate_probe == nullptr)
                {
                    const auto skeleton = tree.skeleton(node);
                    if (try_process_down_s3_leaf(split, block, tree, plan, skeleton, node, states))
                    {
                        if (!small_kernel_verify)
                            return;
                        const EdgeState expected_down = states[node].down;
                        const EdgeState expected_up = states[node].up;
                        process_down_general(split, block, tree, plan, node, states);
                        if (!same_edge_state(expected_down, states[node].down) ||
                            !same_edge_state(expected_up, states[node].up))
                        {
                            throw std::logic_error("S3 leaf postorder state mismatch");
                        }
                        // The general check reset both states, so set the flag back after it passed
                        states[node].down.validated_s3_leaf = true;
                        ++small_verified_down;
                        return;
                    }
                    if (try_process_down_small(split, block, tree, plan, skeleton, node, states))
                    {
                        if (!small_kernel_verify)
                            return;
                        const EdgeState expected_down = states[node].down;
                        const EdgeState expected_up = states[node].up;
                        process_down_general(split, block, tree, plan, node, states);
                        if (!same_edge_state(expected_down, states[node].down) ||
                            !same_edge_state(expected_up, states[node].up))
                        {
                            throw std::logic_error("small S/P postorder state mismatch");
                        }
                        ++small_verified_down;
                        return;
                    }
                }
            }
            process_down_general(split, block, tree, plan, node, states);
        }

        static std::uint32_t subtract_degree(std::uint64_t total, std::uint64_t removed)
        {
            if (removed > total)
                fail("negative reroot pole degree");
            return checked_local_degree(total - removed);
        }

        template <class Tree, class Skeleton>
        bool try_process_node_small(const split_view::SplitView &split,
                                    const split_view::SplitBlockView &block, const Tree &tree,
                                    const SpqrTraversalPlan &plan, const Skeleton &skeleton,
                                    std::uint32_t node, SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (!prepare_small_skeleton(split, block, tree, skeleton, node))
            {
                return false;
            }

            for (std::uint32_t edge_id = 0u; edge_id != small_sp.edge_count; ++edge_id)
            {
                const SmallSpEdge &edge = small_sp.edges[edge_id];
                if (!edge.virtual_edge)
                {
                    small_sp.add_graph_edge(edge.local_source, edge.local_target);
                    ++small_sp.local_out[edge.local_source];
                    ++small_sp.local_in[edge.local_target];
                    continue;
                }

                const std::uint32_t neighbor = edge.neighbor;
                EdgeState *incoming = nullptr;
                EdgeState *outgoing = nullptr;
                if (node != plan.root() && neighbor == plan.parent(node))
                {
                    incoming = &states[node].up;
                    outgoing = &states[node].down;
                }
                else if (neighbor != plan.root() && plan.parent(neighbor) == node)
                {
                    incoming = &states[neighbor].down;
                    outgoing = &states[neighbor].up;
                }
                else
                {
                    return false;
                }
                if (incoming->s == invalid_id || incoming->t == invalid_id ||
                    outgoing->s != incoming->s || outgoing->t != incoming->t)
                {
                    return false;
                }
                for (std::uint32_t previous = 0u; previous != small_sp.branch_count; ++previous)
                {
                    if (small_sp.branches[previous].outgoing == outgoing)
                    {
                        return false;
                    }
                }
                const std::uint32_t s = small_sp.find_local(incoming->s);
                const std::uint32_t t = small_sp.find_local(incoming->t);
                if (s == invalid_id || t == invalid_id)
                    return false;
                const int direction = incoming->direction();
                const std::uint32_t graph_edge =
                    direction < 0 ? small_sp.add_graph_edge(t, s) : small_sp.add_graph_edge(s, t);
                add_small_branch_degrees(*incoming, s, t, small_sp);
                if (small_sp.branch_count >= small_sp_capacity)
                    return false;
                SmallSpBranch &branch = small_sp.branches[small_sp.branch_count++];
                branch.graph_edge = graph_edge;
                branch.neighbor = neighbor;
                branch.incoming = incoming;
                branch.outgoing = outgoing;
                branch.before = *outgoing;
                branch.proposed = *outgoing;
            }

            if (small_sp.branch_count == 0u)
                return true;

            std::uint64_t local_source_sink_count = 0u;
            std::uint64_t local_leakage_count = 0u;
            for (std::uint32_t local = 0u; local != small_sp.node_count; ++local)
            {
                const auto &degree = small_sp.global_degrees[local];
                if (degree.global_in == 0u || degree.global_out == 0u)
                {
                    small_sp.local_source_sink[local] = 1u;
                    ++local_source_sink_count;
                }
                if (small_sp.local_in[local] != degree.global_in ||
                    small_sp.local_out[local] != degree.global_out)
                {
                    small_sp.local_leakage[local] = 1u;
                    ++local_leakage_count;
                }
            }

            if (tree.node_type(node) == p_node_type)
            {
                if (!small_sp.p_summary_ready)
                    return false;
                const std::uint32_t pole0 = small_sp.originals[0u];
                const std::uint32_t pole1 = small_sp.originals[1u];
                const bool direct01 = small_sp.p_direct_01 != 0u;
                const bool direct10 = small_sp.p_direct_10 != 0u;
                for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
                {
                    EdgeState &outgoing = small_sp.branches[index].proposed;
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
                        return false;
                    }
                }
            }

            std::uint64_t cyclic_branches = 0u;
            std::uint64_t source_sink_branches = 0u;
            std::uint64_t leaking_branches = 0u;
            std::uint32_t sole_cyclic_branch = small_sp.branch_count;
            for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
            {
                const EdgeState &incoming = *small_sp.branches[index].incoming;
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
                for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
                {
                    small_sp.branches[index].proposed.acyclic = false;
                }
            }
            else if (cyclic_branches == 1u)
            {
                for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
                {
                    EdgeState &outgoing = small_sp.branches[index].proposed;
                    if (index != sole_cyclic_branch)
                    {
                        outgoing.acyclic = false;
                    }
                    else if (outgoing.acyclic)
                    {
                        outgoing.acyclic = small_sp.acyclic(small_sp.branches[index].graph_edge);
                    }
                }
            }
            else if (!small_sp.acyclic())
            {
                // Cyclic skeletons need the general feedback arc choice, so fall back
                return false;
            }

            for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
            {
                SmallSpBranch &branch = small_sp.branches[index];
                const EdgeState &incoming = *branch.incoming;
                EdgeState &outgoing = branch.proposed;
                const std::uint32_t first = small_sp.graph_sources[branch.graph_edge];
                const std::uint32_t second = small_sp.graph_targets[branch.graph_edge];

                const std::uint64_t other_source_sink =
                    source_sink_branches - static_cast<std::uint64_t>(incoming.global_source_sink);
                const std::uint64_t endpoint_source_sinks =
                    static_cast<std::uint64_t>(small_sp.local_source_sink[first]) +
                    static_cast<std::uint64_t>(small_sp.local_source_sink[second]);
                if (other_source_sink != 0u || endpoint_source_sinks < local_source_sink_count)
                {
                    outgoing.global_source_sink = true;
                }

                const std::uint64_t other_leakage =
                    leaking_branches - static_cast<std::uint64_t>(incoming.leakage);
                const std::uint64_t endpoint_leakage =
                    static_cast<std::uint64_t>(small_sp.local_leakage[first]) +
                    static_cast<std::uint64_t>(small_sp.local_leakage[second]);
                if (other_leakage != 0u || endpoint_leakage < local_leakage_count)
                {
                    outgoing.leakage = true;
                }

                const std::uint32_t s = small_sp.find_local(outgoing.s);
                const std::uint32_t t = small_sp.find_local(outgoing.t);
                if (s == invalid_id || t == invalid_id)
                    return false;
                outgoing.local_in_s = subtract_degree(small_sp.local_in[s], incoming.local_in_s);
                outgoing.local_out_s = subtract_degree(small_sp.local_out[s], incoming.local_out_s);
                outgoing.local_in_t = subtract_degree(small_sp.local_in[t], incoming.local_in_t);
                outgoing.local_out_t = subtract_degree(small_sp.local_out[t], incoming.local_out_t);
            }

            for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
            {
                *small_sp.branches[index].outgoing = small_sp.branches[index].proposed;
            }
            return true;
        }

        template <class Tree>
        void process_node_general(const split_view::SplitView &split,
                                  const split_view::SplitBlockView &block, const Tree &tree,
                                  const SpqrTraversalPlan &plan, std::uint32_t node,
                                  SpqrRerootWorkspace<TreeNodeState> &states)
        {
            const auto skeleton = tree.skeleton(node);
            prepare_skeleton(block, skeleton);
            const auto edges = skeleton.edges();

            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                const auto incidence = skeleton.edge(edge_id);
                if (incidence.real_edge != invalid_id)
                {
                    const DirectedRealEdge directed = directed_real_edge(block, incidence);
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
                    const auto incidence = skeleton.edge(edge_id);
                    if (incidence.real_edge == invalid_id)
                        continue;
                    const DirectedRealEdge directed = directed_real_edge(block, incidence);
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

        template <class Tree>
        void process_node(const split_view::SplitView &split,
                          const split_view::SplitBlockView &block, const Tree &tree,
                          const SpqrTraversalPlan &plan, std::uint32_t node,
                          SpqrRerootWorkspace<TreeNodeState> &states)
        {
            small_candidate_node = invalid_id;
            if constexpr (std::is_same_v<Tree, spqr_view::BorrowedSpqrTree> ||
                          std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
            {
                if (small_kernel_enabled && candidate_probe == nullptr)
                {
                    const auto skeleton = tree.skeleton(node);
                    if (try_process_node_small(split, block, tree, plan, skeleton, node, states))
                    {
                        if (!small_kernel_verify)
                        {
                            small_candidate_node = node;
                            return;
                        }
                        for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
                        {
                            *small_sp.branches[index].outgoing = small_sp.branches[index].before;
                        }
                        process_node_general(split, block, tree, plan, node, states);
                        for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
                        {
                            if (!same_edge_state(small_sp.branches[index].proposed,
                                                 *small_sp.branches[index].outgoing))
                            {
                                throw std::logic_error("small S/P preorder state mismatch");
                            }
                        }
                        ++small_verified_node;
                        return;
                    }
                }
            }
            process_node_general(split, block, tree, plan, node, states);
        }

        template <class Tree>
        bool skip_validated_s3_leaf_reroot(const Tree &tree, const SpqrTraversalPlan &plan,
                                           std::uint32_t node,
                                           SpqrRerootWorkspace<TreeNodeState> &states)
        {
            const EdgeState &down = states[node].down;
            const EdgeState &up = states[node].up;
            // The flag already shows the leaf shape. No need to read child offsets
            if (!down.validated_s3_leaf || candidate_probe != nullptr || node == plan.root() ||
                tree.node_type(node) != s_node_type || down.s == invalid_id ||
                down.t == invalid_id || up.s == invalid_id || up.t == invalid_id ||
                down.s != up.s || down.t != up.t)
            {
                return false;
            }
            if (small_kernel_verify)
            {
                ++small_verified_s3_leaf_skip;
                return false;
            }
            return true;
        }

        void record_try_bubble_general(const split_view::SplitView &split,
                                       const split_view::SplitBlockView &block,
                                       const EdgeState &current, const EdgeState &back, bool swap,
                                       bool additional_check, std::uint32_t tree_node,
                                       bool expansion_is_up = false)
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
            std::uint32_t rejection = 0u;
            if (!current.acyclic)
                rejection |= probe_reject_current_cyclic;
            if (current.global_source_sink)
                rejection |= probe_reject_current_source_sink;
            if (current.leakage)
                rejection |= probe_reject_current_leakage;
            if (!back_good)
                rejection |= probe_reject_back_direct;
            if (out_s == 0u)
                rejection |= probe_reject_source_out_zero;
            if (in_t == 0u)
                rejection |= probe_reject_target_in_zero;
            if (in_s != 0u)
                rejection |= probe_reject_source_in_nonzero;
            if (out_t != 0u)
                rejection |= probe_reject_target_out_nonzero;
            if (out_s != source_degree.global_out)
                rejection |= probe_reject_source_global_degree;
            if (in_t != target_degree.global_in)
                rejection |= probe_reject_target_global_degree;
            if (additional_check && !((!swap && back.direct_st) || (swap && back.direct_ts)))
            {
                rejection |= probe_reject_additional_direct;
            }
            const std::uint32_t source_split = block_vertex(block, source_local).split_vertex;
            const std::uint32_t target_split = block_vertex(block, target_local).split_vertex;
            if (probe_candidate_enabled(source_split, target_split) &&
                candidate_probe->wants_details())
            {
                DirectedSpqrCandidateProbeDetails detail{};
                const EdgeState *edge_states[2]{&current, &back};
                std::uint64_t *degree_arrays[2]{detail.current_degrees, detail.back_degrees};
                std::uint32_t *pole_arrays[2]{detail.current_poles, detail.back_poles};
                for (unsigned i = 0u; i != 2u; ++i)
                {
                    const auto &state = *edge_states[i];
                    degree_arrays[i][0] = state.local_in_s;
                    degree_arrays[i][1] = state.local_out_s;
                    degree_arrays[i][2] = state.local_in_t;
                    degree_arrays[i][3] = state.local_out_t;
                    pole_arrays[i][0] = block_vertex(block, state.s).split_vertex;
                    pole_arrays[i][1] = block_vertex(block, state.t).split_vertex;
                }
                detail.adjusted_degrees[0] = in_s;
                detail.adjusted_degrees[1] = out_s;
                detail.adjusted_degrees[2] = in_t;
                detail.adjusted_degrees[3] = out_t;
                detail.global_degrees[0] = source_degree.global_in;
                detail.global_degrees[1] = source_degree.global_out;
                detail.global_degrees[2] = target_degree.global_in;
                detail.global_degrees[3] = target_degree.global_out;
                detail.current_flags = probe_state_flags(current);
                detail.back_flags = probe_state_flags(back);
                detail.swapped = swap;
                detail.additional_check = additional_check;
                detail.expansion_is_up = expansion_is_up;
                probe_candidate(source_split, target_split, tree_node,
                                DirectedSpqrCandidateProbeKind::edge, rejection, &detail);
            }
            else
            {
                probe_candidate(source_split, target_split, tree_node,
                                DirectedSpqrCandidateProbeKind::edge, rejection);
            }
            if (rejection != 0u)
                return;
            append_candidate(tree_node, true, source_split, target_split);
        }

        void record_try_bubble_projected(const PoleProjection &source, const PoleProjection &target,
                                         const EdgeState &current, const EdgeState &back, bool swap,
                                         bool additional_check, std::uint32_t tree_node)
        {
            // the four endpoint ids were checked in record_orientations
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

            std::uint32_t rejection = 0u;
            if (!current.acyclic)
                rejection |= probe_reject_current_cyclic;
            if (current.global_source_sink)
                rejection |= probe_reject_current_source_sink;
            if (current.leakage)
                rejection |= probe_reject_current_leakage;
            if (!back_good)
                rejection |= probe_reject_back_direct;
            if (out_s == 0u)
                rejection |= probe_reject_source_out_zero;
            if (in_t == 0u)
                rejection |= probe_reject_target_in_zero;
            if (in_s != 0u)
                rejection |= probe_reject_source_in_nonzero;
            if (out_t != 0u)
                rejection |= probe_reject_target_out_nonzero;
            if (additional_check && !((!swap && back.direct_st) || (swap && back.direct_ts)))
            {
                rejection |= probe_reject_additional_direct;
            }

            // Both ends were checked before the first orientation, so no new lookup is needed for the reverse
            if (rejection != 0u)
                return;

            if (out_s != source.degree.global_out)
                rejection |= probe_reject_source_global_degree;
            if (in_t != target.degree.global_in)
                rejection |= probe_reject_target_global_degree;
            if (rejection != 0u)
                return;
            append_candidate(tree_node, true, source.split_vertex, target.split_vertex);
        }

        template <class Tree>
        void record_edge_candidates_general(const split_view::SplitView &split,
                                            const split_view::SplitBlockView &block,
                                            const Tree &tree, std::uint32_t parent,
                                            std::uint32_t child,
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
                record_try_bubble_general(split, block, down, up, false, check, child);
                record_try_bubble_general(split, block, down, up, true, check, child);
            }
            if (child_type == s_node_type && parent_type == p_node_type)
            {
                record_try_bubble_general(split, block, down, up, false, true, child);
                record_try_bubble_general(split, block, down, up, true, true, child);
            }
            if ((parent_type == r_node_type && child_type != p_node_type) ||
                (parent_type == p_node_type && child_type == s_node_type))
            {
                const bool check = parent_type == p_node_type;
                record_try_bubble_general(split, block, up, down, false, check, child, true);
                record_try_bubble_general(split, block, up, down, true, check, child, true);
            }
            if (parent_type == s_node_type && child_type == p_node_type)
            {
                record_try_bubble_general(split, block, up, down, false, true, child, true);
                record_try_bubble_general(split, block, up, down, true, true, child, true);
            }
        }

        template <class Tree>
        void record_edge_candidates(const split_view::SplitView &split,
                                    const split_view::SplitBlockView &block, const Tree &tree,
                                    std::uint32_t parent, std::uint32_t child,
                                    SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (!pole_cache_enabled || candidate_probe != nullptr)
            {
                record_edge_candidates_general(split, block, tree, parent, child, states);
                return;
            }

            const EdgeState &down = states[child].down;
            const EdgeState &up = states[child].up;
            const std::uint8_t parent_type = tree.node_type(parent);
            const std::uint8_t child_type = tree.node_type(child);
            if (parent_type > r_node_type || child_type > r_node_type)
            {
                fail("unknown SPQR node type");
            }
            PoleProjectionCache cache;

            const PoleProjection *first_projection = nullptr;
            const PoleProjection *second_projection = nullptr;
            const auto record_orientations =
                [&](const EdgeState &current, const EdgeState &back, bool additional_check)
            {
                if (current.s == invalid_id || current.t == invalid_id || back.s == invalid_id ||
                    back.t == invalid_id)
                {
                    return;
                }
                // down and up share their two poles, so reuse the checked pair for both orientations
                const bool same = first_projection != nullptr &&
                                  first_projection->block_local == current.s &&
                                  second_projection->block_local == current.t;
                const bool reverse = first_projection != nullptr &&
                                     first_projection->block_local == current.t &&
                                     second_projection->block_local == current.s;
                if (!same && !reverse)
                {
                    first_projection = &resolve_pole_projection(split, block, cache, current.s);
                    second_projection = &resolve_pole_projection(split, block, cache, current.t);
                }
                const PoleProjection &source = reverse ? *second_projection : *first_projection;
                const PoleProjection &target = reverse ? *first_projection : *second_projection;
                record_try_bubble_projected(source, target, current, back, false, additional_check,
                                            child);
                record_try_bubble_projected(target, source, current, back, true, additional_check,
                                            child);
            };

            if ((child_type == r_node_type && parent_type != p_node_type) ||
                (child_type == p_node_type && parent_type == s_node_type))
            {
                const bool check = child_type == p_node_type;
                record_orientations(down, up, check);
            }
            if (child_type == s_node_type && parent_type == p_node_type)
            {
                record_orientations(down, up, true);
            }
            if ((parent_type == r_node_type && child_type != p_node_type) ||
                (parent_type == p_node_type && child_type == s_node_type))
            {
                const bool check = parent_type == p_node_type;
                record_orientations(up, down, check);
            }
            if (parent_type == s_node_type && child_type == p_node_type)
            {
                record_orientations(up, down, true);
            }
        }

        template <class Tree>
        void record_p_candidates_general(const split_view::SplitView &split,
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
            good_s.reserve(edges.size());
            good_t.reserve(edges.size());
            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                const auto incidence = skeleton.edge(edge_id);
                if (incidence.real_edge == invalid_id)
                    continue;
                const DirectedRealEdge directed = small_candidate_node == node
                                                      ? small_directed_real_edge(node, edge_id)
                                                      : directed_real_edge(block, incidence);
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
                    const auto incidence = skeleton.edge(edge_id);
                    if (incidence.real_edge != invalid_id)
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
                std::uint32_t rejection = 0u;
                for (const EdgeState *state : good_s)
                {
                    if ((state->s == pole_s && state->local_in_s != 0u) ||
                        (state->s == pole_t && state->local_in_t != 0u))
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_source_in;
                    }
                    if (!state->acyclic)
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_cyclic;
                    }
                    if (state->global_source_sink)
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_source_sink;
                    }
                    if (state->leakage)
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_leakage;
                    }
                }
                for (const EdgeState *state : good_t)
                {
                    if ((state->t == pole_t && state->local_out_t != 0u) ||
                        (state->t == pole_s && state->local_out_s != 0u))
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_target_out;
                    }
                    if (!state->acyclic)
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_cyclic;
                    }
                    if (state->global_source_sink)
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_source_sink;
                    }
                    if (state->leakage)
                    {
                        good = false;
                        rejection |= probe_reject_p_branch_leakage;
                    }
                }
                if (direct_ts != 0u)
                {
                    good = false;
                    rejection |= probe_reject_p_direct_reverse;
                }
                if (good_s != good_t)
                {
                    good = false;
                    rejection |= probe_reject_p_branch_set_mismatch;
                }
                if (good_s.empty())
                {
                    good = false;
                    rejection |= probe_reject_p_empty;
                }
                if (good_s.size() == 1u &&
                    (single_good_neighbor == invalid_id ||
                     tree.node_type(single_good_neighbor) == s_node_type) &&
                    direct_st == 0u)
                {
                    good = false;
                    rejection |= probe_reject_p_single;
                }
                const auto &source_degree = global_degree(split, block, pole_s);
                const auto &target_degree = global_degree(split, block, pole_t);
                if (local_out_s_sum != source_degree.global_out)
                {
                    good = false;
                    rejection |= probe_reject_p_source_global_degree;
                }
                if (local_in_t_sum != target_degree.global_in)
                {
                    good = false;
                    rejection |= probe_reject_p_target_global_degree;
                }
                const std::uint32_t source_split = block_vertex(block, pole_s).split_vertex;
                const std::uint32_t target_split = block_vertex(block, pole_t).split_vertex;
                if (probe_candidate_enabled(source_split, target_split) &&
                    candidate_probe->wants_details())
                {
                    DirectedSpqrCandidateProbeDetails detail{};
                    detail.adjusted_degrees[0] = std::numeric_limits<std::uint64_t>::max();
                    detail.adjusted_degrees[1] = local_out_s_sum;
                    detail.adjusted_degrees[2] = local_in_t_sum;
                    detail.adjusted_degrees[3] = std::numeric_limits<std::uint64_t>::max();
                    detail.global_degrees[0] = source_degree.global_in;
                    detail.global_degrees[1] = source_degree.global_out;
                    detail.global_degrees[2] = target_degree.global_in;
                    detail.global_degrees[3] = target_degree.global_out;
                    detail.current_poles[0] = source_split;
                    detail.current_poles[1] = target_split;
                    detail.direct_forward = direct_st;
                    detail.direct_reverse = direct_ts;
                    detail.good_source_branches = good_s.size();
                    detail.good_target_branches = good_t.size();
                    detail.swapped = orientation != 0u;
                    probe_candidate(source_split, target_split, node,
                                    DirectedSpqrCandidateProbeKind::p_node, rejection, &detail);
                }
                else
                {
                    probe_candidate(source_split, target_split, node,
                                    DirectedSpqrCandidateProbeKind::p_node, rejection);
                }
                if (good)
                {
                    append_candidate(node, false, source_split, target_split);
                }
                std::swap(direct_st, direct_ts);
                std::swap(pole_s, pole_t);
            }
        }

        template <class Tree>
        bool try_record_p_candidates_fused(const split_view::SplitView &split,
                                           const split_view::SplitBlockView &block,
                                           const Tree &tree, const SpqrTraversalPlan &plan,
                                           std::uint32_t node,
                                           SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (tree.node_type(node) != p_node_type)
                return true;
            std::uint32_t pole0 = invalid_id;
            std::uint32_t pole1 = invalid_id;
            std::uint64_t direct01 = 0u;
            std::uint64_t direct10 = 0u;

            struct Orientation
            {
                std::uint64_t direct_forward = 0u;
                std::uint64_t direct_reverse = 0u;
                std::uint64_t local_out_sum = 0u;
                std::uint64_t local_in_sum = 0u;
                std::uint64_t good_source_count = 0u;
                std::uint64_t good_target_count = 0u;
                std::uint32_t single_good_neighbor = invalid_id;
                std::uint32_t rejection = 0u;
            } orientation[2]{};

            const auto initialize_direct = [&]() noexcept
            {
                orientation[0].direct_forward = direct01;
                orientation[0].direct_reverse = direct10;
                orientation[1].direct_forward = direct10;
                orientation[1].direct_reverse = direct01;
                for (auto &current : orientation)
                {
                    current.local_out_sum = current.direct_forward;
                    current.local_in_sum = current.direct_forward;
                }
            };
            const auto accumulate_branch = [&](std::uint32_t neighbor, const EdgeState &state)
            {
                const bool aligned01 = state.s == pole0 && state.t == pole1;
                const bool aligned10 = state.s == pole1 && state.t == pole0;
                if (!aligned01 && !aligned10)
                    return false;

                for (unsigned index = 0u; index != 2u; ++index)
                {
                    Orientation &current = orientation[index];
                    const std::uint32_t pole_s = index == 0u ? pole0 : pole1;
                    const std::uint32_t pole_t = index == 0u ? pole1 : pole0;
                    const std::uint64_t local_out_s =
                        state.s == pole_s ? state.local_out_s : state.local_out_t;
                    const std::uint64_t local_in_t =
                        state.t == pole_t ? state.local_in_t : state.local_in_s;
                    current.local_out_sum += local_out_s;
                    current.local_in_sum += local_in_t;
                    const bool good_source = local_out_s != 0u;
                    const bool good_target = local_in_t != 0u;
                    if (good_source)
                    {
                        ++current.good_source_count;
                        current.single_good_neighbor = neighbor;
                        if ((state.s == pole_s && state.local_in_s != 0u) ||
                            (state.s == pole_t && state.local_in_t != 0u))
                        {
                            current.rejection |= probe_reject_p_branch_source_in;
                        }
                        if (!state.acyclic)
                        {
                            current.rejection |= probe_reject_p_branch_cyclic;
                        }
                        if (state.global_source_sink)
                        {
                            current.rejection |= probe_reject_p_branch_source_sink;
                        }
                        if (state.leakage)
                        {
                            current.rejection |= probe_reject_p_branch_leakage;
                        }
                    }
                    if (good_target)
                    {
                        ++current.good_target_count;
                        if ((state.t == pole_t && state.local_out_t != 0u) ||
                            (state.t == pole_s && state.local_out_s != 0u))
                        {
                            current.rejection |= probe_reject_p_branch_target_out;
                        }
                        if (!state.acyclic)
                        {
                            current.rejection |= probe_reject_p_branch_cyclic;
                        }
                        if (state.global_source_sink)
                        {
                            current.rejection |= probe_reject_p_branch_source_sink;
                        }
                        if (state.leakage)
                        {
                            current.rejection |= probe_reject_p_branch_leakage;
                        }
                    }
                    // Each virtual edge has one neighbour and both lists use the same order, so == works
                    if (good_source != good_target)
                    {
                        current.rejection |= probe_reject_p_branch_set_mismatch;
                    }
                }
                return true;
            };

            if (small_candidate_node == node)
            {
                // Reuse what the small P node code already decoded, instead of reading the skeleton again
                if (small_sp.tree_node != node || small_sp.node_count != 2u ||
                    !small_sp.p_summary_ready || small_sp.branch_count > small_sp.edge_count)
                {
                    return false;
                }
                pole0 = small_sp.originals[0u];
                pole1 = small_sp.originals[1u];
                direct01 = small_sp.p_direct_01;
                direct10 = small_sp.p_direct_10;
                initialize_direct();
                for (std::uint32_t index = 0u; index != small_sp.branch_count; ++index)
                {
                    const SmallSpBranch &branch = small_sp.branches[index];
                    if (branch.incoming == nullptr || branch.neighbor >= tree.tree_node_count() ||
                        !accumulate_branch(branch.neighbor, *branch.incoming))
                    {
                        return false;
                    }
                }
            }
            else
            {
                const auto skeleton = tree.skeleton(node);
                // A valid P skeleton has two nodes. Anything else takes the general path
                if (skeleton.node_count() != 2u)
                    return false;
                pole0 = skeleton.original(0u);
                pole1 = skeleton.original(1u);
                const auto edges = skeleton.edges();
                for (std::uint32_t edge_id = 0u; edge_id < edges.size(); ++edge_id)
                {
                    const auto incidence = skeleton.edge(edge_id);
                    if (incidence.real_edge == invalid_id)
                        continue;
                    const DirectedRealEdge directed = directed_real_edge(block, incidence);
                    if (directed.block_source == pole0 && directed.block_target == pole1)
                    {
                        ++direct01;
                    }
                    else if (directed.block_source == pole1 && directed.block_target == pole0)
                    {
                        ++direct10;
                    }
                    else
                    {
                        fail("P skeleton real edge does not join its poles");
                    }
                }
                initialize_direct();
                for (std::uint32_t edge_id = 0u; edge_id < edges.size(); ++edge_id)
                {
                    const auto incidence = skeleton.edge(edge_id);
                    if (incidence.real_edge != invalid_id)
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
                    if (!accumulate_branch(neighbor, *state))
                        return false;
                }
            }

            const std::uint32_t source_poles[2]{pole0, pole1};
            const std::uint32_t target_poles[2]{pole1, pole0};
            PoleProjectionCache cache;
            for (unsigned index = 0u; index != 2u; ++index)
            {
                Orientation &current = orientation[index];
                if (current.direct_reverse != 0u)
                {
                    current.rejection |= probe_reject_p_direct_reverse;
                }
                if (current.good_source_count != current.good_target_count)
                {
                    current.rejection |= probe_reject_p_branch_set_mismatch;
                }
                if (current.good_source_count == 0u)
                {
                    current.rejection |= probe_reject_p_empty;
                }
                if (current.good_source_count == 1u &&
                    (current.single_good_neighbor == invalid_id ||
                     tree.node_type(current.single_good_neighbor) == s_node_type) &&
                    current.direct_forward == 0u)
                {
                    current.rejection |= probe_reject_p_single;
                }

                // Resolve source then target. The reverse hits the same two cache entries
                const PoleProjection &source =
                    resolve_pole_projection(split, block, cache, source_poles[index]);
                const PoleProjection &target =
                    resolve_pole_projection(split, block, cache, target_poles[index]);
                if (current.local_out_sum != source.degree.global_out)
                {
                    current.rejection |= probe_reject_p_source_global_degree;
                }
                if (current.local_in_sum != target.degree.global_in)
                {
                    current.rejection |= probe_reject_p_target_global_degree;
                }
                if (current.rejection == 0u)
                {
                    append_candidate(node, false, source.split_vertex, target.split_vertex);
                }
            }
            return true;
        }

        template <class Tree>
        void record_p_candidates(const split_view::SplitView &split,
                                 const split_view::SplitBlockView &block, const Tree &tree,
                                 const SpqrTraversalPlan &plan, std::uint32_t node,
                                 SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (!pole_cache_enabled || candidate_probe != nullptr)
            {
                record_p_candidates_general(split, block, tree, plan, node, states);
                return;
            }
            if (!try_record_p_candidates_fused(split, block, tree, plan, node, states))
            {
                record_p_candidates_general(split, block, tree, plan, node, states);
            }
        }

        void flush_p_slots(const split_view::SplitView &split,
                           const SuperbubbleRawProjection &raw_projection,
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
                           CandidateOrigin::spqr, DirectedRawSuperbubbleKind::spqr_p_node,
                           certificate, sink);
                    record = candidate.next;
                }
                if (record != invalid_id)
                    fail("trailing P candidate record");
                ++next_p_slot;
            }
        }

        void flush_edge_slots(const split_view::SplitView &split,
                              const SuperbubbleRawProjection &raw_projection,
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
                           CandidateOrigin::spqr, DirectedRawSuperbubbleKind::spqr_edge,
                           certificate, sink);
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
            const SuperbubbleRawProjection &raw_projection;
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
                owner.small_candidate_node = invalid_id;
                if (!owner.skip_validated_s3_leaf_reroot(tree, plan, child, states))
                {
                    owner.process_node(split, block, tree, plan, child, states);
                }
                owner.edge_slot_ready[child] = 1u;
                owner.flush_edge_slots(split, raw_projection, certificate, sink);
                owner.record_p_candidates(split, block, tree, plan, child, states);
                owner.p_slot_ready[child] = 1u;
                owner.flush_p_slots(split, raw_projection, certificate, sink);
            }
        };

        template <class Tree>
        bool try_run_parallel_spqr_block_tree(const split_view::SplitView &split,
                                              const SuperbubbleRawProjection &raw_projection,
                                              const split_view::SplitBlockView &block,
                                              const Tree &tree, const SpqrTraversalPlan &plan,
                                              std::uint32_t requested_workers,
                                              SuperbubbleKernelCertificate &certificate,
                                              RawTopologySink &sink)
        {
            // Diagnostic probes need their callbacks in order, so they stay serial
            if (requested_workers <= 1u || candidate_probe != nullptr ||
                tree.tree_node_count() < 16384u)
            {
                return false;
            }
            constexpr bool compact = std::is_same_v<Tree, spqr_view::CompactSpqrTree>;
            if constexpr (compact)
            {
                if (environment_switch_enabled("BF_DISABLE_PARALLEL_COMPACT_SUPERBUBBLES"))
                    return false;
            }
            else
            {
                if (tree.compact_backed())
                    return false;
            }
            const std::uint32_t workers = std::min(requested_workers, tree.tree_node_count());
            if (workers <= 1u)
                return false;

            using ProfileClock = std::chrono::steady_clock;
            const bool profile = false || false;
            const auto schedule_begin = profile ? ProfileClock::now() : ProfileClock::time_point{};
            const auto schedule = [&]()
            {
                if constexpr (compact)
                {
                    return SpqrSubtreeSchedule(plan, workers,
                                               [&](std::uint32_t node) -> std::uint64_t
                                               { return 1u + plan.children(node).size(); });
                }
                else
                {
                    return SpqrSubtreeSchedule(tree, plan, workers);
                }
            }();
            const auto schedule_end = profile ? ProfileClock::now() : ProfileClock::time_point{};
            // With one task there is nothing to run in parallel (e.g. a long chain)
            if (schedule.task_count() < 2u)
                return false;

            std::vector<spqr_view::CompactSpqrTree> compact_readers;
            if constexpr (compact)
            {
                // Build the twin edge links before the workers read the tree.
                // Each worker gets its own reader
                tree.prepare_readers();
                compact_readers.reserve(workers);
                for (std::uint32_t lane = 0u; lane != workers; ++lane)
                    compact_readers.push_back(tree.make_reader());
            }
            const auto lane_tree = [&](std::uint32_t lane) -> const Tree &
            {
                if constexpr (compact)
                    return compact_readers.at(lane);
                else
                    return tree;
            };

            reroot.reset(plan);
            std::vector<std::unique_ptr<Impl>> lanes;
            lanes.reserve(workers);
            for (std::uint32_t lane = 0u; lane != workers; ++lane)
            {
                auto scratch = std::make_unique<Impl>();
                scratch->component_begin = component_begin;
                scratch->component_end = component_end;
                scratch->active_tree_nodes = tree.tree_node_count();
                scratch->active_tree_root = tree.root();
                scratch->defer_candidates = true;
                scratch->borrowed_global_degrees =
                    probe_global_degrees.empty() ? nullptr : &probe_global_degrees;
                scratch->borrowed_global_degrees_begin = probe_global_degrees_begin;
                if constexpr (compact)
                {
                    scratch->bounded_block_mapping = true;
                }
                else
                {
                    scratch->block_to_skeleton.assign(block.vertices().size, invalid_id);
                }
                lanes.push_back(std::move(scratch));
            }
            const auto prepare_end = profile ? ProfileClock::now() : ProfileClock::time_point{};

            std::vector<std::uint64_t> post_visits(workers, 0u);
            std::vector<std::uint64_t> pre_visits(workers, 0u);
            schedule.postorder(
                [&](std::uint32_t lane, std::uint32_t node)
                {
                    lanes.at(lane)->process_down(split, block, lane_tree(lane), plan, node, reroot);
                    ++post_visits.at(lane);
                });
            const auto postorder_end = profile ? ProfileClock::now() : ProfileClock::time_point{};
            schedule.preorder(
                [&](std::uint32_t lane, std::uint32_t node)
                {
                    Impl &scratch = *lanes.at(lane);
                    const Tree &tree = lane_tree(lane);
                    if (node == plan.root())
                    {
                        scratch.process_node(split, block, tree, plan, node, reroot);
                    }
                    else
                    {
                        const std::uint32_t parent = plan.parent(node);
                        scratch.record_edge_candidates(split, block, tree, parent, node, reroot);
                        scratch.small_candidate_node = invalid_id;
                        if (!scratch.skip_validated_s3_leaf_reroot(tree, plan, node, reroot))
                        {
                            scratch.process_node(split, block, tree, plan, node, reroot);
                        }
                    }
                    scratch.record_p_candidates(split, block, tree, plan, node, reroot);
                    ++pre_visits.at(lane);
                });
            const auto preorder_end = profile ? ProfileClock::now() : ProfileClock::time_point{};
            compact_readers.clear();
            // Free the big state array before allocating the candidate buffers
            if (plan.tree_node_count() >= 100000u)
            {
                reroot = SpqrRerootWorkspace<TreeNodeState>{};
            }

            std::uint64_t post_total = 0u;
            std::uint64_t pre_total = 0u;
            std::uint64_t verified_down_total = 0u;
            std::uint64_t verified_node_total = 0u;
            std::uint64_t verified_s3_leaf_skip_total = 0u;
            std::size_t deferred_total = 0u;
            std::size_t deferred_edge_total = 0u;
            std::size_t deferred_p_total = 0u;
            std::uint64_t mapping_bytes = 0u;
            std::uint32_t sparse_mapping_lanes = 0u;
            for (std::uint32_t lane = 0u; lane != workers; ++lane)
            {
                mapping_bytes += lanes[lane]->block_to_skeleton.capacity() * sizeof(std::uint32_t);
                mapping_bytes +=
                    lanes[lane]->sparse_block_mapping.capacity() * sizeof(std::uint64_t);
                sparse_mapping_lanes += !lanes[lane]->sparse_block_mapping.empty();
                checked_add(post_total, post_visits.at(lane),
                            "parallel postorder counter overflow");
                checked_add(pre_total, pre_visits.at(lane), "parallel preorder counter overflow");
                checked_add(verified_down_total, lanes[lane]->small_verified_down,
                            "small S/P verified-postorder counter overflow");
                checked_add(verified_node_total, lanes[lane]->small_verified_node,
                            "small S/P verified-preorder counter overflow");
                checked_add(verified_s3_leaf_skip_total, lanes[lane]->small_verified_s3_leaf_skip,
                            "S3 leaf skip verification counter overflow");
                if (lanes[lane]->deferred_candidates.size() >
                    std::numeric_limits<std::size_t>::max() - deferred_total)
                {
                    throw std::overflow_error("parallel candidate record count overflow");
                }
                deferred_total += lanes[lane]->deferred_candidates.size();
                for (const auto &candidate : lanes[lane]->deferred_candidates)
                {
                    if (candidate.phase > 1u)
                    {
                        throw std::logic_error("invalid parallel candidate phase");
                    }
                    std::size_t &phase_total =
                        candidate.phase == 0u ? deferred_edge_total : deferred_p_total;
                    if (phase_total == std::numeric_limits<std::size_t>::max())
                    {
                        throw std::overflow_error("parallel candidate phase count overflow");
                    }
                    ++phase_total;
                }
                checked_add(contracted_csr_materialization_count,
                            lanes[lane]->contracted_csr_materialization_count,
                            "contracted CSR materialization counter overflow");
                checked_add(contracted_csr_reuse_count, lanes[lane]->contracted_csr_reuse_count,
                            "contracted CSR reuse counter overflow");
                checked_add(feedback_cyclic_skeleton_count,
                            lanes[lane]->feedback_cyclic_skeleton_count,
                            "feedback cyclic-skeleton counter overflow");
                checked_add(feedback_csr_materialization_count,
                            lanes[lane]->feedback_csr_materialization_count,
                            "feedback CSR materialization counter overflow");
                checked_add(feedback_csr_reuse_count, lanes[lane]->feedback_csr_reuse_count,
                            "feedback CSR reuse counter overflow");
            }
            if (post_total != tree.tree_node_count() || pre_total != tree.tree_node_count() ||
                deferred_edge_total > deferred_total ||
                deferred_p_total != deferred_total - deferred_edge_total)
            {
                throw std::logic_error("parallel SPQR traversal coverage");
            }

            std::vector<DeferredCandidateRecord> deferred_edges;
            std::vector<DeferredCandidateRecord> deferred_p;
            deferred_edges.reserve(deferred_edge_total);
            deferred_p.reserve(deferred_p_total);
            for (auto &lane : lanes)
            {
                for (const auto &candidate : lane->deferred_candidates)
                {
                    if (candidate.phase == 0u)
                    {
                        deferred_edges.push_back(candidate);
                    }
                    else
                    {
                        deferred_p.push_back(candidate);
                    }
                }
                std::vector<DeferredCandidateRecord>().swap(lane->deferred_candidates);
                lane.reset();
            }
            lanes.clear();
            radix_sort_deferred_candidates(deferred_edges);
            radix_sort_deferred_candidates(deferred_p);
            const auto validate_order =
                [](const std::vector<DeferredCandidateRecord> &values, std::uint8_t expected_phase)
            {
                std::uint32_t previous_node = invalid_id;
                std::uint8_t expected_ordinal = 0u;
                bool first = true;
                for (const auto &value : values)
                {
                    if (value.phase != expected_phase ||
                        (!first && value.tree_node < previous_node))
                    {
                        throw std::logic_error("misordered parallel superbubble candidate");
                    }
                    if (first || value.tree_node != previous_node)
                    {
                        expected_ordinal = 0u;
                    }
                    if (value.ordinal != expected_ordinal)
                    {
                        throw std::logic_error("duplicate parallel superbubble candidate slot");
                    }
                    ++expected_ordinal;
                    previous_node = value.tree_node;
                    first = false;
                }
            };
            validate_order(deferred_edges, 0u);
            validate_order(deferred_p, 1u);
            const auto order_end = profile ? ProfileClock::now() : ProfileClock::time_point{};

            const std::uint64_t spqr_pairs_before = certificate.spqr_pairs;
            const auto commit_phase = [&](const std::vector<DeferredCandidateRecord> &values,
                                          DirectedRawSuperbubbleKind kind)
            {
                for (const auto &candidate : values)
                {
                    commit(split, raw_projection, candidate.source, candidate.sink, true,
                           CandidateOrigin::spqr, kind, certificate, sink);
                }
            };
            commit_phase(deferred_edges, DirectedRawSuperbubbleKind::spqr_edge);
            commit_phase(deferred_p, DirectedRawSuperbubbleKind::spqr_p_node);
            const auto commit_end = profile ? ProfileClock::now() : ProfileClock::time_point{};

            SpqrTopologyCertificate tree_certificate;
            tree_certificate.trees = 1u;
            tree_certificate.tree_nodes = tree.tree_node_count();
            tree_certificate.tree_arcs = plan.tree_arc_count();
            tree_certificate.postorder_visits = post_total;
            tree_certificate.preorder_visits = pre_total;
            tree_certificate.reroot_edges = plan.tree_arc_count();
            tree_certificate.pair_factors = certificate.spqr_pairs - spqr_pairs_before;
            add_traversal_certificate(certificate.traversal, tree_certificate);
            checked_add(certificate.postorder_sweeps, 1u, "postorder sweep counter overflow");
            checked_add(certificate.preorder_sweeps, 1u, "preorder sweep counter overflow");
            checked_add(certificate.performance.sparse_candidate_records, deferred_total,
                        "sparse candidate record counter overflow");
            certificate.performance.peak_sparse_candidate_records =
                std::max(certificate.performance.peak_sparse_candidate_records,
                         static_cast<std::uint64_t>(deferred_total));
            if (profile)
            {
                const auto seconds =
                    [](ProfileClock::time_point first, ProfileClock::time_point last)
                { return std::chrono::duration<double>(last - first).count(); };
                std::cerr << "[superbubbles-spqr-parallel] tree_nodes=" << tree.tree_node_count()
                          << " compact=" << compact << " workers=" << workers
                          << " tasks=" << schedule.task_count()
                          << " trunk=" << schedule.trunk_count()
                          << " mapping_bytes=" << mapping_bytes
                          << " sparse_mapping_lanes=" << sparse_mapping_lanes
                          << " schedule_seconds=" << seconds(schedule_begin, schedule_end)
                          << " prepare_seconds=" << seconds(schedule_end, prepare_end)
                          << " postorder_seconds=" << seconds(prepare_end, postorder_end)
                          << " preorder_seconds=" << seconds(postorder_end, preorder_end)
                          << " order_seconds=" << seconds(preorder_end, order_end)
                          << " commit_seconds=" << seconds(order_end, commit_end) << '\n';
            }
            if (small_kernel_verify && tree.tree_node_count() >= 16384u)
            {
                std::cerr << "[superbubbles-sp-small-verify] tree_nodes=" << tree.tree_node_count()
                          << " down=" << verified_down_total << " node=" << verified_node_total
                          << " s3_leaf_skip_eligible=" << verified_s3_leaf_skip_total << '\n';
            }
            return true;
        }

        template <class Tree>
        void run_spqr_block_tree(const split_view::SplitView &split,
                                 const SuperbubbleRawProjection &raw_projection,
                                 const split_view::SplitBlockView &block, const Tree &tree,
                                 SuperbubbleKernelCertificate &certificate, RawTopologySink &sink,
                                 std::uint32_t requested_workers = 1u)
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
            if constexpr (std::is_same_v<Tree, spqr_view::BorrowedSpqrTree> ||
                          std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
            {
                if (try_run_parallel_spqr_block_tree(split, raw_projection, block, tree, plan,
                                                     requested_workers, certificate, sink))
                {
                    return;
                }
            }
            const std::uint64_t verified_down_before = small_verified_down;
            const std::uint64_t verified_node_before = small_verified_node;
            const std::uint64_t verified_s3_leaf_skip_before = small_verified_s3_leaf_skip;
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
            // Don't reserve tree_node_count() here, because these only hold one P node's branches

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
            if constexpr (std::is_same_v<Tree, spqr_view::BorrowedSpqrTree> ||
                          std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
            {
                if (small_kernel_verify && tree.tree_node_count() >= 16384u)
                {
                    std::cerr << "[superbubbles-sp-small-verify] tree_nodes="
                              << tree.tree_node_count()
                              << " compact=" << has_compact_skeletons(tree)
                              << " down=" << small_verified_down - verified_down_before
                              << " node=" << small_verified_node - verified_node_before
                              << " s3_leaf_skip_eligible="
                              << small_verified_s3_leaf_skip - verified_s3_leaf_skip_before << '\n';
                }
            }
        }

        void run_spqr_block(const split_view::SplitView &split,
                            const SuperbubbleRawProjection &raw_projection,
                            const split_view::SplitBlockView &block,
                            SuperbubbleKernelCertificate &certificate, RawTopologySink &sink,
                            std::uint32_t requested_workers = 1u)
        {
            if (const auto *compact = block.owned_compact_spqr_block())
            {
                if (!compact->valid())
                    return;
                run_spqr_block_tree(split, raw_projection, block, *compact, certificate, sink,
                                    requested_workers);
                return;
            }
            if (block.vertices().size < 3u)
                return;
            if (const auto *owned = block.owned_spqr_block())
            {
                if (!owned->sp_reduction_stats.empty())
                {
                    std::vector<std::uint32_t> external_endpoints;
                    spqr_view::SpReductionInputCatalogView input_catalog;
                    if (owned->external_input_endpoints)
                    {
                        const auto arcs = block.arcs();
                        external_endpoints.reserve(static_cast<std::size_t>(2u * arcs.size));
                        for (std::uint64_t i = 0; i != arcs.size; ++i)
                        {
                            const auto arc = arcs.at(i);
                            external_endpoints.push_back(arc.source);
                            external_endpoints.push_back(arc.target);
                        }
                        input_catalog.endpoints = external_endpoints.data();
                        input_catalog.endpoints_len = external_endpoints.size();
                    }
                    if (owned->external_input_edge_ids)
                    {
                        input_catalog.edge_ids_len = block.arcs().size;
                        input_catalog.implicit_dense_edge_ids = true;
                        if (block.record().arc_begin > std::numeric_limits<std::uint32_t>::max())
                        {
                            fail("DIRSPQR dense edge-id base exceeds u32");
                        }
                        input_catalog.edge_id_begin =
                            static_cast<std::uint32_t>(block.record().arc_begin);
                    }
                    const auto compact = spqr_view::CompactSpqrTree::bind_owned(
                        static_cast<std::uint32_t>(block.index()), *owned, input_catalog);
                    run_spqr_block_tree(split, raw_projection, block, compact, certificate, sink,
                                        requested_workers);
                    return;
                }
                if (owned->root == spqr_view::invalid_id)
                    return;
                const auto tree = spqr_view::BorrowedSpqrTree::bind_owned(*owned);
                run_spqr_block_tree(split, raw_projection, block, tree, certificate, sink,
                                    requested_workers);
                return;
            }

            const spqr_view::SpqrBlockView stored = block.spqr_block();
            if (!stored.valid())
                fail("missing embedded SPQR block");
            if (stored.has_sp_reduction_snapshot())
            {
                const auto arcs = block.arcs();
                spqr_view::SpReductionInputCatalogView input_catalog;
                if (stored.uses_external_input_endpoints())
                {
                    if (arcs.compact_data == nullptr)
                    {
                        fail("external DIRSPQR endpoints require compact block arcs");
                    }
                    input_catalog.endpoints =
                        reinterpret_cast<const std::uint32_t *>(arcs.compact_data);
                    input_catalog.endpoints_len = 2u * arcs.size;
                }
                if (stored.uses_external_input_edge_ids())
                {
                    input_catalog.edge_ids_len = arcs.size;
                    input_catalog.implicit_dense_edge_ids = true;
                    if (block.record().arc_begin > std::numeric_limits<std::uint32_t>::max())
                    {
                        fail("DIRSPQR dense edge-id base exceeds u32");
                    }
                    input_catalog.edge_id_begin =
                        static_cast<std::uint32_t>(block.record().arc_begin);
                }
                const auto compact = spqr_view::CompactSpqrTree::bind_mapped(stored, input_catalog);
                run_spqr_block_tree(split, raw_projection, block, compact, certificate, sink,
                                    requested_workers);
                return;
            }
            if (stored.empty())
                return;
            const auto tree = spqr_view::BorrowedSpqrTree::bind(stored);
            run_spqr_block_tree(split, raw_projection, block, tree, certificate, sink,
                                requested_workers);
        }

        void run_whole_block(const split_view::SplitView &split,
                             const SuperbubbleRawProjection &raw_projection,
                             const split_view::SplitBlockView &block,
                             SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            const auto vertices = block.vertices();
            const auto candidate = find_whole_block_superbubble(
                vertices, block.arcs(),
                [&](std::uint32_t vertex) { return split.vertex_degrees().at(vertex); }, *this);
            if (!candidate)
                return;
            commit(split, raw_projection, vertices.at(candidate->first).split_vertex,
                   vertices.at(candidate->second).split_vertex, vertices.size > 2u,
                   CandidateOrigin::whole_block, DirectedRawSuperbubbleKind::whole_block,
                   certificate, sink);
        }
    };

    SuperbubbleWorkspace::SuperbubbleWorkspace() : impl_(std::make_unique<Impl>()) {}

    SuperbubbleWorkspace::~SuperbubbleWorkspace() = default;
    SuperbubbleWorkspace::SuperbubbleWorkspace(SuperbubbleWorkspace &&) noexcept = default;
    SuperbubbleWorkspace &
    SuperbubbleWorkspace::operator=(SuperbubbleWorkspace &&) noexcept = default;

    struct OwnedSplitSuperbubbleComponentStream::Impl
    {
        const split_view::SplitGraphData *graph = nullptr;
        split_view::SplitView split{};
        SuperbubbleRawProjection raw_projection{};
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
        const split_view::SplitGraphData &graph, const SuperbubbleRawProjection &raw_projection,
        std::uint64_t component_id, SuperbubbleWorkspace &workspace,
        DirectedRawSuperbubbleSink &directed_sink)
        : impl_(std::make_unique<Impl>())
    {
        Impl &stream = *impl_;
        stream.graph = &graph;
        stream.raw_projection = raw_projection;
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
                                                             const spqr_view::CompactSpqrTree *tree,
                                                             std::uint32_t requested_workers)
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
            stream.workspace->run_spqr_block_tree(stream.split, stream.raw_projection, block, *tree,
                                                  stream.certificate, stream.discard,
                                                  requested_workers);
        }
        stream.workspace->run_whole_block(stream.split, stream.raw_projection, block,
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
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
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

    SuperbubbleKernelCertificate run_tree_only_split_superbubble_component(
        const split_view::SplitView &split, const SuperbubbleRawProjection &raw_projection,
        std::uint64_t component_id, SuperbubbleWorkspace &workspace,
        DirectedRawSuperbubbleSink &directed_sink, std::uint32_t threads)
    {
        if (threads == 0u)
            fail("standalone SPQR thread count");
        if (!split.valid() || !raw_projection.valid())
            fail("unbound standalone SPQR view");
        split.require_tree_traversal(split.header().graph_profile);
        const auto &header = split.header();
        if (component_id >= split.components().size ||
            header.shard_index != raw_projection.header().shard_index ||
            header.raw_node_count != raw_projection.counts().nodes ||
            header.raw_edge_count != raw_projection.counts().edges ||
            header.split_vertex_count > invalid_id)
            fail("standalone SPQR binding");
        const auto component = split.components().at(component_id);
        if (component.vertex_begin > component.vertex_end ||
            component.vertex_end > header.split_vertex_count ||
            component.block_begin > component.block_end ||
            component.block_end > split.blocks().size)
            fail("standalone SPQR component range");

        if (!workspace.impl_)
            workspace.impl_ = std::make_unique<SuperbubbleWorkspace::Impl>();
        auto &impl = *workspace.impl_;
        if (impl.directed_sink || impl.candidate_probe || !impl.probe_global_degrees.empty())
            fail("standalone SPQR workspace already bound");
        impl.directed_sink = &directed_sink;
        struct Reset
        {
            SuperbubbleWorkspace::Impl &impl;
            ~Reset()
            {
                impl.directed_sink = nullptr;
                impl.probe_global_degrees_begin = 0u;
                std::vector<split_view::SplitVertexDegreeRecord>().swap(impl.probe_global_degrees);
            }
        } reset{impl};
        impl.probe_global_degrees_begin = static_cast<std::uint32_t>(component.vertex_begin);
        impl.probe_global_degrees.assign(
            static_cast<std::size_t>(component.vertex_end - component.vertex_begin), {});
        impl.reset_component(static_cast<std::uint32_t>(component.vertex_begin),
                             static_cast<std::uint32_t>(component.vertex_end));
        SuperbubbleKernelCertificate certificate;
        certificate.component_id = component_id;
        auto &degrees = impl.probe_global_degrees;
        {
            std::vector<std::uint32_t> sole(degrees.size(), invalid_id);
            for (std::uint64_t b = component.block_begin; b != component.block_end; ++b)
            {
                const auto block = split.block(b);
                const auto vertices = block.vertices();
                const auto arcs = block.arcs();
                if (block.record().component != component_id)
                    fail("standalone block component");
                for (std::uint64_t i = 0; i != arcs.size; ++i)
                {
                    const auto arc = arcs.at(i);
                    const auto source = vertices.at(arc.source).split_vertex;
                    const auto target = vertices.at(arc.target).split_vertex;
                    (void)impl.component_index(source);
                    (void)impl.component_index(target);
                    if (degrees[impl.component_index(source)].global_out == UINT32_MAX ||
                        degrees[impl.component_index(target)].global_in == UINT32_MAX)
                        fail("standalone degree overflow");
                    ++degrees[impl.component_index(source)].global_out;
                    ++degrees[impl.component_index(target)].global_in;
                    sole[impl.component_index(source)] = target;
                }
                ++certificate.performance.validated_blocks;
                certificate.performance.block_vertex_validation_visits += vertices.size;
                certificate.performance.block_arc_validation_visits += arcs.size;
            }
            // Sources may have many successors, and a second linear pass avoids a full CSR
            std::vector<bool> returning(degrees.size(), false);
            for (std::uint64_t b = component.block_begin; b != component.block_end; ++b)
            {
                const auto block = split.block(b);
                const auto vertices = block.vertices();
                const auto arcs = block.arcs();
                for (std::uint64_t i = 0; i != arcs.size; ++i)
                {
                    const auto arc = arcs.at(i);
                    const auto source = vertices.at(arc.source).split_vertex;
                    const auto target = vertices.at(arc.target).split_vertex;
                    if (degrees[impl.component_index(target)].global_out == 1u &&
                        sole[impl.component_index(target)] == source)
                        returning[impl.component_index(target)] = true;
                }
            }
            for (std::uint32_t source = impl.component_begin; source != impl.component_end;
                 ++source)
            {
                if (degrees[impl.component_index(source)].global_out != 1u ||
                    returning[impl.component_index(source)])
                    continue;
                const auto target = sole[impl.component_index(source)];
                if (degrees[impl.component_index(target)].global_in == 1u)
                    impl.mini_pending.push_back({source, target});
            }
        }
        DiscardRawTopologySink discard;
        impl.flush_mini(split, raw_projection, certificate, discard);
        std::vector<split_view::SplitBlockVertexRecord> local;
        for (std::uint64_t b = component.block_begin; b != component.block_end; ++b)
        {
            const auto block = split.block(b);
            ++certificate.blocks;
            impl.run_spqr_block(split, raw_projection, block, certificate, discard, threads);
            const auto vertices = block.vertices();
            const auto arcs = block.arcs();
            local.resize(static_cast<std::size_t>(vertices.size));
            for (std::uint64_t i = 0; i != vertices.size; ++i)
                local[i] = {vertices.at(i).split_vertex, 0u, 0u};
            for (std::uint64_t i = 0; i != arcs.size; ++i)
            {
                const auto arc = arcs.at(i);
                ++local.at(arc.source).local_out;
                ++local.at(arc.target).local_in;
            }
            const split_view::SplitBlockVertexColumn locals{local.data(), nullptr, local.size()};
            const auto candidate = find_whole_block_superbubble(
                locals, arcs, [&](std::uint32_t vertex)
                { return degrees.at(impl.component_index(vertex)); }, impl);
            if (candidate)
                impl.commit(split, raw_projection, local[candidate->first].split_vertex,
                            local[candidate->second].split_vertex, vertices.size > 2u,
                            CandidateOrigin::whole_block, DirectedRawSuperbubbleKind::whole_block,
                            certificate, discard);
        }
        certificate.performance.contracted_csr_materialization_count =
            impl.contracted_csr_materialization_count;
        certificate.performance.contracted_csr_reuse_count = impl.contracted_csr_reuse_count;
        certificate.performance.feedback_cyclic_skeleton_count =
            impl.feedback_cyclic_skeleton_count;
        certificate.performance.feedback_csr_materialization_count =
            impl.feedback_csr_materialization_count;
        certificate.performance.feedback_csr_reuse_count = impl.feedback_csr_reuse_count;
        return certificate;
    }

    SuperbubbleKernelCertificate run_owned_split_superbubble_component(
        const split_view::ValidatedSplitViewData &validated_split,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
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

    SuperbubbleKernelCertificate run_owned_split_superbubble_component(
        const split_view::ValidatedSplitViewData &validated_split,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink,
        DirectedSpqrCandidateProbeSink &probe_sink)
    {
        const split_view::SplitView split = split_view::SplitView::bind_owned(validated_split);
        if (split.components().size != 1u)
        {
            fail("owned component count");
        }
        if (!workspace.impl_)
            workspace.impl_ = std::make_unique<SuperbubbleWorkspace::Impl>();
        SuperbubbleWorkspace::Impl &impl = *workspace.impl_;
        if (impl.candidate_probe != nullptr || impl.probe_split_vertex_mask != nullptr ||
            impl.probe_split_vertex_count != 0u || !impl.probe_global_degrees.empty())
        {
            fail("superbubble workspace candidate probe is already bound");
        }
        impl.candidate_probe = &probe_sink;
        impl.probe_split_vertex_mask = nullptr;
        impl.probe_split_vertex_count = split.header().split_vertex_count;
        struct ProbeReset
        {
            SuperbubbleWorkspace::Impl &impl;
            ~ProbeReset()
            {
                impl.candidate_probe = nullptr;
                impl.probe_split_vertex_mask = nullptr;
                impl.probe_split_vertex_count = 0u;
                std::vector<split_view::SplitVertexDegreeRecord>().swap(impl.probe_global_degrees);
            }
        } reset{impl};

        DiscardRawTopologySink discard;
        return run_split_superbubble_component(split, split.components().at(0), raw_projection,
                                               component_id, workspace, discard, &directed_sink);
    }

    // Finds ultrabubbles on the SPQR data, one block at a time.
    namespace
    {

        using BorrowedSpqrSkeleton = spqr_partition_index::spqr_view::BorrowedSpqrSkeleton;
        using BorrowedSpqrTree = spqr_partition_index::spqr_view::BorrowedSpqrTree;
        using SpqrSkeletonEdgeRecord = spqr_partition_index::spqr_view::SpqrSkeletonEdgeRecord;
        namespace topov = spqr_partition_index::topology_view;

        inline constexpr std::uint8_t k_spqr_s_node = 0u;
        inline constexpr std::uint8_t k_spqr_p_node = 1u;
        inline constexpr std::uint8_t k_spqr_r_node = 2u;
        inline constexpr std::uint8_t k_ultrabubble_mask = static_cast<std::uint8_t>(
            ::haplobubble::TopologyUltrabubble | ::haplobubble::TopologySnarl);
        inline constexpr std::uint64_t k_no_side = std::numeric_limits<std::uint64_t>::max();
        inline constexpr std::uint64_t k_conflicting_side = k_no_side - 1u;

        bool
        use_structural_microtrees(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree)
        {
            return tree.has_transient_parent_edges() &&
                   std::getenv("BF_DISABLE_UB_MICROTREES") == nullptr &&
                   (tree.compact_backed() || !tree.microtree_slots().empty() ||
                    std::getenv("BF_EXPERIMENTAL_UB_MICROTREES") != nullptr);
        }

        bool
        four_port_directed_details_enabled(const SignedRawUltrabubbleSink *signed_sink) noexcept
        {

            if (signed_sink == nullptr || !signed_sink->wants_directed_details())
                return false;
            if (std::getenv("BF_TOPVIEW_DISABLE_FOUR_PORT_DIRECTED") != nullptr)
            {
                return false;
            }
            return true;
        }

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

        template <bool Global> class BorrowedBlockNodes
        {
          public:
            using Value = std::conditional_t<Global, std::uint64_t, std::uint32_t>;

            void bind(const topov::MappedTopologyView &view,
                      const topov::TopologyBlockRecord &block)
            {
                view_ = &view;
                nodes_ = view.block_nodes();
                begin_ = block.node_begin;
                count_ = block.node_end - block.node_begin;
            }
            void clear() noexcept
            {
                view_ = nullptr;
                nodes_ = {};
                begin_ = count_ = 0u;
            }
            std::uint64_t size() const noexcept { return count_; }
            Value at(std::uint64_t local) const
            {
                if (local >= count_ || view_ == nullptr)
                    throw std::out_of_range("borrowed block node");
                const auto node = nodes_.at(begin_ + local);
                if constexpr (Global)
                    return view_->global_node(node);
                else
                    return node;
            }
            Value operator[](std::uint64_t local) const { return at(local); }

          private:
            const topov::MappedTopologyView *view_ = nullptr;
            topov::MappedColumn<std::uint32_t> nodes_{};
            std::uint64_t begin_ = 0u, count_ = 0u;
        };

        class BorrowedBlockEdges
        {
          public:
            void bind(const topov::MappedTopologyView &view,
                      const topov::TopologyBlockRecord &block)
            {
                endpoints_ = view.block_input_endpoints();
                orientations_ = view.block_input_orientations();
                begin_ = block.input_edge_begin;
                count_ = block.input_edge_end - block.input_edge_begin;
            }
            void clear() noexcept
            {
                endpoints_ = {};
                orientations_ = {};
                begin_ = count_ = 0u;
            }
            std::uint64_t size() const noexcept { return count_; }
            BidirectedEdge at(std::uint64_t local) const
            {
                if (local >= count_ || local > std::numeric_limits<std::uint32_t>::max())
                    throw std::out_of_range("borrowed block edge");
                const auto endpoints = endpoints_.at(begin_ + local);
                const auto orientation = orientations_.at(begin_ + local);
                return {endpoints.source, endpoints.target, ultrabubble_source_sign(orientation),
                        ultrabubble_target_sign(orientation), static_cast<std::uint32_t>(local)};
            }
            static BidirectedEdge read(const void *context, std::uint64_t local)
            {
                return static_cast<const BorrowedBlockEdges *>(context)->at(local);
            }

          private:
            topov::MappedColumn<topov::TopologyEndpointRecord> endpoints_{};
            topov::MappedColumn<std::uint8_t> orientations_{};
            std::uint64_t begin_ = 0u, count_ = 0u;
        };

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

        // Plus and minus degrees of a block's nodes as 32 bit rows, or 64 bit for all if one value is too big
        class BlockSideDegrees
        {
          public:
            using Row = std::array<std::uint64_t, 2>;
            void assign_zero(std::size_t count, bool permit_narrow)
            {
                narrow_ = permit_narrow;
                if (narrow_)
                {
                    narrow_rows_.assign(count, {0u, 0u});
                    std::vector<Row>().swap(wide_rows_);
                }
                else
                {
                    wide_rows_.assign(count, {0u, 0u});
                    std::vector<std::array<std::uint32_t, 2>>().swap(narrow_rows_);
                }
            }
            void release() noexcept
            {
                std::vector<std::array<std::uint32_t, 2>>().swap(narrow_rows_);
                std::vector<Row>().swap(wide_rows_);
            }
            void clear() noexcept
            {
                narrow_rows_.clear();
                wide_rows_.clear();
            }
            Row at(std::size_t index) const
            {
                if (!narrow_)
                    return wide_rows_.at(index);
                const auto &row = narrow_rows_.at(index);
                return {row[0], row[1]};
            }
            void increment(std::size_t index, std::uint8_t sign, const char *detail)
            {
                if (narrow_)
                {
                    auto &cell = narrow_rows_[index][sign];
                    if (cell != std::numeric_limits<std::uint32_t>::max())
                    {
                        ++cell;
                        return;
                    }
                    promote();
                }
                ultrabubble_checked_add(wide_rows_[index][sign], 1u, detail);
            }
            std::uint64_t capacity_bytes() const noexcept
            {
                return vector_capacity_bytes(narrow_rows_) + vector_capacity_bytes(wide_rows_);
            }

          private:
            void promote()
            {
                wide_rows_.resize(narrow_rows_.size());
                for (std::size_t i = 0; i < narrow_rows_.size(); ++i)
                    wide_rows_[i] = {narrow_rows_[i][0], narrow_rows_[i][1]};
                std::vector<std::array<std::uint32_t, 2>>().swap(narrow_rows_);
                narrow_ = false;
            }
            std::vector<std::array<std::uint32_t, 2>> narrow_rows_;
            std::vector<Row> wide_rows_;
            bool narrow_ = false;
        };

        // Degree on each side of each node for one skeleton
        // Rows are 8 bytes when values fit in 32 bits, else 16
        class LocalSideDegrees
        {
          public:
            using Row = std::array<std::uint64_t, 2>;
            // Change the row width only between expansions. assign() rewrites every row first
            void use_narrow(bool narrow) noexcept { narrow_ = narrow; }
            bool narrow() const noexcept { return narrow_; }
            void assign(std::size_t count, const Row &value)
            {
                if (narrow_)
                {
                    if (value[0] > std::numeric_limits<std::uint32_t>::max() ||
                        value[1] > std::numeric_limits<std::uint32_t>::max())
                        throw std::overflow_error("ultrabubble narrow degree initial value");
                    narrow_rows_.assign(count, {static_cast<std::uint32_t>(value[0]),
                                                static_cast<std::uint32_t>(value[1])});
                    wide_rows_.clear();
                }
                else
                {
                    wide_rows_.assign(count, value);
                    narrow_rows_.clear();
                }
            }
            std::size_t size() const noexcept
            {
                return narrow_ ? narrow_rows_.size() : wide_rows_.size();
            }
            Row at(std::size_t index) const
            {
                if (!narrow_)
                    return wide_rows_.at(index);
                const auto &row = narrow_rows_.at(index);
                return {row[0], row[1]};
            }
            Row operator[](std::size_t index) const
            {
                if (!narrow_)
                    return wide_rows_[index];
                const auto &row = narrow_rows_[index];
                return {row[0], row[1]};
            }
            void add(std::size_t index, std::uint8_t sign, std::uint64_t value, const char *detail)
            {
                if (!narrow_)
                {
                    ultrabubble_checked_add(wide_rows_.at(index)[sign], value, detail);
                    return;
                }
                auto &target = narrow_rows_.at(index)[sign];
                if (value > std::numeric_limits<std::uint32_t>::max() - target)
                {
                    throw std::overflow_error(std::string("ultrabubble narrow degree overflow: ") +
                                              detail);
                }
                target += static_cast<std::uint32_t>(value);
            }
            void clear() noexcept
            {
                narrow_rows_.clear();
                wide_rows_.clear();
            }
            void swap(LocalSideDegrees &other) noexcept
            {
                narrow_rows_.swap(other.narrow_rows_);
                wide_rows_.swap(other.wide_rows_);
                std::swap(narrow_, other.narrow_);
            }
            std::uint64_t capacity_bytes() const noexcept
            {
                return vector_capacity_bytes(narrow_rows_) + vector_capacity_bytes(wide_rows_);
            }

          private:
            std::vector<std::array<std::uint32_t, 2>> narrow_rows_;
            std::vector<Row> wide_rows_;
            bool narrow_ = false;
        };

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
            bool leakage = false;
            bool global_source_sink = false;
            bool initialized = false;
            std::uint8_t boundary_p_direct_mask = 0u;
        };
        static_assert(sizeof(ExpansionState) == 48u,
                      "UB shadow state must fit existing aligned footprint");

        struct NodeState
        {
            ExpansionState down;
            ExpansionState up;
            bool postorder_done = false;
            bool outgoing_ready = false;
            bool small_p_ready = false;
            bool r_expansions_emitted = false;
            // Up to six unit degree child branches in 4 bins of (real 3 bits, virtual 3,
            // source/sink 1), then 4 signature bits
            std::uint32_t small_p_bins = 0u;
        };
        static_assert(sizeof(NodeState) == 104u, "small P summary must not grow UB states");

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
            bool leakage = false;
            bool global_source_sink = false;
            std::uint8_t signature = 255u;
        };

        struct SoloRunnerState
        {
        };

        struct Shared
        {
            const topov::MappedTopologyView *topology = nullptr;
            topov::TopologyBlockRecord block{};
            const spqr_partition_index::spqr_view::BorrowedSpqrTree *tree = nullptr;
            const SpqrTraversalPlan *plan = nullptr;

            std::vector<NodeState> node_states;
            bool group_requested = false;
            bool prepare_native_group_summaries = false;
            bool pack_r_requested = false;
            std::uint64_t packed_r_leaves = 0u;
            std::vector<std::uint32_t> group_slots;
            std::vector<std::uint8_t> group_roots;
            spqr_partition_index::spqr_view::BorrowedSpqrSpan<std::uint32_t> group_slot_view;
            spqr_partition_index::spqr_view::BorrowedSpqrSpan<std::uint8_t> group_root_view;
            bool persisted_groups = false;
            std::vector<std::uint32_t> leaf_down_codes;
            std::uint64_t grouped_leaves = 0u;
            BorrowedBlockNodes<false> topology_nodes;
            BorrowedBlockNodes<true> raw_nodes;
            std::vector<std::uint32_t> node_flags;
            std::vector<std::uint8_t> confined_masks;
            BorrowedBlockEdges block_edges;
            BlockSideDegrees block_degree;
            topov::MappedExactBlockDegrees mapped_block_degrees;
            std::vector<std::uint32_t> virtual_edge_to_parent;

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
            // Cut and loop vertices need whole graph degrees, and a loop may lie outside the block
            std::vector<std::array<std::uint64_t, 2>> cut_global_side_degree;
            std::unordered_map<std::uint32_t, std::array<std::uint64_t, 2>>
                global_side_degree_overrides;
            std::vector<std::uint64_t> global_degree_override_bits;
            bool global_side_degree_overrides_ready = false;
            bool four_port_predict = false;
            // Used by this query only. The cut node cache is never changed and blocks share no DP state
            std::shared_ptr<Shared> cut_cache_owner;
            bool cut_cache_frozen = false;
        };
        std::shared_ptr<Shared> shared;
        Impl() : shared(std::make_shared<Shared>()) {}
        explicit Impl(std::shared_ptr<Shared> backing) : shared(std::move(backing))
        {
            if (shared->tree)
                bind_reader(*shared->tree);
        }
        decltype(Shared::topology) &topology = shared->topology;
        decltype(Shared::block) &block = shared->block;
        BorrowedSpqrTree reader_view;
        const BorrowedSpqrTree *tree = nullptr;
        void bind_reader(const BorrowedSpqrTree &source)
        {
            reader_view = source.private_reader();
            tree = source.compact_backed() ? &reader_view : &source;
        }
        decltype(Shared::plan) &plan = shared->plan;
        decltype(Shared::node_states) &node_states = shared->node_states;
        decltype(Shared::group_slots) &group_slots = shared->group_slots;
        decltype(Shared::group_roots) &group_roots = shared->group_roots;
        decltype(Shared::group_slot_view) &group_slot_view = shared->group_slot_view;
        decltype(Shared::group_root_view) &group_root_view = shared->group_root_view;
        decltype(Shared::leaf_down_codes) &leaf_down_codes = shared->leaf_down_codes;
        std::array<NodeState, 4> group_scratch{};
        std::array<std::uint32_t, 4> group_nodes{};
        std::uint32_t group_size = 0u;
        static constexpr std::uint32_t packed_r_slot = bidirected_invalid_node - 1u;
        static constexpr std::uint32_t packed_r_post_done = 1u << 20u;
        static constexpr std::uint32_t packed_r_up_ready = 1u << 21u;
        static constexpr std::uint32_t packed_r_outgoing_ready = 1u << 22u;

        bool packed_r_leaf(std::uint32_t node) const
        {
            return shared->packed_r_leaves != 0u && group_slot_view.at(node) == packed_r_slot;
        }

        // Keep inline, because this runs on every branch state access
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((always_inline))
#endif
        NodeState &
        node_state(std::uint32_t node)
        {
            if (group_slot_view.empty())
                return node_states.at(node);
            const auto slot = group_slot_view.at(node);
            if (slot == packed_r_slot)
                throw std::logic_error("packed R/S3 leaf requested a full node state");
            if (slot != bidirected_invalid_node)
                return node_states.at(slot);
            for (std::uint32_t i = 0u; i < group_size; ++i)
                if (group_nodes[i] == node)
                    return group_scratch[i];
            throw std::logic_error("UB microtree leaf accessed outside its group");
        }
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((always_inline))
#endif
        const NodeState &
        node_state(std::uint32_t node) const
        {
            return const_cast<Impl *>(this)->node_state(node);
        }

        void prepare_node_storage()
        {
            const auto n = plan->tree_node_count();
            group_slots.clear();
            group_roots.clear();
            leaf_down_codes.clear();
            group_slot_view = {};
            group_root_view = {};
            shared->persisted_groups = false;
            shared->packed_r_leaves = 0u;
            group_size = 0u;
            shared->grouped_leaves = 0u;
            const bool requested = std::exchange(shared->group_requested, false);
            if (!requested)
            {
                node_states.clear();
                node_states.resize(n);
                return;
            }
            const bool profile = false;
            const auto begin = profile ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
            if (!tree->microtree_slots().empty())
            {
                group_slot_view = tree->microtree_slots();
                group_root_view = tree->microtree_roots();
                const auto slots = tree->microtree_preorder().size();
                if (group_slot_view.size() != n || group_root_view.size() != n || slots == 0u ||
                    slots >= n || tree->microtree_postorder().size() != slots)
                    throw std::runtime_error("invalid persisted UB microtree schedule");
                node_states.clear();
                node_states.resize(slots);
                leaf_down_codes.assign(n, 0u);
                shared->persisted_groups = true;
                shared->grouped_leaves = n - slots;
                if (profile)
                {
                    const auto seconds =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
                            .count();
                    std::cerr << "[ub-microtrees] source=persisted leaves="
                              << shared->grouped_leaves << " global_states=" << slots
                              << " prepare_seconds=" << seconds << '\n';
                }
                return;
            }
            group_slots.assign(n, 0u);
            group_roots.assign(n, 0u);
            leaf_down_codes.assign(n, 0u);
            std::uint64_t groups = 0u;
            for (std::uint32_t node = 0u; node < n; ++node)
            {
                if (tree->node_type(node) != k_spqr_p_node)
                    continue;
                const auto children = plan->children(node);
                if (children.empty() || children.size() > group_scratch.size())
                    continue;
                bool eligible = true;
                // Keep the leaf math in the parallel step, not in this serial setup
                bool summarized = shared->prepare_native_group_summaries &&
                                  tree->compact_backed() && direct_sp_acyclic;
                std::array<std::uint32_t, 4> codes{};
                unsigned child_position = 0u;
                for (auto child : children)
                {
                    if (tree->node_type(child) != k_spqr_s_node || !plan->children(child).empty())
                    {
                        eligible = false;
                        break;
                    }
                    std::array<std::uint32_t, 7> recipe;
                    if (tree->leaf_triangle(child, recipe))
                    {
                        if (summarized)
                        {
                            if (recipe[5] != node || tree->transient_parent_edge(child) != 2u ||
                                tree->transient_parent_twin_edge(child) != recipe[6])
                                throw std::logic_error("prepared S3 parent binding");
                            codes[child_position] =
                                pack_leaf_down(compute_leaf_series(recipe.data()));
                        }
                    }
                    else
                    {
                        const auto skeleton = tree->skeleton(child);
                        if (skeleton.node_count() != 3u || skeleton.edge_count() != 3u)
                        {
                            eligible = false;
                            break;
                        }
                        summarized = false;
                    }
                    ++child_position;
                }
                if (!eligible)
                    continue;
                group_roots[node] = summarized ? 3u : 1u;
                ++groups;
                for (auto child : children)
                    group_slots[child] = bidirected_invalid_node;
                if (summarized)
                {
                    child_position = 0u;
                    for (auto child : children)
                        leaf_down_codes[child] = codes[child_position++];
                }
                shared->grouped_leaves += children.size();
            }
            if (shared->pack_r_requested)
            {
                for (std::uint32_t leaf = 0u; leaf < n; ++leaf)
                {
                    if (tree->node_type(leaf) != k_spqr_s_node || !plan->children(leaf).empty() ||
                        leaf == plan->root())
                        continue;
                    const auto parent = plan->parent(leaf);
                    if (tree->node_type(parent) != k_spqr_r_node)
                        continue;
                    std::array<std::uint32_t, 7> recipe;
                    if (!tree->leaf_triangle(leaf, recipe))
                        continue;
                    if (recipe[5] != parent || tree->transient_parent_edge(leaf) != 2u ||
                        recipe[6] != tree->transient_parent_twin_edge(leaf))
                        throw std::logic_error("packed R/S3 parent binding");
                    group_slots[leaf] = packed_r_slot;
                    leaf_down_codes[leaf] = pack_leaf_down(compute_leaf_series(recipe.data()));
                    ++shared->packed_r_leaves;
                }
            }
            if (groups == 0u && shared->packed_r_leaves == 0u)
            {
                group_slots.clear();
                group_roots.clear();
                leaf_down_codes.clear();
                node_states.clear();
                node_states.resize(n);
                return;
            }
            std::uint32_t slots = 0u;
            for (auto &slot : group_slots)
                if (slot != bidirected_invalid_node && slot != packed_r_slot)
                    slot = slots++;
            node_states.clear();
            node_states.resize(slots);
            group_slot_view = {group_slots.data(), static_cast<std::uint32_t>(group_slots.size())};
            group_root_view = {group_roots.data(), static_cast<std::uint32_t>(group_roots.size())};
            if (profile)
            {
                const auto seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                std::cerr << "[ub-microtrees] groups=" << groups
                          << " leaves=" << shared->grouped_leaves << " global_states=" << slots
                          << " prepare_seconds=" << seconds << '\n';
            }
        }

        static std::uint32_t pack_leaf_down(const ExpansionState &state)
        {
            if (state.poles[0] == bidirected_invalid_node ||
                state.poles[1] == bidirected_invalid_node || state.poles[0] == state.poles[1])
                throw std::logic_error("S3 leaf down poles are invalid");
            std::uint32_t bits = 0u;
            for (std::uint32_t pole = 0u; pole < 2u; ++pole)
                for (std::uint32_t sign = 0u; sign < 2u; ++sign)
                {
                    const auto degree = state.pole_degree[pole][sign];
                    if (degree > 1u)
                        throw std::logic_error("S3 leaf pole degree exceeds one");
                    bits |= static_cast<std::uint32_t>(degree) << (2u * pole + sign);
                }
            if (state.reachability_mask > 15u || state.boundary_p_direct_mask > 15u)
                throw std::logic_error("S3 leaf mask overflow");
            bits |= std::uint32_t(state.reachability_mask) << 4u;
            bits |= std::uint32_t(state.acyclic) << 8u;
            bits |= std::uint32_t(state.no_inner_extremity) << 10u;
            bits |= std::uint32_t(state.has_internal_vertex) << 11u;
            bits |= std::uint32_t(state.leakage) << 12u;
            bits |= std::uint32_t(state.global_source_sink) << 13u;
            bits |= std::uint32_t(state.initialized) << 14u;
            bits |= std::uint32_t(state.boundary_p_direct_mask) << 15u;
            // Pole order bit. Gives the child pole order without decoding the leaf again
            bits |= std::uint32_t(state.poles[0] > state.poles[1]) << 19u;
            return bits;
        }

        ExpansionState unpack_leaf_down(std::uint32_t node,
                                        const std::array<std::uint32_t, 2> &ordered_poles) const
        {
            const auto bits = leaf_down_codes.at(node);
            ExpansionState state;
            state.poles = ordered_poles;
            if ((bits >> 19u) & 1u)
                std::swap(state.poles[0], state.poles[1]);
            for (std::uint32_t pole = 0u; pole < 2u; ++pole)
                for (std::uint32_t sign = 0u; sign < 2u; ++sign)
                    state.pole_degree[pole][sign] = (bits >> (2u * pole + sign)) & 1u;
            state.reachability_mask = (bits >> 4u) & 15u;
            state.acyclic = static_cast<AcyclicValue>((bits >> 8u) & 3u);
            state.no_inner_extremity = (bits >> 10u) & 1u;
            state.has_internal_vertex = (bits >> 11u) & 1u;
            state.leakage = (bits >> 12u) & 1u;
            state.global_source_sink = (bits >> 13u) & 1u;
            state.initialized = (bits >> 14u) & 1u;
            state.boundary_p_direct_mask = (bits >> 15u) & 15u;
            if (!state.initialized)
                throw std::logic_error("S3 leaf down state unavailable");
            return state;
        }

        bool grouped_leaf(std::uint32_t node) const
        {
            return !group_slot_view.empty() && group_slot_view.at(node) == bidirected_invalid_node;
        }
        bool group_root(std::uint32_t node) const
        {
            return !group_root_view.empty() && group_root_view.at(node) != 0u;
        }
        bool group_summarized(std::uint32_t node) const
        {
            return !shared->persisted_groups && !group_root_view.empty() &&
                   (group_root_view.at(node) & 2u) != 0u;
        }

        bool can_use_small_p(std::uint32_t node) const
        {
            const auto &state = node_state(node);
            if (!state.small_p_ready)
                return false;
            // Overflow check for artificial big states, because real group counts are at most six
            for (const auto &pole : state.up.pole_degree)
                for (auto degree : pole)
                    if (degree > std::numeric_limits<std::uint64_t>::max() / 8u)
                        return false;
            return true;
        }

        void activate_group(std::uint32_t node, bool reload_down)
        {
            group_size = 0u;
            if (!group_root(node))
                return;
            if (reload_down && can_use_small_p(node))
                return;
            reload_down = reload_down || group_summarized(node);
            std::array<std::uint32_t, 2> ordered_poles{};
            if (reload_down)
            {
                ordered_poles = tree->parallel_poles(node);
                if (ordered_poles[1] < ordered_poles[0])
                    std::swap(ordered_poles[0], ordered_poles[1]);
            }
            for (auto child : plan->children(node))
            {
                if (group_size == group_scratch.size() || !grouped_leaf(child))
                    throw std::logic_error("invalid P/S3 structural group");
                group_nodes[group_size] = child;
                auto &state = group_scratch[group_size++];
                state = NodeState{};
                if (reload_down)
                {
                    state.down = unpack_leaf_down(child, ordered_poles);
                    state.postorder_done = true;
                }
            }
        }
        decltype(Shared::topology_nodes) &topology_nodes = shared->topology_nodes;
        decltype(Shared::raw_nodes) &raw_nodes = shared->raw_nodes;
        decltype(Shared::node_flags) &node_flags = shared->node_flags;
        decltype(Shared::confined_masks) &confined_masks = shared->confined_masks;
        decltype(Shared::block_edges) &block_edges = shared->block_edges;
        decltype(Shared::block_degree) &block_degree = shared->block_degree;
        decltype(Shared::mapped_block_degrees) &mapped_block_degrees = shared->mapped_block_degrees;
        decltype(Shared::virtual_edge_to_parent) &virtual_edge_to_parent =
            shared->virtual_edge_to_parent;
        Shared &cut_backing = shared->cut_cache_owner ? *shared->cut_cache_owner : *shared;
        decltype(Shared::cache_cuts_data) &cache_cuts_data = cut_backing.cache_cuts_data;
        decltype(Shared::cache_cuts_size) &cache_cuts_size = cut_backing.cache_cuts_size;
        decltype(Shared::cache_incidences_data) &cache_incidences_data =
            cut_backing.cache_incidences_data;
        decltype(Shared::cache_incidences_size) &cache_incidences_size =
            cut_backing.cache_incidences_size;
        decltype(Shared::cache_blocks_data) &cache_blocks_data = cut_backing.cache_blocks_data;
        decltype(Shared::cache_blocks_size) &cache_blocks_size = cut_backing.cache_blocks_size;
        decltype(Shared::cache_block_nodes_data) &cache_block_nodes_data =
            cut_backing.cache_block_nodes_data;
        decltype(Shared::cache_block_nodes_size) &cache_block_nodes_size =
            cut_backing.cache_block_nodes_size;
        decltype(Shared::cache_degree_codes_data) &cache_degree_codes_data =
            cut_backing.cache_degree_codes_data;
        decltype(Shared::cache_degree_codes_size) &cache_degree_codes_size =
            cut_backing.cache_degree_codes_size;
        decltype(Shared::cut_by_node) &cut_by_node = cut_backing.cut_by_node;
        decltype(Shared::cut_side_block_counts) &cut_side_block_counts =
            cut_backing.cut_side_block_counts;
        decltype(Shared::cut_global_side_degree) &cut_global_side_degree =
            cut_backing.cut_global_side_degree;
        decltype(Shared::global_side_degree_overrides) &global_side_degree_overrides =
            cut_backing.global_side_degree_overrides;
        decltype(Shared::global_degree_override_bits) &global_degree_override_bits =
            cut_backing.global_degree_override_bits;
        static constexpr std::uint32_t global_degree_override_flag = 1u << 31u;
        static_assert((global_degree_override_flag & topov::allowed_node_flags) == 0u);
        decltype(Shared::global_side_degree_overrides_ready) &global_side_degree_overrides_ready =
            cut_backing.global_side_degree_overrides_ready;
        decltype(Shared::four_port_predict) &four_port_predict = shared->four_port_predict;
        const bool direct_sp_acyclic = std::getenv("BF_DISABLE_DIRECT_SP_UB_ACYCLIC") == nullptr;
        const bool p_signature_bins_enabled = std::getenv("BF_DISABLE_P_SIGNATURE_BINS") == nullptr;
        const bool experimental_j1_pipeline = std::getenv("BF_EXPERIMENTAL_J1_PIPELINE") != nullptr;
        const bool compact_outgoing = std::getenv("BF_DISABLE_UB_OUTGOING_STORAGE") == nullptr;

        const bool narrow_local_degrees =
            std::getenv("BF_DISABLE_UB_NARROW_LOCAL_DEGREES") == nullptr;
        LocalSideDegrees local_degree;
        LocalSideDegrees fallback_degree;
        void reserve_large_effective_edges(std::uint64_t edges)
        {
            if (edges >= 4096u && edges > effective_edges.capacity() &&
                std::getenv("BF_DISABLE_UB_EXACT_EFFECTIVE_EDGES") == nullptr)
                effective_edges.reserve(static_cast<std::size_t>(edges));
        }
        // Call once per block, after its side degrees are known
        void choose_local_degree_width(std::uint64_t edge_count,
                                       std::uint64_t max_side_degree) noexcept
        {
            const bool narrow = narrow_local_degrees &&
                                (edge_count <= std::numeric_limits<std::uint32_t>::max() / 2u ||
                                 max_side_degree <= std::numeric_limits<std::uint32_t>::max());
            local_degree.use_narrow(narrow);
            fallback_degree.use_narrow(narrow);
        }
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
            group_slot_view = {};
            group_root_view = {};
            shared->packed_r_leaves = 0u;
            shared->pack_r_requested = false;
            block = {};
            tree = nullptr;
            shared->tree = nullptr;
            reader_view = {};
            plan = nullptr;
            node_states.clear();
            group_slots.clear();
            group_roots.clear();
            leaf_down_codes.clear();
            topology_nodes.clear();
            raw_nodes.clear();
            node_flags.clear();
            confined_masks.clear();
            block_edges.clear();
            block_degree.clear();
            mapped_block_degrees = {};
            virtual_edge_to_parent.clear();
            if (!shared->cut_cache_frozen)
            {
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
                cut_global_side_degree.clear();
                global_side_degree_overrides.clear();
                global_degree_override_bits.clear();
                global_side_degree_overrides_ready = false;
            }
            four_port_predict = false;
            local_degree.clear();
            fallback_degree.clear();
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

        // Whole graph side degree, and it counts every link end, same as block degrees.
        // With unique_destinations, each distinct target counts once (small directed check only)
        std::array<std::uint64_t, 2>
        exact_global_side_degree(const topov::MappedTopologyView &view, std::uint32_t node,
                                 bool unique_destinations = false) const
        {
            const auto offsets = view.csr_offsets();
            const auto arcs = view.csr_arcs();
            const auto edges = view.edges();
            const auto begin = offsets.at(node);
            const auto end = offsets.at(std::uint64_t(node) + 1u);
            const auto visit = [&](const auto &append)
            {
                for (auto at = begin; at != end; ++at)
                {
                    const auto &arc = arcs.at(at);
                    const auto &edge = edges.at(arc.edge);
                    const bool from_source =
                        edge.source == node && (edge.source != edge.target ||
                                                arc.flags == topov::arc_self_loop_first_flag);
                    const auto side = from_source ? ultrabubble_source_sign(edge.orientation)
                                                  : ultrabubble_target_sign(edge.orientation);
                    const auto arrival = from_source ? ultrabubble_target_sign(edge.orientation)
                                                     : ultrabubble_source_sign(edge.orientation);
                    append(side, 2u * std::uint64_t(arc.neighbor) + (arrival ^ 1u));
                }
            };
            std::array<std::uint64_t, 2> result{};
            if (end >= begin && end - begin <= 16u)
            {
                std::array<std::array<std::uint64_t, 16>, 2> destinations;
                std::array<std::size_t, 2> sizes{};
                visit([&](unsigned side, std::uint64_t destination)
                      { destinations[side][sizes[side]++] = destination; });
                for (unsigned side = 0; side != 2u; ++side)
                {
                    auto first = destinations[side].begin();
                    auto last = first + sizes[side];
                    std::sort(first, last);
                    result[side] =
                        unique_destinations
                            ? static_cast<std::uint64_t>(std::unique(first, last) - first)
                            : static_cast<std::uint64_t>(sizes[side]);
                }
                return result;
            }
            std::vector<std::uint64_t> destinations[2];
            visit([&](unsigned side, std::uint64_t destination)
                  { destinations[side].push_back(destination); });
            for (unsigned side = 0; side != 2u; ++side)
            {
                auto &values = destinations[side];
                std::sort(values.begin(), values.end());
                result[side] = unique_destinations
                                   ? static_cast<std::uint64_t>(
                                         std::unique(values.begin(), values.end()) - values.begin())
                                   : static_cast<std::uint64_t>(values.size());
            }
            return result;
        }

        void prepare_cut_cache(const topov::MappedTopologyView &view)
        {
            const auto cuts = view.cuts();
            if (cache_matches(view) && global_side_degree_overrides_ready &&
                (!four_port_predict || cut_global_side_degree.size() == cuts.size))
            {
                return;
            }
            if (shared->cut_cache_frozen)
                throw std::logic_error("shared ultrabubble cache used outside its mapped shard");

            const auto incidences = view.cut_incidences();
            const auto blocks = view.blocks();
            const auto block_nodes_column = view.block_nodes();
            const auto degree_codes = view.block_node_degree_codes();
            const auto csr_offsets = view.csr_offsets();
            const auto csr_arcs = view.csr_arcs();
            const auto edges = view.edges();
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
            global_side_degree_overrides.clear();
            const auto global_nodes = view.nodes().size;
            const auto override_words = global_nodes / 64u + (global_nodes % 64u != 0u);
            if (override_words > std::numeric_limits<std::size_t>::max())
                throw std::length_error("global degree membership exceeds addressable storage");
            global_degree_override_bits.assign(static_cast<std::size_t>(override_words), 0u);
            global_side_degree_overrides_ready = false;
            if (four_port_predict)
            {
                if (csr_offsets.size != view.nodes().size + 1u)
                {
                    throw std::runtime_error("four-port predictor requires complete TOPOLOGY CSR");
                }
                cut_global_side_degree.assign(static_cast<std::size_t>(cuts.size), {0u, 0u});
            }
            else
            {
                cut_global_side_degree.clear();
            }
            for (std::uint64_t cut_index = 0; cut_index < cuts.size; ++cut_index)
            {
                const topov::TopologyCutRecord &cut = cuts.at(cut_index);
                if (!cut_by_node.emplace(cut.node, cut_index).second)
                {
                    throw std::runtime_error("TOPOLOGY repeats a cut node");
                }
                if (four_port_predict)
                {
                    if (static_cast<std::uint64_t>(cut.node) + 1u >= csr_offsets.size)
                    {
                        throw std::runtime_error(
                            "four-port predictor cut node is outside TOPOLOGY CSR");
                    }
                    auto &global = cut_global_side_degree[static_cast<std::size_t>(cut_index)];
                    const std::uint64_t begin = csr_offsets.at(cut.node);
                    const std::uint64_t end =
                        csr_offsets.at(static_cast<std::uint64_t>(cut.node) + 1u);
                    for (std::uint64_t at = begin; at != end; ++at)
                    {
                        const auto &arc = csr_arcs.at(at);
                        if (arc.edge >= edges.size)
                        {
                            throw std::runtime_error(
                                "four-port predictor CSR edge is outside TOPOLOGY");
                        }
                        const auto &edge = edges.at(arc.edge);
                        std::uint8_t sign = 0u;
                        if (edge.source == edge.target)
                        {
                            if (edge.source != cut.node)
                            {
                                throw std::runtime_error(
                                    "four-port predictor self-loop incidence changed");
                            }
                            if (arc.flags == topov::arc_self_loop_first_flag)
                            {
                                sign = ultrabubble_source_sign(edge.orientation);
                            }
                            else if (arc.flags == topov::arc_self_loop_second_flag)
                            {
                                sign = ultrabubble_target_sign(edge.orientation);
                            }
                            else
                            {
                                throw std::runtime_error(
                                    "four-port predictor self-loop flag changed");
                            }
                        }
                        else if (edge.source == cut.node)
                        {
                            sign = ultrabubble_source_sign(edge.orientation);
                        }
                        else if (edge.target == cut.node)
                        {
                            sign = ultrabubble_target_sign(edge.orientation);
                        }
                        else
                        {
                            throw std::runtime_error("four-port predictor CSR incidence changed");
                        }
                        ultrabubble_checked_add(global[sign], 1u,
                                                "four-port predictor global side degree");
                    }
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

            {
                // Closure depends on the whole graph. Self loop blocks may miss the cut list.
                // Always needed, even with the directed and four port checks off
                if (csr_offsets.size != view.nodes().size + 1u)
                    throw std::runtime_error("ultrabubble closure requires TOPOLOGY CSR");
                global_side_degree_overrides.reserve(reserve_count);
                for (std::uint64_t i = 0; i != cuts.size; ++i)
                {
                    const auto node = cuts.at(i).node;
                    global_side_degree_overrides.emplace(node,
                                                         exact_global_side_degree(view, node));
                }
                if ((view.header().flags & topov::has_self_loop_incidences_flag) != 0u)
                {
                    for (std::uint64_t i = 0; i != edges.size; ++i)
                    {
                        const auto &edge = edges.at(i);
                        if (edge.source == edge.target &&
                            global_side_degree_overrides.find(edge.source) ==
                                global_side_degree_overrides.end())
                        {
                            global_side_degree_overrides.emplace(
                                edge.source, exact_global_side_degree(view, edge.source));
                        }
                    }
                }
                for (const auto &entry : global_side_degree_overrides)
                {
                    if (entry.first >= view.nodes().size)
                        throw std::logic_error("global degree override vertex is out of range");
                    global_degree_override_bits[entry.first / 64u] |= std::uint64_t{1}
                                                                      << (entry.first % 64u);
                }
                global_side_degree_overrides_ready = true;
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
                     const SpqrTraversalPlan &bound_plan, bool want_four_port_directed_details)
        {
            require_spqr_traversal_plan_binding(bound_tree, bound_plan);
            four_port_predict = want_four_port_directed_details;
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
            shared->tree = &bound_tree;
            bind_reader(bound_tree);
            plan = &bound_plan;
            if (bound_tree.has_transient_parent_edges())
            {
                virtual_edge_to_parent.clear();
            }
            else
            {
                virtual_edge_to_parent.assign(bound_plan.tree_node_count(),
                                              bidirected_invalid_node);
            }

            const std::size_t node_count = static_cast<std::size_t>(local_node_count);
            topology_nodes.bind(view, block_record);
            raw_nodes.bind(view, block_record);
            node_flags.resize(node_count);
            confined_masks.assign(node_count, 0u);
            mapped_block_degrees = view.exact_block_degrees();
            if (mapped_block_degrees.empty())
                block_degree.assign_zero(
                    node_count, std::getenv("BF_DISABLE_UB_NARROW_BLOCK_DEGREES") == nullptr);
            else
                block_degree.release();
            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint32_t topology_node =
                    block_nodes_column.at(block_record.node_begin + local);
                if (topology_node >= view_nodes.size)
                {
                    throw std::runtime_error("ultrabubble block node is outside TOPOLOGY nodes");
                }
                (void)view.global_node(topology_node); // only for its check
                node_flags[local] = view_nodes.at(topology_node).flags;
                if ((global_degree_override_bits.at(topology_node / 64u) >> (topology_node % 64u)) &
                    1u)
                    node_flags[local] |= global_degree_override_flag;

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

            block_edges.bind(view, block_record);
            if (mapped_block_degrees.empty())
                for (std::uint32_t edge = 0; edge < static_cast<std::uint32_t>(local_edge_count);
                     ++edge)
                {
                    const std::uint64_t column = block_record.input_edge_begin + edge;
                    const topov::TopologyEndpointRecord &endpoints = input_endpoints.at(column);
                    const std::uint8_t orientation = input_orientations.at(column);
                    if (endpoints.source >= local_node_count ||
                        endpoints.target >= local_node_count || orientation > 3u)
                    {
                        throw std::runtime_error(
                            "ultrabubble input edge has invalid endpoints/signs");
                    }
                    BidirectedEdge item{endpoints.source, endpoints.target,
                                        ultrabubble_source_sign(orientation),
                                        ultrabubble_target_sign(orientation), edge};
                    block_degree.increment(item.first, item.first_sign, "block source");
                    block_degree.increment(item.second, item.second_sign, "block target");
                }

            std::uint64_t max_side_degree = 0u;
            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint8_t code = degree_codes.at(block_record.node_begin + local);
                if (topov::decode_block_node_degree_plus(code) !=
                        saturated_degree(block_degree_at(local)[0]) ||
                    topov::decode_block_node_degree_minus(code) !=
                        saturated_degree(block_degree_at(local)[1]))
                {
                    throw std::runtime_error("ultrabubble degree codes disagree with input signs");
                }
                // A loop elsewhere can hide a tip in this block, so mark tips from block degrees
                if (block_degree_at(local)[0] == 0u || block_degree_at(local)[1] == 0u)
                {
                    node_flags[local] |= topov::node_tip_flag;
                }
                max_side_degree = std::max(
                    {max_side_degree, block_degree_at(local)[0], block_degree_at(local)[1]});
            }
            choose_local_degree_width(local_edge_count, max_side_degree);

            prepare_node_storage();

            // With stored parents, check the root here. The down pass checks the rest
            const bool indexed_parents = bound_tree.has_transient_parent_edges();
            for (std::uint32_t visit = 0;
                 visit < (indexed_parents ? 1u : bound_tree.tree_node_count()); ++visit)
            {
                const auto node = indexed_parents ? bound_plan.root() : visit;
                if (bound_tree.node_type(node) > k_spqr_r_node)
                {
                    throw std::runtime_error("ultrabubble tree has an unknown SPQR node type");
                }
                const bool has_parent = node != bound_plan.root();
                const std::uint32_t parent =
                    has_parent ? bound_plan.parent(node) : bidirected_invalid_node;
                const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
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
                        if (has_parent && twin.tree_node == parent)
                        {
                            if (bound_tree.has_transient_parent_edges())
                            {
                                if (bound_tree.transient_parent_edge(node) != edge ||
                                    bound_tree.transient_parent_twin_edge(node) != twin.edge_index)
                                {
                                    throw std::runtime_error(
                                        "persisted UB parent edge disagrees with skeleton");
                                }
                            }
                            else if (virtual_edge_to_parent.at(node) != bidirected_invalid_node)
                            {
                                throw std::runtime_error(
                                    "SPQR tree repeats its parent virtual edge");
                            }
                            else
                            {
                                virtual_edge_to_parent.at(node) = edge;
                            }
                        }
                    }
                    else if (skeleton.real_edge(edge) >= local_edge_count)
                    {
                        throw std::runtime_error("ultrabubble real edge id is outside block");
                    }
                }
            }
            if (!indexed_parents)
            {
                for (std::uint32_t node = 0; node < bound_tree.tree_node_count(); ++node)
                {
                    if (node != bound_plan.root())
                        (void)parent_edge(node);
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
                              const topov::TopologyBlockRecord &block_record,
                              bool want_four_port_directed_details)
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

            four_port_predict = want_four_port_directed_details;
            prepare_cut_cache(view);
            topology = &view;
            block = block_record;
            tree = nullptr;
            shared->tree = nullptr;
            reader_view = {};
            plan = nullptr;
            node_states.clear();

            const std::size_t node_count = static_cast<std::size_t>(local_node_count);
            topology_nodes.bind(view, block_record);
            raw_nodes.bind(view, block_record);
            node_flags.resize(node_count);
            confined_masks.assign(node_count, 0u);
            mapped_block_degrees = view.exact_block_degrees();
            if (mapped_block_degrees.empty())
                block_degree.assign_zero(
                    node_count, std::getenv("BF_DISABLE_UB_NARROW_BLOCK_DEGREES") == nullptr);
            else
                block_degree.release();
            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint32_t topology_node =
                    block_nodes_column.at(block_record.node_begin + local);
                if (topology_node >= view_nodes.size)
                {
                    throw std::runtime_error("non-tree block node is outside TOPOLOGY nodes");
                }
                (void)view.global_node(topology_node); // only for its check
                node_flags[local] = view_nodes.at(topology_node).flags;
                if ((global_degree_override_bits.at(topology_node / 64u) >> (topology_node % 64u)) &
                    1u)
                    node_flags[local] |= global_degree_override_flag;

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

            block_edges.bind(view, block_record);
            if (mapped_block_degrees.empty())
                for (std::uint32_t edge = 0; edge < static_cast<std::uint32_t>(local_edge_count);
                     ++edge)
                {
                    const std::uint64_t column = block_record.input_edge_begin + edge;
                    const topov::TopologyEndpointRecord &endpoints = input_endpoints.at(column);
                    const std::uint8_t orientation = input_orientations.at(column);
                    if (endpoints.source >= local_node_count ||
                        endpoints.target >= local_node_count || orientation > 3u)
                    {
                        throw std::runtime_error("non-tree input edge has invalid endpoints/signs");
                    }
                    const BidirectedEdge item{endpoints.source, endpoints.target,
                                              ultrabubble_source_sign(orientation),
                                              ultrabubble_target_sign(orientation), edge};
                    block_degree.increment(item.first, item.first_sign, "non-tree block source");
                    block_degree.increment(item.second, item.second_sign, "non-tree block target");
                }

            std::uint64_t max_side_degree = 0u;
            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint8_t code = degree_codes.at(block_record.node_begin + local);
                if (topov::decode_block_node_degree_plus(code) !=
                        saturated_degree(block_degree_at(local)[0]) ||
                    topov::decode_block_node_degree_minus(code) !=
                        saturated_degree(block_degree_at(local)[1]))
                {
                    throw std::runtime_error("non-tree degree codes disagree with input signs");
                }
                if (block_degree_at(local)[0] == 0u || block_degree_at(local)[1] == 0u)
                {
                    node_flags[local] |= topov::node_tip_flag;
                }
                max_side_degree = std::max(
                    {max_side_degree, block_degree_at(local)[0], block_degree_at(local)[1]});
            }
            choose_local_degree_width(local_edge_count, max_side_degree);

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
                const ExpansionState &result = node_state(neighbor).down;
                if (!result.initialized)
                {
                    throw std::logic_error("ultrabubble child state is not initialized");
                }
                return result;
            }
            if (plan->parent(current) == neighbor)
            {
                const ExpansionState &result = node_state(current).up;
                if (!result.initialized)
                {
                    throw std::logic_error("ultrabubble parent-side state is not initialized");
                }
                return result;
            }
            throw std::logic_error("ultrabubble virtual twin is not a traversal neighbor");
        }

        const ExpansionState &branch_state_at(std::uint32_t current, std::uint32_t neighbor,
                                              const BorrowedSpqrSkeleton &skeleton,
                                              std::uint32_t edge, ExpansionState &storage) const
        {
            if (!packed_r_leaf(neighbor))
                return branch_state(current, neighbor);
            if (plan->parent(neighbor) != current)
                throw std::logic_error("packed R/S3 branch has a different owner");
            const auto row = skeleton.edge(edge);
            std::array<std::uint32_t, 2> poles{skeleton.original(row.source),
                                               skeleton.original(row.target)};
            if (poles[1] < poles[0])
                std::swap(poles[0], poles[1]);
            storage = unpack_leaf_down(neighbor, poles);
            return storage;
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

        static std::uint8_t signature_bit(std::uint8_t first_sign, std::uint8_t second_sign)
        {
            if (first_sign > 1u || second_sign > 1u)
            {
                throw std::logic_error("invalid signed direct-edge signature");
            }
            return static_cast<std::uint8_t>(1u << (2u * first_sign + second_sign));
        }

        std::uint8_t signature_bit_for_state(const ExpansionState &state,
                                             const BorrowedSpqrSkeleton &skeleton,
                                             const BidirectedEdge &edge) const
        {
            const std::uint32_t first_original = skeleton.original(edge.first);
            const std::uint32_t second_original = skeleton.original(edge.second);
            if (first_original == state.poles[0] && second_original == state.poles[1])
            {
                return signature_bit(edge.first_sign, edge.second_sign);
            }
            if (first_original == state.poles[1] && second_original == state.poles[0])
            {
                return signature_bit(edge.second_sign, edge.first_sign);
            }
            throw std::logic_error("P direct edge does not match expansion poles");
        }

        static std::uint8_t remap_direct_signature_mask(std::uint8_t mask, std::uint32_t mask_first,
                                                        std::uint32_t mask_second,
                                                        std::uint32_t out_first,
                                                        std::uint32_t out_second)
        {
            if (mask_first == out_first && mask_second == out_second)
            {
                return mask;
            }
            if (mask_first != out_second || mask_second != out_first)
            {
                throw std::logic_error(
                    "cannot remap P direct signature mask across unrelated poles");
            }
            std::uint8_t remapped = 0u;
            for (std::uint8_t first = 0; first < 2u; ++first)
            {
                for (std::uint8_t second = 0; second < 2u; ++second)
                {
                    if ((mask & signature_bit(first, second)) != 0u)
                    {
                        remapped |= signature_bit(second, first);
                    }
                }
            }
            return remapped;
        }

        bool has_direct_signature(const ExpansionState &state, std::uint32_t first,
                                  std::uint8_t first_sign, std::uint32_t second,
                                  std::uint8_t second_sign) const
        {
            if (first == state.poles[0] && second == state.poles[1])
            {
                return (state.boundary_p_direct_mask & signature_bit(first_sign, second_sign)) !=
                       0u;
            }
            if (first == state.poles[1] && second == state.poles[0])
            {
                return (state.boundary_p_direct_mask & signature_bit(second_sign, first_sign)) !=
                       0u;
            }
            return false;
        }

        static void encode_rejection_mask(std::uint32_t mask, std::uint8_t &detail0,
                                          std::uint8_t &detail1, std::uint8_t &detail2)
        {
            detail0 = static_cast<std::uint8_t>(mask & 0xffu);
            detail1 = static_cast<std::uint8_t>((mask >> 8u) & 0xffu);
            detail2 = static_cast<std::uint8_t>((mask >> 16u) & 0xffu);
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

        void add_real_degrees(const BidirectedEdge &edge, LocalSideDegrees &degrees)
        {
            degrees.add(edge.first, edge.first_sign, 1u, "real skeleton first endpoint");
            degrees.add(edge.second, edge.second_sign, 1u, "real skeleton second endpoint");
        }

        void add_branch_degrees(const BorrowedSpqrSkeleton &skeleton, std::uint32_t local_edge,
                                const ExpansionState &state, LocalSideDegrees &degrees)
        {
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(local_edge);
            const std::uint32_t first_original = skeleton.original(edge.source);
            const std::uint32_t second_original = skeleton.original(edge.target);
            for (std::uint8_t sign = 0; sign < 2u; ++sign)
            {
                degrees.add(edge.source, sign, degree_at(state, first_original, sign),
                            "virtual skeleton first endpoint");
                degrees.add(edge.target, sign, degree_at(state, second_original, sign),
                            "virtual skeleton second endpoint");
            }
        }

        std::array<std::uint64_t, 2> block_degree_at(std::uint32_t local) const
        {
            return mapped_block_degrees.empty() ? block_degree.at(local)
                                                : mapped_block_degrees.at(block.node_begin + local);
        }

        std::array<std::uint64_t, 2> reference_side_degree_at(std::uint32_t block_local) const
        {
            const auto block_value = block_degree_at(block_local);
            // Only cut and loop vertices have overrides, and the flag skips the hash lookup
            if ((node_flags.at(block_local) & global_degree_override_flag) == 0u)
                return block_value;
            const std::uint32_t topology_node = topology_nodes.at(block_local);
            const auto found = global_side_degree_overrides.find(topology_node);
            if (found == global_side_degree_overrides.end())
                throw std::logic_error("global degree membership lost its exact override");
            return found->second;
        }

        bool global_directed_arc(std::uint32_t from_local, std::uint8_t from_split_side,
                                 std::uint32_t to_local, std::uint8_t to_split_side) const
        {
            if (!four_port_predict || topology == nullptr || from_split_side > 1u ||
                to_split_side > 1u)
            {
                return false;
            }
            const std::uint32_t from = topology_nodes.at(from_local);
            const std::uint32_t to = topology_nodes.at(to_local);
            const auto offsets = topology->csr_offsets();
            const auto arcs = topology->csr_arcs();
            const auto edges = topology->edges();
            if (static_cast<std::uint64_t>(from) + 1u >= offsets.size)
            {
                throw std::logic_error("four-port predictor directed-arc CSR is incomplete");
            }
            for (std::uint64_t at = offsets.at(from);
                 at != offsets.at(static_cast<std::uint64_t>(from) + 1u); ++at)
            {
                const auto &arc = arcs.at(at);
                if (arc.edge >= edges.size)
                {
                    throw std::logic_error("four-port predictor directed-arc edge is invalid");
                }
                const auto &edge = edges.at(arc.edge);
                if (edge.source == from && edge.target == to &&
                    ultrabubble_source_sign(edge.orientation) == from_split_side &&
                    static_cast<std::uint8_t>(ultrabubble_target_sign(edge.orientation) ^ 1u) ==
                        to_split_side)
                {
                    return true;
                }
                if (edge.target == from && edge.source == to &&
                    ultrabubble_target_sign(edge.orientation) == from_split_side &&
                    static_cast<std::uint8_t>(ultrabubble_source_sign(edge.orientation) ^ 1u) ==
                        to_split_side)
                {
                    return true;
                }
            }
            return false;
        }

        std::uint32_t four_port_edge_rejection(const ExpansionState &current,
                                               const ExpansionState &back,
                                               bool additional_check) const
        {
            std::uint32_t rejection = 0u;
            if (!current.initialized || current.acyclic != AcyclicValue::true_value ||
                !one_bit(current.reachability_mask))
            {
                rejection |= probe_reject_current_cyclic;
            }
            if (current.global_source_sink)
            {
                rejection |= probe_reject_current_source_sink;
            }
            if (current.leakage)
            {
                rejection |= probe_reject_current_leakage;
            }
            if (!one_bit(current.reachability_mask))
            {
                return rejection;
            }

            const std::uint8_t index = reach_index(current.reachability_mask);
            const std::uint8_t ultrabubble_source_sign = static_cast<std::uint8_t>(index >> 1u);
            const std::uint8_t target_arrival_sign = static_cast<std::uint8_t>(index & 1u);
            const std::uint32_t source = current.poles[0];
            const std::uint32_t target = current.poles[1];

            std::uint64_t source_out = current.pole_degree[0][ultrabubble_source_sign];
            std::uint64_t source_in = current.pole_degree[0][ultrabubble_source_sign ^ 1u];
            std::uint64_t target_in = current.pole_degree[1][target_arrival_sign];
            std::uint64_t target_out = current.pole_degree[1][target_arrival_sign ^ 1u];

            const bool back_forward = has_direct_signature(back, source, ultrabubble_source_sign,
                                                           target, target_arrival_sign);
            const bool back_reverse = has_direct_signature(
                back, source, ultrabubble_source_sign ^ 1u, target, target_arrival_sign ^ 1u);
            if (back_forward)
            {
                ultrabubble_checked_add(source_out, 1u, "four-port source direct out");
                ultrabubble_checked_add(target_in, 1u, "four-port target direct in");
            }
            if (back_reverse)
            {
                ultrabubble_checked_add(source_in, 1u, "four-port source direct in");
                ultrabubble_checked_add(target_out, 1u, "four-port target direct out");
                rejection |= probe_reject_back_direct;
            }

            if (source_out == 0u)
            {
                rejection |= probe_reject_source_out_zero;
            }
            if (target_in == 0u)
            {
                rejection |= probe_reject_target_in_zero;
            }
            if (source_in != 0u)
            {
                rejection |= probe_reject_source_in_nonzero;
            }
            if (target_out != 0u)
            {
                rejection |= probe_reject_target_out_nonzero;
            }
            if (source_out != reference_side_degree_at(source)[ultrabubble_source_sign])
            {
                rejection |= probe_reject_source_global_degree;
            }
            if (target_in != reference_side_degree_at(target)[target_arrival_sign])
            {
                rejection |= probe_reject_target_global_degree;
            }
            if (additional_check && !back_forward)
            {
                rejection |= probe_reject_additional_direct;
            }
            return rejection;
        }

        bool local_leakage_at(const BorrowedSpqrSkeleton &skeleton, std::uint32_t local) const
        {
            const std::uint32_t original = skeleton.original(local);
            const auto &full = reference_side_degree_at(original);
            const auto &inside = local_degree.at(local);
            return inside[0] != full[0] || inside[1] != full[1];
        }

        bool local_global_source_sink_at(const BorrowedSpqrSkeleton &skeleton,
                                         std::uint32_t local) const
        {
            const auto &full = reference_side_degree_at(skeleton.original(local));
            // In the doubled digraph, a zero on either side gives a global source or sink
            return full[0] == 0u || full[1] == 0u;
        }

        std::uint32_t parent_edge(std::uint32_t node) const
        {
            if (node == plan->root())
                return bidirected_invalid_node;
            if (tree->has_transient_parent_edges())
            {
                const std::uint32_t edge = tree->transient_parent_edge(node);
                const auto twin = tree->skeleton(node).virtual_twin(edge);
                if (twin.tree_node != plan->parent(node) ||
                    twin.edge_index != tree->transient_parent_twin_edge(node))
                {
                    throw std::runtime_error("persisted UB parent edge disagrees with tree");
                }
                return edge;
            }
            if (node >= virtual_edge_to_parent.size())
            {
                throw std::logic_error("ultrabubble parent-edge lookup is unprepared");
            }
            const std::uint32_t found = virtual_edge_to_parent.at(node);
            if (found == bidirected_invalid_node)
            {
                throw std::runtime_error("SPQR tree parent has no virtual edge");
            }
            return found;
        }

        ExpansionState compute_leaf_series(const std::uint32_t *series)
        {
            if (!series)
                throw std::logic_error("series summary requires a native recipe");
            const auto oriented_edge = [&](std::uint32_t e) -> BidirectedEdge
            {
                const auto input = block_edges.at(series[3u + e]);
                if (input.first == series[e] && input.second == series[e + 1u])
                    return {e, e + 1u, input.first_sign, input.second_sign, e};
                if (input.second == series[e] && input.first == series[e + 1u])
                    return {e, e + 1u, input.second_sign, input.first_sign, e};
                throw std::runtime_error("series recipe real edge disagrees with TOPOLOGY input");
            };
            const auto first = oriented_edge(0u);
            const auto second = oriented_edge(1u);
            ExpansionState result;
            result.initialized = true;
            result.poles = {series[0], series[2]};
            result.pole_degree[0][first.first_sign] = 1u;
            result.pole_degree[1][second.second_sign] = 1u;
            result.has_internal_vertex = true;
            result.no_inner_extremity = !is_extremity(series[1]);
            std::array<std::uint64_t, 2> middle_degree{};
            ++middle_degree[first.second_sign];
            ++middle_degree[second.first_sign];
            const auto full = reference_side_degree_at(series[1]);
            result.leakage = middle_degree != full;
            result.global_source_sink = full[0] == 0u || full[1] == 0u;
            if (!result.no_inner_extremity)
                return result;
            if (middle_degree[0] == 0u || middle_degree[1] == 0u)
                throw std::logic_error("series expansion has an internal tip");
            set_acyclic_reach(result);
            return result;
        }

        // Only for compact_backed() trees. Reuse the triangle S leaf codes from group setup
        // instead of rebuilding their states
        bool postorder_native_group_codes(std::uint32_t node)
        {
            if (node == plan->root() || !group_summarized(node) || !p_signature_bins_enabled)
                return false;
            const auto skeleton = tree->skeleton(node);
            const auto excluded_id = tree->has_transient_parent_edges()
                                         ? tree->transient_parent_edge(node)
                                         : parent_edge(node);
            if (skeleton.node_count() != 2u || skeleton.edge_count() > 7u ||
                excluded_id >= skeleton.edge_count() || !skeleton.is_virtual(excluded_id))
                return false;
            const auto excluded = skeleton.edge(excluded_id);
            if (excluded.source != 0u || excluded.target != 1u)
                return false;
            const auto twin = skeleton.twin(excluded_id);
            if (twin.tree_node != plan->parent(node) ||
                twin.edge_index != tree->transient_parent_twin_edge(node))
                throw std::logic_error("native coded P parent binding");
            auto &owner = node_state(node);
            if (owner.postorder_done)
                throw std::logic_error("native coded P visited twice");
            ExpansionState result;
            result.poles = {skeleton.original(0u), skeleton.original(1u)};
            if (result.poles[0] >= raw_nodes.size() || result.poles[1] >= raw_nodes.size() ||
                result.poles[0] == result.poles[1])
                throw std::logic_error("native coded P poles");
            result.initialized = result.no_inner_extremity = true;
            std::uint32_t bins = 0u, leaves = 0u, included = 0u;
            bool cyclic = false;
            constexpr unsigned left_masks[4] = {0u, 3u, 12u, 15u};
            constexpr unsigned right_masks[4] = {0u, 5u, 10u, 15u};
            const auto add = [&](unsigned left, unsigned right, bool real, bool good, bool leakage,
                                 bool source_sink)
            {
                for (unsigned sign = 0; sign < 2u; ++sign)
                {
                    result.pole_degree[0][sign] += (left >> sign) & 1u;
                    result.pole_degree[1][sign] += (right >> sign) & 1u;
                }
                bins |= (left_masks[left] ^ right_masks[right]) << 28u;
                if ((left != 1u && left != 2u) || (right != 1u && right != 2u) || !good || leakage)
                {
                    bins |= (left_masks[left] & right_masks[right]) << 28u;
                    return;
                }
                const unsigned q = 2u * unsigned(left == 2u) + unsigned(right == 2u);
                const unsigned shift = 7u * q;
                bins += 1u << (shift + (real ? 0u : 3u));
                if (source_sink)
                    bins |= 1u << (shift + 6u);
            };
            for (std::uint32_t edge_id = 0u; edge_id < skeleton.edge_count(); ++edge_id)
            {
                if (edge_id == excluded_id)
                    continue;
                const auto edge = skeleton.edge(edge_id);
                if (edge.source != 0u || edge.target != 1u)
                    throw std::logic_error("native coded P edge incidence");
                ++included;
                if (edge.real_edge != spqr_partition_index::spqr_view::invalid_id)
                {
                    const auto real = real_skeleton_edge(skeleton, edge_id);
                    result.boundary_p_direct_mask |=
                        signature_bit(real.first_sign, real.second_sign);
                    add(1u << real.first_sign, 1u << real.second_sign, true, true, false, false);
                    continue;
                }
                const auto child = edge.twin_tree_node;
                if (plan->parent(child) != node || !grouped_leaf(child))
                    throw std::logic_error("native coded P child ownership");
                const auto code = leaf_down_codes.at(child);
                if ((code & (1u << 14u)) == 0u)
                    throw std::logic_error("native coded P missing validated leaf");
                unsigned left = code & 3u, right = (code >> 2u) & 3u;
                if (((code >> 19u) & 1u) != unsigned(result.poles[0] > result.poles[1]))
                    std::swap(left, right);
                const bool no_inner = ((code >> 10u) & 1u) != 0u;
                const bool acyclic = ((code >> 8u) & 3u) == unsigned(AcyclicValue::true_value);
                const bool leakage = ((code >> 12u) & 1u) != 0u;
                const bool source_sink = ((code >> 13u) & 1u) != 0u;
                if (acyclic)
                    (void)reach_index((code >> 4u) & 15u);
                result.no_inner_extremity &= no_inner;
                result.has_internal_vertex |= ((code >> 11u) & 1u) != 0u;
                result.leakage |= leakage;
                result.global_source_sink |= source_sink;
                cyclic |= !acyclic;
                add(left, right, false, no_inner && acyclic, leakage, source_sink);
                ++leaves;
            }
            if (included == 0u || leaves != plan->children(node).size())
                throw std::logic_error("native coded P complete leaf coverage");
            if (result.no_inner_extremity)
            {
                const auto pure = [](const auto &d) { return (d[0] != 0u) != (d[1] != 0u); };
                if (cyclic || !pure(result.pole_degree[0]) || !pure(result.pole_degree[1]))
                    result.acyclic = AcyclicValue::false_value;
                else
                    set_acyclic_reach(result);
            }
            owner.down = result;
            owner.small_p_bins = bins;
            owner.small_p_ready = owner.postorder_done = true;
            return true;
        }

        ExpansionState compute_direct(std::uint32_t node, std::uint32_t excluded_edge)
        {
            std::array<std::uint32_t, 7> recipe;
            if (direct_sp_acyclic && excluded_edge == 2u && tree->leaf_triangle(node, recipe))
            {
                if (!node_state(node).postorder_done && tree->has_transient_parent_edges() &&
                    (recipe[5] != plan->parent(node) ||
                     recipe[6] != tree->transient_parent_twin_edge(node)))
                    throw std::runtime_error("native series parent edge disagrees with skeleton");
                return compute_leaf_series(recipe.data());
            }
            const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
            if (skeleton.mapping().size() != skeleton.node_count())
                throw std::runtime_error("ultrabubble skeleton mapping size disagrees");
            if (excluded_edge >= skeleton.edge_count() || !skeleton.is_virtual(excluded_edge))
            {
                throw std::invalid_argument("ultrabubble state exclusion is not virtual");
            }
            const SpqrSkeletonEdgeRecord &excluded = skeleton.edge(excluded_edge);
            const bool first_down = !node_state(node).postorder_done;
            if (first_down && tree->has_transient_parent_edges())
            {
                const auto twin = skeleton.twin(excluded_edge);
                if (twin.tree_node != plan->parent(node) ||
                    twin.edge_index != tree->transient_parent_twin_edge(node))
                    throw std::runtime_error("persisted UB parent edge disagrees with skeleton");
            }
            if (direct_sp_acyclic && excluded_edge == 2u &&
                skeleton.leaf_series_recipe() != nullptr)
            {
                return compute_leaf_series(skeleton.leaf_series_recipe());
            }
            ExpansionState result;
            result.initialized = true;
            result.poles = {skeleton.original(excluded.source), skeleton.original(excluded.target)};
            result.no_inner_extremity = true;
            result.has_internal_vertex = skeleton.node_count() > 2u;
            const bool is_p_node = tree->node_type(node) == k_spqr_p_node;
            const bool summary_only =
                direct_sp_acyclic && (is_p_node || tree->node_type(node) == k_spqr_s_node);
            bool small_p = first_down && tree->compact_backed() && group_root(node) &&
                           excluded_edge == parent_edge(node) && skeleton.edge_count() <= 7u &&
                           excluded.source == 0u && excluded.target == 1u &&
                           p_signature_bins_enabled;
            std::uint32_t small_bins = 0u;
            const auto keep_small_branch =
                [&](const auto &degree, bool real, bool good, bool leakage, bool source_sink)
            {
                if (!small_p)
                    return;
                for (const auto &pole : degree)
                    for (auto value : pole)
                        if (value > 1u)
                        {
                            small_p = false;
                            return;
                        }
                constexpr unsigned left_masks[4] = {0u, 3u, 12u, 15u};
                constexpr unsigned right_masks[4] = {0u, 5u, 10u, 15u};
                const unsigned l =
                    unsigned(degree[0][0] != 0u) | (unsigned(degree[0][1] != 0u) << 1u);
                const unsigned r =
                    unsigned(degree[1][0] != 0u) | (unsigned(degree[1][1] != 0u) << 1u);
                small_bins |= (left_masks[l] ^ right_masks[r]) << 28u;
                const bool pure = (l == 1u || l == 2u) && (r == 1u || r == 2u);
                if (!pure || !good || leakage)
                {
                    small_bins |= (left_masks[l] & right_masks[r]) << 28u;
                    return;
                }
                const unsigned q = 2u * unsigned(l == 2u) + unsigned(r == 2u);
                const unsigned shift = 7u * q;
                small_bins += 1u << (shift + (real ? 0u : 3u));
                if (source_sink)
                    small_bins |= 1u << (shift + 6u);
            };

            if (direct_sp_acyclic && tree->compact_backed() && is_p_node &&
                skeleton.node_count() == 2u && excluded.source == 0u && excluded.target == 1u)
            {
                // P has no inner vertex. Reduce branch summaries straight into four counters
                if (result.poles[0] >= raw_nodes.size() || result.poles[1] >= raw_nodes.size())
                    throw std::runtime_error("parallel macro pole outside block");
                bool cyclic = false;
                std::uint32_t included = 0u;
                for (std::uint32_t local_edge = 0; local_edge < skeleton.edge_count(); ++local_edge)
                {
                    if (local_edge == excluded_edge)
                        continue;
                    const auto edge = skeleton.edge(local_edge);
                    if (edge.source != 0u || edge.target != 1u)
                        throw std::runtime_error("parallel macro incidence is not on its poles");
                    ++included;
                    if (edge.real_edge != spqr_partition_index::spqr_view::invalid_id)
                    {
                        const auto real = real_skeleton_edge(skeleton, local_edge);
                        ultrabubble_checked_add(result.pole_degree[0][real.first_sign], 1u,
                                                "parallel real first degree");
                        ultrabubble_checked_add(result.pole_degree[1][real.second_sign], 1u,
                                                "parallel real second degree");
                        result.boundary_p_direct_mask |=
                            signature_bit(real.first_sign, real.second_sign);
                        if (small_p)
                        {
                            std::array<std::array<std::uint64_t, 2>, 2> degree{};
                            degree[0][real.first_sign] = degree[1][real.second_sign] = 1u;
                            keep_small_branch(degree, true, true, false, false);
                        }
                        continue;
                    }
                    const auto neighbor = edge.twin_tree_node;
                    if (first_down && neighbor == plan->parent(node))
                        throw std::runtime_error("SPQR tree repeats its parent virtual edge");
                    const auto &sub = branch_state(node, neighbor);
                    const std::array<std::array<std::uint64_t, 2>, 2> degree{
                        {sub.pole_degree[pole_index(sub, result.poles[0])],
                         sub.pole_degree[pole_index(sub, result.poles[1])]}};
                    for (unsigned p = 0; p < 2u; ++p)
                        for (unsigned s = 0; s < 2u; ++s)
                            ultrabubble_checked_add(result.pole_degree[p][s], degree[p][s],
                                                    "parallel virtual degree");
                    result.no_inner_extremity &= sub.no_inner_extremity;
                    result.has_internal_vertex |= sub.has_internal_vertex;
                    result.leakage |= sub.leakage;
                    result.global_source_sink |= sub.global_source_sink;
                    const bool acyclic = sub.acyclic == AcyclicValue::true_value;
                    if (acyclic)
                        (void)reach_index(sub.reachability_mask);
                    else
                        cyclic = true;
                    if (small_p)
                        keep_small_branch(degree, false, sub.no_inner_extremity && acyclic,
                                          sub.leakage, sub.global_source_sink);
                }
                if (small_p)
                {
                    auto &owner = node_state(node);
                    owner.small_p_bins = small_bins;
                    owner.small_p_ready = true;
                }
                if (!result.no_inner_extremity)
                    return result;
                if (!included)
                    throw std::logic_error("empty parallel macro expansion");
                if (cyclic ||
                    !((result.pole_degree[0][0] != 0u) != (result.pole_degree[0][1] != 0u)) ||
                    !((result.pole_degree[1][0] != 0u) != (result.pole_degree[1][1] != 0u)))
                {
                    result.acyclic = AcyclicValue::false_value;
                    return result;
                }
                set_acyclic_reach(result);
                return result;
            }

            local_degree.assign(static_cast<std::size_t>(skeleton.node_count()), {0u, 0u});
            for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
            {
                const std::uint32_t original = skeleton.original(local);
                if (original >= raw_nodes.size())
                    throw std::runtime_error("ultrabubble skeleton original is outside block");
                if (original != result.poles[0] && original != result.poles[1] &&
                    is_extremity(original))
                {
                    result.no_inner_extremity = false;
                }
            }

            effective_edges.clear();
            if (!summary_only && result.no_inner_extremity)
                reserve_large_effective_edges(skeleton.edge_count());
            bool included_cyclic = false;
            // A bad inner vertex or a cyclic branch rejects this for good, so skip the edge list
            bool retain_effective_edges = !summary_only && result.no_inner_extremity;
            std::uint32_t effective_count = 0u;
            for (std::uint32_t local_edge = 0; local_edge < skeleton.edge_count(); ++local_edge)
            {
                if (local_edge == excluded_edge)
                    continue;
                if (!skeleton.is_virtual(local_edge))
                {
                    const BidirectedEdge edge = real_skeleton_edge(skeleton, local_edge);
                    if (is_p_node)
                    {
                        result.boundary_p_direct_mask |=
                            signature_bit_for_state(result, skeleton, edge);
                    }
                    if (small_p)
                    {
                        std::array<std::array<std::uint64_t, 2>, 2> degree{};
                        const auto signature = normalized_signature(edge);
                        degree[0][signature >> 1u] = 1u;
                        degree[1][signature & 1u] = 1u;
                        keep_small_branch(degree, true, true, false, false);
                    }
                    add_real_degrees(edge, local_degree);
                    ++effective_count;
                    if (retain_effective_edges)
                        effective_edges.push_back(edge);
                    continue;
                }
                const std::uint32_t neighbor = skeleton.twin(local_edge).tree_node;
                if (first_down && neighbor == plan->parent(node))
                    throw std::runtime_error("SPQR tree repeats its parent virtual edge");
                ExpansionState packed_branch;
                const ExpansionState &sub =
                    branch_state_at(node, neighbor, skeleton, local_edge, packed_branch);
                if (small_p)
                    keep_small_branch(state_degrees_in_poles(skeleton, local_edge, sub), false,
                                      sub.no_inner_extremity &&
                                          sub.acyclic == AcyclicValue::true_value,
                                      sub.leakage, sub.global_source_sink);
                result.no_inner_extremity &= sub.no_inner_extremity;
                result.has_internal_vertex |= sub.has_internal_vertex;
                result.leakage = result.leakage || sub.leakage;
                result.global_source_sink = result.global_source_sink || sub.global_source_sink;
                add_branch_degrees(skeleton, local_edge, sub, local_degree);
                if (!result.no_inner_extremity && retain_effective_edges)
                {
                    effective_edges.clear();
                    retain_effective_edges = false;
                }
                if (sub.acyclic == AcyclicValue::true_value)
                {
                    ++effective_count;
                    if (summary_only)
                        (void)reach_index(sub.reachability_mask);
                    else
                    {
                        // still check the summary, even if the edge is not kept
                        const auto edge = summary_edge(skeleton, local_edge, sub);
                        if (retain_effective_edges)
                            effective_edges.push_back(edge);
                    }
                }
                else
                {
                    included_cyclic = true;
                    if (retain_effective_edges)
                    {
                        effective_edges.clear();
                        retain_effective_edges = false;
                    }
                }
            }

            for (std::uint32_t local = 0u; local != skeleton.node_count(); ++local)
            {
                if (local == excluded.source || local == excluded.target)
                    continue;
                if (result.leakage && result.global_source_sink)
                    break;
                const auto full = reference_side_degree_at(skeleton.original(local));
                result.leakage |= local_degree.at(local) != full;
                result.global_source_sink |= full[0] == 0u || full[1] == 0u;
            }

            if (small_p)
            {
                auto &owner = node_state(node);
                owner.small_p_bins = small_bins;
                owner.small_p_ready = true;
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

            // Without one virtual edge, S is a path and P is parallel edges, so no graph is needed.
            // R still uses the full algorithm
            const auto node_type = tree->node_type(node);
            if (direct_sp_acyclic && (node_type == k_spqr_s_node || node_type == k_spqr_p_node))
            {
                const auto single_side = [](const auto &degree)
                { return (degree[0] != 0u) != (degree[1] != 0u); };
                const bool two_pole_tips =
                    single_side(result.pole_degree[0]) && single_side(result.pole_degree[1]);
                if (node_type == k_spqr_p_node)
                {
                    if (skeleton.node_count() != 2u || effective_count == 0u)
                        throw std::logic_error("invalid parallel split expansion");
                    // Mixed signs on parallel edges make a cycle. Same signs at both poles do not
                    if (!two_pole_tips)
                    {
                        result.acyclic = AcyclicValue::false_value;
                        return result;
                    }
                }
                else
                {
                    if (std::uint64_t(effective_count) + 1u != skeleton.node_count())
                        throw std::logic_error("invalid series split expansion");
                    if (!two_pole_tips)
                        throw std::logic_error("series expansion lacks pole tips");
                    for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
                    {
                        if (local == excluded.source || local == excluded.target)
                            continue;
                        if (!local_degree[local][0] || !local_degree[local][1])
                            throw std::logic_error("series expansion has an internal tip");
                    }
                }
                set_acyclic_reach(result);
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
            if (packed_r_leaf(node))
            {
                auto &code = leaf_down_codes.at(node);
                if (code & packed_r_post_done)
                    throw std::logic_error("packed R/S3 postorder was visited twice");
                code |= packed_r_post_done;
                return;
            }
            if (tree->node_type(node) > k_spqr_r_node)
                throw std::runtime_error("ultrabubble tree has an unknown SPQR node type");
            NodeState &state = node_state(node);
            if (state.postorder_done)
            {
                throw std::logic_error("ultrabubble postorder node was visited twice");
            }
            for (const std::uint32_t child : plan->children(node))
            {
                if (packed_r_leaf(child) ? (leaf_down_codes.at(child) & packed_r_post_done) == 0u
                                         : !node_state(child).postorder_done)
                {
                    throw std::logic_error("ultrabubble postorder is not child-first");
                }
            }
            if (node != plan->root())
            {
                // Mapped skeletons repeat the full parent-edge check in compute_direct().
                // Compact leaf recipes can return before it, so keep their validating lookup.
                const auto excluded = tree->has_transient_parent_edges() && !tree->compact_backed()
                                          ? tree->transient_parent_edge(node)
                                          : parent_edge(node);
                state.down = compute_direct(node, excluded);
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

        void prepare_outgoing(std::uint32_t node, RawTopologySink *immediate_sink = nullptr,
                              SignedRawUltrabubbleSink *immediate_signed_sink = nullptr)
        {
            if (packed_r_leaf(node))
            {
                auto &code = leaf_down_codes.at(node);
                if ((code & packed_r_up_ready) == 0u)
                    throw std::logic_error("packed R/S3 parent side unavailable");
                code |= packed_r_outgoing_ready;
                return;
            }
            NodeState &node_state = this->node_state(node);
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

            // Leaves and full P or triangle S groups have no outgoing state to compute
            if (plan->children(node).empty() || group_root(node))
            {
                node_state.outgoing_ready = true;
                return;
            }

            const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
            local_degree.assign(static_cast<std::size_t>(skeleton.node_count()), {0u, 0u});
            local_extremity.assign(static_cast<std::size_t>(skeleton.node_count()), 0u);
            std::uint64_t local_bad_count = 0u;
            bool possible_tipless = true;
            for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
            {
                const auto flags = node_flags.at(skeleton.original(local));
                if (flags & (topov::node_tip_flag | topov::node_cut_flag))
                {
                    local_extremity[local] = 1u;
                    ++local_bad_count;
                }
                possible_tipless &= (flags & topov::node_tip_flag) == 0u;
            }

            branches.clear();
            effective_edges.clear();
            const bool direct_series = direct_sp_acyclic && tree->node_type(node) == k_spqr_s_node;
            const bool is_p = tree->node_type(node) == k_spqr_p_node;
            if (is_p && skeleton.node_count() != 2u)
            {
                throw std::runtime_error("SPQR P-node does not have exactly two poles");
            }
            const bool replay_children = compact_outgoing && tree->has_transient_parent_edges();
            if (replay_children && branches.capacity() >= 100000u)
                decltype(branches)().swap(branches);
            bool materialize_effective = !compact_outgoing && !direct_series;
            if (compact_outgoing && !is_p && !direct_series && local_bad_count <= 2u &&
                possible_tipless)
            {
                // Fast pre check on branch summaries only. The degrees below still decide
                const auto good = [](const ExpansionState &state)
                { return state.no_inner_extremity && state.acyclic == AcyclicValue::true_value; };
                materialize_effective = node == plan->root() || good(node_state.up);
                if (materialize_effective)
                {
                    for (const auto child : plan->children(node))
                    {
                        bool child_good;
                        if (packed_r_leaf(child))
                        {
                            const auto code = leaf_down_codes.at(child);
                            child_good = ((code >> 10u) & 1u) != 0u &&
                                         ((code >> 8u) & 3u) == unsigned(AcyclicValue::true_value);
                        }
                        else
                            child_good = good(this->node_state(child).down);
                        if (!child_good)
                        {
                            materialize_effective = false;
                            break;
                        }
                    }
                }
            }
            std::array<std::uint64_t, 4> p_signature_counts{};
            std::uint8_t p_real_direct_mask = 0u;
            // At most one row per skeleton edge, so reserve that size. Doubling costs too much on a huge R node
            if (materialize_effective)
                reserve_large_effective_edges(skeleton.edge_count());
            std::uint64_t bad_branch_count = 0u;
            std::uint64_t cyclic_branch_count = 0u;
            std::uint64_t internal_branch_count = 0u;
            std::uint64_t leakage_branch_count = 0u;
            std::uint64_t source_sink_branch_count = 0u;
            bool has_child_branch = false;
            for (std::uint32_t local_edge = 0; local_edge < skeleton.edge_count(); ++local_edge)
            {
                if (!skeleton.is_virtual(local_edge))
                {
                    const BidirectedEdge edge = real_skeleton_edge(skeleton, local_edge);
                    add_real_degrees(edge, local_degree);
                    if (materialize_effective)
                        effective_edges.push_back(edge);
                    if (is_p)
                    {
                        const auto signature = normalized_signature(edge);
                        ultrabubble_checked_add(p_signature_counts[signature], 1u,
                                                "P-node signature");
                        p_real_direct_mask |= signature_bit(signature >> 1u, signature & 1u);
                    }
                    continue;
                }
                const std::uint32_t neighbor = skeleton.twin(local_edge).tree_node;
                has_child_branch |= plan->parent(neighbor) == node;
                ExpansionState packed_branch;
                const ExpansionState &sub =
                    branch_state_at(node, neighbor, skeleton, local_edge, packed_branch);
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
                if (sub.leakage)
                    ++leakage_branch_count;
                if (sub.global_source_sink)
                    ++source_sink_branch_count;
                if (sub.acyclic == AcyclicValue::true_value)
                {
                    branch.summary = summary_edge(skeleton, local_edge, sub);
                    branch.has_summary = true;
                    if (materialize_effective)
                        effective_edges.push_back(branch.summary);
                    if (is_p)
                    {
                        ultrabubble_checked_add(
                            p_signature_counts[normalized_signature(branch.summary)], 1u,
                            "P-node signature");
                    }
                }
                if (!replay_children)
                    branches.push_back(branch);
            }

            std::uint64_t local_leakage_count = 0u;
            std::uint64_t local_source_sink_count = 0u;
            std::uint64_t local_tip_count = 0u;
            for (std::uint32_t local = 0u; local != skeleton.node_count(); ++local)
            {
                if (direct_series && (!local_degree[local][0] || !local_degree[local][1]))
                    ++local_tip_count;
                const auto full = reference_side_degree_at(skeleton.original(local));
                local_leakage_count += local_degree.at(local) != full;
                local_source_sink_count += full[0] == 0u || full[1] == 0u;
            }

            bool feedback_usable = false;
            BidirectedFeedbackEdgeResult feedback{};
            feedback_marks.assign(!compact_outgoing && !is_p && !direct_series
                                      ? static_cast<std::size_t>(skeleton.edge_count())
                                      : 0u,
                                  0u);
            if (!is_p && !direct_series && has_child_branch && bad_branch_count == 0u &&
                cyclic_branch_count == 0u && (!compact_outgoing || local_bad_count <= 2u))
            {
                bool tipless = true;
                for (std::size_t local = 0; local < local_degree.size(); ++local)
                {
                    const auto degree = local_degree[local];
                    if (degree[0] == 0u || degree[1] == 0u)
                    {
                        tipless = false;
                        break;
                    }
                }
                if (tipless)
                {
                    // The hint never rejects, so build the edge list now if the pre check skipped it
                    if (!materialize_effective)
                    {
                        effective_edges.reserve(skeleton.edge_count());
                        for (std::uint32_t edge = 0u; edge < skeleton.edge_count(); ++edge)
                        {
                            if (!skeleton.is_virtual(edge))
                                effective_edges.push_back(real_skeleton_edge(skeleton, edge));
                            else
                            {
                                ExpansionState packed_branch;
                                effective_edges.push_back(summary_edge(
                                    skeleton, edge,
                                    branch_state_at(node, skeleton.twin(edge).tree_node, skeleton,
                                                    edge, packed_branch)));
                            }
                        }
                    }
                    const BidirectedGraphView full_graph{
                        skeleton.node_count(),
                        effective_edges.empty() ? nullptr : effective_edges.data(),
                        static_cast<std::uint64_t>(effective_edges.size())};
                    if (compact_outgoing)
                        feedback_marks.assign(static_cast<std::size_t>(skeleton.edge_count()), 0u);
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

            // Every child rejects early here, so free a big edge list left from postorder
            if (compact_outgoing &&
                (local_bad_count > 2u || bad_branch_count + cyclic_branch_count >= 2u))
            {
                if (effective_edges.capacity() >= 100000u)
                    decltype(effective_edges)().swap(effective_edges);
                if (feedback_marks.capacity() >= 100000u)
                    decltype(feedback_marks)().swap(feedback_marks);
            }

            const bool emit_r_children =
                shared->packed_r_leaves != 0u && tree->node_type(node) == k_spqr_r_node;
            if (emit_r_children && immediate_sink == nullptr)
                throw std::logic_error("packed R/S3 parent has no immediate output");
            const auto publish_up = [&](const BranchMeta &excluded, const ExpansionState &output)
            {
                if (!packed_r_leaf(excluded.neighbor))
                    this->node_state(excluded.neighbor).up = output;
                else
                    leaf_down_codes.at(excluded.neighbor) |= packed_r_up_ready;
                if (!emit_r_children)
                    return;
                const auto child_type = tree->node_type(excluded.neighbor);
                if (child_type == k_spqr_r_node)
                    enumerate_r_expansion(*excluded.state, output, *immediate_sink,
                                          immediate_signed_sink, 1u, k_spqr_r_node, child_type,
                                          false);
                if (child_type != k_spqr_p_node)
                    enumerate_r_expansion(output, *excluded.state, *immediate_sink,
                                          immediate_signed_sink, 2u, k_spqr_r_node, child_type,
                                          false);
            };
            const auto prepare_child = [&](const BranchMeta &excluded)
            {
                ExpansionState output;
                const bool no_inner = local_no_inner_for_exclusion(
                    skeleton, excluded, local_bad_count, bad_branch_count);
                fill_aggregate_state(skeleton, excluded, internal_branch_count, no_inner, output);
                if (is_p)
                {
                    output.boundary_p_direct_mask = remap_direct_signature_mask(
                        p_real_direct_mask, skeleton.original(0u), skeleton.original(1u),
                        output.poles[0], output.poles[1]);
                }

                const SpqrSkeletonEdgeRecord &excluded_edge = skeleton.edge(excluded.local_edge);
                std::uint64_t included_local_leakage = local_leakage_count;
                std::uint64_t included_local_source_sink = local_source_sink_count;
                const auto remove_local = [&](std::uint32_t local)
                {
                    const auto full = reference_side_degree_at(skeleton.original(local));
                    included_local_leakage -= local_degree.at(local) != full;
                    included_local_source_sink -= full[0] == 0u || full[1] == 0u;
                };
                remove_local(excluded_edge.source);
                if (excluded_edge.target != excluded_edge.source)
                    remove_local(excluded_edge.target);
                const std::uint64_t included_branch_leakage =
                    leakage_branch_count - (excluded.state->leakage ? 1u : 0u);
                const std::uint64_t included_branch_source_sink =
                    source_sink_branch_count - (excluded.state->global_source_sink ? 1u : 0u);
                output.leakage = included_local_leakage != 0u || included_branch_leakage != 0u;
                output.global_source_sink =
                    included_local_source_sink != 0u || included_branch_source_sink != 0u;

                if (!no_inner)
                {
                    output.acyclic = AcyclicValue::null_value;
                    publish_up(excluded, output);
                    return;
                }

                const bool excluded_cyclic = excluded.state->no_inner_extremity &&
                                             excluded.state->acyclic != AcyclicValue::true_value;
                const std::uint64_t included_cyclic =
                    cyclic_branch_count - (excluded_cyclic ? 1u : 0u);
                if (included_cyclic != 0u)
                {
                    output.acyclic = AcyclicValue::false_value;
                    publish_up(excluded, output);
                    return;
                }

                if (direct_series)
                {
                    // Removing one cycle edge leaves a path. Only its two ends change, so no scan per child
                    if (skeleton.edge_count() != skeleton.node_count())
                        throw std::logic_error("invalid series complement shape");
                    const auto single_side = [](const auto &degree)
                    { return (degree[0] != 0u) != (degree[1] != 0u); };
                    if (!single_side(output.pole_degree[0]) || !single_side(output.pole_degree[1]))
                        throw std::logic_error("series expansion lacks pole tips");
                    auto inner_tips = local_tip_count;
                    for (auto local : {excluded_edge.source, excluded_edge.target})
                    {
                        if (!local_degree[local][0] || !local_degree[local][1])
                        {
                            if (!inner_tips)
                                throw std::logic_error("series complement tip count underflow");
                            --inner_tips;
                        }
                    }
                    if (inner_tips)
                        throw std::logic_error("series expansion has an internal tip");
                    set_acyclic_reach(output);
                }
                else if (is_p)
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
                    // compute_direct() uses these degrees as scratch, so restore them for the next child
                    struct RestoreDegrees
                    {
                        decltype(local_degree) &aggregate;
                        decltype(fallback_degree) &scratch;
                        RestoreDegrees(decltype(local_degree) &a, decltype(fallback_degree) &s)
                            : aggregate(a), scratch(s)
                        {
                            aggregate.swap(scratch);
                        }
                        ~RestoreDegrees() { aggregate.swap(scratch); }
                    } restore(local_degree, fallback_degree);
                    if (compact_outgoing && effective_edges.capacity() < skeleton.edge_count())
                        effective_edges.reserve(skeleton.edge_count());
                    output = compute_direct(node, excluded.local_edge);
                }
                publish_up(excluded, output);
            };
            if (replay_children)
            {
                // Child order does not matter, because no event is sent before all children are ready
                for (const auto child : plan->children(node))
                {
                    BranchMeta excluded;
                    ExpansionState packed_down;
                    excluded.local_edge = tree->transient_parent_twin_edge(child);
                    excluded.neighbor = child;
                    excluded.state =
                        &branch_state_at(node, child, skeleton, excluded.local_edge, packed_down);
                    if (is_p && excluded.state->acyclic == AcyclicValue::true_value)
                    {
                        excluded.summary =
                            summary_edge(skeleton, excluded.local_edge, *excluded.state);
                        excluded.has_summary = true;
                    }
                    prepare_child(excluded);
                }
            }
            else
            {
                for (const BranchMeta &excluded : branches)
                {
                    if (plan->parent(excluded.neighbor) == node)
                        prepare_child(excluded);
                }
            }

            node_state.r_expansions_emitted = emit_r_children;
            node_state.outgoing_ready = true;
        }

        void emit_pair(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink,
                       std::uint32_t first_local, std::uint8_t first_sign,
                       std::uint32_t second_local, std::uint8_t second_sign, bool nontrivial,
                       SignedRawUltrabubbleOrigin origin, std::uint8_t origin_detail0 = 0u,
                       std::uint8_t origin_detail1 = 0u, std::uint8_t origin_detail2 = 0u,
                       std::uint32_t known_p_owner = bidirected_invalid_node)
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
                                   nontrivial ? k_ultrabubble_mask : 0u, origin, origin_detail0,
                                   origin_detail1, origin_detail2});
            }
            const auto pair = make_raw_topology_pair(first, second, k_ultrabubble_mask,
                                                     nontrivial ? k_ultrabubble_mask : 0u);
            if (known_p_owner != bidirected_invalid_node && sink.accepts_known_p())
                sink.push_known_p_pair(known_p_owner, pair);
            else
                sink.push_pair(pair);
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
            DirectedRawSuperbubbleSink *const directed_mini_sink =
                signed_sink == nullptr ? nullptr : signed_sink->experimental_directed_mini_sink();
            if (directed_mini_sink != nullptr &&
                (!four_port_predict || topology == nullptr || !global_side_degree_overrides_ready))
            {
                throw std::logic_error(
                    "experimental directed mini channel requires four-port details and global degree overrides");
            }
            side_profiles.assign(raw_nodes.size(), {k_no_side, k_no_side});
            for (std::uint64_t edge_id = 0u; edge_id < block_edges.size(); ++edge_id)
            {
                const BidirectedEdge edge = block_edges.at(edge_id);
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
                    if (directed_mini_sink != nullptr)
                    {
                        // Never use block degrees here. Parallel edges count as one directed neighbour
                        const auto source_override =
                            global_side_degree_overrides.find(topology_nodes.at(local));
                        const auto target_override =
                            global_side_degree_overrides.find(topology_nodes.at(other));
                        const bool source_unique =
                            source_override == global_side_degree_overrides.end() ||
                            exact_global_side_degree(*topology, topology_nodes.at(local),
                                                     true)[sign] == 1u;
                        const bool target_unique =
                            target_override == global_side_degree_overrides.end() ||
                            exact_global_side_degree(*topology, topology_nodes.at(other),
                                                     true)[other_sign] == 1u;
                        if (source_unique && target_unique &&
                            topology_nodes.at(local) != topology_nodes.at(other) &&
                            raw_nodes.at(local) != raw_nodes.at(other) &&
                            !global_directed_arc(other, static_cast<std::uint8_t>(other_sign ^ 1u),
                                                 local, sign))
                        {
                            const auto first_raw = raw_nodes.at(local);
                            const auto second_raw = raw_nodes.at(other);
                            constexpr auto max_global =
                                std::numeric_limits<std::uint64_t>::max() / 2u;
                            if (first_raw > max_global || second_raw > max_global)
                            {
                                throw std::overflow_error(
                                    "experimental directed mini global endpoint width");
                            }
                            const auto orientation =
                                ::haplobubble::partition_ultrabubble_sides_to_handle_orientation(
                                    sign, other_sign);
                            DirectedRawSuperbubbleEvent event{};
                            event.source_raw_ordinal = topology_nodes.at(local);
                            event.target_raw_ordinal = topology_nodes.at(other);
                            event.source_global_raw_ordinal = first_raw;
                            event.target_global_raw_ordinal = second_raw;
                            event.source_reverse = orientation.first_reverse;
                            event.target_reverse = orientation.second_reverse;
                            event.nontrivial = false;
                            event.origin = DirectedRawSuperbubbleOrigin::mini;
                            event.kind = DirectedRawSuperbubbleKind::mini;
                            directed_mini_sink->push(event);
                            // Both directions are sent here. Readers must not add the reverse again
                            std::swap(event.source_raw_ordinal, event.target_raw_ordinal);
                            std::swap(event.source_global_raw_ordinal,
                                      event.target_global_raw_ordinal);
                            event.source_reverse = !orientation.second_reverse;
                            event.target_reverse = !orientation.first_reverse;
                            directed_mini_sink->push(event);
                        }
                    }
                    if (reference_side_degree_at(local)[sign] != block_degree_at(local)[sign] ||
                        reference_side_degree_at(other)[other_sign] !=
                            block_degree_at(other)[other_sign])
                    {
                        continue;
                    }
                    std::uint8_t detail0 = 0u;
                    std::uint8_t detail1 = 0u;
                    std::uint8_t detail2 = 0u;
                    if (four_port_predict)
                    {
                        // Trivial superbubble s->t means s has only t as out neighbor, t only s as in neighbor,
                        // and no arc t->s (Onodera et al. 2013). The first two are checked above
                        std::uint32_t rejection = 0u;
                        const std::uint8_t target_split_side =
                            static_cast<std::uint8_t>(other_sign ^ 1u);
                        if (global_directed_arc(other, target_split_side, local, sign))
                        {
                            rejection |= probe_reject_back_direct;
                        }
                        encode_rejection_mask(rejection, detail0, detail1, detail2);
                    }
                    emit_pair(sink, signed_sink, local, sign, other, other_sign, false,
                              SignedRawUltrabubbleOrigin::trivial, detail0, detail1, detail2);
                }
            }
        }

        void enumerate_whole_block(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink)
        {
            if (raw_nodes.size() <= 2u)
                return;
            const BidirectedGraphView graph{static_cast<std::uint32_t>(raw_nodes.size()), nullptr,
                                            block_edges.size(), &block_edges,
                                            BorrowedBlockEdges::read};
            const BidirectedTwoTipResult analysis =
                analyze_bidirected_two_tip_acyclic(graph, acyclic_workspace);
            if (!analysis.connected || !analysis.acyclic || analysis.tip_count != 2u ||
                !analysis.has_expected_tips)
            {
                return;
            }
            std::uint32_t directed_rejection = 0u;
            for (std::uint32_t local = 0; local < raw_nodes.size(); ++local)
            {
                if (local != analysis.first_tip && local != analysis.second_tip &&
                    is_extremity(local))
                {
                    return;
                }
                const auto &exact = reference_side_degree_at(local);
                const auto inside = block_degree_at(local);
                if (local == analysis.first_tip)
                {
                    if (inside[analysis.first_tip_sign] != exact[analysis.first_tip_sign])
                        return;
                }
                else if (local == analysis.second_tip)
                {
                    if (inside[analysis.second_tip_sign] != exact[analysis.second_tip_sign])
                        return;
                }
                else if (inside != exact)
                {
                    // An inner vertex has links outside this block, so this block alone cannot decide
                    return;
                }
                if (four_port_predict)
                {
                    const auto &global = reference_side_degree_at(local);
                    const auto degree = block_degree_at(local);
                    // Same rules as the whole block directed check, so entry may have outside in links,
                    // and exit outside out links, and inner vertices must be closed (loops count)
                    if (local == analysis.first_tip)
                    {
                        const auto sign = analysis.first_tip_sign;
                        if (degree[sign] != global[sign])
                        {
                            directed_rejection |= probe_reject_source_global_degree;
                        }
                    }
                    else if (local == analysis.second_tip)
                    {
                        const auto sign = analysis.second_tip_sign;
                        if (degree[sign] != global[sign])
                        {
                            directed_rejection |= probe_reject_target_global_degree;
                        }
                    }
                    else if (degree != global)
                    {
                        directed_rejection |= probe_reject_current_leakage;
                    }
                }
            }
            if (!side_confined(analysis.first_tip, analysis.first_tip_sign) ||
                !side_confined(analysis.second_tip, analysis.second_tip_sign))
            {
                return;
            }
            std::uint8_t detail0 = 0u, detail1 = 0u, detail2 = 0u;
            encode_rejection_mask(directed_rejection, detail0, detail1, detail2);
            emit_pair(sink, signed_sink, analysis.first_tip, analysis.first_tip_sign,
                      analysis.second_tip, analysis.second_tip_sign, true,
                      SignedRawUltrabubbleOrigin::whole_block, detail0, detail1, detail2);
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

        bool preorder_native_group_codes(std::uint32_t node, RawTopologySink &sink,
                                         SignedRawUltrabubbleSink *signed_sink)
        {
            if (!group_summarized(node) || !can_use_small_p(node))
                return false;
            auto &owner = node_state(node);
            const auto &up = owner.up;
            if (!owner.postorder_done || !up.initialized || node == plan->root())
                throw std::logic_error("native P boundary operator lacks parent context");
            const auto poles = owner.down.poles;
            const auto parent = plan->parent(node);
            const auto &d0 = up.pole_degree[pole_index(up, poles[0])];
            const auto &d1 = up.pole_degree[pole_index(up, poles[1])];
            const unsigned left = unsigned(d0[0] != 0u) | (unsigned(d0[1] != 0u) << 1u);
            const unsigned right = unsigned(d1[0] != 0u) | (unsigned(d1[1] != 0u) << 1u);
            constexpr unsigned left_masks[4] = {0u, 3u, 12u, 15u};
            constexpr unsigned right_masks[4] = {0u, 5u, 10u, 15u};
            const auto code = owner.small_p_bins;
            unsigned blocked = (code >> 28u) | (left_masks[left] ^ right_masks[right]);
            const bool parent_good = (left == 1u || left == 2u) && (right == 1u || right == 2u) &&
                                     up.no_inner_extremity &&
                                     up.acyclic == AcyclicValue::true_value && !up.leakage;
            if (!parent_good)
                blocked |= left_masks[left] & right_masks[right];
            const unsigned parent_signature =
                parent_good ? 2u * unsigned(left == 2u) + unsigned(right == 2u) : 4u;
            // Group children are all triangle S leaves. Nothing reads their outgoing state
            owner.outgoing_ready = true;
            for (unsigned q = 0u; q < 4u; ++q)
            {
                if (blocked & (1u << q))
                    continue;
                const auto bits = (code >> (7u * q)) & 127u;
                const unsigned real = bits & 7u, leaf = (bits >> 3u) & 7u;
                const bool from_parent = q == parent_signature;
                const unsigned selected = real + leaf + unsigned(from_parent);
                if (selected == 0u)
                    continue;
                // Skip a single real edge or leaf. A single parent branch follows the usual node type rule
                if (selected == 1u && (!from_parent || parent == bidirected_invalid_node ||
                                       tree->node_type(parent) == k_spqr_s_node))
                    continue;
                const auto first_sign = static_cast<std::uint8_t>(q >> 1u);
                const auto second_sign = static_cast<std::uint8_t>(q & 1u);
                std::uint64_t first_sum = real + leaf, second_sum = real + leaf;
                if (from_parent)
                {
                    ultrabubble_checked_add(first_sum, d0[first_sign], "native P first pole");
                    ultrabubble_checked_add(second_sum, d1[second_sign], "native P second pole");
                }
                if (first_sum != reference_side_degree_at(poles[0])[first_sign] ||
                    second_sum != reference_side_degree_at(poles[1])[second_sign] ||
                    !side_confined(poles[0], first_sign) || !side_confined(poles[1], second_sign))
                    continue;
                const unsigned virtual_count = leaf + unsigned(from_parent);
                const bool source_sink =
                    (bits & 64u) != 0u || (from_parent && up.global_source_sink);
                const bool nontrivial = leaf != 0u || (from_parent && up.has_internal_vertex);
                const unsigned opposite_real = (code >> (7u * (q ^ 3u))) & 7u;
                std::uint8_t detail0 = 0u, detail1 = 0u, detail2 = 0u;
                if (!four_port_predict)
                {
                    detail0 = static_cast<std::uint8_t>(real);
                    if (source_sink)
                        detail0 |= 0x80u;
                    detail1 = static_cast<std::uint8_t>(virtual_count);
                    detail2 = static_cast<std::uint8_t>(opposite_real);
                }
                else
                {
                    std::uint32_t rejection = 0u;
                    if (source_sink)
                        rejection |= probe_reject_p_branch_source_sink;
                    if (opposite_real)
                        rejection |= probe_reject_p_direct_reverse;
                    if (virtual_count == 0u)
                        rejection |= probe_reject_p_empty;
                    encode_rejection_mask(rejection, detail0, detail1, detail2);
                }
                emit_pair(sink, signed_sink, poles[0], first_sign, poles[1], second_sign,
                          nontrivial, SignedRawUltrabubbleOrigin::p_node, detail0, detail1, detail2,
                          node);
            }
            return true;
        }

        // noinline keeps this compact tree code apart from the generic parallel runner
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((noinline))
#endif
        void
        run_native_compact_passes(const SpqrSubtreeSchedule &schedule, RawTopologySink &sink,
                                  SignedRawUltrabubbleSink *signed_sink, std::uint64_t &post_visits,
                                  std::uint64_t &pre_visits, bool profile,
                                  std::chrono::steady_clock::time_point &post_end,
                                  std::chrono::steady_clock::time_point &pre_spqr_end)
        {
            if (schedule.workers() != 1u || !tree || !tree->compact_backed() ||
                shared->persisted_groups || group_slot_view.empty())
                throw std::logic_error("native compact runner admission");
            schedule.postorder(
                [&](auto, auto node)
                {
                    if (grouped_leaf(node))
                        return;
                    if (postorder_native_group_codes(node))
                    {
                        post_visits += 1u + plan->children(node).size();
                        return;
                    }
                    activate_group(node, false);
                    if (group_root(node))
                    {
                        for (auto child : plan->children(node))
                        {
                            if (!group_summarized(node))
                            {
                                postorder(child);
                                leaf_down_codes.at(child) = pack_leaf_down(node_state(child).down);
                            }
                            ++post_visits;
                        }
                    }
                    postorder(node);
                    ++post_visits;
                });
            if (profile)
                post_end = std::chrono::steady_clock::now();
            mark_memory("ub_kernel_postorder_done");
            emit_pre_spqr(sink, signed_sink);
            if (profile)
                pre_spqr_end = std::chrono::steady_clock::now();
            mark_memory("ub_kernel_pre_spqr_done");
            schedule.preorder(
                [&](auto, auto node)
                {
                    if (grouped_leaf(node))
                        return;
                    if (preorder_native_group_codes(node, sink, signed_sink))
                    {
                        pre_visits += 1u + plan->children(node).size();
                        return;
                    }
                    activate_group(node, true);
                    prepare_outgoing(node, &sink, signed_sink);
                    enumerate_ready_node(node, sink, signed_sink);
                    ++pre_visits;
                    if (group_root(node))
                        pre_visits += plan->children(node).size();
                });
        }

        void enumerate_p_node(std::uint32_t node, RawTopologySink &sink,
                              SignedRawUltrabubbleSink *signed_sink)
        {
            if (tree->node_type(node) != k_spqr_p_node)
                return;
            const bool small_p = can_use_small_p(node);
            const BorrowedSpqrSkeleton skeleton =
                small_p ? BorrowedSpqrSkeleton{} : tree->skeleton(node);
            if (!small_p && skeleton.node_count() != 2u)
            {
                throw std::runtime_error("P-node candidate skeleton has wrong pole count");
            }
            const std::array<std::uint32_t, 2> poles =
                small_p
                    ? node_state(node).down.poles
                    : std::array<std::uint32_t, 2>{skeleton.original(0u), skeleton.original(1u)};

            const auto read_item = [&](std::uint32_t local_edge)
            {
                PItem item;
                if (!skeleton.is_virtual(local_edge))
                {
                    const BidirectedEdge edge = real_skeleton_edge(skeleton, local_edge);
                    const std::uint8_t signature = normalized_signature(edge);
                    item.signature = signature;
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
                    item.leakage = state.leakage;
                    item.global_source_sink = state.global_source_sink;
                }
                return item;
            };

            struct SignatureBin
            {
                std::uint64_t first_sum = 0, second_sum = 0;
                std::uint32_t selected = 0, real = 0, virt = 0;
                PItem singleton{};
                bool internal = false, global_source_sink = false;
            };
            std::array<SignatureBin, 4> bins{};
            std::array<std::uint64_t, 4> real_signature_counts{};
            unsigned blocked = 0u;
            bool use_bins = small_p || ((sink.accepts_known_p() || experimental_j1_pipeline) &&
                                        p_signature_bins_enabled);
            const auto add_real_signature = [&](const PItem &item)
            {
                if (!item.real)
                    return;
                if (item.signature >= real_signature_counts.size())
                {
                    throw std::logic_error("P-node real edge signature was not recorded");
                }
                ultrabubble_checked_add(real_signature_counts[item.signature], 1u,
                                        "P-node real signature count");
            };
            if (use_bins)
            {
                // One pass, with one bin per pure branch. Very big counts fall back before anything is written
                const auto safe_degree =
                    std::numeric_limits<std::uint64_t>::max() /
                    (small_p ? 8u : std::max<std::uint64_t>(1u, skeleton.edge_count()));
                constexpr unsigned left_masks[4] = {0u, 3u, 12u, 15u};
                constexpr unsigned right_masks[4] = {0u, 5u, 10u, 15u};
                const auto add_bin = [&](const PItem &item)
                {
                    for (const auto &pole : item.degree)
                        for (auto degree : pole)
                            if (degree > safe_degree)
                                use_bins = false;
                    if (!use_bins)
                        return;
                    add_real_signature(item);
                    const unsigned l = unsigned(item.degree[0][0] != 0u) |
                                       (unsigned(item.degree[0][1] != 0u) << 1u);
                    const unsigned r = unsigned(item.degree[1][0] != 0u) |
                                       (unsigned(item.degree[1][1] != 0u) << 1u);
                    blocked |= left_masks[l] ^ right_masks[r];
                    const bool pure = (l == 1u || l == 2u) && (r == 1u || r == 2u);
                    if (!pure || !item.good || item.leakage)
                    {
                        blocked |= left_masks[l] & right_masks[r];
                        return;
                    }
                    const unsigned a = l == 2u, b = r == 2u;
                    auto &bin = bins[2u * a + b];
                    ultrabubble_checked_add(bin.first_sum, item.degree[0][a], "P-bin first pole");
                    ultrabubble_checked_add(bin.second_sum, item.degree[1][b], "P-bin second pole");
                    ++bin.selected;
                    if (item.real)
                        ++bin.real;
                    else
                        ++bin.virt;
                    bin.singleton = item;
                    bin.internal |= item.internal;
                    bin.global_source_sink |= item.global_source_sink;
                };
                if (small_p)
                {
                    const auto code = node_state(node).small_p_bins;
                    blocked = code >> 28u;
                    for (unsigned q = 0; q < 4u; ++q)
                    {
                        const auto bits = (code >> (7u * q)) & 127u;
                        auto &bin = bins[q];
                        bin.real = bits & 7u;
                        bin.virt = (bits >> 3u) & 7u;
                        bin.selected = bin.real + bin.virt;
                        bin.first_sum = bin.second_sum = bin.selected;
                        bin.internal = bin.virt != 0u;
                        bin.global_source_sink = (bits & 64u) != 0u;
                        bin.singleton.real = bin.real != 0u;
                        // All grouped virtual children are triangle S nodes, so any one will do here (no id is emitted)
                        if (bin.virt != 0u)
                            bin.singleton.neighbor = *plan->children(node).begin();
                        real_signature_counts[q] = bin.real;
                    }
                    const auto &up = node_state(node).up;
                    if (!up.initialized || node == plan->root())
                        throw std::logic_error("small P summary lacks parent context");
                    PItem parent;
                    parent.neighbor = plan->parent(node);
                    for (unsigned p = 0; p < 2u; ++p)
                        for (unsigned s = 0; s < 2u; ++s)
                            parent.degree[p][s] = degree_at(up, poles[p], s);
                    parent.good = up.no_inner_extremity && up.acyclic == AcyclicValue::true_value;
                    parent.internal = up.has_internal_vertex;
                    parent.leakage = up.leakage;
                    parent.global_source_sink = up.global_source_sink;
                    add_bin(parent);
                }
                else
                    for (std::uint32_t e = 0; e < skeleton.edge_count(); ++e)
                    {
                        add_bin(read_item(e));
                        if (!use_bins)
                            break;
                    }
            }
            p_items.clear();
            if (!use_bins)
            {
                real_signature_counts = {};
                p_items.reserve(skeleton.edge_count());
                for (std::uint32_t e = 0; e < skeleton.edge_count(); ++e)
                {
                    p_items.push_back(read_item(e));
                    add_real_signature(p_items.back());
                }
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
                    std::uint32_t selected_real = 0u;
                    std::uint32_t selected_virtual = 0u;
                    std::uint32_t opposite_real = 0u;
                    bool selected_leakage = false;
                    bool selected_global_source_sink = false;
                    std::uint32_t p_rejection = 0u;
                    const PItem *singleton = nullptr;
                    if (use_bins)
                    {
                        const unsigned q = 2u * first_sign + second_sign;
                        const auto &bin = bins[q];
                        valid = (blocked & (1u << q)) == 0u;
                        nontrivial = bin.internal;
                        first_sum = bin.first_sum;
                        second_sum = bin.second_sum;
                        selected = bin.selected;
                        selected_real = bin.real;
                        selected_virtual = bin.virt;
                        selected_global_source_sink = bin.global_source_sink;
                        opposite_real = static_cast<std::uint32_t>(real_signature_counts[q ^ 3u]);
                        singleton = &bin.singleton;
                        if (selected_global_source_sink)
                            p_rejection |= probe_reject_p_branch_source_sink;
                    }
                    else
                    {
                        for (const PItem &item : p_items)
                        {
                            const bool first_present = item.degree[0][first_sign] != 0u;
                            const bool second_present = item.degree[1][second_sign] != 0u;
                            if (first_present != second_present)
                            {
                                p_rejection |= probe_reject_p_branch_set_mismatch;
                                valid = false;
                                break;
                            }
                            if (!first_present)
                            {
                                if (item.real && item.degree[0][first_sign ^ 1u] != 0u &&
                                    item.degree[1][second_sign ^ 1u] != 0u)
                                {
                                    ++opposite_real;
                                }
                                continue;
                            }
                            ++selected;
                            if (item.real)
                                ++selected_real;
                            else
                                ++selected_virtual;
                            singleton = &item;
                            nontrivial |= item.internal;
                            selected_leakage = selected_leakage || item.leakage;
                            selected_global_source_sink =
                                selected_global_source_sink || item.global_source_sink;
                            if (!item.real)
                            {
                                if (first_present)
                                {
                                    if (item.degree[0][first_sign ^ 1u] != 0u)
                                    {
                                        p_rejection |= probe_reject_p_branch_source_in;
                                    }
                                    if (!item.good)
                                    {
                                        p_rejection |= probe_reject_p_branch_cyclic;
                                    }
                                    if (item.global_source_sink)
                                    {
                                        p_rejection |= probe_reject_p_branch_source_sink;
                                    }
                                    if (item.leakage)
                                    {
                                        p_rejection |= probe_reject_p_branch_leakage;
                                    }
                                }
                                if (second_present)
                                {
                                    if (item.degree[1][second_sign ^ 1u] != 0u)
                                    {
                                        p_rejection |= probe_reject_p_branch_target_out;
                                    }
                                    if (!item.good)
                                    {
                                        p_rejection |= probe_reject_p_branch_cyclic;
                                    }
                                    if (item.global_source_sink)
                                    {
                                        p_rejection |= probe_reject_p_branch_source_sink;
                                    }
                                    if (item.leakage)
                                    {
                                        p_rejection |= probe_reject_p_branch_leakage;
                                    }
                                }
                            }
                            valid &= item.good && item.degree[0][first_sign ^ 1u] == 0u &&
                                     item.degree[1][second_sign ^ 1u] == 0u;
                            ultrabubble_checked_add(first_sum, item.degree[0][first_sign],
                                                    "P-node selected first pole");
                            ultrabubble_checked_add(second_sum, item.degree[1][second_sign],
                                                    "P-node selected second pole");
                        }
                    }
                    if (!valid || selected == 0u || selected_leakage)
                        continue;
                    if (first_sum != reference_side_degree_at(poles[0])[first_sign] ||
                        second_sum != reference_side_degree_at(poles[1])[second_sign] ||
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
                    std::uint8_t detail0 = 0u;
                    std::uint8_t detail1 = 0u;
                    std::uint8_t detail2 = 0u;
                    if (!four_port_predict)
                    {
                        detail0 =
                            static_cast<std::uint8_t>(std::min<std::uint32_t>(selected_real, 63u));
                        if (selected_leakage)
                            detail0 |= 0x40u;
                        if (selected_global_source_sink)
                            detail0 |= 0x80u;
                        detail1 = static_cast<std::uint8_t>(
                            std::min<std::uint32_t>(selected_virtual, 255u));
                        detail2 =
                            static_cast<std::uint8_t>(std::min<std::uint32_t>(opposite_real, 255u));
                    }
                    else
                    {
                        if (selected_leakage)
                        {
                            p_rejection |= probe_reject_p_branch_leakage;
                        }
                        if (selected_global_source_sink)
                        {
                            p_rejection |= probe_reject_p_branch_source_sink;
                        }
                        const std::uint8_t reverse_signature =
                            static_cast<std::uint8_t>(2u * (first_sign ^ 1u) + (second_sign ^ 1u));
                        if (real_signature_counts[reverse_signature] != 0u)
                        {
                            p_rejection |= probe_reject_p_direct_reverse;
                        }
                        if (selected_virtual == 0u)
                        {
                            p_rejection |= probe_reject_p_empty;
                        }
                        if (selected_virtual == 1u && selected_real == 0u &&
                            (singleton == nullptr ||
                             singleton->neighbor == bidirected_invalid_node ||
                             tree->node_type(singleton->neighbor) == k_spqr_s_node))
                        {
                            p_rejection |= probe_reject_p_single;
                        }
                        if (first_sum != reference_side_degree_at(poles[0])[first_sign])
                        {
                            p_rejection |= probe_reject_p_source_global_degree;
                        }
                        if (second_sum != reference_side_degree_at(poles[1])[second_sign])
                        {
                            p_rejection |= probe_reject_p_target_global_degree;
                        }
                        encode_rejection_mask(p_rejection, detail0, detail1, detail2);
                    }
                    emit_pair(sink, signed_sink, poles[0], first_sign, poles[1], second_sign,
                              nontrivial, SignedRawUltrabubbleOrigin::p_node, detail0, detail1,
                              detail2, node);
                }
            }
        }

        void enumerate_r_expansion(const ExpansionState &state, const ExpansionState &back,
                                   RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink,
                                   std::uint8_t direction, std::uint8_t parent_type,
                                   std::uint8_t child_type, bool additional_check)
        {
            if (!state.initialized || !state.no_inner_extremity || state.leakage ||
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
                if (local >= raw_nodes.size() || state.pole_degree[pole][sign ^ 1u] != 0u ||
                    state.pole_degree[pole][sign] != reference_side_degree_at(local)[sign] ||
                    !side_confined(local, sign))
                {
                    return;
                }
            }
            std::uint8_t detail0 = static_cast<std::uint8_t>(direction & 0x03u);
            std::uint8_t detail1 = parent_type;
            std::uint8_t detail2 = child_type;
            if (four_port_predict)
            {
                const std::uint32_t rejection =
                    four_port_edge_rejection(state, back, additional_check);
                encode_rejection_mask(rejection, detail0, detail1, detail2);
            }
            else
            {
                if (state.leakage)
                    detail0 |= 0x40u;
                if (state.global_source_sink)
                    detail0 |= 0x80u;
            }
            emit_pair(sink, signed_sink, state.poles[0], signs[0], state.poles[1], signs[1],
                      state.has_internal_vertex, SignedRawUltrabubbleOrigin::r_expansion, detail0,
                      detail1, detail2);
        }

        void emit_pre_spqr(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink)
        {
            enumerate_trivial(sink, signed_sink);
            // Quick filter. A whole block needs exactly two tips, so reject before building any graph
            bool whole_block_candidate = true;
            if (std::getenv("BF_DISABLE_WHOLE_BLOCK_TIP_PREFILTER") == nullptr)
            {
                unsigned tips = 0u;
                for (const auto &sides : side_profiles)
                {
                    if ((sides[0] != k_no_side) != (sides[1] != k_no_side))
                    {
                        if (++tips > 2u)
                            break;
                    }
                }
                whole_block_candidate = tips == 2u;
            }
            // Free big side profile buffers now, and keep small ones for normal blocks
            if (side_profiles.capacity() >= 100000u &&
                std::getenv("BF_DISABLE_UB_EARLY_SIDE_PROFILE_RELEASE") == nullptr)
                decltype(side_profiles)().swap(side_profiles);
            else
                side_profiles.clear();
            if (!whole_block_candidate)
                return;
            enumerate_whole_block(sink, signed_sink);
        }

        // Called once, when this node's parent side states are ready
        void enumerate_ready_node(std::uint32_t node, RawTopologySink &sink,
                                  SignedRawUltrabubbleSink *signed_sink)
        {
            if (packed_r_leaf(node))
            {
                if ((leaf_down_codes.at(node) & packed_r_outgoing_ready) == 0u)
                    throw std::logic_error("packed R/S3 enumeration precedes preorder");
                return;
            }
            if (tree == nullptr || plan == nullptr || !node_state(node).outgoing_ready)
            {
                throw std::logic_error("ultrabubble node enumerated before reroot state is ready");
            }
            enumerate_p_node(node, sink, signed_sink);
            if (node_state(node).r_expansions_emitted)
                return;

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
                    enumerate_r_expansion(node_state(child).down, node_state(child).up, sink,
                                          signed_sink, 1u, parent_type, child_type, false);
                }
                if (parent_type == k_spqr_r_node && child_type != k_spqr_p_node)
                {
                    enumerate_r_expansion(node_state(child).up, node_state(child).down, sink,
                                          signed_sink, 2u, parent_type, child_type, false);
                }
            }
        }

        // Set by the giant block kernel when BF_PROFILE_QUERY_MEMORY is on
        bool memory_markers = false;
        void mark_memory(const char *stage) const
        {
            if (!memory_markers)
                return;
            bfcore::profile_query_memory(stage, plan ? plan->tree_node_count() : 0u, 0u);
            profile_columns(stage);
        }

        void profile_columns(const char *stage) const
        {
            using bfcore::capacity_bytes;
            bfcore::profile_query_columns(
                stage,
                {{"node_states", capacity_bytes(node_states)},
                 {"group_slots", capacity_bytes(group_slots)},
                 {"group_roots", capacity_bytes(group_roots)},
                 {"leaf_down_codes", capacity_bytes(leaf_down_codes)},
                 {"node_flags", capacity_bytes(node_flags)},
                 {"global_degree_override_bits", capacity_bytes(global_degree_override_bits)},
                 {"confined_masks", capacity_bytes(confined_masks)},
                 {"block_degree", block_degree.capacity_bytes()},
                 {"virtual_edge_to_parent", capacity_bytes(virtual_edge_to_parent)},
                 {"cut_by_node_entries", static_cast<std::uint64_t>(cut_by_node.size())},
                 {"cut_side_block_counts", capacity_bytes(cut_side_block_counts)},
                 {"cut_global_side_degree", capacity_bytes(cut_global_side_degree)},
                 {"local_degree", local_degree.capacity_bytes()},
                 {"fallback_degree", fallback_degree.capacity_bytes()},
                 {"local_extremity", capacity_bytes(local_extremity)},
                 {"effective_edges", capacity_bytes(effective_edges)},
                 {"branches", capacity_bytes(branches)},
                 {"p_items", capacity_bytes(p_items)},
                 {"feedback_marks", capacity_bytes(feedback_marks)},
                 {"side_profiles", capacity_bytes(side_profiles)},
                 {"acyclic_workspace", acyclic_workspace.scratch_bytes()},
                 {"feedback_workspace", feedback_workspace.scratch_bytes()},
                 {"cut_cache_owner",
                  static_cast<std::uint64_t>(shared->cut_cache_owner != nullptr)},
                 {"total", scratch_bytes()}});
        }

        std::uint64_t scratch_bytes() const noexcept
        {
            std::uint64_t result = 0u;
            add_scratch(result, vector_capacity_bytes(node_states));
            add_scratch(result, vector_capacity_bytes(group_slots));
            add_scratch(result, vector_capacity_bytes(group_roots));
            add_scratch(result, vector_capacity_bytes(leaf_down_codes));
            add_scratch(result, vector_capacity_bytes(node_flags));
            if (!shared->cut_cache_owner)
                add_scratch(result, vector_capacity_bytes(global_degree_override_bits));
            add_scratch(result, vector_capacity_bytes(confined_masks));
            add_scratch(result, block_degree.capacity_bytes());
            add_scratch(result, vector_capacity_bytes(virtual_edge_to_parent));
            if (!shared->cut_cache_owner)
            {
                add_scratch(result,
                            scratch_product(static_cast<std::uint64_t>(cut_by_node.bucket_count()),
                                            sizeof(void *)));
                add_scratch(result,
                            scratch_product(static_cast<std::uint64_t>(cut_by_node.size()),
                                            sizeof(decltype(Shared::cut_by_node)::value_type) +
                                                2u * sizeof(void *)));
                add_scratch(result, vector_capacity_bytes(cut_side_block_counts));
                add_scratch(result, vector_capacity_bytes(cut_global_side_degree));
            }
            add_scratch(result, local_degree.capacity_bytes());
            add_scratch(result, fallback_degree.capacity_bytes());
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

    void
    UltrabubbleBlockWorkspace::share_shard_cache_from(UltrabubbleBlockWorkspace &owner,
                                                      const topov::MappedTopologyView &topology,
                                                      bool directed_details)
    {
        if (this == &owner || !impl_ || !owner.impl_ || impl_->topology ||
            impl_->shared->cut_cache_owner || owner.impl_->topology ||
            owner.impl_->shared->cut_cache_owner)
            throw std::logic_error("shard cache sharing requires fresh independent workspaces");
        // Fill only the cache fields this query needs, before any thread starts
        auto &source = *owner.impl_;
        const bool prior = source.four_port_predict;
        source.four_port_predict = directed_details;
        try
        {
            source.prepare_cut_cache(topology);
        }
        catch (...)
        {
            source.four_port_predict = prior;
            throw;
        }
        source.four_port_predict = prior;
        source.shared->cut_cache_frozen = true;
        auto backing = std::make_shared<Impl::Shared>();
        backing->cut_cache_owner = source.shared;
        backing->cut_cache_frozen = true;
        impl_ = std::make_unique<Impl>(std::move(backing));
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
        workspace_->impl_->prepare(*topology_, block_, tree, plan,
                                   four_port_directed_details_enabled(signed_sink_));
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
        workspace_->impl_->prepare_outgoing(root, &sink, signed_sink_);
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
            plan.parent(child) != parent || !workspace_->impl_->node_state(parent).outgoing_ready)
        {
            throw std::logic_error("ultrabubble preorder binding/order changed");
        }
        workspace_->impl_->prepare_outgoing(child, &sink, signed_sink_);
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
        workspace_->impl_->reader_view = {};
        workspace_->impl_->tree = nullptr;
        if (plan_ && plan_->tree_node_count() >= 100000u)
            std::vector<UltrabubbleBlockWorkspace::Impl::NodeState>().swap(
                workspace_->impl_->node_states);
    }

    SpqrTopologyCertificate run_parallel_spqr_ultrabubble_kernel(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
        const topov::MappedTopologyView &topology, const topov::TopologyBlockRecord &block,
        const SpqrTraversalPlan &plan, const SpqrSubtreeSchedule &schedule,
        UltrabubbleBlockWorkspace &workspace, const std::vector<RawTopologySink *> &outputs,
        const std::vector<SignedRawUltrabubbleSink *> &signed_outputs)
    {
        if (!workspace.impl_ || outputs.size() != schedule.workers() ||
            signed_outputs.size() != outputs.size())
            throw std::invalid_argument("parallel ultrabubble lanes");
        workspace.impl_->shared->group_requested =
            use_structural_microtrees(tree) &&
            (schedule.workers() == 1u ||
             std::getenv("BF_DISABLE_PARALLEL_UB_MICROTREES") == nullptr);
        workspace.impl_->shared->prepare_native_group_summaries = schedule.workers() == 1u;
        workspace.impl_->shared->pack_r_requested =
            std::getenv("BF_EXPERIMENTAL_UB_PACKED_R_LEAVES") != nullptr &&
            schedule.workers() == 1u && tree.compact_backed() &&
            tree.has_transient_parent_edges() && workspace.impl_->compact_outgoing &&
            workspace.impl_->direct_sp_acyclic && workspace.impl_->shared->group_requested &&
            tree.microtree_slots().empty();
        const bool profile = false && plan.tree_node_count() >= 100000u;
        const auto prepare_begin =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool profile_memory = plan.tree_node_count() >= 100000u &&
                                    block.input_edge_end - block.input_edge_begin >= (1u << 20u) &&
                                    bfcore::profile_query_memory_enabled();
        const auto mark = [&](const char *stage)
        {
            if (!profile_memory)
                return;
            bfcore::profile_query_memory(stage, plan.tree_node_count(),
                                         block.input_edge_end - block.input_edge_begin);
            workspace.impl_->profile_columns(stage);
        };
        mark("ub_kernel_begin");
        workspace.impl_->memory_markers = profile_memory;
        UltrabubblePolicy policy(topology, block, workspace, signed_outputs[0]);
        policy.prepare_block(tree, plan);
        mark("ub_kernel_prepared");
        const auto prepare_end =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto post_end = prepare_end, pre_spqr_end = prepare_end;
        auto &state = *workspace.impl_;
        std::vector<std::unique_ptr<UltrabubbleBlockWorkspace::Impl>> forks;
        std::vector<UltrabubbleBlockWorkspace::Impl *> contexts{&state};
        std::vector<std::unique_ptr<CountingRawTopologySink>> sinks;
        for (std::size_t lane = 0; lane < outputs.size(); ++lane)
        {
            if (!outputs[lane])
                throw std::invalid_argument("null parallel UB sink");
            sinks.emplace_back(std::make_unique<CountingRawTopologySink>(*outputs[lane]));
            if (lane)
            {
                forks.emplace_back(std::make_unique<UltrabubbleBlockWorkspace::Impl>(state.shared));
                forks.back()->local_degree.use_narrow(state.local_degree.narrow());
                forks.back()->fallback_degree.use_narrow(state.local_degree.narrow());
                contexts.push_back(forks.back().get());
            }
        }
        std::vector<std::uint64_t> post(outputs.size()), pre(outputs.size());
        if (tree.compact_backed() && schedule.workers() == 1u && !state.group_slot_view.empty() &&
            state.shared->prepare_native_group_summaries && state.direct_sp_acyclic &&
            state.p_signature_bins_enabled && !state.shared->persisted_groups)
        {
            state.run_native_compact_passes(schedule, *sinks[0], signed_outputs[0], post[0], pre[0],
                                            profile, post_end, pre_spqr_end);
        }
        else if (state.group_slot_view.empty())
        {
            schedule.postorder(
                [&](auto lane, auto node)
                {
                    contexts[lane]->postorder(node);
                    ++post[lane];
                });
            if (profile)
                post_end = std::chrono::steady_clock::now();
            state.mark_memory("ub_kernel_postorder_done");
            state.emit_pre_spqr(*sinks[0], signed_outputs[0]);
            state.mark_memory("ub_kernel_pre_spqr_done");
            if (profile)
                pre_spqr_end = std::chrono::steady_clock::now();
            schedule.preorder(
                [&](auto lane, auto node)
                {
                    contexts[lane]->prepare_outgoing(node, sinks[lane].get(), signed_outputs[lane]);
                    contexts[lane]->enumerate_ready_node(node, *sinks[lane], signed_outputs[lane]);
                    ++pre[lane];
                });
        }
        else
        {
            const auto postorder_node = [&](auto lane, auto node)
            {
                if (contexts[lane]->grouped_leaf(node))
                    return;
                contexts[lane]->activate_group(node, false);
                if (contexts[lane]->group_root(node))
                {
                    for (auto child : plan.children(node))
                    {
                        if (!contexts[lane]->group_summarized(node))
                        {
                            contexts[lane]->postorder(child);
                            state.leaf_down_codes.at(child) =
                                state.pack_leaf_down(contexts[lane]->node_state(child).down);
                        }
                        ++post[lane];
                    }
                }
                contexts[lane]->postorder(node);
                ++post[lane];
            };
            // A grouped leaf runs inside its parent's callback, and its own callback does nothing
            // Only the parent P node writes leaf_down_codes, and the preorder pass sees them after the join
            if (state.shared->persisted_groups && schedule.workers() == 1u)
            {
                for (auto node : tree.microtree_postorder())
                    postorder_node(0u, node);
            }
            else
                schedule.postorder(postorder_node);
            if (profile)
                post_end = std::chrono::steady_clock::now();
            state.mark_memory("ub_kernel_postorder_done");
            state.emit_pre_spqr(*sinks[0], signed_outputs[0]);
            state.mark_memory("ub_kernel_pre_spqr_done");
            if (profile)
                pre_spqr_end = std::chrono::steady_clock::now();
            const auto preorder_node = [&](auto lane, auto node)
            {
                if (contexts[lane]->grouped_leaf(node))
                    return;
                contexts[lane]->activate_group(node, true);
                contexts[lane]->prepare_outgoing(node, sinks[lane].get(), signed_outputs[lane]);
                contexts[lane]->enumerate_ready_node(node, *sinks[lane], signed_outputs[lane]);
                ++pre[lane];
                if (contexts[lane]->group_root(node))
                    pre[lane] += plan.children(node).size();
            };
            if (state.shared->persisted_groups && schedule.workers() == 1u)
            {
                for (auto node : tree.microtree_preorder())
                    preorder_node(0u, node);
            }
            else
                schedule.preorder(preorder_node);
        }
        if (profile)
        {
            const auto traversal_end = std::chrono::steady_clock::now();
            const auto seconds = [](auto first, auto last)
            { return std::chrono::duration<double>(last - first).count(); };
            std::cerr << "[ub-phases] block=" << block.block << " lanes=" << schedule.workers()
                      << " grouped_leaves=" << state.shared->grouped_leaves
                      << " prepare=" << seconds(prepare_begin, prepare_end)
                      << " postorder=" << seconds(prepare_end, post_end)
                      << " pre_spqr=" << seconds(post_end, pre_spqr_end)
                      << " preorder=" << seconds(pre_spqr_end, traversal_end) << '\n';
        }
        mark("ub_kernel_traversal_done");
        const auto certificate = subtree_certificate(plan, sinks, post, pre);
        state.reader_view = {};
        state.tree = nullptr;
        // All workers are done, so free the giant DP array and keep graph data for reuse
        if (plan.tree_node_count() >= 100000u)
        {
            std::vector<UltrabubbleBlockWorkspace::Impl::NodeState>().swap(state.node_states);
            std::vector<std::uint32_t>().swap(state.group_slots);
            std::vector<std::uint8_t>().swap(state.group_roots);
            std::vector<std::uint32_t>().swap(state.leaf_down_codes);
            state.group_slot_view = {};
            state.group_root_view = {};
        }
        mark("ub_kernel_released");
        state.memory_markers = false;
        return certificate;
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
        if (use_structural_microtrees(tree))
        {
            SpqrSubtreeSchedule schedule(tree, plan, 1u);
            std::vector<RawTopologySink *> sinks{&sink};
            std::vector<SignedRawUltrabubbleSink *> signed_sinks{signed_sink};
            return run_parallel_spqr_ultrabubble_kernel(tree, topology, block, plan, schedule,
                                                        workspace, sinks, signed_sinks);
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
        workspace.impl_->prepare_non_tree(topology, block,
                                          four_port_directed_details_enabled(signed_sink));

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

        bool has_child_offsets(const SpqrTraversalColumns &columns) noexcept
        {
            return (columns.child_offsets != nullptr) != (columns.wide_child_offsets != nullptr);
        }

        std::uintptr_t child_offsets_address(const SpqrTraversalColumns &columns) noexcept
        {
            return columns.wide_child_offsets
                       ? reinterpret_cast<std::uintptr_t>(columns.wide_child_offsets)
                       : reinterpret_cast<std::uintptr_t>(columns.child_offsets);
        }

        std::uint64_t child_offset(const SpqrTraversalColumns &columns, std::uint32_t index)
        {
            return columns.wide_child_offsets ? columns.wide_child_offsets[index]
                                              : columns.child_offsets[index];
        }

    }

    bool SpqrTraversalPlan::valid() const noexcept
    {
        if (!borrowed_parents_.empty())
        {
            // Only the builder for borrowed arrays fills the orders.
            // Checking sizes also catches a traversal plan that was moved from
            if (!preorder_.empty())
            {
                return preorder_.size() == borrowed_parents_.size() &&
                       postorder_.size() == borrowed_parents_.size();
            }
            const auto n = borrowed_parents_.size();
            const bool wide = !borrowed_wide_child_offsets_.empty();
            return block_ != spqr_partition_index::spqr_view::invalid_id && root_ < n &&
                   n <= std::numeric_limits<std::uint32_t>::max() &&
                   (wide ? borrowed_child_offsets_.empty() &&
                               borrowed_wide_child_offsets_.size() == n + 1u
                         : borrowed_child_offsets_.size() == n + 1u) &&
                   borrowed_children_.size() + 1u == n && borrowed_preorder_.size() == n &&
                   borrowed_postorder_.size() == n && parent_binding_address_ != 0 &&
                   child_offsets_binding_address_ != 0 && wide_child_offsets_binding_ == wide &&
                   borrowed_parents_.data()[root_] == spqr_partition_index::spqr_view::invalid_id &&
                   (wide ? borrowed_wide_child_offsets_.data()[0]
                         : borrowed_child_offsets_.data()[0]) == 0u &&
                   (wide ? borrowed_wide_child_offsets_.data()[n]
                         : borrowed_child_offsets_.data()[n]) == n - 1u &&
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
            const auto next = static_cast<std::uint64_t>(tree_node) + 1u;
            const auto begin = borrowed_wide_child_offsets_.empty()
                                   ? borrowed_child_offsets_.at(tree_node)
                                   : borrowed_wide_child_offsets_.at(tree_node);
            const auto end = borrowed_wide_child_offsets_.empty()
                                 ? borrowed_child_offsets_.at(next)
                                 : borrowed_wide_child_offsets_.at(next);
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
        if (!borrowed_preorder_.empty())
            return borrowed_preorder_;
        return {preorder_.empty() ? nullptr : preorder_.data(),
                static_cast<std::uint64_t>(preorder_.size())};
    }

    SpqrTraversalPlan::NodeSpan SpqrTraversalPlan::postorder() const noexcept
    {
        if (!borrowed_postorder_.empty())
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
               has_child_offsets(columns) && columns.child_offsets_len == columns.node_count + 1u &&
               reinterpret_cast<std::uintptr_t>(columns.parents) == parent_binding_address_ &&
               child_offsets_address(columns) == child_offsets_binding_address_ &&
               wide_child_offsets_binding_ == (columns.wide_child_offsets != nullptr);
    }

    SpqrTraversalPlan build_spqr_traversal_plan(const SpqrTraversalColumns &columns)
    {
        const std::uint32_t node_count = columns.node_count;
        const std::uint32_t root = columns.root;
        if (node_count == 0 || node_count == spqr_partition_index::spqr_view::invalid_id ||
            root == spqr_partition_index::spqr_view::invalid_id || root >= node_count ||
            columns.block == spqr_partition_index::spqr_view::invalid_id ||
            columns.parents == nullptr || !has_child_offsets(columns) ||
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
        plan.child_offsets_binding_address_ = child_offsets_address(columns);
        plan.wide_child_offsets_binding_ = columns.wide_child_offsets != nullptr;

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

            const auto child_begin = child_offset(columns, node);
            const auto child_end = child_offset(columns, node + 1u);
            if (child_begin > child_end || child_end > columns.children_len)
            {
                reroot_fail("source child range");
            }
            const std::uint64_t room =
                static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) -
                plan.children_.size();
            if (child_end - child_begin > room)
                reroot_fail("child count overflow");
            for (std::uint64_t offset = child_begin; offset < child_end; ++offset)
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

    SpqrTraversalPlan build_borrowed_spqr_traversal_plan(const SpqrTraversalColumns &columns)
    {
        const std::uint32_t node_count = columns.node_count;
        const std::uint32_t root = columns.root;
        if (node_count == 0u || node_count == spqr_partition_index::spqr_view::invalid_id ||
            root >= node_count || columns.block == spqr_partition_index::spqr_view::invalid_id ||
            columns.parents == nullptr || !has_child_offsets(columns) ||
            columns.child_offsets_len != node_count + 1u ||
            columns.children_len != node_count - 1u ||
            (columns.children_len != 0u && columns.children == nullptr))
        {
            reroot_fail("tree identity");
        }

        SpqrTraversalPlan plan;
        plan.block_ = columns.block;
        plan.root_ = root;
        plan.parent_binding_address_ = reinterpret_cast<std::uintptr_t>(columns.parents);
        plan.child_offsets_binding_address_ = child_offsets_address(columns);
        plan.wide_child_offsets_binding_ = columns.wide_child_offsets != nullptr;
        plan.borrowed_parents_ = {columns.parents, node_count};
        if (columns.wide_child_offsets)
            plan.borrowed_wide_child_offsets_ = {columns.wide_child_offsets,
                                                 columns.child_offsets_len};
        else
            plan.borrowed_child_offsets_ = {columns.child_offsets, columns.child_offsets_len};
        plan.borrowed_children_ = {columns.children, columns.children_len};

        // Choose the offset width once. The DFS reads the source arrays directly
        const auto build_orders = [&](const auto *offsets)
        {
            for (std::uint32_t node = 0u; node < node_count; ++node)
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
                const auto child_begin = offsets[node];
                const auto child_end = offsets[node + 1u];
                if (child_begin > child_end || child_end > columns.children_len)
                    reroot_fail("source child range");
                for (std::uint64_t offset = child_begin; offset < child_end; ++offset)
                {
                    const std::uint32_t child = columns.children[offset];
                    if (child == spqr_partition_index::spqr_view::invalid_id ||
                        child >= node_count || child == node)
                        reroot_fail("child node");
                }
            }
            if (offsets[0] != 0u || offsets[node_count] != columns.children_len)
                reroot_fail("tree arc count");

            plan.preorder_.reserve(node_count);
            plan.postorder_.reserve(node_count);
            std::vector<std::uint8_t> state(node_count, 0u);
            std::vector<TraversalFrame> stack;
            stack.reserve(node_count);
            state[root] = 1u;
            plan.preorder_.push_back(root);
            stack.push_back({root, static_cast<std::uint32_t>(offsets[root])});
            while (!stack.empty())
            {
                TraversalFrame &frame = stack.back();
                const auto child_end = offsets[static_cast<std::size_t>(frame.node) + 1u];
                if (frame.next_child != child_end)
                {
                    const std::uint32_t child = columns.children[frame.next_child++];
                    if (columns.parents[child] != frame.node)
                        reroot_fail("parent-child mismatch");
                    if (state[child] != 0u)
                        reroot_fail("cycle or duplicate child");
                    state[child] = 1u;
                    plan.preorder_.push_back(child);
                    stack.push_back({child, static_cast<std::uint32_t>(offsets[child])});
                    continue;
                }
                state[frame.node] = 2u;
                plan.postorder_.push_back(frame.node);
                stack.pop_back();
            }
        };
        if (columns.wide_child_offsets)
            build_orders(columns.wide_child_offsets);
        else
            build_orders(columns.child_offsets);

        if (plan.preorder_.size() != node_count || plan.postorder_.size() != node_count)
            reroot_fail("disconnected tree");
        if (!plan.valid())
            reroot_fail("internal construction");
        return plan;
    }

    SpqrTraversalPlan borrow_validated_spqr_traversal_plan(const SpqrTraversalColumns &columns,
                                                           SpqrTraversalPlan::NodeSpan preorder,
                                                           SpqrTraversalPlan::NodeSpan postorder)
    {
        if (columns.node_count == 0u ||
            columns.node_count == spqr_partition_index::spqr_view::invalid_id ||
            columns.block == spqr_partition_index::spqr_view::invalid_id ||
            columns.root >= columns.node_count || columns.parents == nullptr ||
            !has_child_offsets(columns) || columns.child_offsets_len != columns.node_count + 1u ||
            columns.children_len != columns.node_count - 1u ||
            (columns.children_len != 0u && columns.children == nullptr) ||
            preorder.data() == nullptr || postorder.data() == nullptr ||
            preorder.size() != columns.node_count || postorder.size() != columns.node_count)
            reroot_fail("persisted navigation identity");
        SpqrTraversalPlan plan;
        plan.block_ = columns.block;
        plan.root_ = columns.root;
        plan.parent_binding_address_ = reinterpret_cast<std::uintptr_t>(columns.parents);
        plan.child_offsets_binding_address_ = child_offsets_address(columns);
        plan.wide_child_offsets_binding_ = columns.wide_child_offsets != nullptr;
        plan.borrowed_parents_ = {columns.parents, columns.node_count};
        if (columns.wide_child_offsets)
            plan.borrowed_wide_child_offsets_ = {columns.wide_child_offsets,
                                                 columns.child_offsets_len};
        else
            plan.borrowed_child_offsets_ = {columns.child_offsets, columns.child_offsets_len};
        plan.borrowed_children_ = {columns.children, columns.children_len};
        plan.borrowed_preorder_ = preorder;
        plan.borrowed_postorder_ = postorder;
        if (!plan.valid())
            reroot_fail("persisted navigation columns");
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
            return borrow_validated_spqr_traversal_plan(
                {tree.block(), tree.root(), tree.tree_node_count(), parents.data(),
                 child_offsets.data(), static_cast<std::uint32_t>(child_offsets.size()),
                 children.data(), static_cast<std::uint32_t>(children.size())},
                pre, post);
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
