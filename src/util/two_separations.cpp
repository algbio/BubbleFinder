// Two separations of each block, the pairs of nodes whose removal splits it, and the pieces they split it into.
// They are written in one fixed order so that two runs give the same output, also for 64 bit blocks.

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "util/all_topology.hpp"
#include "spqr_rust_wrapper.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/haplobubble.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/safe_files.hpp"

// Finds the 2 separation pairs, grouped into factors, in a partitioned SPQR index.
namespace haplobubble
{
    namespace
    {

        using spqr_partition_index::MappedPartitionViews;
        namespace spqrv = spqr_partition_index::spqr_view;
        namespace topov = spqr_partition_index::topology_view;

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(
                std::string("invalid mapped partitioned generic SPQR two-separation view: ") +
                detail);
        }

        [[noreturn]] void require_generic_columns()
        {
            throw std::runtime_error(
                "strict 2sep requires generic SPQR tree columns; recreate index");
        }

        void add(std::uint64_t &total, std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                throw std::overflow_error(detail);
            }
            total += value;
        }

        std::uint32_t checked_u32(std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint32_t>::max())
                fail(detail);
            return static_cast<std::uint32_t>(value);
        }

        std::uint64_t block_node_count(const topov::TopologyBlockRecord &block)
        {
            if (block.node_end < block.node_begin)
                fail("topology block node range");
            return block.node_end - block.node_begin;
        }

        template <class Column>
        void validate_prefix(const Column &offsets, std::uint64_t payload, const char *detail)
        {
            if (offsets.size == 0 || offsets.data == nullptr || offsets.at(0) != 0 ||
                offsets.at(offsets.size - 1u) != payload)
            {
                require_generic_columns();
            }
            for (std::uint64_t i = 1; i != offsets.size; ++i)
            {
                if (offsets.at(i - 1u) > offsets.at(i) || offsets.at(i) > payload)
                {
                    fail(detail);
                }
            }
        }

        GenericSpqrEdge mapped_edge_at(const void *state, std::uint64_t index)
        {
            const auto *const edges = static_cast<const spqrv::SpqrSkeletonEdgeRecord *>(state);
            const auto &edge = edges[index];
            return {edge.source,     edge.target,         edge.real_edge,
                    edge.virtual_id, edge.twin_tree_node, edge.twin_edge_index};
        }

        GenericSpqrEdge packed_edge_at(const void *state, std::uint64_t index)
        {
            const auto edge = spqrv::decode_packed_skeleton_edge(
                static_cast<const spqrv::PackedSpqrSkeletonEdgeRecord *>(state)[index]);
            return {edge.source,     edge.target,         edge.real_edge,
                    edge.virtual_id, edge.twin_tree_node, edge.twin_edge_index};
        }

        std::uint64_t outer_to_raw(const void *state, std::uint32_t block_local)
        {
            const auto &storage = *static_cast<const OuterProjectionStorage *>(state);
            const std::uint64_t local_nodes = block_node_count(storage.block);
            if (block_local >= local_nodes)
                fail("SPQR mapping is outside topology block");
            if (storage.block_nodes == nullptr ||
                storage.block.node_begin > std::numeric_limits<std::uint64_t>::max() - block_local)
            {
                fail("topology block-node storage");
            }
            const std::uint64_t block_node_index = storage.block.node_begin + block_local;
            if (block_node_index >= storage.block_node_values)
            {
                fail("topology block-node storage");
            }
            const std::uint32_t shard_local =
                storage.block_nodes[static_cast<std::size_t>(block_node_index)];
            if (shard_local >= storage.topology_nodes || storage.nodes == nullptr)
            {
                fail("topology block node is outside shard");
            }
            if ((storage.nodes[shard_local].flags & topov::node_trash_flag) != 0)
            {
                throw std::runtime_error("strict 2sep projected topology pole is trash");
            }
            const std::uint64_t raw_global = storage.topology->global_node(shard_local);
            if (raw_global >= storage.raw_nodes)
            {
                fail("topology mapping is outside raw graph");
            }
            return raw_global;
        }

        bool outer_invalid_raw(const void *, std::uint64_t)
        {
            // Every node here is a real graph node. Trash nodes were already checked by their local id
            return false;
        }

    }

    GenericSpqrTreeView borrow_generic_spqr_tree(const spqrv::BorrowedSpqrTree &tree)
    {
        if (!tree.valid() || tree.tree_node_count() == 0u ||
            tree.tree_node_count() >= spqrv::invalid_id)
        {
            require_generic_columns();
        }
        (void)checked_u32(tree.input_edge_count(), "generic SPQR input edge count exceeds u32");

        const std::uint64_t tree_nodes = tree.tree_node_count();
        if (tree.node_types_.size() != tree_nodes || tree.node_parents_.size() != tree_nodes ||
            tree.skeleton_node_counts_.size() != tree_nodes ||
            tree.child_offsets_.size() != tree_nodes + 1u ||
            tree.skeleton_offsets_.size() != tree_nodes + 1u ||
            tree.mapping_offsets_.size() != tree_nodes + 1u ||
            tree.edge_to_tree_node_.size() != tree.input_edge_count() || tree.root() >= tree_nodes)
        {
            require_generic_columns();
        }
        (void)checked_u32(tree.skeleton_edges_.size(), "generic SPQR edge count exceeds u32");
        (void)checked_u32(tree.mappings_.size(), "generic SPQR mapping count exceeds u32");

        GenericSpqrTreeView result;
        result.tree_nodes = tree_nodes;
        result.root = tree.root();
        result.parents = tree.node_parents_.data();
        result.node_types = tree.node_types_.data();
        result.skeleton_node_counts = tree.skeleton_node_counts_.data();
        result.skeleton_offsets = tree.skeleton_offsets_.data();
        result.mapping_offsets = tree.mapping_offsets_.data();
        result.mappings = tree.mappings_.data();
        result.skeleton_edges = tree.skeleton_edges_.size();
        result.mapping_values = tree.mappings_.size();
        result.edge_state = tree.skeleton_edges_.packed_data()
                                ? static_cast<const void *>(tree.skeleton_edges_.packed_data())
                                : tree.skeleton_edges_.data();
        result.edge_at = tree.skeleton_edges_.packed_data() ? packed_edge_at : mapped_edge_at;
        return result;
    }

    TwoSepNodeProjection make_outer_raw_projection(const topov::MappedTopologyView &topology,
                                                   const topov::TopologyBlockRecord &block,
                                                   std::uint64_t raw_nodes,
                                                   OuterProjectionStorage &storage)
    {
        if (!topology.valid())
            fail("TOPOLOGY projection owner is not bound");
        const auto block_nodes = topology.block_nodes();
        const auto nodes = topology.nodes();
        const std::uint64_t local_nodes = block_node_count(block);
        if (block.node_end > block_nodes.size ||
            local_nodes > std::numeric_limits<std::uint32_t>::max() ||
            nodes.size != topology.header().node_count ||
            (local_nodes != 0 && block_nodes.data == nullptr) ||
            (nodes.size != 0 && nodes.data == nullptr))
        {
            fail("TOPOLOGY projection columns");
        }

        storage.topology = &topology;
        storage.block = block;
        storage.block_nodes = block_nodes.data;
        storage.block_node_values = block_nodes.size;
        storage.nodes = nodes.data;
        storage.topology_nodes = nodes.size;
        storage.raw_nodes = raw_nodes;

        TwoSepNodeProjection projection;
        projection.state = &storage;
        projection.block_nodes = local_nodes;
        projection.raw_nodes = raw_nodes;
        projection.to_raw_global = outer_to_raw;
        projection.invalid_raw = outer_invalid_raw;
        return projection;
    }

    // Collects the 2 separation pairs of a partitioned index and sorts them by node name.
    namespace
    {

        constexpr std::uint8_t allowed_topology_mask = static_cast<std::uint8_t>(
            TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep);

        [[noreturn]] void canonical_fail(const char *detail)
        {
            throw std::runtime_error(
                std::string("invalid partitioned canonical two-separation view: ") + detail);
        }

        void checked_add(std::uint64_t &total, std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                throw std::overflow_error(detail);
            }
            total += value;
        }

        void validate_overlay_mask(std::uint8_t topology, std::uint8_t nontrivial)
        {
            if (topology == 0 || (topology & ~allowed_topology_mask) != 0 ||
                (nontrivial & ~topology) != 0)
            {
                canonical_fail("topology overlay mask");
            }
        }

        void validate_complete_mask(std::uint8_t topology, std::uint8_t nontrivial)
        {
            validate_overlay_mask(topology, nontrivial);
            if ((topology & TopologyTwoSep) == 0 || (nontrivial & TopologyTwoSep) == 0)
            {
                canonical_fail("raw factor lost its two-separation topology");
            }
        }

        template <class Value, class KeyOf>
        void stable_radix_u64(std::vector<Value> &values, std::vector<Value> &scratch,
                              const KeyOf &key_of)
        {
            std::array<std::size_t, 256> counts{};
            std::array<std::size_t, 256> offsets{};
            for (unsigned pass = 0; pass != 8; ++pass)
            {
                counts.fill(0);
                const unsigned shift = pass * 8u;
                for (const Value &value : values)
                {
                    ++counts[static_cast<std::uint8_t>(key_of(value) >> shift)];
                }
                std::size_t next = 0;
                for (std::size_t byte = 0; byte != counts.size(); ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const Value &value : values)
                {
                    const std::uint8_t byte = static_cast<std::uint8_t>(key_of(value) >> shift);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        template <class Value, class KeyOf>
        void stable_radix_u32(std::vector<Value> &values, std::vector<Value> &scratch,
                              const KeyOf &key_of)
        {
            std::array<std::size_t, 256> counts{};
            std::array<std::size_t, 256> offsets{};
            for (unsigned pass = 0; pass != 4; ++pass)
            {
                counts.fill(0);
                const unsigned shift = pass * 8u;
                for (const Value &value : values)
                {
                    ++counts[static_cast<std::uint8_t>(key_of(value) >> shift)];
                }
                std::size_t next = 0;
                for (std::size_t byte = 0; byte != counts.size(); ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const Value &value : values)
                {
                    const std::uint8_t byte = static_cast<std::uint8_t>(key_of(value) >> shift);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        template <class RawFactor> void radix_sort_raw(std::vector<RawFactor> &values)
        {
            if (values.size() < 2u)
                return;
            std::vector<RawFactor> scratch(values.size());
            stable_radix_u64(values, scratch, [](const RawFactor &value) { return value.key.hi; });
            stable_radix_u64(values, scratch, [](const RawFactor &value) { return value.key.lo; });
        }

        struct NamePair
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint8_t topology_mask = 0;
            std::uint8_t nontrivial_topology_mask = 0;
            bool raw_universe_pair = false;
        };

        struct RawNameBinding
        {
            std::uint32_t canonical_name = 0;
            std::uint64_t raw_ordinal = 0;
        };

    }

    struct PartitionCanonicalTwoSepCollector::RawCliqueIndex
    {
        struct Incidence
        {
            std::uint64_t factor = 0;
            std::uint64_t endpoint_index = 0;
        };
        struct ExclusionKey
        {
            std::uint64_t factor = 0;
            std::uint64_t first_index = 0;
            std::uint64_t second_index = 0;

            bool operator==(const ExclusionKey &other) const noexcept
            {
                return factor == other.factor && first_index == other.first_index &&
                       second_index == other.second_index;
            }
        };
        struct ExclusionHash
        {
            std::size_t operator()(const ExclusionKey &key) const noexcept
            {
                std::uint64_t value = key.factor * UINT64_C(0x9e3779b97f4a7c15);
                value ^=
                    key.first_index + UINT64_C(0x517cc1b727220a95) + (value << 6u) + (value >> 2u);
                value ^=
                    key.second_index + UINT64_C(0x94d049bb133111eb) + (value << 6u) + (value >> 2u);
                return static_cast<std::size_t>(value ^ (value >> 32u));
            }
        };

        std::vector<std::uint64_t> endpoints;
        std::vector<std::uint64_t> offsets;
        std::vector<Incidence> incidences;
        std::unordered_map<std::uint64_t, std::uint64_t> endpoint_to_group;
        std::unordered_set<ExclusionKey, ExclusionHash> exclusions;

        bool contains(std::uint64_t lo, std::uint64_t hi) const
        {
            const auto first_group = endpoint_to_group.find(lo);
            const auto second_group = endpoint_to_group.find(hi);
            if (first_group == endpoint_to_group.end() || second_group == endpoint_to_group.end())
            {
                return false;
            }
            std::uint64_t left = offsets[first_group->second];
            const std::uint64_t left_end = offsets[first_group->second + 1u];
            std::uint64_t right = offsets[second_group->second];
            const std::uint64_t right_end = offsets[second_group->second + 1u];
            while (left != left_end && right != right_end)
            {
                const Incidence &a = incidences[left];
                const Incidence &b = incidences[right];
                if (a.factor < b.factor)
                {
                    ++left;
                }
                else if (b.factor < a.factor)
                {
                    ++right;
                }
                else
                {
                    std::uint64_t first_index = a.endpoint_index;
                    std::uint64_t second_index = b.endpoint_index;
                    if (second_index < first_index)
                        std::swap(first_index, second_index);
                    if (exclusions.find({a.factor, first_index, second_index}) == exclusions.end())
                    {
                        return true;
                    }
                    ++left;
                    ++right;
                }
            }
            return false;
        }
    };

    std::uint64_t CanonicalRawOrdinalSpan::at(std::uint64_t index) const
    {
        if (data == nullptr || index >= size)
        {
            throw std::out_of_range("canonical raw ordinal span");
        }
        return data[static_cast<std::size_t>(index)];
    }

    PartitionCanonicalTwoSepCollector::PartitionCanonicalTwoSepCollector() = default;
    PartitionCanonicalTwoSepCollector::~PartitionCanonicalTwoSepCollector() = default;
    PartitionCanonicalTwoSepCollector::PartitionCanonicalTwoSepCollector(
        PartitionCanonicalTwoSepCollector &&) noexcept = default;
    PartitionCanonicalTwoSepCollector &PartitionCanonicalTwoSepCollector::operator=(
        PartitionCanonicalTwoSepCollector &&) noexcept = default;

    void PartitionCanonicalTwoSepCollector::push(const CanonicalTwoSepOccurrence &occurrence)
    {
        if (raw_sealed_ || finished_)
        {
            throw std::logic_error("partitioned canonical two-separation collector is sealed");
        }
        if (occurrence.key.lo >= occurrence.key.hi)
        {
            canonical_fail("raw key is not canonical");
        }
        factors_.push_back({occurrence.key, TopologyTwoSep, TopologyTwoSep});
    }

    void PartitionCanonicalTwoSepCollector::push_clique(const CanonicalTwoSepCliqueView &clique)
    {
        if (raw_sealed_ || finished_)
        {
            throw std::logic_error("partitioned canonical two-separation collector is sealed");
        }
        if (clique.endpoint_count < 3u || clique.endpoints == nullptr ||
            clique.full_exclusion_count > clique.endpoint_count ||
            (clique.full_exclusion_count != 0u && clique.full_exclusions == nullptr))
        {
            canonical_fail("raw universe clique shape");
        }
        CanonicalTwoSepCliqueFactor owned;
        owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
        if (clique.full_exclusion_count != 0u)
        {
            owned.full_exclusions.assign(clique.full_exclusions,
                                         clique.full_exclusions + clique.full_exclusion_count);
        }
        owned.block = clique.block;
        owned.tree_node = clique.tree_node;
        for (std::size_t i = 0; i != owned.endpoints.size(); ++i)
        {
            if (i != 0u && owned.endpoints[i - 1u] >= owned.endpoints[i])
            {
                canonical_fail("raw universe clique endpoint order");
            }
        }
        for (std::size_t i = 0; i != owned.full_exclusions.size(); ++i)
        {
            const auto &exception = owned.full_exclusions[i];
            if (exception.first_index >= exception.second_index ||
                exception.second_index >= owned.endpoints.size() ||
                exception.topology_mask_override != 0u ||
                exception.nontrivial_topology_mask != 0u ||
                !spqr_topology::has_zero_reserved_bytes(exception) ||
                (i != 0u &&
                 (owned.full_exclusions[i - 1u].first_index > exception.first_index ||
                  (owned.full_exclusions[i - 1u].first_index == exception.first_index &&
                   owned.full_exclusions[i - 1u].second_index >= exception.second_index))))
            {
                canonical_fail("raw universe clique full exclusion");
            }
        }
        raw_universe_cliques_.push_back(std::move(owned));
    }

    void PartitionCanonicalTwoSepCollector::build_raw_clique_index()
    {
        if (!raw_sealed_ || finished_ || raw_clique_index_ != nullptr)
        {
            throw std::logic_error("raw clique membership index build state");
        }
        std::uint64_t clique_endpoints = 0;
        std::uint64_t clique_exclusions = 0;
        for (const CanonicalTwoSepCliqueFactor &clique : raw_universe_cliques_)
        {
            checked_add(clique_endpoints, clique.endpoints.size(),
                        "raw clique incidence count overflow");
            checked_add(clique_exclusions, clique.full_exclusions.size(),
                        "raw clique exclusion count overflow");
        }
        if (clique_endpoints > std::numeric_limits<std::size_t>::max() ||
            clique_exclusions > std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("raw clique membership index is too large");
        }

        auto index = std::make_unique<RawCliqueIndex>();
        std::unordered_map<std::uint64_t, std::uint64_t> endpoint_counts;
        endpoint_counts.reserve(static_cast<std::size_t>(clique_endpoints));
        index->endpoints.reserve(static_cast<std::size_t>(clique_endpoints));
        for (const CanonicalTwoSepCliqueFactor &clique : raw_universe_cliques_)
        {
            for (std::uint64_t endpoint : clique.endpoints)
            {
                auto [position, inserted] = endpoint_counts.emplace(endpoint, 0u);
                checked_add(position->second, 1u, "raw clique endpoint incidence overflow");
                if (inserted)
                    index->endpoints.push_back(endpoint);
            }
        }
        if (index->endpoints.size() > 1u)
        {
            std::vector<std::uint64_t> scratch(index->endpoints.size());
            stable_radix_u64(index->endpoints, scratch, [](std::uint64_t value) { return value; });
        }
        index->offsets.resize(index->endpoints.size() + 1u, 0u);
        index->endpoint_to_group.reserve(index->endpoints.size());
        for (std::size_t group = 0; group != index->endpoints.size(); ++group)
        {
            index->endpoint_to_group.emplace(index->endpoints[group], group);
            const std::uint64_t count = endpoint_counts.at(index->endpoints[group]);
            checked_add(index->offsets[group + 1u], index->offsets[group],
                        "raw universe incidence prefix overflow");
            checked_add(index->offsets[group + 1u], count,
                        "raw universe incidence prefix overflow");
        }
        if (index->offsets.back() > std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("raw clique incidence payload is too large");
        }
        index->incidences.resize(static_cast<std::size_t>(index->offsets.back()));
        std::vector<std::uint64_t> cursor = index->offsets;
        for (std::size_t factor = 0; factor != raw_universe_cliques_.size(); ++factor)
        {
            const auto &clique = raw_universe_cliques_[factor];
            for (std::size_t endpoint_index = 0; endpoint_index != clique.endpoints.size();
                 ++endpoint_index)
            {
                const std::uint64_t group =
                    index->endpoint_to_group.at(clique.endpoints[endpoint_index]);
                index->incidences[cursor[group]++] = {factor, endpoint_index};
            }
        }
        index->exclusions.reserve(static_cast<std::size_t>(clique_exclusions));
        for (std::size_t factor = 0; factor != raw_universe_cliques_.size(); ++factor)
        {
            for (const auto &exception : raw_universe_cliques_[factor].full_exclusions)
            {
                index->exclusions.insert({factor, exception.first_index, exception.second_index});
            }
        }
        raw_clique_index_ = std::move(index);
    }

    PartitionRawTopologyOverlayCertificate
    PartitionCanonicalTwoSepCollector::merge_raw_overlay(ReducedPartitionTopologyOverlay &&overlay)
    {
        if (!raw_sealed_ || finished_ || raw_overlay_merged_)
        {
            throw std::logic_error("raw topology overlay merge requires one sealed universe");
        }
        const auto &reduced = overlay.certificate_;
        if (reduced.reducer_version != 2u || reduced.raw_nodes != factor_certificate_.raw_nodes ||
            reduced.reduced_pair_factor_count != overlay.pair_factors_.size() ||
            reduced.reduced_clique_factor_count != overlay.clique_factors_.size() ||
            reduced.duplicate_pair_factor_count > reduced.raw_pair_factor_count ||
            reduced.reduced_pair_factor_count !=
                reduced.raw_pair_factor_count - reduced.duplicate_pair_factor_count ||
            reduced.duplicate_clique_factor_count > reduced.raw_clique_factor_count ||
            reduced.reduced_clique_factor_count !=
                reduced.raw_clique_factor_count - reduced.duplicate_clique_factor_count ||
            reduced.duplicate_clique_endpoint_count > reduced.raw_clique_endpoint_count ||
            reduced.reduced_clique_endpoint_count !=
                reduced.raw_clique_endpoint_count - reduced.duplicate_clique_endpoint_count ||
            reduced.duplicate_clique_exception_count > reduced.raw_clique_exception_count ||
            reduced.reduced_clique_exception_count !=
                reduced.raw_clique_exception_count - reduced.duplicate_clique_exception_count ||
            reduced.duplicate_clique_full_exclusion_count >
                reduced.raw_clique_full_exclusion_count ||
            reduced.reduced_clique_full_exclusion_count !=
                reduced.raw_clique_full_exclusion_count -
                    reduced.duplicate_clique_full_exclusion_count)
        {
            canonical_fail("reduced raw overlay certificate");
        }

        std::uint64_t clique_endpoints = 0;
        std::uint64_t clique_exceptions = 0;
        std::uint64_t clique_full_exclusions = 0;
        for (const ReducedRawTopologyClique &clique : overlay.clique_factors_)
        {
            const spqr_topology::RawTopologyCliqueView view{
                clique.endpoints.data(),
                static_cast<std::uint64_t>(clique.endpoints.size()),
                clique.topology_mask,
                clique.nontrivial_topology_mask,
                clique.factor_id,
                clique.exceptions.data(),
                static_cast<std::uint64_t>(clique.exceptions.size())};
            spqr_topology::require_valid(view);
            validate_overlay_mask(clique.topology_mask, clique.nontrivial_topology_mask);
            if (clique.endpoints.back() >= factor_certificate_.raw_nodes)
            {
                canonical_fail("raw topology clique endpoint");
            }
            if (clique.endpoints.size() >
                    std::numeric_limits<std::uint64_t>::max() - clique_endpoints ||
                clique.exceptions.size() >
                    std::numeric_limits<std::uint64_t>::max() - clique_exceptions)
            {
                throw std::overflow_error("raw topology clique certificate overflow");
            }
            clique_endpoints += clique.endpoints.size();
            clique_exceptions += clique.exceptions.size();
            for (const auto &exception : clique.exceptions)
            {
                if (spqr_topology::effective_topology_mask(exception, clique.topology_mask) == 0u)
                {
                    if (clique_full_exclusions == std::numeric_limits<std::uint64_t>::max())
                    {
                        throw std::overflow_error("raw topology full exclusion overflow");
                    }
                    ++clique_full_exclusions;
                }
            }
        }
        if (clique_endpoints != reduced.reduced_clique_endpoint_count ||
            clique_exceptions != reduced.reduced_clique_exception_count ||
            clique_full_exclusions != reduced.reduced_clique_full_exclusion_count)
        {
            canonical_fail("reduced raw clique certificate");
        }

        PartitionRawTopologyOverlayCertificate certificate;
        certificate.merge_version = 2u;
        certificate.raw_pair_factor_count = reduced.raw_pair_factor_count;
        certificate.reduced_pair_factor_count = reduced.reduced_pair_factor_count;
        certificate.duplicate_pair_factor_count = reduced.duplicate_pair_factor_count;
        certificate.raw_clique_factor_count = reduced.raw_clique_factor_count;
        certificate.raw_clique_endpoint_count = reduced.raw_clique_endpoint_count;
        certificate.raw_clique_exception_count = reduced.raw_clique_exception_count;
        certificate.raw_clique_full_exclusion_count = reduced.raw_clique_full_exclusion_count;
        certificate.reduced_clique_factor_count = reduced.reduced_clique_factor_count;
        certificate.reduced_clique_endpoint_count = reduced.reduced_clique_endpoint_count;
        certificate.reduced_clique_exception_count = reduced.reduced_clique_exception_count;
        certificate.reduced_clique_full_exclusion_count =
            reduced.reduced_clique_full_exclusion_count;
        certificate.duplicate_clique_factor_count = reduced.duplicate_clique_factor_count;
        certificate.duplicate_clique_endpoint_count = reduced.duplicate_clique_endpoint_count;
        certificate.duplicate_clique_exception_count = reduced.duplicate_clique_exception_count;
        certificate.duplicate_clique_full_exclusion_count =
            reduced.duplicate_clique_full_exclusion_count;

        if (!overlay.pair_factors_.empty())
        {
            build_raw_clique_index();
        }

        std::vector<RawFactor> merged;
        if (overlay.pair_factors_.size() >
            std::numeric_limits<std::size_t>::max() - factors_.size())
        {
            throw std::length_error("raw topology pair merge is too large");
        }
        merged.reserve(factors_.size() + overlay.pair_factors_.size());
        std::size_t factor_index = 0;
        CanonicalTwoSepKey previous_key{};
        bool have_previous = false;
        for (const spqr_topology::RawTopologyPair &pair : overlay.pair_factors_)
        {
            spqr_topology::require_valid(pair);
            validate_overlay_mask(pair.topology_mask, pair.nontrivial_topology_mask);
            if (pair.hi >= factor_certificate_.raw_nodes)
            {
                canonical_fail("raw topology pair endpoint");
            }
            const CanonicalTwoSepKey key{pair.lo, pair.hi};
            if (have_previous && !(previous_key < key))
            {
                canonical_fail("reduced raw topology pair order");
            }
            while (factor_index != factors_.size() && factors_[factor_index].key < key)
            {
                merged.push_back(factors_[factor_index++]);
            }
            if (factor_index != factors_.size() && factors_[factor_index].key == key)
            {
                RawFactor factor = factors_[factor_index++];
                factor.topology_mask =
                    static_cast<std::uint8_t>(factor.topology_mask | pair.topology_mask);
                factor.nontrivial_topology_mask = static_cast<std::uint8_t>(
                    factor.nontrivial_topology_mask | pair.nontrivial_topology_mask);
                validate_complete_mask(factor.topology_mask, factor.nontrivial_topology_mask);
                merged.push_back(factor);
                ++certificate.matched_pair_factor_count;
            }
            else if (raw_clique_index_ != nullptr && raw_clique_index_->contains(pair.lo, pair.hi))
            {
                RawFactor factor{
                    key, static_cast<std::uint8_t>(TopologyTwoSep | pair.topology_mask),
                    static_cast<std::uint8_t>(TopologyTwoSep | pair.nontrivial_topology_mask),
                    false};
                validate_complete_mask(factor.topology_mask, factor.nontrivial_topology_mask);
                merged.push_back(factor);
                ++certificate.matched_pair_factor_count;
            }
            else
            {
                ++certificate.outside_universe_pair_factor_count;
            }
            previous_key = key;
            have_previous = true;
        }
        merged.insert(merged.end(), factors_.begin() + static_cast<std::ptrdiff_t>(factor_index),
                      factors_.end());
        factors_ = std::move(merged);
        if (certificate.matched_pair_factor_count > certificate.reduced_pair_factor_count ||
            certificate.outside_universe_pair_factor_count !=
                certificate.reduced_pair_factor_count - certificate.matched_pair_factor_count)
        {
            throw std::logic_error("raw topology pair merge counts are inconsistent");
        }

        raw_overlay_cliques_ = std::move(overlay.clique_factors_);
        overlay_certificate_ = certificate;
        raw_overlay_merged_ = true;
        raw_clique_index_.reset();
        return certificate;
    }

    // Finds the 2 separation pairs of SPQR trees, grouped into factors (one clique row stands
    // for many pairs), and checks them.
    namespace
    {

        [[noreturn]] void factor_fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid generic SPQR two-separation view: ") +
                                     detail);
        }

        CanonicalTwoSepKey project_key(const TwoSepNodeProjection &projection,
                                       const spqr_rust::SpqrTreeFlatView::TreeEdgeTwinPoles &pair)
        {
            if (pair.first_pole >= projection.block_nodes ||
                pair.second_pole >= projection.block_nodes)
            {
                factor_fail("mapped pole is outside the block");
            }
            const std::uint64_t first = projection.to_raw_global(projection.state, pair.first_pole);
            const std::uint64_t second =
                projection.to_raw_global(projection.state, pair.second_pole);
            if (first >= projection.raw_nodes || second >= projection.raw_nodes)
            {
                factor_fail("projected pole is outside the raw graph");
            }
            if (projection.invalid_raw(projection.state, first) ||
                projection.invalid_raw(projection.state, second))
            {
                factor_fail("projected pole is generated or trash");
            }
            if (first == second)
                factor_fail("projected poles are not distinct");
            return first < second ? CanonicalTwoSepKey{first, second}
                                  : CanonicalTwoSepKey{second, first};
        }

        template <class KeyOf>
        void factor_stable_radix_u64(std::vector<CanonicalTwoSepKey> &values,
                                     std::vector<CanonicalTwoSepKey> &scratch, const KeyOf &key_of)
        {
            std::array<std::size_t, 256> counts{};
            std::array<std::size_t, 256> offsets{};
            for (unsigned pass = 0; pass != 8; ++pass)
            {
                counts.fill(0);
                const unsigned shift = pass * 8u;
                for (const CanonicalTwoSepKey &value : values)
                {
                    ++counts[static_cast<std::uint8_t>(key_of(value) >> shift)];
                }
                std::size_t next = 0;
                for (std::size_t byte = 0; byte != counts.size(); ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const CanonicalTwoSepKey &value : values)
                {
                    const std::uint8_t byte = static_cast<std::uint8_t>(key_of(value) >> shift);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        template <class T, class KeyOf>
        void stable_radix_values(std::vector<T> &values, std::vector<T> &scratch,
                                 const KeyOf &key_of)
        {
            if (values.size() < 2)
                return;
            // Most skeletons are tiny, so a stable sort is cheaper than eight radix passes there.
            // Order is by second_index, then first_index, so the sort must be stable
            constexpr std::size_t comparison_sort_cutoff = 64u;
            if (values.size() <= comparison_sort_cutoff)
            {
                std::stable_sort(values.begin(), values.end(), [&](const T &left, const T &right)
                                 { return key_of(left) < key_of(right); });
                return;
            }
            scratch.resize(values.size());
            std::array<std::size_t, 256> counts{};
            std::array<std::size_t, 256> offsets{};
            for (unsigned pass = 0; pass != 8; ++pass)
            {
                counts.fill(0);
                const unsigned shift = pass * 8u;
                for (const T &value : values)
                    ++counts[static_cast<std::uint8_t>(key_of(value) >> shift)];
                std::size_t next = 0;
                for (std::size_t byte = 0; byte != counts.size(); ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const T &value : values)
                    scratch[offsets[static_cast<std::uint8_t>(key_of(value) >> shift)]++] = value;
                values.swap(scratch);
            }
        }

        void validate_block_certificate(const TwoSepBlockCertificate &certificate)
        {
            const std::uint64_t expected =
                certificate.tree_nodes == 0 ? 0 : certificate.tree_nodes - 1u;
            bool type_counts_valid = certificate.s_nodes <= certificate.tree_nodes;
            std::uint64_t remaining =
                type_counts_valid ? certificate.tree_nodes - certificate.s_nodes : 0;
            type_counts_valid = type_counts_valid && certificate.p_nodes <= remaining;
            if (type_counts_valid)
                remaining -= certificate.p_nodes;
            type_counts_valid = type_counts_valid && certificate.r_nodes == remaining;
            if (certificate.expected_tree_edges != expected ||
                certificate.reciprocal_pairs != expected ||
                certificate.emitted_occurrences != expected ||
                expected > std::numeric_limits<std::uint64_t>::max() / 2u ||
                certificate.virtual_incidences != expected * 2u || !type_counts_valid ||
                certificate.p_pair_factors != certificate.p_nodes ||
                certificate.s_clique_factors != certificate.s_nodes ||
                certificate.s_clique_exception_count > certificate.s_clique_endpoints ||
                certificate.s_clique_exception_count != certificate.s_clique_full_exclusion_count)
            {
                throw std::runtime_error(
                    "inconsistent generic SPQR two-separation block certificate");
            }
        }

    }

    void CanonicalTwoSepSink::push_clique(const CanonicalTwoSepCliqueView &)
    {
        throw std::logic_error("canonical two-separation sink does not accept clique factors");
    }

    std::uint64_t TwoSepInternalFactorScratch::scratch_bytes() const noexcept
    {
        std::uint64_t total = 0;
        const auto count = [&](std::size_t capacity, std::size_t width)
        {
            if (capacity > std::numeric_limits<std::uint64_t>::max() / width ||
                total > std::numeric_limits<std::uint64_t>::max() -
                            static_cast<std::uint64_t>(capacity) * width)
            {
                total = std::numeric_limits<std::uint64_t>::max();
            }
            else
            {
                total += static_cast<std::uint64_t>(capacity) * width;
            }
        };
        count(projected_.capacity(), sizeof(ProjectedEndpoint));
        count(projected_scratch_.capacity(), sizeof(ProjectedEndpoint));
        count(local_to_sorted_.capacity(), sizeof(std::uint32_t));
        count(endpoints_.capacity(), sizeof(std::uint64_t));
        count(exclusions_.capacity(), sizeof(spqr_topology::RawTopologyCliqueException));
        count(exclusion_scratch_.capacity(), sizeof(spqr_topology::RawTopologyCliqueException));
        return total;
    }

    TwoSepInternalFactorCertificate
    emit_internal_two_sep_factor(const GenericSpqrTreeView &tree, std::uint32_t tree_node,
                                 const TwoSepNodeProjection &projection, std::uint64_t block,
                                 CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &scratch)
    {
        if (tree_node >= tree.tree_nodes || tree.node_types == nullptr)
        {
            factor_fail("internal factor input");
        }
        TwoSepInternalFactorCertificate result;
        const std::uint8_t type = tree.node_types[tree_node];
        if (type == SPQR_NODE_TYPE_R)
        {
            ++result.r_nodes;
            return result;
        }
        if (type != SPQR_NODE_TYPE_S && type != SPQR_NODE_TYPE_P)
        {
            factor_fail("internal factor node type");
        }
        if (tree.mapping_offsets == nullptr || tree.skeleton_node_counts == nullptr ||
            tree.skeleton_offsets == nullptr ||
            (tree.mapping_values != 0 && tree.mappings == nullptr) ||
            projection.to_raw_global == nullptr || projection.invalid_raw == nullptr)
        {
            factor_fail("internal factor columns");
        }

        const std::uint64_t mapping_begin = tree.mapping_offsets[tree_node];
        const std::uint64_t mapping_end = tree.mapping_offsets[tree_node + 1u];
        const std::uint64_t local_count = tree.skeleton_node_counts[tree_node];
        if (mapping_begin > mapping_end || mapping_end > tree.mapping_values ||
            mapping_end - mapping_begin != local_count ||
            local_count > std::numeric_limits<std::uint32_t>::max())
        {
            factor_fail("internal factor mapping range");
        }

        scratch.projected_.clear();
        scratch.projected_.reserve(static_cast<std::size_t>(local_count));
        for (std::uint32_t local = 0; local != static_cast<std::uint32_t>(local_count); ++local)
        {
            const std::uint32_t block_local = tree.mappings[mapping_begin + local];
            if (block_local >= projection.block_nodes)
            {
                factor_fail("internal factor block mapping");
            }
            const std::uint64_t raw = projection.to_raw_global(projection.state, block_local);
            if (raw >= projection.raw_nodes || projection.invalid_raw(projection.state, raw))
            {
                factor_fail("internal factor raw mapping");
            }
            scratch.projected_.push_back({raw, local});
        }
        stable_radix_values(scratch.projected_, scratch.projected_scratch_,
                            [](const TwoSepInternalFactorScratch::ProjectedEndpoint &value)
                            { return value.raw; });

        scratch.endpoints_.resize(static_cast<std::size_t>(local_count));
        scratch.local_to_sorted_.resize(static_cast<std::size_t>(local_count));
        for (std::size_t i = 0; i != scratch.projected_.size(); ++i)
        {
            if (i != 0 && scratch.projected_[i - 1u].raw == scratch.projected_[i].raw)
            {
                factor_fail("internal factor raw endpoints are not unique");
            }
            scratch.endpoints_[i] = scratch.projected_[i].raw;
            scratch.local_to_sorted_[scratch.projected_[i].local] = static_cast<std::uint32_t>(i);
        }

        if (type == SPQR_NODE_TYPE_P)
        {
            ++result.p_nodes;
            if (local_count != 2u)
                factor_fail("P skeleton does not have two poles");
            CanonicalTwoSepOccurrence occurrence;
            occurrence.key = {scratch.endpoints_[0], scratch.endpoints_[1]};
            occurrence.block = block;
            occurrence.child_tree_node = tree_node;
            occurrence.parent_tree_node = tree_node;
            sink.push(occurrence);
            ++result.p_pair_factors;
            return result;
        }

        ++result.s_nodes;
        if (local_count < 3u)
            factor_fail("S skeleton has fewer than three endpoints");
        if (tree.edge_at == nullptr || (tree.skeleton_edges != 0 && tree.edge_state == nullptr))
        {
            factor_fail("S skeleton edge accessor");
        }
        const std::uint64_t edge_begin = tree.skeleton_offsets[tree_node];
        const std::uint64_t edge_end = tree.skeleton_offsets[tree_node + 1u];
        if (edge_begin > edge_end || edge_end > tree.skeleton_edges ||
            edge_end - edge_begin != local_count)
        {
            factor_fail("S skeleton is not a compact cycle");
        }
        scratch.exclusions_.clear();
        scratch.exclusions_.reserve(static_cast<std::size_t>(local_count));
        for (std::uint64_t edge_index = edge_begin; edge_index != edge_end; ++edge_index)
        {
            const GenericSpqrEdge edge = tree.edge_at(tree.edge_state, edge_index);
            if (edge.source >= local_count || edge.target >= local_count ||
                edge.source == edge.target)
            {
                factor_fail("S skeleton edge endpoint");
            }
            if (edge.real_edge == spqr_rust::INVALID_EDGE)
                continue;
            if (scratch.exclusions_.size() >= local_count)
            {
                factor_fail("S skeleton has too many real-edge exclusions");
            }
            std::uint64_t first = scratch.local_to_sorted_[edge.source];
            std::uint64_t second = scratch.local_to_sorted_[edge.target];
            if (second < first)
                std::swap(first, second);
            spqr_topology::RawTopologyCliqueException exception;
            exception.first_index = first;
            exception.second_index = second;
            exception.nontrivial_topology_mask = 0;
            exception.topology_mask_override = 0;
            scratch.exclusions_.push_back(exception);
        }
        stable_radix_values(scratch.exclusions_, scratch.exclusion_scratch_,
                            [](const spqr_topology::RawTopologyCliqueException &value)
                            { return value.second_index; });
        stable_radix_values(scratch.exclusions_, scratch.exclusion_scratch_,
                            [](const spqr_topology::RawTopologyCliqueException &value)
                            { return value.first_index; });
        scratch.exclusions_.erase(std::unique(scratch.exclusions_.begin(),
                                              scratch.exclusions_.end(),
                                              [](const auto &left, const auto &right) {
                                                  return left.first_index == right.first_index &&
                                                         left.second_index == right.second_index;
                                              }),
                                  scratch.exclusions_.end());
        if (scratch.exclusions_.size() > local_count)
        {
            factor_fail("S skeleton full exclusions exceed endpoints");
        }

        CanonicalTwoSepCliqueView clique;
        clique.endpoints = scratch.endpoints_.data();
        clique.endpoint_count = scratch.endpoints_.size();
        clique.full_exclusions = scratch.exclusions_.data();
        clique.full_exclusion_count = scratch.exclusions_.size();
        clique.block = block;
        clique.tree_node = tree_node;
        sink.push_clique(clique);
        ++result.s_clique_factors;
        result.s_clique_endpoints = clique.endpoint_count;
        result.s_clique_exception_count = clique.full_exclusion_count;
        result.s_clique_full_exclusion_count = clique.full_exclusion_count;
        return result;
    }

    TwoSepInternalFactorCertificate emit_internal_two_sep_factor(
        std::uint8_t node_type,
        const spqr_partition_index::spqr_view::BorrowedSpqrSkeleton &skeleton,
        std::uint32_t tree_node, const TwoSepNodeProjection &projection, std::uint64_t block,
        CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &scratch)
    {
        using spqr_partition_index::spqr_view::invalid_id;
        if (!skeleton.valid() || projection.to_raw_global == nullptr ||
            projection.invalid_raw == nullptr)
        {
            factor_fail("internal compact factor input");
        }

        TwoSepInternalFactorCertificate result;
        if (node_type == SPQR_NODE_TYPE_R)
        {
            ++result.r_nodes;
            return result;
        }
        if (node_type != SPQR_NODE_TYPE_S && node_type != SPQR_NODE_TYPE_P)
        {
            factor_fail("internal compact factor node type");
        }

        const std::uint32_t local_count = skeleton.node_count();
        if (skeleton.mapping().size() != local_count)
        {
            factor_fail("internal compact factor mapping range");
        }
        static const bool small_sp = []
        {
            const char *value = std::getenv("BF_DISABLE_SMALL_SP_FACTORS");
            return !(value && value[0] == '1');
        }();
        if (small_sp && ((node_type == SPQR_NODE_TYPE_P && local_count == 2u) ||
                         (node_type == SPQR_NODE_TYPE_S && local_count == 3u)))
        {
            // Fast path for tiny P skeletons and triangle S skeletons, which are most of them after compression.
            // Gives the same output as the general code
            std::array<std::pair<std::uint64_t, std::uint32_t>, 3> projected{};
            for (std::uint32_t local = 0; local != local_count; ++local)
            {
                const auto mapped = skeleton.original(local);
                if (mapped >= projection.block_nodes)
                    factor_fail("internal compact factor block mapping");
                const auto raw = projection.to_raw_global(projection.state, mapped);
                if (raw >= projection.raw_nodes || projection.invalid_raw(projection.state, raw))
                    factor_fail("internal compact factor raw mapping");
                projected[local] = {raw, local};
            }
            const auto compare_swap = [&](unsigned a, unsigned b)
            {
                if (projected[b].first < projected[a].first)
                    std::swap(projected[a], projected[b]);
            };
            compare_swap(0, 1);
            if (local_count == 3u)
            {
                compare_swap(1, 2);
                compare_swap(0, 1);
            }
            std::array<std::uint64_t, 3> endpoints{};
            std::array<std::uint32_t, 3> local_to_sorted{};
            for (std::uint32_t i = 0; i != local_count; ++i)
            {
                if (i && projected[i - 1].first == projected[i].first)
                    factor_fail("internal compact factor raw endpoints are not unique");
                endpoints[i] = projected[i].first;
                local_to_sorted[projected[i].second] = i;
            }
            if (node_type == SPQR_NODE_TYPE_P)
            {
                CanonicalTwoSepOccurrence occurrence;
                occurrence.key = {endpoints[0], endpoints[1]};
                occurrence.block = block;
                occurrence.child_tree_node = occurrence.parent_tree_node = tree_node;
                sink.push(occurrence);
                result.p_nodes = result.p_pair_factors = 1u;
                return result;
            }
            if (skeleton.edge_count() != 3u)
                factor_fail("compact S skeleton is not a cycle");
            unsigned excluded = 0u;
            for (std::uint32_t i = 0; i != 3u; ++i)
            {
                const auto edge = skeleton.edge(i);
                if (edge.source >= 3u || edge.target >= 3u || edge.source == edge.target)
                    factor_fail("compact S skeleton edge endpoint");
                if (edge.real_edge == invalid_id)
                    continue;
                auto a = local_to_sorted[edge.source], b = local_to_sorted[edge.target];
                if (b < a)
                    std::swap(a, b);
                excluded |= 1u << (a == 0u ? b - 1u : 2u);
            }
            std::array<spqr_topology::RawTopologyCliqueException, 3> exclusions{};
            std::uint32_t count = 0u;
            for (unsigned pair = 0; pair != 3u; ++pair)
                if (excluded & (1u << pair))
                {
                    auto &exception = exclusions[count++];
                    exception.first_index = pair == 2u ? 1u : 0u;
                    exception.second_index = pair == 0u ? 1u : 2u;
                    exception.topology_mask_override = 0u;
                }
            CanonicalTwoSepCliqueView clique;
            clique.endpoints = endpoints.data();
            clique.endpoint_count = 3u;
            clique.full_exclusions = exclusions.data();
            clique.full_exclusion_count = count;
            clique.block = block;
            clique.tree_node = tree_node;
            sink.push_clique(clique);
            result.s_nodes = result.s_clique_factors = 1u;
            result.s_clique_endpoints = 3u;
            result.s_clique_exception_count = result.s_clique_full_exclusion_count = count;
            return result;
        }
        scratch.projected_.clear();
        scratch.projected_.reserve(local_count);
        for (std::uint32_t local = 0u; local != local_count; ++local)
        {
            const std::uint32_t block_local = skeleton.mapping().at(local);
            if (block_local >= projection.block_nodes)
            {
                factor_fail("internal compact factor block mapping");
            }
            const std::uint64_t raw = projection.to_raw_global(projection.state, block_local);
            if (raw >= projection.raw_nodes || projection.invalid_raw(projection.state, raw))
            {
                factor_fail("internal compact factor raw mapping");
            }
            scratch.projected_.push_back({raw, local});
        }
        stable_radix_values(scratch.projected_, scratch.projected_scratch_,
                            [](const TwoSepInternalFactorScratch::ProjectedEndpoint &value)
                            { return value.raw; });

        scratch.endpoints_.resize(local_count);
        scratch.local_to_sorted_.resize(local_count);
        for (std::size_t i = 0u; i != scratch.projected_.size(); ++i)
        {
            if (i != 0u && scratch.projected_[i - 1u].raw == scratch.projected_[i].raw)
            {
                factor_fail("internal compact factor raw endpoints are not unique");
            }
            scratch.endpoints_[i] = scratch.projected_[i].raw;
            scratch.local_to_sorted_[scratch.projected_[i].local] = static_cast<std::uint32_t>(i);
        }

        if (node_type == SPQR_NODE_TYPE_P)
        {
            ++result.p_nodes;
            if (local_count != 2u)
            {
                factor_fail("compact P skeleton does not have two poles");
            }
            CanonicalTwoSepOccurrence occurrence;
            occurrence.key = {scratch.endpoints_[0], scratch.endpoints_[1]};
            occurrence.block = block;
            occurrence.child_tree_node = tree_node;
            occurrence.parent_tree_node = tree_node;
            sink.push(occurrence);
            ++result.p_pair_factors;
            return result;
        }

        ++result.s_nodes;
        if (local_count < 3u || skeleton.edge_count() != local_count)
        {
            factor_fail("compact S skeleton is not a cycle");
        }
        scratch.exclusions_.clear();
        scratch.exclusions_.reserve(local_count);
        for (std::uint32_t local_edge = 0u; local_edge != skeleton.edge_count(); ++local_edge)
        {
            const auto &edge = skeleton.edges().at(local_edge);
            if (edge.source >= local_count || edge.target >= local_count ||
                edge.source == edge.target)
            {
                factor_fail("compact S skeleton edge endpoint");
            }
            if (edge.real_edge == invalid_id)
                continue;
            if (scratch.exclusions_.size() >= local_count)
            {
                factor_fail("compact S skeleton has too many real-edge exclusions");
            }
            std::uint64_t first = scratch.local_to_sorted_[edge.source];
            std::uint64_t second = scratch.local_to_sorted_[edge.target];
            if (second < first)
                std::swap(first, second);
            spqr_topology::RawTopologyCliqueException exception;
            exception.first_index = first;
            exception.second_index = second;
            exception.nontrivial_topology_mask = 0u;
            exception.topology_mask_override = 0u;
            scratch.exclusions_.push_back(exception);
        }
        stable_radix_values(scratch.exclusions_, scratch.exclusion_scratch_,
                            [](const spqr_topology::RawTopologyCliqueException &value)
                            { return value.second_index; });
        stable_radix_values(scratch.exclusions_, scratch.exclusion_scratch_,
                            [](const spqr_topology::RawTopologyCliqueException &value)
                            { return value.first_index; });
        scratch.exclusions_.erase(std::unique(scratch.exclusions_.begin(),
                                              scratch.exclusions_.end(),
                                              [](const auto &left, const auto &right) {
                                                  return left.first_index == right.first_index &&
                                                         left.second_index == right.second_index;
                                              }),
                                  scratch.exclusions_.end());
        if (scratch.exclusions_.size() > local_count)
        {
            factor_fail("compact S skeleton full exclusions exceed endpoints");
        }

        CanonicalTwoSepCliqueView clique;
        clique.endpoints = scratch.endpoints_.data();
        clique.endpoint_count = scratch.endpoints_.size();
        clique.full_exclusions = scratch.exclusions_.data();
        clique.full_exclusion_count = scratch.exclusions_.size();
        clique.block = block;
        clique.tree_node = tree_node;
        sink.push_clique(clique);
        ++result.s_clique_factors;
        result.s_clique_endpoints = clique.endpoint_count;
        result.s_clique_exception_count = clique.full_exclusion_count;
        result.s_clique_full_exclusion_count = clique.full_exclusion_count;
        return result;
    }

    TwoSepBlockCertificate CanonicalTwoSepFactorView::visit(const TwoSepNodeProjection &projection,
                                                            CanonicalTwoSepSink &sink) const
    {
        spqr_rust::TwinPoleValidationScratch twin_scratch;
        TwoSepInternalFactorScratch internal_scratch;
        return visit(projection, sink, twin_scratch, internal_scratch);
    }

    TwoSepBlockCertificate
    CanonicalTwoSepFactorView::visit(const TwoSepNodeProjection &projection,
                                     CanonicalTwoSepSink &sink,
                                     spqr_rust::TwinPoleValidationScratch &twin_scratch) const
    {
        TwoSepInternalFactorScratch internal_scratch;
        return visit(projection, sink, twin_scratch, internal_scratch);
    }

    TwoSepBlockCertificate
    CanonicalTwoSepFactorView::visit(const TwoSepNodeProjection &projection,
                                     CanonicalTwoSepSink &sink,
                                     spqr_rust::TwinPoleValidationScratch &scratch,
                                     TwoSepInternalFactorScratch &internal_scratch) const
    {

        if (projection.to_raw_global == nullptr || projection.invalid_raw == nullptr ||
            projection.block_nodes == 0 || projection.raw_nodes == 0)
        {
            factor_fail("raw node projection is incomplete");
        }

        const std::uint32_t tree_nodes =
            checked_u32(tree_.tree_nodes, "tree node count exceeds the live ABI");
        spqr_rust::SpqrTreeFlatView flat(
            tree_nodes, tree_.root, tree_.node_types, tree_.parents, nullptr, nullptr, 0,
            tree_.skeleton_offsets, nullptr,
            checked_u32(tree_.skeleton_edges, "skeleton edge count exceeds the live ABI"),
            tree_.skeleton_node_counts, tree_.mapping_offsets, tree_.mappings,
            checked_u32(tree_.mapping_values, "mapping value count exceeds the live ABI"), nullptr,
            0);

        const auto edge_at = [&](std::uint32_t index)
        {
            const GenericSpqrEdge edge = tree_.edge_at(tree_.edge_state, index);
            return spqr_rust::SpqrTreeFlatView::TwinPoleEdge{
                edge.source,     edge.target,         edge.real_edge,
                edge.virtual_id, edge.twin_tree_node, edge.twin_edge_index};
        };
        const auto certificate = flat.forEachTreeEdgeTwinPolesFromAccessor(
            scratch, edge_at, [&](const auto &pair) { (void)project_key(projection, pair); },
            [&](const auto &pair)
            {
                CanonicalTwoSepOccurrence occurrence;
                occurrence.key = project_key(projection, pair);
                occurrence.block = block_;
                occurrence.child_tree_node = pair.child_tree_node;
                occurrence.parent_tree_node = pair.parent_tree_node;
                occurrence.child_edge_index = pair.child_local_edge_index;
                occurrence.parent_edge_index = pair.parent_local_edge_index;
                sink.push(occurrence);
            });

        TwoSepBlockCertificate result;
        result.block = block_;
        result.tree_nodes = tree_nodes;
        result.expected_tree_edges = static_cast<std::uint64_t>(tree_nodes) - 1u;
        result.real_incidences = certificate.real_incidences;
        result.virtual_incidences = certificate.virtual_incidences;
        result.reciprocal_pairs = certificate.reciprocal_pairs;
        result.emitted_occurrences = certificate.emitted_pairs;
        for (std::uint32_t node = 0; node != tree_nodes; ++node)
        {
            const TwoSepInternalFactorCertificate internal = emit_internal_two_sep_factor(
                tree_, node, projection, block_, sink, internal_scratch);
            add(result.s_nodes, internal.s_nodes, "too many S nodes");
            add(result.p_nodes, internal.p_nodes, "too many P nodes");
            add(result.r_nodes, internal.r_nodes, "too many R nodes");
            add(result.p_pair_factors, internal.p_pair_factors, "too many P pair factors");
            add(result.s_clique_factors, internal.s_clique_factors, "too many S clique factors");
            add(result.s_clique_endpoints, internal.s_clique_endpoints,
                "too many S clique endpoints");
            add(result.s_clique_exception_count, internal.s_clique_exception_count,
                "too many S clique exceptions");
            add(result.s_clique_full_exclusion_count, internal.s_clique_full_exclusion_count,
                "too many S clique full exclusions");
        }
        validate_block_certificate(result);
        return result;
    }

    void CanonicalTwoSepVectorCollector::push(const CanonicalTwoSepOccurrence &occurrence)
    {
        if (sealed_)
        {
            throw std::logic_error("raw two-separation collector is sealed");
        }
        if (occurrence.key.lo >= occurrence.key.hi)
        {
            throw std::runtime_error("raw two-separation key is not canonical");
        }
        keys_.push_back(occurrence.key);
    }

    void CanonicalTwoSepVectorCollector::push_clique(const CanonicalTwoSepCliqueView &clique)
    {
        if (sealed_)
        {
            throw std::logic_error("raw two-separation collector is sealed");
        }
        if (clique.endpoint_count < 2u || clique.endpoints == nullptr ||
            clique.full_exclusion_count > clique.endpoint_count ||
            (clique.full_exclusion_count != 0 && clique.full_exclusions == nullptr))
        {
            throw std::runtime_error("invalid raw two-separation clique");
        }
        CanonicalTwoSepCliqueFactor owned;
        owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
        if (clique.full_exclusion_count != 0)
        {
            owned.full_exclusions.assign(clique.full_exclusions,
                                         clique.full_exclusions + clique.full_exclusion_count);
        }
        owned.block = clique.block;
        owned.tree_node = clique.tree_node;
        for (std::size_t i = 0; i != owned.endpoints.size(); ++i)
        {
            if (i != 0 && owned.endpoints[i - 1u] >= owned.endpoints[i])
            {
                throw std::runtime_error(
                    "raw two-separation clique endpoints are not sorted unique");
            }
        }
        for (std::size_t i = 0; i != owned.full_exclusions.size(); ++i)
        {
            const auto &exception = owned.full_exclusions[i];
            if (exception.first_index >= exception.second_index ||
                exception.second_index >= owned.endpoints.size() ||
                exception.topology_mask_override != 0 || exception.nontrivial_topology_mask != 0 ||
                !spqr_topology::has_zero_reserved_bytes(exception) ||
                (i != 0 &&
                 (owned.full_exclusions[i - 1u].first_index > exception.first_index ||
                  (owned.full_exclusions[i - 1u].first_index == exception.first_index &&
                   owned.full_exclusions[i - 1u].second_index >= exception.second_index))))
            {
                throw std::runtime_error("invalid raw two-separation clique full exclusion");
            }
        }
        cliques_.push_back(std::move(owned));
    }

}

// Finds the 2 separation pairs of SPQR trees in big graphs, grouped into factors
// (one clique row stands for many pairs).
namespace haplobubble::query64
{
    namespace
    {
        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid 64-bit query SPQR factor view: ") +
                                     detail);
        }
        void add(std::uint64_t &total, std::uint64_t value, const char *detail)
        {
            if (value > UINT64_MAX - total)
                throw std::overflow_error(detail);
            total += value;
        }
        CanonicalTwoSepKey project_key(const TwoSepNodeProjection &projection,
                                       const TreeEdgeTwinPoles &pair)
        {
            if (pair.first_pole >= projection.block_nodes ||
                pair.second_pole >= projection.block_nodes)
                fail("mapped pole is outside the block");
            const auto first = projection.to_raw_global(projection.state, pair.first_pole);
            const auto second = projection.to_raw_global(projection.state, pair.second_pole);
            if (first >= projection.raw_nodes || second >= projection.raw_nodes)
                fail("projected pole is outside the raw graph");
            if (projection.invalid_raw(projection.state, first) ||
                projection.invalid_raw(projection.state, second))
                fail("projected pole is generated or trash");
            if (first == second)
                fail("projected poles are not distinct");
            return first < second ? CanonicalTwoSepKey{first, second}
                                  : CanonicalTwoSepKey{second, first};
        }
        GenericSpqrEdge owned_edge_at(const void *state, std::uint64_t index)
        {
            const auto e = static_cast<const storage::Tree *>(state)->skeleton_edges.at(index);
            return {e.source,     e.target,         e.real_edge,
                    e.virtual_id, e.twin_tree_node, e.twin_edge_index};
        }
        GenericSpqrEdge narrow_edge_at(const void *state, std::uint64_t index)
        {
            const auto &tree = *static_cast<const haplobubble::GenericSpqrTreeView *>(state);
            const auto e = tree.edge_at(tree.edge_state, index);
            return {e.source,
                    e.target,
                    e.real_edge == no_id ? no_edge : std::uint64_t(e.real_edge),
                    e.virtual_id == no_id ? no_edge : std::uint64_t(e.virtual_id),
                    e.twin_tree_node,
                    e.twin_edge_index};
        }
        struct OffsetAccess
        {
            storage::OffsetColumn column;
            std::uint64_t operator[](std::uint64_t i) const { return column.at(i); }
        };
        template <class T, class KeyOf>
        void stable_radix_values(std::vector<T> &values, std::vector<T> &scratch,
                                 const KeyOf &key_of)
        {
            if (values.size() < 2)
                return;
            // small vectors use a stable sort, because radix setup costs more than the work for them
            // keys are second index, then first index, so the sort must be stable
            constexpr std::size_t comparison_sort_cutoff = 64u;
            if (values.size() <= comparison_sort_cutoff)
            {
                std::stable_sort(values.begin(), values.end(), [&](const T &left, const T &right)
                                 { return key_of(left) < key_of(right); });
                return;
            }
            scratch.resize(values.size());
            std::array<std::size_t, 256> counts{};
            std::array<std::size_t, 256> offsets{};
            for (unsigned pass = 0; pass != 8; ++pass)
            {
                counts.fill(0);
                const unsigned shift = pass * 8u;
                for (const T &value : values)
                    ++counts[static_cast<std::uint8_t>(key_of(value) >> shift)];
                std::size_t next = 0;
                for (std::size_t byte = 0; byte != counts.size(); ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const T &value : values)
                    scratch[offsets[static_cast<std::uint8_t>(key_of(value) >> shift)]++] = value;
                values.swap(scratch);
            }
        }

        void validate_block_certificate(const TwoSepBlockCertificate &certificate)
        {
            const std::uint64_t expected =
                certificate.tree_nodes == 0 ? 0 : certificate.tree_nodes - 1u;
            bool type_counts_valid = certificate.s_nodes <= certificate.tree_nodes;
            std::uint64_t remaining =
                type_counts_valid ? certificate.tree_nodes - certificate.s_nodes : 0;
            type_counts_valid = type_counts_valid && certificate.p_nodes <= remaining;
            if (type_counts_valid)
                remaining -= certificate.p_nodes;
            type_counts_valid = type_counts_valid && certificate.r_nodes == remaining;
            if (certificate.expected_tree_edges != expected ||
                certificate.reciprocal_pairs != expected ||
                certificate.emitted_occurrences != expected ||
                expected > std::numeric_limits<std::uint64_t>::max() / 2u ||
                certificate.virtual_incidences != expected * 2u || !type_counts_valid ||
                certificate.p_pair_factors != certificate.p_nodes ||
                certificate.s_clique_factors != certificate.s_nodes ||
                certificate.s_clique_exception_count > certificate.s_clique_endpoints ||
                certificate.s_clique_exception_count != certificate.s_clique_full_exclusion_count)
            {
                throw std::runtime_error(
                    "inconsistent generic SPQR two-separation block certificate");
            }
        }

    }

    GenericSpqrTreeView borrow_owned_generic_spqr_tree(const storage::Tree &d)
    {
        const auto reader = storage::TreeReader::bind_owned(d);
        if (d.mapped_edges)
        {
            GenericSpqrTreeView result;
            result.tree_nodes = reader.tree_node_count();
            result.root = reader.root();
            result.logical_tree = std::make_shared<storage::TreeReader>(reader);
            result.parents = result.logical_tree->node_parents().data();
            return result;
        }
        return {d.node_types.size(),
                d.root,
                d.node_parents.data(),
                d.skeleton_node_counts.data(),
                {nullptr, d.skeleton_offsets.data(), d.skeleton_offsets.size()},
                {nullptr, d.mapping_offsets.data(), d.mapping_offsets.size()},
                d.mappings.data(),
                d.skeleton_edges.size(),
                d.mappings.size(),
                &d,
                owned_edge_at,
                d.node_types.data()};
    }
    GenericSpqrTreeView borrow_narrow_generic_spqr_tree(const haplobubble::GenericSpqrTreeView &d)
    {
        (void)storage::count32(d.tree_nodes);
        if (d.skeleton_edges && (!d.edge_at || !d.edge_state))
            fail("narrow edge backing");
        return {d.tree_nodes,
                d.root,
                d.parents,
                d.skeleton_node_counts,
                {d.skeleton_offsets, nullptr, d.tree_nodes + 1u},
                {d.mapping_offsets, nullptr, d.tree_nodes + 1u},
                d.mappings,
                d.skeleton_edges,
                d.mapping_values,
                &d,
                narrow_edge_at,
                d.node_types};
    }
    GenericSpqrTreeView borrow_compact_generic_spqr_tree(const storage::TreeReader &d)
    {
        if (!d.valid() || !d.compact_backed())
            fail("logical backing must be a prepared compact reader");
        GenericSpqrTreeView result;
        result.tree_nodes = d.tree_node_count();
        result.root = d.root();
        result.logical_tree = std::make_shared<storage::TreeReader>(d.private_reader());
        result.parents = result.logical_tree->node_parents().data();
        return result;
    }

    TwoSepInternalFactorCertificate
    emit_internal_two_sep_factor(const GenericSpqrTreeView &tree, std::uint32_t tree_node,
                                 const TwoSepNodeProjection &projection, std::uint64_t block,
                                 CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &scratch)
    {
        (void)storage::count32(tree.tree_nodes);
        if (tree_node >= tree.tree_nodes || (!tree.logical_tree && tree.node_types == nullptr))
        {
            fail("internal factor input");
        }
        TwoSepInternalFactorCertificate result;
        const std::uint8_t type = tree.logical_tree ? tree.logical_tree->node_type(tree_node)
                                                    : tree.node_types[tree_node];
        if (type == SPQR_NODE_TYPE_R)
        {
            ++result.r_nodes;
            return result;
        }
        if (type != SPQR_NODE_TYPE_S && type != SPQR_NODE_TYPE_P)
        {
            fail("internal factor node type");
        }
        std::optional<storage::SkeletonReader> logical;
        if (tree.logical_tree)
            logical.emplace(tree.logical_tree->skeleton(tree_node));
        if ((!logical && (tree.mapping_offsets.size != tree.tree_nodes + 1u ||
                          tree.skeleton_node_counts == nullptr ||
                          tree.skeleton_offsets.size != tree.tree_nodes + 1u ||
                          (tree.mapping_values != 0 && tree.mappings == nullptr))) ||
            projection.to_raw_global == nullptr || projection.invalid_raw == nullptr)
        {
            fail("internal factor columns");
        }

        const std::uint64_t mapping_begin = logical ? 0 : tree.mapping_offsets.at(tree_node);
        const std::uint64_t mapping_end =
            logical ? logical->mapping().size() : tree.mapping_offsets.at(tree_node + 1u);
        const std::uint64_t local_count =
            logical ? logical->node_count() : tree.skeleton_node_counts[tree_node];
        if (mapping_begin > mapping_end || (!logical && mapping_end > tree.mapping_values) ||
            mapping_end - mapping_begin != local_count ||
            local_count > std::numeric_limits<std::uint32_t>::max())
        {
            fail("internal factor mapping range");
        }

        scratch.projected_.clear();
        scratch.projected_.reserve(storage::allocation_count(local_count, scratch.projected_));
        for (std::uint32_t local = 0; local != storage::count32(local_count); ++local)
        {
            const std::uint32_t block_local =
                logical ? logical->mapping().at(local) : tree.mappings[mapping_begin + local];
            if (block_local >= projection.block_nodes)
            {
                fail("internal factor block mapping");
            }
            const std::uint64_t raw = projection.to_raw_global(projection.state, block_local);
            if (raw >= projection.raw_nodes || projection.invalid_raw(projection.state, raw))
            {
                fail("internal factor raw mapping");
            }
            scratch.projected_.push_back({raw, local});
        }
        stable_radix_values(scratch.projected_, scratch.projected_scratch_,
                            [](const TwoSepInternalFactorScratch::ProjectedEndpoint &value)
                            { return value.raw; });

        scratch.endpoints_.resize(storage::allocation_count(local_count, scratch.endpoints_));
        scratch.local_to_sorted_.resize(
            storage::allocation_count(local_count, scratch.local_to_sorted_));
        for (std::size_t i = 0; i != scratch.projected_.size(); ++i)
        {
            if (i != 0 && scratch.projected_[i - 1u].raw == scratch.projected_[i].raw)
            {
                fail("internal factor raw endpoints are not unique");
            }
            scratch.endpoints_[i] = scratch.projected_[i].raw;
            scratch.local_to_sorted_[scratch.projected_[i].local] = storage::id32(i);
        }

        if (type == SPQR_NODE_TYPE_P)
        {
            ++result.p_nodes;
            if (local_count != 2u)
                fail("P skeleton does not have two poles");
            CanonicalTwoSepOccurrence occurrence;
            occurrence.key = {scratch.endpoints_[0], scratch.endpoints_[1]};
            occurrence.block = block;
            occurrence.child_tree_node = tree_node;
            occurrence.parent_tree_node = tree_node;
            sink.push(occurrence);
            ++result.p_pair_factors;
            return result;
        }

        ++result.s_nodes;
        if (local_count < 3u)
            fail("S skeleton has fewer than three endpoints");
        if (!logical &&
            (tree.edge_at == nullptr || (tree.skeleton_edges != 0 && tree.edge_state == nullptr)))
        {
            fail("S skeleton edge accessor");
        }
        const std::uint64_t edge_begin = logical ? 0 : tree.skeleton_offsets.at(tree_node);
        const std::uint64_t edge_end =
            logical ? logical->edge_count() : tree.skeleton_offsets.at(tree_node + 1u);
        if (edge_begin > edge_end || (!logical && edge_end > tree.skeleton_edges) ||
            edge_end - edge_begin != local_count)
        {
            fail("S skeleton is not a compact cycle");
        }
        scratch.exclusions_.clear();
        scratch.exclusions_.reserve(storage::allocation_count(local_count, scratch.exclusions_));
        for (std::uint64_t edge_index = edge_begin; edge_index != edge_end; ++edge_index)
        {
            const auto read_edge = [&]() -> GenericSpqrEdge
            {
                if (!logical)
                    return tree.edge_at(tree.edge_state, edge_index);
                const auto e = logical->edge(storage::count32(edge_index));
                return {e.source,     e.target,         e.real_edge,
                        e.virtual_id, e.twin_tree_node, e.twin_edge_index};
            };
            const GenericSpqrEdge edge = read_edge();
            if (edge.source >= local_count || edge.target >= local_count ||
                edge.source == edge.target)
            {
                fail("S skeleton edge endpoint");
            }
            if (edge.real_edge == no_edge)
                continue;
            if (scratch.exclusions_.size() >= local_count)
            {
                fail("S skeleton has too many real-edge exclusions");
            }
            std::uint64_t first = scratch.local_to_sorted_[edge.source];
            std::uint64_t second = scratch.local_to_sorted_[edge.target];
            if (second < first)
                std::swap(first, second);
            spqr_topology::RawTopologyCliqueException exception;
            exception.first_index = first;
            exception.second_index = second;
            exception.nontrivial_topology_mask = 0;
            exception.topology_mask_override = 0;
            scratch.exclusions_.push_back(exception);
        }
        stable_radix_values(scratch.exclusions_, scratch.exclusion_scratch_,
                            [](const spqr_topology::RawTopologyCliqueException &value)
                            { return value.second_index; });
        stable_radix_values(scratch.exclusions_, scratch.exclusion_scratch_,
                            [](const spqr_topology::RawTopologyCliqueException &value)
                            { return value.first_index; });
        scratch.exclusions_.erase(std::unique(scratch.exclusions_.begin(),
                                              scratch.exclusions_.end(),
                                              [](const auto &left, const auto &right) {
                                                  return left.first_index == right.first_index &&
                                                         left.second_index == right.second_index;
                                              }),
                                  scratch.exclusions_.end());
        if (scratch.exclusions_.size() > local_count)
        {
            fail("S skeleton full exclusions exceed endpoints");
        }

        CanonicalTwoSepCliqueView clique;
        clique.endpoints = scratch.endpoints_.data();
        clique.endpoint_count = scratch.endpoints_.size();
        clique.full_exclusions = scratch.exclusions_.data();
        clique.full_exclusion_count = scratch.exclusions_.size();
        clique.block = block;
        clique.tree_node = tree_node;
        sink.push_clique(clique);
        ++result.s_clique_factors;
        result.s_clique_endpoints = clique.endpoint_count;
        result.s_clique_exception_count = clique.full_exclusion_count;
        result.s_clique_full_exclusion_count = clique.full_exclusion_count;
        return result;
    }

    TwinPoleTraversalCertificate
    visit_tree_edge_twin_poles(const GenericSpqrTreeView &tree,
                               spqr_rust::TwinPoleValidationScratch &scratch,
                               const std::function<void(const TreeEdgeTwinPoles &)> &validate,
                               const std::function<void(const TreeEdgeTwinPoles &)> &callback)
    {
        if (tree.logical_tree)
        {
            auto reader = tree.logical_tree->private_reader();
            if ((!reader.compact_backed() && !reader.mapped_wide_backed()) ||
                reader.tree_node_count() != tree.tree_nodes || reader.root() != tree.root)
                fail("compact twin-pole binding");
            const auto nodes = reader.tree_node_count();
            const auto root = reader.root();
            if (!nodes || reader.raw_parent(root) != no_id || !reader.has_transient_parent_edges())
                fail("compact rooted schedule");
            scratch.reset(0);
            const auto pair_at = [&](std::uint32_t child)
            {
                const auto parent = reader.raw_parent(child);
                if (parent >= nodes || parent == child)
                    fail("compact parent domain");
                const auto local = reader.transient_parent_edge(child),
                           twin = reader.transient_parent_twin_edge(child);
                const auto a = reader.skeleton(child);
                const auto b = reader.skeleton(parent);
                const auto e = a.edge(local), back = b.edge(twin);
                if (e.real_edge != no_edge || back.real_edge != no_edge ||
                    e.twin_tree_node != parent || back.twin_tree_node != child ||
                    e.twin_edge_index != twin || back.twin_edge_index != local ||
                    e.virtual_id != back.virtual_id)
                    fail("compact reciprocal virtual edge");
                const auto first = a.original(e.source), second = a.original(e.target);
                const auto x = b.original(back.source), y = b.original(back.target);
                if (first == second ||
                    !((first == x && second == y) || (first == y && second == x)))
                    fail("compact mapped twin poles");
                return TreeEdgeTwinPoles{child, parent, local, twin, first, second};
            };
            TwinPoleTraversalCertificate result;
            result.real_incidences = reader.logical_real_incidences();
            for (std::uint32_t n = 0; n < nodes; ++n)
                if (n != root)
                {
                    (void)pair_at(n);
                    result.virtual_incidences += 2;
                    ++result.reciprocal_pairs;
                }
            for (std::uint32_t n = 0; n < nodes; ++n)
                if (n != root)
                    validate(pair_at(n));
            for (std::uint32_t n = 0; n < nodes; ++n)
                if (n != root)
                {
                    callback(pair_at(n));
                    ++result.emitted_pairs;
                }
            return result;
        }
        const auto numNodes = storage::count32(tree.tree_nodes);
        const auto root = tree.root;
        const auto nodeParents = tree.parents;
        const auto skeletonNumNodes = tree.skeleton_node_counts;
        const auto nodeMapping = tree.mappings;
        const auto numSkeletonEdges = tree.skeleton_edges;
        const auto numNodeMapping = tree.mapping_values;
        if (numSkeletonEdges > std::numeric_limits<std::size_t>::max() ||
            numNodeMapping > std::numeric_limits<std::size_t>::max())
            fail("host address domain");
        const bool haveSkeletonOffsets =
            tree.skeleton_offsets.size == std::uint64_t(numNodes) + 1u &&
            bool(tree.skeleton_offsets.narrow) != bool(tree.skeleton_offsets.wide);
        const bool haveMappingOffsets =
            tree.mapping_offsets.size == std::uint64_t(numNodes) + 1u &&
            bool(tree.mapping_offsets.narrow) != bool(tree.mapping_offsets.wide);
        if (numNodes != 0 && (!haveSkeletonOffsets || !haveMappingOffsets))
            fail("offset backing");
        if (numSkeletonEdges != 0 && (!tree.edge_state || !tree.edge_at))
            fail("edge backing");
        const OffsetAccess skeletonOffsets{tree.skeleton_offsets},
            nodeMappingOffsets{tree.mapping_offsets};
        const auto edgeAt = [&](std::uint64_t i) { return tree.edge_at(tree.edge_state, i); };
        constexpr auto INVALID_TREE_NODE = no_id;
        TwinPoleTraversalCertificate certificate;
        if (numNodes == 0)
        {
            if (numSkeletonEdges != 0 || numNodeMapping != 0)
            {
                throw std::runtime_error("empty SPQR flat view has non-empty skeleton storage");
            }
            scratch.reset(0);
            return certificate;
        }
        if (root >= numNodes || nodeParents == nullptr || !haveSkeletonOffsets ||
            skeletonNumNodes == nullptr || !haveMappingOffsets)
        {
            throw std::runtime_error("SPQR flat twin-pole view is missing required tree columns");
        }
        if (numNodeMapping != 0 && nodeMapping == nullptr)
        {
            throw std::runtime_error(
                "SPQR flat twin-pole view is missing required payload columns");
        }
        if (skeletonOffsets[0] != 0 || nodeMappingOffsets[0] != 0)
        {
            throw std::runtime_error("SPQR flat twin-pole offsets do not start at zero");
        }

        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode)
        {
            const uint64_t skeletonBegin = skeletonOffsets[treeNode];
            const uint64_t skeletonEnd = skeletonOffsets[treeNode + 1];
            const uint64_t mappingBegin = nodeMappingOffsets[treeNode];
            const uint64_t mappingEnd = nodeMappingOffsets[treeNode + 1];
            if (skeletonEnd < skeletonBegin || skeletonEnd > numSkeletonEdges ||
                mappingEnd < mappingBegin || mappingEnd > numNodeMapping)
            {
                throw std::runtime_error(
                    "SPQR flat twin-pole offsets are not monotone and bounded");
            }
            storage::count32(skeletonEnd - skeletonBegin);
            if (mappingEnd - mappingBegin != skeletonNumNodes[treeNode])
            {
                throw std::runtime_error(
                    "SPQR flat twin-pole node mapping has the wrong local size");
            }
        }
        if (skeletonOffsets[numNodes] != numSkeletonEdges ||
            nodeMappingOffsets[numNodes] != numNodeMapping)
        {
            throw std::runtime_error("SPQR flat twin-pole offsets do not cover their payloads");
        }

        const uint32_t rootParent = nodeParents[root];
        if (rootParent != INVALID_TREE_NODE && rootParent != root)
        {
            throw std::runtime_error("SPQR flat twin-pole root has a non-root parent");
        }
        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode)
        {
            if (treeNode == root)
                continue;
            const uint32_t parent = nodeParents[treeNode];
            if (parent >= numNodes || parent == treeNode)
            {
                throw std::runtime_error("SPQR flat twin-pole tree has an invalid parent");
            }
        }

        scratch.reset(numNodes);
        scratch.parentState[root] = 2;
        for (uint32_t start = 0; start < numNodes; ++start)
        {
            if (scratch.parentState[start] == 2)
                continue;
            scratch.parentPath.clear();
            uint32_t current = start;
            while (current != root && scratch.parentState[current] == 0)
            {
                scratch.parentState[current] = 1;
                scratch.parentPath.push_back(current);
                current = nodeParents[current];
            }
            if (current != root && scratch.parentState[current] == 1)
            {
                throw std::runtime_error("SPQR flat twin-pole parent relation contains a cycle");
            }
            if (current != root && scratch.parentState[current] != 2)
            {
                throw std::runtime_error("SPQR flat twin-pole parent relation is disconnected");
            }
            for (uint32_t treeNode : scratch.parentPath)
            {
                scratch.parentState[treeNode] = 2;
            }
        }

        // first pass checks edge data and parent/child links, with no user callback yet
        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode)
        {
            const uint64_t skeletonBegin = skeletonOffsets[treeNode];
            const uint64_t skeletonEnd = skeletonOffsets[treeNode + 1];
            const uint64_t mappingBegin = nodeMappingOffsets[treeNode];
            const uint32_t localNodes = skeletonNumNodes[treeNode];
            for (uint64_t absoluteEdge = skeletonBegin; absoluteEdge < skeletonEnd; ++absoluteEdge)
            {
                const GenericSpqrEdge skeletonEdge = edgeAt(absoluteEdge);
                if (skeletonEdge.source >= localNodes || skeletonEdge.target >= localNodes)
                {
                    throw std::runtime_error("SPQR flat view has an invalid skeleton edge");
                }
                if (skeletonEdge.real_edge != no_edge)
                {
                    if (skeletonEdge.twin_tree_node != INVALID_TREE_NODE ||
                        skeletonEdge.twin_edge_index != no_id)
                    {
                        throw std::runtime_error(
                            "SPQR flat real edge has virtual twin coordinates");
                    }
                    ++certificate.real_incidences;
                    continue;
                }
                ++certificate.virtual_incidences;
                if (skeletonEdge.twin_tree_node >= numNodes ||
                    skeletonEdge.twin_tree_node == treeNode)
                {
                    throw std::runtime_error("SPQR flat view has an invalid virtual edge");
                }

                const uint32_t twinNode = skeletonEdge.twin_tree_node;
                const uint64_t twinBegin = skeletonOffsets[twinNode];
                const uint64_t twinEnd = skeletonOffsets[twinNode + 1];
                const uint64_t twinCount = twinEnd - twinBegin;
                if (skeletonEdge.twin_edge_index >= twinCount)
                {
                    throw std::runtime_error(
                        "SPQR flat virtual edge has an out-of-range local twin index");
                }
                const uint64_t twinAbsolute = twinBegin + skeletonEdge.twin_edge_index;
                const GenericSpqrEdge twin = edgeAt(twinAbsolute);
                const uint32_t localEdge = storage::id32(absoluteEdge - skeletonBegin);
                if (twin.real_edge != no_edge || twin.twin_tree_node != treeNode ||
                    twin.twin_edge_index != localEdge)
                {
                    throw std::runtime_error("SPQR flat virtual twin relation is not reciprocal");
                }

                const uint32_t twinLocalNodes = skeletonNumNodes[twinNode];
                if (twin.source >= twinLocalNodes || twin.target >= twinLocalNodes)
                {
                    throw std::runtime_error("SPQR flat virtual twin has invalid local poles");
                }
                const uint32_t first = nodeMapping[mappingBegin + skeletonEdge.source];
                const uint32_t second = nodeMapping[mappingBegin + skeletonEdge.target];
                const uint64_t twinMappingBegin = nodeMappingOffsets[twinNode];
                const uint32_t twinFirst = nodeMapping[twinMappingBegin + twin.source];
                const uint32_t twinSecond = nodeMapping[twinMappingBegin + twin.target];
                if (!((first == twinFirst && second == twinSecond) ||
                      (first == twinSecond && second == twinFirst)))
                {
                    throw std::runtime_error("SPQR flat virtual twins disagree on mapped poles");
                }

                const bool currentIsChild = nodeParents[treeNode] == twinNode;
                const bool twinIsChild = nodeParents[twinNode] == treeNode;
                if (currentIsChild == twinIsChild)
                {
                    throw std::runtime_error(
                        "SPQR flat virtual twin does not represent one tree edge");
                }
                if (!currentIsChild)
                    continue;
                if (scratch.seen[treeNode] != 0)
                {
                    throw std::runtime_error(
                        "SPQR flat tree edge has more than one virtual twin pair");
                }
                scratch.seen[treeNode] = 1;
                ++certificate.reciprocal_pairs;
            }
        }

        const uint64_t expectedPairs = static_cast<uint64_t>(numNodes) - 1u;
        if (certificate.reciprocal_pairs != expectedPairs)
        {
            throw std::runtime_error("SPQR flat tree does not have one virtual twin pair per edge");
        }
        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode)
        {
            if (treeNode != root && scratch.seen[treeNode] == 0)
            {
                throw std::runtime_error("SPQR flat tree edge is missing its virtual twin pair");
            }
        }
        if (certificate.virtual_incidences != expectedPairs * 2u)
        {
            throw std::runtime_error("SPQR flat tree has extra virtual incidences");
        }

        const auto forEachChildPair = [&](auto &&visitor)
        {
            for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode)
            {
                const uint64_t skeletonBegin = skeletonOffsets[treeNode];
                const uint64_t skeletonEnd = skeletonOffsets[treeNode + 1];
                const uint64_t mappingBegin = nodeMappingOffsets[treeNode];
                for (uint64_t absoluteEdge = skeletonBegin; absoluteEdge < skeletonEnd;
                     ++absoluteEdge)
                {
                    const GenericSpqrEdge edge = edgeAt(absoluteEdge);
                    if (edge.real_edge != no_edge || nodeParents[treeNode] != edge.twin_tree_node)
                    {
                        continue;
                    }
                    const uint32_t twinNode = edge.twin_tree_node;
                    visitor(TreeEdgeTwinPoles{
                        treeNode, twinNode, storage::id32(absoluteEdge - skeletonBegin),
                        edge.twin_edge_index, nodeMapping[mappingBegin + edge.source],
                        nodeMapping[mappingBegin + edge.target]});
                }
            }
        };

        // check everything before emitting anything
        forEachChildPair([&](const TreeEdgeTwinPoles &pair) { validate(pair); });
        forEachChildPair(
            [&](const TreeEdgeTwinPoles &pair)
            {
                callback(pair);
                ++certificate.emitted_pairs;
            });
        return certificate;
    }

    CanonicalTwoSepFactorView CanonicalTwoSepFactorView::bind(GenericSpqrTreeView tree,
                                                              std::uint64_t block)
    {
        if (tree.tree_nodes == 0)
            fail("tree is empty");
        (void)storage::count32(tree.tree_nodes);
        if (tree.logical_tree)
        {
            if ((!tree.logical_tree->compact_backed() &&
                 !tree.logical_tree->mapped_wide_backed()) ||
                tree.logical_tree->tree_node_count() != tree.tree_nodes ||
                tree.logical_tree->root() != tree.root ||
                tree.parents != tree.logical_tree->node_parents().data())
                fail("compact factor binding");
            CanonicalTwoSepFactorView result;
            result.tree_ = std::move(tree);
            result.block_ = block;
            return result;
        }
        if (tree.skeleton_edges > std::numeric_limits<std::size_t>::max() ||
            tree.mapping_values > std::numeric_limits<std::size_t>::max())
            fail("host address domain");
        if (tree.root >= tree.tree_nodes || !tree.parents || !tree.skeleton_node_counts ||
            !tree.node_types || (tree.mapping_values && !tree.mappings) ||
            (tree.skeleton_edges && (!tree.edge_state || !tree.edge_at)))
            fail("borrowed columns incomplete");
        if (tree.skeleton_offsets.size != tree.tree_nodes + 1u ||
            tree.mapping_offsets.size != tree.tree_nodes + 1u ||
            bool(tree.skeleton_offsets.narrow) == bool(tree.skeleton_offsets.wide) ||
            bool(tree.mapping_offsets.narrow) == bool(tree.mapping_offsets.wide))
            fail("offset backing");
        for (std::uint64_t node = 0; node < tree.tree_nodes; ++node)
            if (tree.node_types[node] > SPQR_NODE_TYPE_R)
                fail("tree node type");
        CanonicalTwoSepFactorView result;
        result.tree_ = tree;
        result.block_ = block;
        return result;
    }
    TwoSepBlockCertificate CanonicalTwoSepFactorView::visit(const TwoSepNodeProjection &projection,
                                                            CanonicalTwoSepSink &sink) const
    {
        spqr_rust::TwinPoleValidationScratch twin;
        TwoSepInternalFactorScratch internal;
        return visit(projection, sink, twin, internal);
    }
    TwoSepBlockCertificate
    CanonicalTwoSepFactorView::visit(const TwoSepNodeProjection &projection,
                                     CanonicalTwoSepSink &sink,
                                     spqr_rust::TwinPoleValidationScratch &scratch,
                                     TwoSepInternalFactorScratch &internal_scratch) const
    {
        auto tree = tree_;
        if (tree.logical_tree)
            tree.logical_tree =
                std::make_shared<storage::TreeReader>(tree.logical_tree->private_reader());

        if (projection.to_raw_global == nullptr || projection.invalid_raw == nullptr ||
            projection.block_nodes == 0 || projection.raw_nodes == 0)
        {
            fail("raw node projection is incomplete");
        }

        const std::uint32_t tree_nodes = storage::count32(tree.tree_nodes);
        const auto certificate = visit_tree_edge_twin_poles(
            tree, scratch, [&](const auto &pair) { (void)project_key(projection, pair); },
            [&](const auto &pair)
            {
                CanonicalTwoSepOccurrence occurrence;
                occurrence.key = project_key(projection, pair);
                occurrence.block = block_;
                occurrence.child_tree_node = pair.child_tree_node;
                occurrence.parent_tree_node = pair.parent_tree_node;
                occurrence.child_edge_index = pair.child_local_edge_index;
                occurrence.parent_edge_index = pair.parent_local_edge_index;
                sink.push(occurrence);
            });

        TwoSepBlockCertificate result;
        result.block = block_;
        result.tree_nodes = tree_nodes;
        result.expected_tree_edges = static_cast<std::uint64_t>(tree_nodes) - 1u;
        result.real_incidences = certificate.real_incidences;
        result.virtual_incidences = certificate.virtual_incidences;
        result.reciprocal_pairs = certificate.reciprocal_pairs;
        result.emitted_occurrences = certificate.emitted_pairs;
        for (std::uint32_t node = 0; node != tree_nodes; ++node)
        {
            const TwoSepInternalFactorCertificate internal = emit_internal_two_sep_factor(
                tree, node, projection, block_, sink, internal_scratch);
            add(result.s_nodes, internal.s_nodes, "too many S nodes");
            add(result.p_nodes, internal.p_nodes, "too many P nodes");
            add(result.r_nodes, internal.r_nodes, "too many R nodes");
            add(result.p_pair_factors, internal.p_pair_factors, "too many P pair factors");
            add(result.s_clique_factors, internal.s_clique_factors, "too many S clique factors");
            add(result.s_clique_endpoints, internal.s_clique_endpoints,
                "too many S clique endpoints");
            add(result.s_clique_exception_count, internal.s_clique_exception_count,
                "too many S clique exceptions");
            add(result.s_clique_full_exclusion_count, internal.s_clique_full_exclusion_count,
                "too many S clique full exclusions");
        }
        validate_block_certificate(result);
        return result;
    }

}
