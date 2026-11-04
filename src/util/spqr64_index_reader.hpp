// Reads the stored SPQR trees and topology of very big blocks, whose ids do not fit in 32 bits. Normal blocks keep
// 32 bit ids to save memory, so only these blocks pay for 64 bit ids.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iosfwd>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

#include "util/spqr_partition_views.hpp"
#include "query_spqr_tree_storage64.hpp"
#include "sp_compress_logical64.h"
#include "util/spqr_partition_index.hpp"

// Builds, checks and writes the SPQR data of blocks too big for 32 bit ids.
// SPQR tree data with 64 bit ids, used when one block is too big for a normal part of the index
struct SpqrTree64;
struct SpqrPayloadTree64;
struct SpqrGraphFFI64;

namespace spqr_partition_index
{

    struct WideSkeletonEdge
    {
        std::uint64_t src = 0;
        std::uint64_t dst = 0;
        std::uint64_t real_edge = 0;
        std::uint64_t virtual_id = 0;
        std::uint64_t twin_tree_node = 0;
        std::uint64_t twin_edge = 0;
    };

    struct WideSpqrPayload
    {
        std::uint64_t source_node_count = 0;
        std::uint64_t source_edge_count = 0;
        std::uint64_t node_count = 0;
        std::uint64_t root = 0;
        std::vector<std::uint64_t> sources;
        std::vector<std::uint64_t> targets;
        std::vector<std::uint8_t> orientations;
        std::vector<std::uint8_t> tree_node_types;
        std::vector<std::uint64_t> tree_node_parents;
        std::vector<std::uint64_t> tree_child_offsets;
        std::vector<std::uint64_t> tree_children;
        std::vector<std::uint64_t> skeleton_offsets;
        std::vector<WideSkeletonEdge> skeleton_edges;
        std::vector<std::uint64_t> node_mapping_offsets;
        std::vector<std::uint64_t> node_mapping;
        std::vector<std::uint64_t> skeleton_node_counts;

        void validate() const;
        void write(std::ostream &out) const;
        static WideSpqrPayload read(std::istream &in);
    };

    struct WideSpqrGraph
    {
        std::uint64_t source_node_count = 0;
        std::uint64_t source_edge_count = 0;
        std::uint64_t node_count = 0;
        std::vector<std::uint64_t> sources;
        std::vector<std::uint64_t> targets;
        std::vector<std::uint8_t> orientations;
    };

    bool is_wide_spqr_payload(std::istream &in);
    WideSpqrGraph read_wide_spqr_graph(std::istream &in);

    WideSpqrPayload make_wide_spqr_payload(const SpqrTree64 *tree, std::uint64_t node_count,
                                           std::vector<std::uint64_t> sources,
                                           std::vector<std::uint64_t> targets,
                                           std::vector<std::uint8_t> orientations);

    WideSpqrPayload make_wide_spqr_payload_from_payload_tree(
        const SpqrPayloadTree64 *tree, std::uint64_t source_node_count,
        std::uint64_t source_edge_count, std::uint64_t node_count,
        std::vector<std::uint64_t> sources, std::vector<std::uint64_t> targets,
        std::vector<std::uint8_t> orientations);

    void write_wide_spqr_payload(std::ostream &out, const SpqrTree64 *tree,
                                 std::uint64_t node_count,
                                 const std::vector<std::uint64_t> &sources,
                                 const std::vector<std::uint64_t> &targets,
                                 const std::vector<std::uint8_t> &orientations);

    std::streampos write_wide_spqr_payload_prefix_from_graph(
        std::ostream &out, const SpqrGraphFFI64 *graph, std::uint64_t source_node_count,
        std::uint64_t source_edge_count, std::uint64_t node_count,
        const std::vector<std::uint8_t> &orientations);

    void finish_wide_spqr_payload_from_graph(std::ostream &out, const SpqrPayloadTree64 *tree,
                                             std::streampos root_position);

    // Gets back the input graph of a big block by removing the extra nodes the writer added for parallel edges.

    // Removes only the extra S3 nodes that the writer added for parallel edges.
    // Real degree two vertices stay. Each removed leaf becomes its edge in the P node
    inline void project_wide_query_to_source(WideSpqrPayload &p)
    {
        constexpr auto none = UINT64_MAX;
        p.validate();
        if (p.node_count == p.source_node_count)
            return;
        if (p.node_count >= UINT32_MAX || p.sources.size() >= UINT32_MAX ||
            p.tree_node_types.size() >= UINT32_MAX)
            throw std::overflow_error("wide source projection exceeds query adapter domain");
        struct Path
        {
            std::uint32_t first, second, original;
            std::uint64_t x, y;
            std::uint8_t orientation;
        };
        std::vector<Path> paths;
        paths.reserve(p.node_count - p.source_node_count);
        std::vector<std::uint32_t> real_id(p.sources.size());
        std::size_t e = 0;
        for (std::uint32_t original = 0; original < p.source_edge_count; ++original)
        {
            if (e >= p.sources.size())
                throw std::invalid_argument("truncated wide source edge sequence");
            if (p.sources[e] < p.source_node_count && p.targets[e] < p.source_node_count)
            {
                real_id[e++] = original;
                continue;
            }
            const bool forward = p.sources[e] < p.source_node_count;
            const auto middle = forward ? p.targets[e] : p.sources[e];
            if (e + 1u >= p.sources.size() || middle != p.source_node_count + paths.size())
                throw std::invalid_argument("invalid anonymous wide vertex sequence");
            // Check the direction rule the writer used for paths, and don't guess sides.
            // Any other encoding fails
            const auto x = forward ? p.sources[e] : p.targets[e];
            const auto y = forward ? p.targets[e + 1] : p.sources[e + 1];
            if ((forward ? p.sources[e + 1] : p.targets[e + 1]) != middle || x == y ||
                x >= p.source_node_count || y >= p.source_node_count ||
                ((p.orientations[e] >> (forward ? 1u : 0u)) & 1u) != (forward ? 1u : 0u) ||
                ((p.orientations[e + 1] >> (forward ? 0u : 1u)) & 1u) != (forward ? 0u : 1u))
                throw std::invalid_argument("unsupported anonymous wide edge encoding");
            const auto orientation = static_cast<std::uint8_t>(
                forward ? (p.orientations[e] & 1u) | (p.orientations[e + 1] & 2u)
                        : (1u - ((p.orientations[e] >> 1u) & 1u)) |
                              ((1u - (p.orientations[e + 1] & 1u)) << 1u));
            paths.push_back({static_cast<std::uint32_t>(e), static_cast<std::uint32_t>(e + 1),
                             original, x, y, orientation});
            real_id[e++] = original;
            real_id[e++] = original;
        }
        if (paths.size() != p.node_count - p.source_node_count || e != p.sources.size())
            throw std::invalid_argument("wide source projection coverage");
        // Two parallel edges alone form a block. Split, they give one S node with 4 edges, not two with 3
        // Restore its two edge P skeleton
        if (p.source_node_count == 2u && p.source_edge_count == 2u && paths.size() == 2u &&
            p.tree_node_types.size() == 1u && p.tree_node_types[0] == 0u &&
            p.node_mapping.size() == 4u && p.skeleton_edges.size() == 4u)
        {
            unsigned coverage = 0;
            for (const auto &edge : p.skeleton_edges)
            {
                if (edge.real_edge >= 4u || (coverage & (1u << edge.real_edge)))
                    throw std::invalid_argument("invalid two-edge wide cycle coverage");
                coverage |= 1u << edge.real_edge;
            }
            if (coverage != 15u)
                throw std::invalid_argument("incomplete two-edge wide cycle");
            p.node_count = 2u;
            p.sources.resize(2);
            p.targets.resize(2);
            p.orientations.resize(2);
            for (std::size_t i = 0; i < 2; ++i)
            {
                p.sources[i] = paths[i].x;
                p.targets[i] = paths[i].y;
                p.orientations[i] = paths[i].orientation;
            }
            p.root = 0u;
            p.tree_node_types = {1u};
            p.tree_node_parents = {none};
            p.tree_child_offsets = {0u, 0u};
            p.tree_children.clear();
            p.skeleton_node_counts = {2u};
            p.skeleton_offsets = {0u, 2u};
            p.node_mapping_offsets = {0u, 2u};
            p.node_mapping = {0u, 1u};
            p.skeleton_edges = {{0u, 1u, 0u, none, none, none}, {0u, 1u, 1u, none, none, none}};
            p.validate();
            return;
        }
        std::vector<std::uint32_t> replacement(p.tree_node_types.size(), UINT32_MAX);
        std::vector<std::uint8_t> seen(paths.size(), 0u);
        auto new_root = p.root;
        for (std::uint32_t n = 0; n < p.tree_node_types.size(); ++n)
        {
            const auto mb = p.node_mapping_offsets[n], me = p.node_mapping_offsets[n + 1];
            std::uint64_t anonymous = none;
            for (auto m = mb; m < me; ++m)
                if (p.node_mapping[m] >= p.source_node_count)
                {
                    if (anonymous != none)
                        throw std::invalid_argument("multiple anonymous vertices in wide skeleton");
                    anonymous = p.node_mapping[m] - p.source_node_count;
                }
            if (anonymous == none)
                continue;
            if (p.tree_node_types[n] != 0u || me - mb != 3u ||
                p.skeleton_offsets[n + 1] - p.skeleton_offsets[n] != 3u || seen.at(anonymous)++)
                throw std::invalid_argument("anonymous vertex is not a unique wide S3 leaf");
            const auto &path = paths.at(anonymous);
            unsigned real_mask = 0, virtuals = 0;
            std::uint64_t neighbor = none;
            for (auto i = p.skeleton_offsets[n]; i < p.skeleton_offsets[n + 1]; ++i)
            {
                const auto &edge = p.skeleton_edges[i];
                if (edge.real_edge == path.first)
                    real_mask |= 1u;
                else if (edge.real_edge == path.second)
                    real_mask |= 2u;
                else if (edge.real_edge == none && edge.virtual_id != none)
                {
                    ++virtuals;
                    neighbor = edge.twin_tree_node;
                    const auto a = p.node_mapping[mb + edge.src], b = p.node_mapping[mb + edge.dst];
                    if (!((a == path.x && b == path.y) || (a == path.y && b == path.x)))
                        throw std::invalid_argument("anonymous leaf has wrong poles");
                }
                else
                    throw std::invalid_argument("anonymous leaf contains foreign real edge");
            }
            if (real_mask != 3u || virtuals != 1u || neighbor >= p.tree_node_types.size() ||
                p.tree_node_types[neighbor] != 1u || p.skeleton_node_counts[neighbor] != 2u)
                throw std::invalid_argument("anonymous leaf has no parallel owner");
            replacement[n] = path.original;
            if (n == p.root)
                new_root = neighbor;
        }
        for (auto value : seen)
            if (value != 1u)
                throw std::invalid_argument("anonymous leaf omitted");

        std::vector<std::uint32_t> node_id(p.tree_node_types.size(), UINT32_MAX);
        std::uint32_t kept = 0;
        for (std::size_t n = 0; n < node_id.size(); ++n)
            if (replacement[n] == UINT32_MAX)
                node_id[n] = kept++;
        if (!kept || node_id[new_root] == UINT32_MAX)
            throw std::invalid_argument("wide projection removed root without owner");
        std::size_t write_node = 0, write_edge = 0, write_mapping = 0, write_child = 0;
        for (std::size_t n = 0; n < node_id.size(); ++n)
        {
            if (node_id[n] == UINT32_MAX)
                continue;
            const auto eb = p.skeleton_offsets[n], ee = p.skeleton_offsets[n + 1];
            const auto mb = p.node_mapping_offsets[n], me = p.node_mapping_offsets[n + 1];
            const auto cb = p.tree_child_offsets[n], ce = p.tree_child_offsets[n + 1];
            const auto parent = p.tree_node_parents[n];
            p.tree_node_types[write_node] = p.tree_node_types[n];
            p.skeleton_node_counts[write_node] = p.skeleton_node_counts[n];
            p.tree_node_parents[write_node] =
                (parent == none || node_id[parent] == UINT32_MAX) ? none : node_id[parent];
            p.skeleton_offsets[write_node] = write_edge;
            p.node_mapping_offsets[write_node] = write_mapping;
            p.tree_child_offsets[write_node] = write_child;
            for (auto i = mb; i < me; ++i)
            {
                if (p.node_mapping[i] >= p.source_node_count)
                    throw std::invalid_argument("unprojected anonymous mapping");
                p.node_mapping[write_mapping++] = p.node_mapping[i];
            }
            for (auto i = cb; i < ce; ++i)
            {
                const auto child = p.tree_children[i];
                if (node_id[child] != UINT32_MAX)
                    p.tree_children[write_child++] = node_id[child];
            }
            for (auto i = eb; i < ee; ++i)
            {
                auto edge = p.skeleton_edges[i];
                if (edge.real_edge != none)
                    edge.real_edge = real_id.at(edge.real_edge);
                else if (edge.virtual_id != none)
                {
                    if (node_id.at(edge.twin_tree_node) == UINT32_MAX)
                    {
                        edge.real_edge = replacement[edge.twin_tree_node];
                        edge.virtual_id = edge.twin_tree_node = edge.twin_edge = none;
                    }
                    else
                        edge.twin_tree_node = node_id[edge.twin_tree_node];
                }
                p.skeleton_edges[write_edge++] = edge;
            }
            ++write_node;
        }
        p.root = node_id[new_root];
        p.tree_node_types.resize(kept);
        p.tree_node_parents.resize(kept);
        p.skeleton_node_counts.resize(kept);
        p.skeleton_offsets.resize(kept + 1u);
        p.skeleton_offsets.back() = write_edge;
        p.node_mapping_offsets.resize(kept + 1u);
        p.node_mapping_offsets.back() = write_mapping;
        p.tree_child_offsets.resize(kept + 1u);
        p.tree_child_offsets.back() = write_child;
        p.skeleton_edges.resize(write_edge);
        p.node_mapping.resize(write_mapping);
        p.tree_children.resize(write_child);
        // Restore original rows in place, because reads are always ahead of writes
        std::size_t read = 0, path_index = 0;
        for (std::size_t original = 0; original < p.source_edge_count; ++original)
        {
            if (path_index < paths.size() && paths[path_index].first == read)
            {
                const auto path = paths[path_index++];
                p.sources[original] = path.x;
                p.targets[original] = path.y;
                p.orientations[original] = path.orientation;
                read += 2;
            }
            else
            {
                p.sources[original] = p.sources[read];
                p.targets[original] = p.targets[read];
                p.orientations[original] = p.orientations[read++];
            }
        }
        p.sources.resize(p.source_edge_count);
        p.targets.resize(p.source_edge_count);
        p.orientations.resize(p.source_edge_count);
        p.node_count = p.source_node_count;
        p.validate();
    }
}

// Read only access to the graph structure that queries use (nodes, signed edges, blocks, cut nodes).
// The data comes from the index file or from memory.
namespace spqr_partition_index::topology_view
{

    // in memory query records only, never saved
    struct QueryTopologyEdge64
    {
        std::uint32_t source = invalid_id, target = invalid_id;
        std::uint64_t source_edge_id = UINT64_MAX;
        std::uint8_t orientation = 0, reserved0 = 0, reserved1 = 0, reserved2 = 0;
    };
    // the edge comes first so the record packs into 16 bytes, not 24
    // set fields by name only
    struct QueryTopologyArc64
    {
        std::uint64_t edge = UINT64_MAX;
        std::uint32_t neighbor = invalid_id;
        std::uint8_t flags = 0, reserved0 = 0, reserved1 = 0, reserved2 = 0;
    };
    static_assert(sizeof(QueryTopologyArc64) == 16u, "64-bit query CSR arc must stay 16 bytes");
    struct QueryTopologyData64;
    struct QueryTopologyEdgeColumn
    {
        MappedTopologyEdgeColumn narrow{};
        const QueryTopologyEdge64 *wide_data = nullptr;
        std::uint64_t size = 0;
        QueryTopologyEdge64 at(std::uint64_t index) const;
        bool empty() const noexcept { return size == 0; }
    };
    struct QueryTopologyArcColumn
    {
        MappedTopologyArcColumn narrow{};
        const QueryTopologyArc64 *wide_data = nullptr;
        std::uint64_t size = 0;
        QueryTopologyArc64 at(std::uint64_t index) const;
        bool empty() const noexcept { return size == 0; }
    };
    struct QueryTopologyInputEdgeColumn
    {
        const std::uint32_t *narrow_data = nullptr;
        const std::uint64_t *wide_data = nullptr;
        std::uint64_t size = 0;
        std::uint64_t at(std::uint64_t index) const;
        bool empty() const noexcept { return size == 0; }
    };
    // In memory metadata only, not a disk header
    struct QueryTopologyLogicalHeader64
    {
        std::uint64_t flags = 0;
        std::uint64_t component_count = 0, node_count = 0, edge_count = 0;
        std::uint64_t block_count = 0, arc_count = 0;
        std::uint64_t cut_count = 0, cut_incidence_count = 0;
        std::uint64_t shard_index = UINT64_MAX;
    };

    // Reads the 64 bit columns directly, with no 32 bit copy
    // The columns must outlive this object and all workers
    class QueryMappedTopologyView64 final
    {
      public:
        static QueryMappedTopologyView64 bind_borrowed(const MappedTopologyView &);
        static QueryMappedTopologyView64 bind_owned_once(const QueryTopologyData64 &,
                                                         const LiveTopologyLogicalBinding &);
        bool valid() const noexcept;
        // Copies of a view keep its id. A view built in memory gets a new id
        std::uint64_t binding_id() const noexcept
        {
            if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
                return narrow->binding_id();
            if (const auto *owned = std::get_if<OwnedBinding>(&backing_))
                return owned->binding_id;
            return 0u;
        }
        const ShardCounts &counts() const;
        const QueryTopologyLogicalHeader64 &header() const;
        std::uint64_t global_node(std::uint64_t local_node) const;
        MappedExactBlockDegrees exact_block_degrees() const;
        MappedColumn<TopologyComponentRecord> components() const;
        MappedColumn<TopologyNodeRecord> nodes() const;
        MappedTopologyCsrOffsetColumn csr_offsets() const;
        MappedColumn<TopologyBlockRecord> blocks() const;
        MappedColumn<std::uint32_t> block_nodes() const;
        MappedColumn<std::uint8_t> block_node_degree_codes() const;
        MappedColumn<std::uint8_t> block_input_orientations() const;
        MappedColumn<TopologyEndpointRecord> block_input_endpoints() const;
        MappedColumn<TopologyCutRecord> cuts() const;
        MappedColumn<TopologyCutIncidenceRecord> cut_incidences() const;
        QueryTopologyEdgeColumn query_edges() const;
        QueryTopologyArcColumn query_csr_arcs() const;
        QueryTopologyInputEdgeColumn query_block_input_edge_ids() const;

      private:
        struct OwnedBinding
        {
            const QueryTopologyData64 *data = nullptr;
            LiveTopologyLogicalBinding logical{};
            std::uint64_t binding_id = 0u;
        };
        std::variant<std::monostate, MappedTopologyView, OwnedBinding> backing_{};
        ShardCounts counts_{};
        QueryTopologyLogicalHeader64 header_{};
    };
    static_assert(!std::is_base_of_v<MappedTopologyView, QueryMappedTopologyView64>);
    static_assert(!std::is_convertible_v<QueryMappedTopologyView64, MappedTopologyView>);
    static_assert(!std::is_constructible_v<MappedTopologyView, QueryMappedTopologyView64>);
}

// SPQR tree used only by queries. It shares the main tree data
// and keeps small private buffers for S and P nodes
namespace spqr_partition_index::query64
{
    class CompactTree
    {
        using Plan = std::shared_ptr<SpCompressLogicalPlan64>;
        struct ReaderDelete
        {
            void operator()(SpCompressLogicalReader64 *p) const
            {
                sp_compress_logical_reader_free_ffi_u64(p);
            }
        };
        struct NativeDelete
        {
            void operator()(SpCompressNativeRigidReader64 *p) const
            {
                sp_compress_native_rigid_reader_free_ffi_u64(p);
            }
        };

      public:
        struct Storage
        {
            Plan plan;
            const std::uint32_t *parents = nullptr;
            std::uint32_t tree_nodes = 0, node = no_id;
            std::uint8_t kind = 255;
            std::unique_ptr<SpCompressLogicalReader64, ReaderDelete> reader;
            std::unique_ptr<SpCompressNativeRigidReader64, NativeDelete> native;
            SpCompressNativeRigidView64 rigid{};
            SpCompressLogicalSkeletonView64 logical{};
            std::array<std::uint32_t, 3> leaf_mapping{};
            std::array<SpCompressLogicalSkeletonEdge64, 3> leaf_edges{};
            mutable std::once_flag csr_once;
            mutable std::vector<std::uint64_t> offsets;
            mutable std::vector<std::uint32_t> incidences_flat;

            std::uint32_t node_count() const
            {
                return native ? rigid.node_count : logical.node_count;
            }
            std::uint32_t edge_count() const
            {
                return native ? rigid.edge_count : logical.edges_len;
            }
            spqr_view::BorrowedSpqrSpan<std::uint32_t> mapping() const
            {
                return native ? spqr_view::BorrowedSpqrSpan<std::uint32_t>{rigid.mapping_ptr,
                                                                           rigid.node_count}
                              : spqr_view::BorrowedSpqrSpan<std::uint32_t>{logical.mapping_ptr,
                                                                           logical.mapping_len};
            }
            SkeletonEdge edge(std::uint32_t index) const
            {
                if (index >= edge_count())
                    fail("compact64 local edge range");
                if (native)
                {
                    SpCompressNativeRigidEdge64 e{};
                    if (!sp_compress_native_rigid_reader_edge_ffi_u64(native.get(), index, &e))
                        fail("compact64 native R recipe");
                    return {e.source,     e.target,         e.real_edge,
                            e.virtual_id, e.twin_tree_node, e.twin_edge_index};
                }
                const auto &e = logical.edges_ptr[index];
                std::uint64_t virtual_id = no_edge;
                if (e.neighbor_tree_node != no_id)
                {
                    if (e.neighbor_tree_node >= tree_nodes || e.neighbor_edge_index == no_id ||
                        e.real_edge != no_edge)
                        fail("compact64 virtual incidence");
                    if (parents[node] == e.neighbor_tree_node)
                        virtual_id = node;
                    else if (parents[e.neighbor_tree_node] == node)
                        virtual_id = e.neighbor_tree_node;
                    else
                        fail("compact64 non-tree incidence");
                }
                else if (e.real_edge == no_edge)
                    fail("compact64 absent edge identity");
                return {e.source,
                        e.target,
                        e.real_edge,
                        virtual_id,
                        e.neighbor_tree_node,
                        e.neighbor_edge_index};
            }
            void fill(std::uint32_t id, std::uint8_t type,
                      const SpCompressLeafRecipe64 *leaf = nullptr)
            {
                if (node != id && logical.edges_len >= 65536u)
                    reader.reset();
                node = id;
                kind = type;
                if (leaf)
                {
                    leaf_mapping = {leaf->pole_a, leaf->middle, leaf->pole_b};
                    leaf_edges = {
                        SpCompressLogicalSkeletonEdge64{0, 1, leaf->first, no_id, no_id},
                        SpCompressLogicalSkeletonEdge64{1, 2, leaf->second, no_id, no_id},
                        SpCompressLogicalSkeletonEdge64{0, 2, no_edge, leaf->neighbor, leaf->twin}};
                    logical = {3, leaf_mapping.data(), 3, leaf_edges.data(), 3, 1};
                    return;
                }
                if (type == 2u)
                {
                    native.reset(sp_compress_native_rigid_reader_create_ffi_u64(plan.get(), node));
                    if (!native)
                        fail("compact64 residual R cannot bind natively");
                    rigid = sp_compress_native_rigid_reader_view_ffi_u64(native.get());
                    if (!rigid.mapping_ptr || !rigid.node_count || !rigid.edge_count)
                        fail("compact64 native R shape");
                    return;
                }
                if (!reader)
                    reader.reset(sp_compress_logical_reader_create_ffi_u64());
                if (!reader)
                    fail("compact64 scratch allocation");
                logical =
                    sp_compress_logical_reader_skeleton_ffi_u64(plan.get(), reader.get(), node);
                if (!logical.mapping_ptr || !logical.edges_ptr || !logical.node_count ||
                    !logical.edges_len || logical.mapping_len != logical.node_count)
                    fail("compact64 logical skeleton shape");
            }
            bool cyclic_order() const { return kind == 0u && logical.cyclic_order != 0; }
            spqr_view::SpqrIncidenceView incidences(std::uint32_t vertex) const
            {
                if (vertex >= node_count())
                    fail("compact64 incidence vertex");
                if (kind == 1u)
                    return spqr_view::SpqrIncidenceView::parallel(edge_count());
                if (cyclic_order())
                {
                    const auto previous = vertex == 0u ? node_count() - 1u : vertex - 1u;
                    return spqr_view::SpqrIncidenceView::cycle(std::min(previous, vertex),
                                                               std::max(previous, vertex));
                }
                std::call_once(
                    csr_once,
                    [this]
                    {
                        offsets.assign(allocation_count(std::uint64_t(node_count()) + 1u, offsets),
                                       0u);
                        for (std::uint64_t i = 0; i < edge_count(); ++i)
                        {
                            const auto e = edge(count32(i));
                            if (e.source >= node_count() || e.target >= node_count())
                                fail("compact64 CSR endpoint");
                            ++offsets[e.source + 1u];
                            ++offsets[e.target + 1u];
                        }
                        for (std::uint64_t i = 1; i < offsets.size(); ++i)
                            offsets[i] = add(offsets[i], offsets[i - 1u]);
                        if (offsets.back() != twice(edge_count()))
                            fail("compact64 CSR incidence total");
                        incidences_flat.resize(allocation_count(offsets.back(), incidences_flat));
                        // Use the prefix sums as write positions, then shift them back
                        // No extra array is needed, and counts above 2^32 work
                        for (std::uint64_t i = 0; i < edge_count(); ++i)
                        {
                            const auto e = edge(count32(i));
                            incidences_flat.at(offsets[e.source]++) = count32(i);
                            incidences_flat.at(offsets[e.target]++) = count32(i);
                        }
                        for (std::uint64_t i = node_count(); i > 0; --i)
                            offsets[i] = offsets[i - 1u];
                        offsets[0] = 0u;
                    });
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{
                    incidences_flat.data() + offsets[vertex],
                    offsets[vertex + 1u] - offsets[vertex]};
            }
        };

      private:
        struct Cache
        {
            std::mutex mutex;
            std::unordered_map<std::uint32_t, std::shared_ptr<Storage>> rigid;
            std::array<std::shared_ptr<Storage>, 2> large_series;
            std::once_flag owner_once;
            std::vector<std::uint32_t> owners;
        };
        Plan plan_;
        std::shared_ptr<Cache> cache_;
        SpCompressLogicalPlanView view_{};
        SpCompressLogicalIndexes64 indexes_{};
        std::uint32_t block_ = no_id;
        std::uint64_t nodes_ = 0, edges_ = 0;
        mutable std::array<std::shared_ptr<Storage>, 2> slots_;
        std::shared_ptr<Storage> fresh() const
        {
            auto s = std::make_shared<Storage>();
            s->plan = plan_;
            s->parents = view_.node_parents_ptr;
            s->tree_nodes = view_.node_count;
            return s;
        }
        std::shared_ptr<Storage> scratch() const
        {
            for (auto &s : slots_)
                if (s && s.use_count() == 1 && s->offsets.empty())
                    return s;
            for (auto &s : slots_)
                if (!s)
                {
                    s = fresh();
                    return s;
                }
            // Views still in use keep their storage, so never overwrite them
            slots_[0] = std::move(slots_[1]);
            slots_[1] = fresh();
            return slots_[1];
        }

      public:
        CompactTree() = default;
        static CompactTree bind_handle(std::uint32_t block, std::uint64_t nodes,
                                       std::uint64_t edges, SpCompressHandle *handle)
        {
            CompactTree result;
            result.block_ = block;
            result.nodes_ = nodes;
            result.edges_ = edges;
            result.plan_ = Plan(sp_compress_handle_into_logical_plan_ffi_u64(handle),
                                sp_compress_logical_plan_free_u64);
            if (!result.plan_ || block == no_id)
                fail("compact64 plan binding");
            std::uint64_t actual_nodes = 0, actual_edges = 0;
            if (!sp_compress_logical_plan_input_counts_ffi_u64(result.plan_.get(), &actual_nodes,
                                                               &actual_edges) ||
                actual_nodes != nodes || actual_edges != edges)
                fail("compact64 source count binding");
            result.view_ = sp_compress_logical_plan_get_view_u64(result.plan_.get());
            const auto &v = result.view_;
            if (!v.node_count || v.node_count == no_id || v.root >= v.node_count ||
                !v.node_types_ptr || !v.node_parents_ptr || !v.child_offsets_ptr ||
                v.node_types_len != v.node_count || v.node_parents_len != v.node_count ||
                v.child_offsets_len != v.node_count + 1u || v.children_len != v.node_count - 1u ||
                v.node_parents_ptr[v.root] != no_id || v.child_offsets_ptr[0] != 0u ||
                v.child_offsets_ptr[v.node_count] != v.children_len)
                fail("compact64 logical scheduling shape");
            if (!sp_compress_logical_plan_prepare_readers_ffi_u64(result.plan_.get()))
                fail("compact64 reciprocal preparation");
            result.indexes_ = sp_compress_logical_plan_indexes_ffi_u64(result.plan_.get());
            if (result.indexes_.parent_len != v.node_count || !result.indexes_.parent_edges_ptr ||
                !result.indexes_.parent_twin_edges_ptr || result.indexes_.edge_in_s_len != edges)
                fail("compact64 prepared indexes");
            result.cache_ = std::make_shared<Cache>();
            return result;
        }
        bool valid() const noexcept { return bool(plan_); }
        std::uint32_t block() const { return block_; }
        std::uint32_t root() const { return view_.root; }
        std::uint32_t tree_node_count() const { return view_.node_count; }
        std::uint64_t input_edge_count() const { return edges_; }
        std::uint64_t input_node_count() const { return nodes_; }
        // Lower bound, because shared control blocks and reader caches are not counted
        std::uint64_t retained_heap_lower_bound() const
        {
            return sizeof(CompactTree) + sizeof(Cache) +
                   sp_compress_logical_plan_heap_bytes_u64(plan_.get());
        }
        std::uint64_t real_incidences() const { return indexes_.real_incidences; }
        std::uint8_t node_type(std::uint32_t n) const
        {
            if (n >= view_.node_count)
                fail("compact64 node type");
            return view_.node_types_ptr[n];
        }
        auto node_parents() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{view_.node_parents_ptr,
                                                              view_.node_parents_len};
        }
        auto child_offsets() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{view_.child_offsets_ptr,
                                                              view_.child_offsets_len};
        }
        auto children_flat() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{view_.children_ptr,
                                                              view_.children_len};
        }
        auto parent_edges() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{indexes_.parent_edges_ptr,
                                                              indexes_.parent_len};
        }
        auto parent_twin_edges() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{indexes_.parent_twin_edges_ptr,
                                                              indexes_.parent_len};
        }
        auto real_edge_s_memberships() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint8_t>{indexes_.edge_in_s_ptr,
                                                             indexes_.edge_in_s_len};
        }
        CompactTree make_reader() const
        {
            auto r = *this;
            r.slots_ = {};
            return r;
        }
        bool leaf_triangle(std::uint32_t n, std::array<std::uint64_t, 7> &out) const
        {
            SpCompressLeafRecipe64 r{};
            if (!sp_compress_logical_plan_leaf_recipe_ffi_u64(plan_.get(), n, &r))
                return false;
            out = {r.pole_a, r.middle, r.pole_b, r.first, r.second, r.neighbor, r.twin};
            return true;
        }
        bool leaf_recipe(std::uint32_t n, SpCompressLeafRecipe64 &out) const
        {
            return sp_compress_logical_plan_leaf_recipe_ffi_u64(plan_.get(), n, &out);
        }
        std::uint32_t edge_owner(std::uint64_t edge) const
        {
            if (edge >= edges_)
                fail("compact64 owner edge range");
            std::call_once(
                cache_->owner_once,
                [this]
                {
                    cache_->owners.assign(allocation_count(edges_, cache_->owners), no_id);
                    auto reader = make_reader();
                    for (std::uint32_t n = 0; n < tree_node_count(); ++n)
                    {
                        auto s = reader.skeleton(n);
                        for (std::uint64_t i = 0; i < s->edge_count(); ++i)
                        {
                            const auto e = s->edge(count32(i));
                            if (e.real_edge == no_edge)
                                continue;
                            if (e.real_edge >= edges_ || cache_->owners[e.real_edge] != no_id)
                                fail("compact64 real edge ownership");
                            cache_->owners[e.real_edge] = n;
                        }
                    }
                });
            return cache_->owners.at(edge);
        }
        std::array<std::uint32_t, 2> parallel_poles(std::uint32_t n) const
        {
            std::array<std::uint32_t, 2> out{};
            if (!sp_compress_logical_plan_parallel_poles_ffi_u64(plan_.get(), n, out.data()))
                fail("compact64 P poles");
            return out;
        }
        std::shared_ptr<Storage> skeleton(std::uint32_t node) const
        {
            const auto type = node_type(node);
            if (type == 2u)
            {
                std::lock_guard<std::mutex> lock(cache_->mutex);
                auto &item = cache_->rigid[node];
                if (!item)
                {
                    auto complete = fresh();
                    complete->fill(node, type);
                    item = std::move(complete);
                }
                return item;
            }
            SpCompressLeafRecipe64 leaf{};
            if (type == 0u &&
                sp_compress_logical_plan_leaf_recipe_ffi_u64(plan_.get(), node, &leaf))
            {
                auto s = scratch();
                s->fill(node, type, &leaf);
                return s;
            }
            // Lock only for S nodes, so two threads never build the same big S node
            if (type == 0u)
            {
                std::lock_guard<std::mutex> lock(cache_->mutex);
                for (const auto &s : cache_->large_series)
                    if (s && s->node == node)
                        return s;
                auto s = scratch();
                s->fill(node, type);
                if (s->edge_count() >= 65536u)
                {
                    cache_->large_series[0] = std::move(cache_->large_series[1]);
                    cache_->large_series[1] = s;
                }
                return s;
            }
            auto s = scratch();
            s->fill(node, type);
            return s;
        }
    };
    inline std::uint64_t retained_tree_heap_bytes(const Tree &d)
    {
        const auto bytes = [](const auto &v) {
            return std::uint64_t(v.capacity()) *
                   sizeof(typename std::decay_t<decltype(v)>::value_type);
        };
        return sizeof(Tree) + bytes(d.node_types) + bytes(d.node_parents) +
               bytes(d.skeleton_node_counts) + bytes(d.children) + bytes(d.mappings) +
               bytes(d.child_offsets) + bytes(d.skeleton_offsets) + bytes(d.mapping_offsets) +
               bytes(d.skeleton_edges) + bytes(d.skeleton_csr_ranges) +
               bytes(d.skeleton_csr_offsets) + bytes(d.skeleton_csr_incidences) +
               bytes(d.edge_to_tree_node) + bytes(d.traversal_preorder) +
               bytes(d.traversal_postorder) + bytes(d.transient_parent_edge) +
               bytes(d.transient_parent_twin_edge) + bytes(d.s_membership_offsets) +
               bytes(d.s_membership_nodes) + bytes(d.microtree_slots) +
               bytes(d.microtree_preorder) + bytes(d.microtree_postorder) +
               bytes(d.microtree_roots);
    }

    // For small blocks only. Builds a full Tree only if it uses fewer bytes than the compact one
    inline std::optional<Tree> develop_small_if_cheaper(const CompactTree &owner,
                                                        std::uint64_t edge_limit = 256u)
    {
        if (!owner.valid() || owner.input_edge_count() > edge_limit)
            return std::nullopt;
        Tree d;
        d.block = owner.block();
        d.root = owner.root();
        d.input_edge_count = owner.input_edge_count();
        d.input_node_count = owner.input_node_count();
        const auto n = owner.tree_node_count();
        auto reader = owner.make_reader();
        d.node_types.reserve(n);
        d.node_parents.reserve(n);
        d.skeleton_node_counts.reserve(n);
        d.child_offsets.reserve(std::uint64_t(n) + 1u);
        d.children.reserve(n - 1u);
        d.skeleton_offsets.reserve(std::uint64_t(n) + 1u);
        d.mapping_offsets.reserve(std::uint64_t(n) + 1u);
        for (auto v : owner.node_parents())
            d.node_parents.push_back(v);
        for (auto v : owner.child_offsets())
            d.child_offsets.push_back(v);
        for (auto v : owner.children_flat())
            d.children.push_back(v);
        d.skeleton_offsets.push_back(0);
        d.mapping_offsets.push_back(0);
        for (std::uint32_t node = 0; node < n; ++node)
        {
            auto skeleton = reader.skeleton(node);
            d.node_types.push_back(owner.node_type(node));
            d.skeleton_node_counts.push_back(skeleton->node_count());
            d.skeleton_offsets.push_back(add(d.skeleton_offsets.back(), skeleton->edge_count()));
            d.mapping_offsets.push_back(add(d.mapping_offsets.back(), skeleton->node_count()));
        }
        d.skeleton_edges.reserve(allocation_count(d.skeleton_offsets.back(), d.skeleton_edges));
        d.mappings.reserve(allocation_count(d.mapping_offsets.back(), d.mappings));
        d.edge_to_tree_node.assign(allocation_count(d.input_edge_count, d.edge_to_tree_node),
                                   no_id);
        for (std::uint32_t node = 0; node < n; ++node)
        {
            auto skeleton = reader.skeleton(node);
            for (auto vertex : skeleton->mapping())
                d.mappings.push_back(vertex);
            for (std::uint32_t i = 0; i < skeleton->edge_count(); ++i)
            {
                auto e = skeleton->edge(i);
                d.skeleton_edges.push_back(e);
                if (e.real_edge != no_edge)
                {
                    auto &assigned = d.edge_to_tree_node.at(e.real_edge);
                    if (assigned != no_id)
                        fail("small compact64 duplicate real edge");
                    assigned = node;
                }
            }
        }
        validate_structure(d);
        canonicalise_s_cycles(d);
        validate_structure(d);
        build_r_csr(d);
        validate_csr(d);
        prepare_navigation(d);
        if (retained_tree_heap_bytes(d) >= owner.retained_heap_lower_bound())
            return std::nullopt;
        return d;
    }
    static_assert(sizeof(SpCompressLogicalSkeletonEdge64) == 24u, "logical 64-bit-edge ABI");
    static_assert(sizeof(SpCompressNativeRigidEdge64) == sizeof(SkeletonEdge),
                  "native 64-bit-edge ABI");

    // Tree reader used only by queries. A 32 bit tree is widened to 64 bit one value at a time
    template <class T> inline spqr_view::BorrowedSpqrSpan<T> span(const std::vector<T> &v)
    {
        return {v.empty() ? nullptr : v.data(), std::uint64_t(v.size())};
    }
    // offsets are counts, not ids, so UINT32_MAX widens to 4294967295, not no_edge
    class OffsetSpan
    {
      public:
        OffsetSpan() = default;
        explicit OffsetSpan(spqr_view::BorrowedSpqrSpan<std::uint32_t> s) : narrow_(s) {}
        explicit OffsetSpan(spqr_view::BorrowedSpqrSpan<std::uint64_t> s) : wide_(s) {}
        std::uint64_t size() const noexcept { return wide_.data() ? wide_.size() : narrow_.size(); }
        bool empty() const noexcept { return size() == 0u; }
        std::uint64_t at(std::uint64_t i) const
        {
            return wide_.data() ? wide_.at(i) : std::uint64_t(narrow_.at(i));
        }
        OffsetSpan subspan(std::uint64_t first, std::uint64_t last) const
        {
            return wide_.data() ? OffsetSpan(wide_.subspan(first, last))
                                : OffsetSpan(narrow_.subspan(first, last));
        }
        const std::uint32_t *narrow_data() const noexcept { return narrow_.data(); }
        const std::uint64_t *wide_data() const noexcept { return wide_.data(); }
        struct Iterator
        {
            const OffsetSpan *view;
            std::uint64_t index;
            std::uint64_t operator*() const { return view->at(index); }
            Iterator &operator++()
            {
                ++index;
                return *this;
            }
            bool operator!=(const Iterator &other) const { return index != other.index; }
        };
        Iterator begin() const { return {this, 0u}; }
        Iterator end() const { return {this, size()}; }

      private:
        spqr_view::BorrowedSpqrSpan<std::uint32_t> narrow_{};
        spqr_view::BorrowedSpqrSpan<std::uint64_t> wide_{};
    };
    class EdgeSpan
    {
      public:
        EdgeSpan() = default;
        explicit EdgeSpan(spqr_view::BorrowedSpqrSpan<spqr_view::SpqrSkeletonEdgeRecord> s)
            : narrow_(s)
        {
        }
        explicit EdgeSpan(spqr_view::BorrowedSpqrSpan<SkeletonEdge> s) : wide_(s) {}
        explicit EdgeSpan(std::shared_ptr<const CompactTree::Storage> s)
            : compact_(std::move(s)), compact_count_(compact_->edge_count())
        {
        }
        std::uint64_t size() const noexcept
        {
            return compact_ ? compact_count_ : wide_.data() ? wide_.size() : narrow_.size();
        }
        bool empty() const noexcept { return size() == 0u; }
        SkeletonEdge at(std::uint64_t i) const
        {
            if (compact_)
            {
                if (i >= compact_count_)
                    fail("compact64 edge span range");
                return compact_->edge(count32(compact_begin_ + i));
            }
            return wide_.data() ? wide_.at(i) : normalise(narrow_.at(i));
        }
        EdgeSpan subspan(std::uint64_t first, std::uint64_t last) const
        {
            if (compact_)
            {
                if (first > last || last > compact_count_)
                    fail("compact64 edge subspan range");
                auto r = *this;
                r.compact_begin_ += first;
                r.compact_count_ = last - first;
                return r;
            }
            return wide_.data() ? EdgeSpan(wide_.subspan(first, last))
                                : EdgeSpan(narrow_.subspan(first, last));
        }
        struct Iterator
        {
            const EdgeSpan *view;
            std::uint64_t index;
            SkeletonEdge operator*() const { return view->at(index); }
            Iterator &operator++()
            {
                ++index;
                return *this;
            }
            bool operator!=(const Iterator &other) const { return index != other.index; }
        };
        Iterator begin() const { return {this, 0u}; }
        Iterator end() const { return {this, size()}; }

      private:
        spqr_view::BorrowedSpqrSpan<spqr_view::SpqrSkeletonEdgeRecord> narrow_{};
        spqr_view::BorrowedSpqrSpan<SkeletonEdge> wide_{};
        std::shared_ptr<const CompactTree::Storage> compact_;
        std::uint64_t compact_begin_ = 0, compact_count_ = 0;
    };
    class SkeletonReader;
    class TreeReader
    {
      public:
        using TreeArc = spqr_view::BorrowedSpqrTree::TreeArc;
        TreeReader() = default;
        // The tree must already be built. Keep it alive and unchanged while this reader uses it
        static TreeReader bind_owned(const Tree &d)
        {
            if (d.block == no_id || d.node_types.empty() || d.root >= d.node_types.size() ||
                d.node_parents.size() != d.node_types.size() ||
                d.skeleton_node_counts.size() != d.node_types.size() ||
                d.child_offsets.size() != d.node_types.size() + 1u ||
                d.skeleton_offsets.size() != d.node_types.size() + 1u ||
                d.mapping_offsets.size() != d.node_types.size() + 1u ||
                d.skeleton_csr_ranges.size() != d.node_types.size() + 1u ||
                d.edge_to_tree_node.size() != d.input_edge_count || !d.implicit_sp_csr)
                fail("reader binding shape");
            if (d.node_parents[d.root] != no_id || d.child_offsets.front() != 0u ||
                d.child_offsets.back() != d.children.size() || d.skeleton_offsets.front() != 0u ||
                d.skeleton_offsets.back() != d.skeleton_edges.size() ||
                d.mapping_offsets.front() != 0u || d.mapping_offsets.back() != d.mappings.size() ||
                d.skeleton_csr_ranges.front() != 0u ||
                d.skeleton_csr_ranges.back() != d.skeleton_csr_offsets.size())
                fail("reader binding prefixes");
            if ((d.skeleton_csr_offsets.empty() && !d.skeleton_csr_incidences.empty()) ||
                (!d.skeleton_csr_offsets.empty() &&
                 (d.skeleton_csr_offsets.front() != 0u ||
                  d.skeleton_csr_offsets.back() != d.skeleton_csr_incidences.size())))
                fail("reader binding CSR");
            count32(d.node_types.size());
            TreeReader r;
            r.data_ = &d;
            r.block_ = d.block;
            return r;
        }
        static TreeReader bind_owned(Tree &&) = delete;
        static TreeReader bind_owned(const Tree &&) = delete;
        // The tree and its columns must stay alive and unchanged while this reader or a copy is used
        static TreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &d)
        {
            if (!d.valid() || d.compact_backed() || d.block() == no_id || !d.tree_node_count() ||
                d.root() >= d.tree_node_count())
                fail("borrowed reader binding");
            const auto n = std::uint64_t(d.tree_node_count());
            const auto parents = d.node_parents(), offsets = d.child_offsets(),
                       links = d.children_flat();
            if (parents.size() != n || offsets.size() != n + 1u || links.size() != n - 1u ||
                parents.at(d.root()) != no_id || offsets.at(0u) != 0u ||
                std::uint64_t(offsets.at(n)) != links.size())
                fail("borrowed reader tree-link shape");
            TreeReader r;
            r.narrow_ = &d;
            r.block_ = d.block();
            return r;
        }
        static TreeReader bind_borrowed(spqr_view::BorrowedSpqrTree &&) = delete;
        static TreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &&) = delete;
        static TreeReader bind_compact(const CompactTree &d)
        {
            if (!d.valid())
                fail("compact64 reader binding");
            TreeReader r;
            r.compact_ = std::make_shared<CompactTree>(d.make_reader());
            r.block_ = d.block();
            return r;
        }
        bool valid() const noexcept
        {
            return data_ != nullptr || narrow_ != nullptr || compact_ != nullptr;
        }
        bool borrowed_narrow_backed() const noexcept { return narrow_ != nullptr; }
        bool compact_backed() const noexcept { return bool(compact_); }
        std::uint64_t compact_real_incidences() const
        {
            if (!compact_)
                fail("reader lacks compact incidence count");
            return compact_->real_incidences();
        }
        TreeReader private_reader() const
        {
            auto r = *this;
            if (compact_)
                r.compact_ = std::make_shared<CompactTree>(compact_->make_reader());
            return r;
        }
        TreeReader shared_sequential_reader() const { return *this; }
        TreeReader with_query_block_id(std::uint32_t block) const
        {
            if (!valid() || block == no_id)
                fail("query block rebind");
            auto r = *this;
            r.block_ = block;
            return r;
        }
        std::uint32_t block() const noexcept { return block_; }
        std::uint32_t root() const
        {
            require();
            return compact_ ? compact_->root() : narrow_ ? narrow_->root() : data_->root;
        }
        std::uint32_t tree_node_count() const
        {
            require();
            return compact_  ? compact_->tree_node_count()
                   : narrow_ ? narrow_->tree_node_count()
                             : count32(data_->node_types.size());
        }
        std::uint64_t input_edge_count() const
        {
            require();
            return compact_  ? compact_->input_edge_count()
                   : narrow_ ? narrow_->input_edge_count()
                             : data_->input_edge_count;
        }
        std::uint8_t node_type(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->node_type(node)
                   : narrow_ ? narrow_->node_type(node)
                             : data_->node_types[node];
        }
        std::uint32_t raw_parent(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->node_parents().at(node)
                   : narrow_ ? narrow_->raw_parent(node)
                             : data_->node_parents[node];
        }
        std::uint32_t dp_parent(std::uint32_t node) const
        {
            const auto p = raw_parent(node);
            if (node == root())
                return node;
            if (p == no_id)
                fail("reader parent");
            return p;
        }
        spqr_view::BorrowedSpqrSpan<std::uint32_t> children(std::uint32_t node) const
        {
            require_node(node);
            if (compact_)
            {
                auto offsets = compact_->child_offsets();
                return compact_->children_flat().subspan(offsets.at(node), offsets.at(node + 1u));
            }
            if (narrow_)
                return narrow_->children(node);
            return span(data_->children)
                .subspan(data_->child_offsets.at(node),
                         data_->child_offsets.at(std::uint64_t(node) + 1u));
        }
        OffsetSpan child_offsets() const
        {
            require();
            return compact_  ? OffsetSpan(compact_->child_offsets())
                   : narrow_ ? OffsetSpan(narrow_->child_offsets())
                             : OffsetSpan(span(data_->child_offsets));
        }
        auto node_parents() const
        {
            require();
            return compact_  ? compact_->node_parents()
                   : narrow_ ? narrow_->node_parents()
                             : span(data_->node_parents);
        }
        auto children_flat() const
        {
            require();
            return compact_  ? compact_->children_flat()
                   : narrow_ ? narrow_->children_flat()
                             : span(data_->children);
        }
        auto traversal_preorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->traversal_preorder() : span(data_->traversal_preorder);
        }
        auto traversal_postorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->traversal_postorder() : span(data_->traversal_postorder);
        }
        auto microtree_slots() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->microtree_slots() : span(data_->microtree_slots);
        }
        auto microtree_roots() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint8_t>{};
            return narrow_ ? narrow_->microtree_roots() : span(data_->microtree_roots);
        }
        auto microtree_preorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->microtree_preorder() : span(data_->microtree_preorder);
        }
        auto microtree_postorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->microtree_postorder() : span(data_->microtree_postorder);
        }
        bool has_transient_parent_edges() const
        {
            require();
            if (compact_)
                return true;
            return narrow_
                       ? narrow_->has_transient_parent_edges()
                       : data_->transient_parent_edge.size() == data_->node_types.size() &&
                             data_->transient_parent_twin_edge.size() == data_->node_types.size();
        }
        std::uint32_t transient_parent_edge(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->parent_edges().at(node)
                   : narrow_ ? narrow_->transient_parent_edge(node)
                             : data_->transient_parent_edge.at(node);
        }
        std::uint32_t transient_parent_twin_edge(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->parent_twin_edges().at(node)
                   : narrow_ ? narrow_->transient_parent_twin_edge(node)
                             : data_->transient_parent_twin_edge.at(node);
        }
        bool has_s_memberships() const
        {
            require();
            return compact_  ? false
                   : narrow_ ? narrow_->has_s_memberships()
                             : !data_->s_membership_offsets.empty();
        }
        spqr_view::BorrowedSpqrSpan<std::uint8_t> real_edge_s_memberships() const
        {
            require();
            return compact_  ? compact_->real_edge_s_memberships()
                   : narrow_ ? narrow_->real_edge_s_memberships()
                             : spqr_view::BorrowedSpqrSpan<std::uint8_t>{};
        }
        spqr_view::BorrowedSpqrSpan<std::uint32_t> s_memberships(std::uint32_t vertex) const
        {
            if (!has_s_memberships())
                fail("reader memberships absent");
            if (narrow_)
                return narrow_->s_memberships(vertex);
            if (std::uint64_t(vertex) + 1u >= data_->s_membership_offsets.size())
                return {};
            return span(data_->s_membership_nodes)
                .subspan(data_->s_membership_offsets.at(vertex),
                         data_->s_membership_offsets.at(std::uint64_t(vertex) + 1u));
        }
        std::uint32_t edge_owner(std::uint64_t edge) const
        {
            require();
            if (edge >= input_edge_count())
                fail("reader input edge");
            return compact_  ? compact_->edge_owner(edge)
                   : narrow_ ? narrow_->edge_owner(edge)
                             : data_->edge_to_tree_node.at(edge);
        }
        TreeArc arc_between(std::uint32_t a, std::uint32_t b) const
        {
            require_node(a);
            require_node(b);
            if (raw_parent(a) == b)
                return {b, a};
            if (raw_parent(b) == a)
                return {a, b};
            return {};
        }
        SkeletonReader skeleton(std::uint32_t node) const;
        TreeArc arc_for_virtual(std::uint32_t node, std::uint32_t edge) const;
        std::array<std::uint32_t, 2> parallel_poles(std::uint32_t node) const;
        bool leaf_triangle(std::uint32_t node, std::array<std::uint64_t, 7> &out) const
        {
            require_node(node);
            return compact_ && compact_->leaf_triangle(node, out);
        }
        bool leaf_triangle(std::uint32_t node, SpCompressLeafRecipe64 &out) const
        {
            require_node(node);
            return compact_ && compact_->leaf_recipe(node, out);
        }
        bool leaf_triangle(std::uint32_t node, std::array<std::uint32_t, 7> &out) const
        {
            std::array<std::uint64_t, 7> wide{};
            if (!leaf_triangle(node, wide))
                return false;
            for (std::size_t i = 0; i < wide.size(); ++i)
                if (wide[i] > no_id || ((i == 3u || i == 4u) && wide[i] >= no_id))
                    return false;
            for (std::size_t i = 0; i < wide.size(); ++i)
                out[i] = count32(wide[i]);
            return true;
        }

      private:
        friend class SkeletonReader;
        void require() const
        {
            if (!valid())
                fail("unbound reader");
        }
        void require_node(std::uint32_t node) const
        {
            require();
            if (node >= tree_node_count())
                fail("reader node");
        }
        const Tree *data_ = nullptr;
        const spqr_view::BorrowedSpqrTree *narrow_ = nullptr;
        std::shared_ptr<CompactTree> compact_;
        std::uint32_t block_ = no_id;
    };
    class SkeletonReader
    {
      public:
        using VirtualTwin = spqr_view::BorrowedSpqrSkeleton::VirtualTwin;
        SkeletonReader() = default;
        bool valid() const noexcept
        {
            return data_ != nullptr || narrow_.valid() || compact_ != nullptr;
        }
        std::uint32_t tree_node() const noexcept { return node_; }
        std::uint32_t node_count() const
        {
            require();
            return compact_          ? compact_->node_count()
                   : narrow_.valid() ? narrow_.node_count()
                                     : data_->skeleton_node_counts.at(node_);
        }
        std::uint32_t edge_count() const
        {
            require();
            return compact_ ? compact_->edge_count()
                   : narrow_.valid()
                       ? narrow_.edge_count()
                       : count32(data_->skeleton_offsets.at(std::uint64_t(node_) + 1u) -
                                 data_->skeleton_offsets.at(node_));
        }
        auto mapping() const
        {
            require();
            if (compact_)
                return compact_->mapping();
            if (narrow_.valid())
                return narrow_.mapping();
            return span(data_->mappings)
                .subspan(data_->mapping_offsets.at(node_),
                         data_->mapping_offsets.at(std::uint64_t(node_) + 1u));
        }
        std::uint32_t original(std::uint32_t node) const
        {
            if (node >= node_count())
                fail("reader skeleton vertex");
            return mapping().at(node);
        }
        EdgeSpan edges() const
        {
            require();
            if (compact_)
                return EdgeSpan(compact_);
            if (narrow_.valid())
                return EdgeSpan(narrow_.edges());
            return EdgeSpan(span(data_->skeleton_edges)
                                .subspan(data_->skeleton_offsets.at(node_),
                                         data_->skeleton_offsets.at(std::uint64_t(node_) + 1u)));
        }
        SkeletonEdge edge(std::uint32_t local) const
        {
            if (local >= edge_count())
                fail("reader local edge");
            return edges().at(local);
        }
        bool is_virtual(std::uint32_t local) const { return edge(local).real_edge == no_edge; }
        std::uint64_t real_edge(std::uint32_t local) const { return edge(local).real_edge; }
        std::uint64_t virtual_id(std::uint32_t local) const { return edge(local).virtual_id; }
        VirtualTwin twin(std::uint32_t local) const
        {
            require();
            if (compact_)
            {
                const auto e = edge(local);
                if (e.real_edge != no_edge || e.twin_tree_node >= compact_->tree_nodes ||
                    e.twin_edge_index == no_id)
                    fail("compact64 virtual twin");
                return {e.twin_tree_node, e.twin_edge_index};
            }
            if (narrow_.valid())
                return narrow_.twin(local);
            const auto e = edge(local);
            if (e.real_edge != no_edge || e.twin_tree_node >= data_->node_types.size() ||
                e.twin_edge_index == no_id)
                fail("reader virtual twin");
            const auto begin = data_->skeleton_offsets.at(e.twin_tree_node),
                       end = data_->skeleton_offsets.at(std::uint64_t(e.twin_tree_node) + 1u);
            if (e.twin_edge_index >= end - begin)
                fail("reader twin local edge");
            const auto &back = data_->skeleton_edges.at(add(begin, e.twin_edge_index));
            if (back.real_edge != no_edge || back.twin_tree_node != node_ ||
                back.twin_edge_index != local || back.virtual_id != e.virtual_id)
                fail("reader twin reciprocity");
            return {e.twin_tree_node, e.twin_edge_index};
        }
        VirtualTwin virtual_twin(std::uint32_t local) const { return twin(local); }
        bool has_cyclic_order() const
        {
            require();
            return compact_          ? compact_->cyclic_order()
                   : narrow_.valid() ? narrow_.has_cyclic_order()
                                     : data_->node_types.at(node_) == 0u;
        }
        const std::uint32_t *leaf_series_recipe() const noexcept { return nullptr; }
        spqr_view::SpqrIncidenceView incidences(std::uint32_t vertex) const
        {
            if (vertex >= node_count())
                fail("reader incidence vertex");
            if (compact_)
                return compact_->incidences(vertex);
            if (narrow_.valid())
                return narrow_.incidences(vertex);
            const auto kind = data_->node_types.at(node_);
            if (kind == 1u)
                return spqr_view::SpqrIncidenceView::parallel(edge_count());
            if (kind == 0u)
            {
                const auto previous = vertex == 0u ? node_count() - 1u : vertex - 1u;
                return spqr_view::SpqrIncidenceView::cycle(std::min(previous, vertex),
                                                           std::max(previous, vertex));
            }
            const auto base = data_->skeleton_csr_ranges.at(node_);
            return span(data_->skeleton_csr_incidences)
                .subspan(data_->skeleton_csr_offsets.at(base + vertex),
                         data_->skeleton_csr_offsets.at(base + std::uint64_t(vertex) + 1u));
        }

      private:
        friend class TreeReader;
        SkeletonReader(const Tree &d, std::uint32_t node) : data_(&d), node_(node) {}
        explicit SkeletonReader(spqr_view::BorrowedSpqrSkeleton narrow)
            : narrow_(narrow), node_(narrow.tree_node())
        {
        }
        explicit SkeletonReader(std::shared_ptr<const CompactTree::Storage> s)
            : compact_(std::move(s)), node_(compact_->node)
        {
        }
        void require() const
        {
            if (!valid())
                fail("unbound skeleton reader");
        }
        const Tree *data_ = nullptr;
        spqr_view::BorrowedSpqrSkeleton narrow_{};
        std::shared_ptr<const CompactTree::Storage> compact_;
        std::uint32_t node_ = no_id;
    };
    inline SkeletonReader TreeReader::skeleton(std::uint32_t node) const
    {
        require_node(node);
        if (compact_)
            return SkeletonReader(compact_->skeleton(node));
        return narrow_ ? SkeletonReader(narrow_->skeleton(node)) : SkeletonReader(*data_, node);
    }
    inline TreeReader::TreeArc TreeReader::arc_for_virtual(std::uint32_t node,
                                                           std::uint32_t edge) const
    {
        const auto t = skeleton(node).twin(edge);
        const auto arc = arc_between(node, t.tree_node);
        if (!arc.valid())
            fail("reader virtual arc");
        return arc;
    }
    inline std::array<std::uint32_t, 2> TreeReader::parallel_poles(std::uint32_t node) const
    {
        if (compact_)
            return compact_->parallel_poles(node);
        if (node_type(node) != 1u)
            fail("reader parallel poles");
        const auto m = skeleton(node).mapping();
        if (m.size() != 2u)
            fail("reader pole mapping");
        return {{m.at(0), m.at(1)}};
    }

    // Lets query code run the shared SPQR tree algorithms on its 64 bit tree

    // tree node ids fit 32 bits. Edge ids and skeleton offsets need 64
    // nothing is copied, so the source tree must stay alive and not change
    class KernelTreeReader : public TreeReader
    {
      public:
        KernelTreeReader() = default;
        static KernelTreeReader bind_owned(const Tree &owner)
        {
            const auto reader = TreeReader::bind_owned(owner);
            const auto n = reader.tree_node_count();
            // SpqrTraversalColumns stores n+1 in u32, so n = UINT32_MAX would wrap. Fail early
            if (n == no_id)
                fail("kernel scheduling prefix length exceeds u32");
            const auto offsets = reader.child_offsets();
            const auto links = reader.children_flat();
            if (offsets.size() != std::uint64_t(n) + 1u || links.size() != std::uint64_t(n) - 1u ||
                offsets.at(0) != 0u || offsets.at(n) != links.size())
                fail("kernel scheduling tree-link certificate");
            auto projection = std::make_shared<std::vector<std::uint32_t>>();
            projection->reserve(allocation_count(offsets.size(), *projection));
            std::uint64_t previous = 0u;
            for (std::uint64_t i = 0; i < offsets.size(); ++i)
            {
                const auto value = offsets.at(i);
                if (value < previous || value > links.size())
                    fail("kernel scheduling prefix order/range");
                projection->push_back(count32(value));
                previous = value;
            }
            return KernelTreeReader(reader, std::move(projection));
        }
        static KernelTreeReader bind_owned(Tree &&) = delete;
        static KernelTreeReader bind_owned(const Tree &&) = delete;

        // No allocation or copies. The tree must stay alive and must not move
        static KernelTreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &owner)
        {
            const auto reader = TreeReader::bind_borrowed(owner);
            if (reader.tree_node_count() == no_id)
                fail("kernel scheduling prefix length exceeds u32");
            return KernelTreeReader(reader, {}, owner.child_offsets());
        }
        static KernelTreeReader bind_borrowed(spqr_view::BorrowedSpqrTree &&) = delete;
        static KernelTreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &&) = delete;

        static KernelTreeReader bind_compact(const CompactTree &owner)
        {
            const auto reader = TreeReader::bind_compact(owner);
            const auto prefix = reader.child_offsets();
            return KernelTreeReader(reader, {}, {prefix.narrow_data(), prefix.size()});
        }
        KernelTreeReader private_reader() const
        {
            return KernelTreeReader(TreeReader::private_reader(), offsets_, borrowed_offsets_);
        }
        KernelTreeReader shared_sequential_reader() const { return *this; }
        KernelTreeReader with_query_block_id(std::uint32_t block) const
        {
            return KernelTreeReader(TreeReader::with_query_block_id(block), offsets_,
                                    borrowed_offsets_);
        }
        auto scheduling_child_offsets() const
        {
            if (!valid())
                fail("unbound kernel scheduling projection");
            if (borrowed_narrow_backed() || compact_backed())
            {
                if (offsets_ || borrowed_offsets_.size() != std::uint64_t(tree_node_count()) + 1u)
                    fail("borrowed kernel scheduling prefix");
                return borrowed_offsets_;
            }
            if (!offsets_)
                fail("unbound kernel scheduling projection");
            return span(*offsets_);
        }
        haplobubble::spqr_topology::SpqrTraversalColumns traversal_columns() const
        {
            const auto parents = node_parents();
            const auto offsets = scheduling_child_offsets();
            const auto links = children_flat();
            return {block(),           root(),
                    tree_node_count(), parents.data(),
                    offsets.data(),    count32(offsets.size()),
                    links.data(),      count32(links.size())};
        }
        std::uint64_t scheduling_projection_bytes() const
        {
            return (borrowed_narrow_backed() || compact_backed())
                       ? 0u
                       : scheduling_child_offsets().size() * sizeof(std::uint32_t);
        }

      private:
        KernelTreeReader(TreeReader base, std::shared_ptr<const std::vector<std::uint32_t>> offsets,
                         spqr_view::BorrowedSpqrSpan<std::uint32_t> borrowed_offsets = {})
            : TreeReader(base), offsets_(std::move(offsets)), borrowed_offsets_(borrowed_offsets)
        {
        }
        std::shared_ptr<const std::vector<std::uint32_t>> offsets_;
        spqr_view::BorrowedSpqrSpan<std::uint32_t> borrowed_offsets_{};
    };

    inline haplobubble::spqr_topology::SpqrTraversalPlan
    build_kernel_traversal_plan(const KernelTreeReader &tree)
    {
        return haplobubble::spqr_topology::build_spqr_traversal_plan(tree.traversal_columns());
    }
    inline void
    require_kernel_plan_binding(const KernelTreeReader &tree,
                                const haplobubble::spqr_topology::SpqrTraversalPlan &plan)
    {
        haplobubble::spqr_topology::require_spqr_traversal_plan_binding(tree.traversal_columns(),
                                                                        plan);
    }
    inline haplobubble::spqr_topology::SpqrSubtreeSchedule
    make_kernel_subtree_schedule(const KernelTreeReader &tree,
                                 const haplobubble::spqr_topology::SpqrTraversalPlan &plan,
                                 std::uint32_t workers)
    {
        require_kernel_plan_binding(tree, plan);
        return haplobubble::spqr_topology::SpqrSubtreeSchedule(
            plan, workers, [&tree](std::uint32_t node) -> std::uint64_t
            { return std::uint64_t{1} + tree.skeleton(node).edge_count(); });
    }
    template <class State, class Policy>
    inline haplobubble::spqr_topology::SpqrTopologyCertificate
    run_kernel_reroot(const KernelTreeReader &tree,
                      const haplobubble::spqr_topology::SpqrTraversalPlan &plan,
                      haplobubble::spqr_topology::SpqrRerootWorkspace<State> &workspace,
                      haplobubble::spqr_topology::RawTopologySink &sink, Policy &policy)
    {
        return haplobubble::spqr_topology::run_compact_spqr_reroot(tree, tree.traversal_columns(),
                                                                   plan, workspace, sink, policy);
    }
}

// Turns the stored SPQR data of a big block into the tree type queries use. Ids must fit in 32 bits.
namespace spqr_partition_index
{

    // Uses an existing SPQR tree for one query, without building or saving anything.
    // The caller must also pass the graph and block cut data
    inline spqr_view::SpqrTreeBlockData make_wide_query_tree(const WideSpqrPayload &payload,
                                                             std::uint32_t block)
    {
        namespace sv = spqr_view;
        const auto count32 = [](std::uint64_t v)
        {
            if (v > sv::invalid_id)
                throw std::overflow_error("wide query column exceeds u32");
            return static_cast<std::uint32_t>(v);
        };
        const auto id32 = [](std::uint64_t v)
        {
            if (v >= sv::invalid_id)
                throw std::overflow_error("wide query identifier exceeds u32");
            return static_cast<std::uint32_t>(v);
        };
        const auto optional32 = [&](std::uint64_t v)
        { return v == UINT64_MAX ? sv::invalid_id : id32(v); };
        id32(payload.node_count);
        id32(payload.tree_node_types.size());
        count32(payload.sources.size());
        count32(payload.skeleton_edges.size());
        count32(payload.node_mapping.size());
        if (block == sv::invalid_id)
            throw std::invalid_argument("invalid wide query block");
        payload.validate();
        sv::SpqrTreeBlockData out;
        out.block = block;
        out.root = id32(payload.root);
        out.input_edge_count = payload.sources.size();
        out.node_types = payload.tree_node_types;
        const auto copy = [&](auto &to, const auto &from, auto convert)
        {
            to.reserve(from.size());
            for (auto value : from)
                to.push_back(convert(value));
        };
        copy(out.node_parents, payload.tree_node_parents, optional32);
        copy(out.child_offsets, payload.tree_child_offsets, count32);
        copy(out.children, payload.tree_children, id32);
        copy(out.skeleton_offsets, payload.skeleton_offsets, count32);
        copy(out.skeleton_node_counts, payload.skeleton_node_counts, count32);
        copy(out.mapping_offsets, payload.node_mapping_offsets, count32);
        copy(out.mappings, payload.node_mapping, id32);
        out.skeleton_edges.reserve(payload.skeleton_edges.size());
        for (const auto &e : payload.skeleton_edges)
            out.skeleton_edges.push_back({id32(e.src), id32(e.dst), optional32(e.real_edge),
                                          optional32(e.virtual_id), optional32(e.twin_tree_node),
                                          optional32(e.twin_edge)});
        out.edge_to_tree_node.assign(payload.sources.size(), sv::invalid_id);
        for (std::uint32_t n = 0; n < out.node_types.size(); ++n)
            for (auto i = out.skeleton_offsets[n]; i < out.skeleton_offsets[n + 1u]; ++i)
            {
                const auto e = out.skeleton_edges[i].real_edge;
                if (e == sv::invalid_id)
                    continue;
                auto &owner = out.edge_to_tree_node.at(e);
                if (owner != sv::invalid_id)
                    throw std::invalid_argument("wide query duplicate real edge owner");
                owner = n;
            }
        // Uses scratch for one cycle only, and fixes the twin edge indexes after reordering
        sv::canonicalize_spqr_s_cycles(out);
        std::uint64_t offset_count = 0, incidence_count = 0;
        for (std::uint32_t n = 0; n < out.node_types.size(); ++n)
            if (out.node_types[n] == 2u)
            {
                offset_count += std::uint64_t(out.skeleton_node_counts[n]) + 1u;
                incidence_count +=
                    2u * std::uint64_t(out.skeleton_offsets[n + 1u] - out.skeleton_offsets[n]);
                count32(offset_count);
                count32(incidence_count);
            }
        out.skeleton_csr_offsets.reserve(offset_count);
        out.skeleton_csr_incidences.reserve(incidence_count);
        out.skeleton_csr_ranges.reserve(out.node_types.size() + 1u);
        out.skeleton_csr_ranges.push_back(0u);
        std::vector<std::uint32_t> degree, cursor;
        for (std::uint32_t n = 0; n < out.node_types.size(); ++n)
        {
            if (out.node_types[n] == 2u)
            {
                const auto vertices = out.skeleton_node_counts[n], first = out.skeleton_offsets[n],
                           last = out.skeleton_offsets[n + 1u];
                degree.assign(vertices, 0u);
                for (auto i = first; i < last; ++i)
                {
                    const auto &e = out.skeleton_edges[i];
                    for (const auto v : {e.source, e.target})
                    {
                        auto &d = degree.at(v);
                        if (d == UINT32_MAX)
                            throw std::overflow_error("wide query R degree overflow");
                        ++d;
                    }
                }
                cursor.resize(vertices);
                std::uint64_t position = out.skeleton_csr_incidences.size();
                for (std::uint32_t v = 0; v < vertices; ++v)
                {
                    cursor[v] = count32(position);
                    out.skeleton_csr_offsets.push_back(cursor[v]);
                    position += degree[v];
                }
                out.skeleton_csr_offsets.push_back(count32(position));
                out.skeleton_csr_incidences.resize(position);
                for (auto i = first; i < last; ++i)
                {
                    const auto &e = out.skeleton_edges[i];
                    out.skeleton_csr_incidences.at(cursor[e.source]++) = i - first;
                    out.skeleton_csr_incidences.at(cursor[e.target]++) = i - first;
                }
            }
            out.skeleton_csr_ranges.push_back(count32(out.skeleton_csr_offsets.size()));
        }
        out.implicit_sp_csr = true;
        out.prefer_wide_static_edges = true;
        sv::prepare_spqr_navigation(out, true, true);
        sv::validate_spqr_tree_block(out, false, 0u);
        return out;
    }

    // Builds in memory the graph structure that queries need for one big component, from all its blocks.

    // Graph data for one whole component, built from all its blocks. Never saved
    // One block alone is not enough. Outside degrees need the whole component
    namespace wide_query_detail
    {
        inline std::uint32_t id32(std::uint64_t value)
        {
            if (value >= UINT32_MAX)
                throw std::overflow_error("wide query topology identifier exceeds u32");
            return static_cast<std::uint32_t>(value);
        }
    }

    class WideQueryTopologyBuilder
    {
        using Data = topology_view::TopologyViewData;
        Data data_;
        std::vector<std::uint32_t> first_block_;
        std::vector<std::uint8_t> signs_;
        std::vector<std::uint8_t> shared_;
        bool finished_ = false;

      public:
        explicit WideQueryTopologyBuilder(std::uint64_t component_nodes)
        {
            wide_query_detail::id32(component_nodes);
            data_.nodes.resize(component_nodes);
            signs_.resize(component_nodes);
            shared_.resize(component_nodes);
            first_block_.assign(component_nodes, UINT32_MAX);
            data_.flags = topology_view::required_header_flags |
                          topology_view::has_snarl_ready_node_metadata_flag |
                          topology_view::has_block_node_degree_codes_flag;
        }

        void mark_trash(std::uint32_t component_node)
        {
            if (finished_)
                throw std::logic_error("wide query context already finalized");
            data_.nodes.at(component_node).flags |= topology_view::node_trash_flag;
        }

        // Edges use block local ids, mapped by vertices. Blocks share only cut vertices
        template <class Vertices, class Sources, class Targets, class Orientations>
        std::uint32_t append(const Vertices &vertices, const Sources &sources,
                             const Targets &targets, const Orientations &orientations)
        {
            namespace tv = topology_view;
            using wide_query_detail::id32;
            if (finished_)
                throw std::logic_error("wide query context already finalized");
            if (sources.size() != targets.size() || sources.size() != orientations.size())
                throw std::invalid_argument("wide query context edge columns differ");
            id32(vertices.size());
            id32(sources.size());
            if (sources.size() > UINT32_MAX - 1u - data_.edges.size())
                throw std::overflow_error("wide query component edge ids exceed u32");
            const auto block = id32(data_.blocks.size());
            if (block > tv::node_snarl_ready_last_bad_mask)
                throw std::overflow_error("wide query block exceeds snarl metadata domain");
            tv::TopologyBlockRecord record{};
            record.block = block;
            record.component = 0u;
            record.node_begin = data_.block_nodes.size();
            record.input_edge_begin = data_.edges.size();
            // A block with only loops does not make its vertex a cut vertex
            bool connecting = false;
            for (std::size_t i = 0; i < sources.size(); ++i)
                connecting |= sources[i] != targets[i];
            for (std::uint64_t raw : vertices)
            {
                const auto v = id32(raw);
                if (v >= data_.nodes.size())
                    throw std::invalid_argument("wide query block vertex outside component");
                if (first_block_[v] == block)
                    throw std::invalid_argument("wide query block repeats vertex");
                // first_block_ also catches a vertex repeated in this block
                if (first_block_[v] != UINT32_MAX)
                    shared_[v] |= 4u;
                if (connecting)
                    shared_[v] = (shared_[v] & 4u) | std::min<unsigned>(2u, (shared_[v] & 3u) + 1u);
                first_block_[v] = block;
                data_.block_nodes.push_back(v);
                data_.block_node_degree_codes.push_back(0u);
            }
            record.node_end = data_.block_nodes.size();
            const auto increment = [&](std::uint32_t local, std::uint8_t sign)
            {
                const auto position = record.node_begin + local;
                const auto v = data_.block_nodes[position];
                signs_[v] |= static_cast<std::uint8_t>(1u << sign);
                auto &code = data_.block_node_degree_codes[position];
                const auto shift = sign * tv::block_node_degree_minus_shift;
                const auto degree = (code >> shift) & tv::block_node_degree_plus_mask;
                if (degree < tv::block_node_degree_saturated_max)
                    code = static_cast<std::uint8_t>(code + (1u << shift));
            };
            for (std::size_t i = 0; i < sources.size(); ++i)
            {
                const auto x = id32(sources[i]), y = id32(targets[i]);
                const auto orientation = orientations[i];
                if (x >= vertices.size() || y >= vertices.size() || orientation > 3u)
                    throw std::invalid_argument("wide query block edge outside domain");
                const auto edge = id32(data_.edges.size());
                data_.edges.push_back({data_.block_nodes[record.node_begin + x],
                                       data_.block_nodes[record.node_begin + y], edge,
                                       static_cast<std::uint8_t>(orientation), 0u, 0u, 0u});
                data_.block_input_edge_ids.push_back(edge);
                data_.block_input_orientations.push_back(orientation);
                data_.block_input_endpoints.push_back({x, y});
                increment(x, orientation & 1u);
                increment(y, 1u - ((orientation >> 1u) & 1u));
            }
            record.input_edge_end = data_.edges.size();
            data_.blocks.push_back(record);
            return block;
        }

        // Stored trees cover only cyclic blocks. Add the bridges from the component section
        template <class EdgeReader>
        void append_missing_bridges(std::uint64_t count, EdgeReader edge_at)
        {
            std::vector<std::pair<std::uint32_t, std::uint32_t>> memberships;
            for (const auto &b : data_.blocks)
                for (auto p = b.node_begin; p < b.node_end; ++p)
                {
                    const auto v = data_.block_nodes[p];
                    if (shared_[v] & 4u)
                        memberships.emplace_back(v, b.block);
                }
            std::sort(memberships.begin(), memberships.end());
            const auto cyclic_owners = first_block_;
            const auto contains = [&](std::uint32_t v, std::uint32_t b)
            {
                return cyclic_owners[v] == b ||
                       std::binary_search(memberships.begin(), memberships.end(),
                                          std::make_pair(v, b));
            };
            // save the block count now, bridges added below must not change later lookups
            const auto stored_blocks = data_.blocks.size();
            std::uint64_t covered = 0u;
            for (std::uint64_t e = 0; e < count; ++e)
            {
                const auto edge = edge_at(e);
                const auto x = wide_query_detail::id32(edge[0]),
                           y = wide_query_detail::id32(edge[1]);
                if (x >= data_.nodes.size() || y >= data_.nodes.size() || edge[2] > 3u)
                    throw std::invalid_argument("wide complete source edge outside context");
                const auto bx = cyclic_owners[x], by = cyclic_owners[y];
                bool found = bx != UINT32_MAX && bx == by;
                if (!found && bx != UINT32_MAX && by != UINT32_MAX)
                {
                    if (contains(y, bx) || contains(x, by))
                        found = true;
                    else
                    {
                        auto it = std::lower_bound(memberships.begin(), memberships.end(),
                                                   std::make_pair(x, 0u));
                        for (; it != memberships.end() && it->first == x && !found; ++it)
                            found = contains(y, it->second);
                    }
                }
                if (found)
                {
                    ++covered;
                    continue;
                }
                if (x == y)
                    throw std::invalid_argument(
                        "wide complete source loop missing from cyclic blocks");
                append(std::array<std::uint32_t, 2>{x, y}, std::array<unsigned, 1>{0u},
                       std::array<unsigned, 1>{1u},
                       std::array<std::uint8_t, 1>{static_cast<std::uint8_t>(edge[2])});
            }
            const auto added = data_.blocks.size() - stored_blocks;
            if (covered + added != count || data_.edges.size() != count)
                throw std::invalid_argument("wide complete source/block edge coverage mismatch");
        }

        Data finish(std::vector<std::uint32_t> expected_cuts)
        {
            namespace tv = topology_view;
            if (finished_)
                throw std::logic_error("wide query context already finalized");
            finished_ = true;
            std::sort(expected_cuts.begin(), expected_cuts.end());
            if (std::adjacent_find(expected_cuts.begin(), expected_cuts.end()) !=
                expected_cuts.end())
                throw std::invalid_argument("wide query BLOCKCUT repeats articulation");
            std::size_t cut_index = 0u;
            // All blocks are added, so reuse first_block_ for cut indices
            for (std::uint32_t v = 0; v < data_.nodes.size(); ++v)
            {
                if (first_block_[v] == UINT32_MAX)
                    throw std::invalid_argument("wide query incomplete component vertex coverage");
                const bool expected =
                    cut_index < expected_cuts.size() && expected_cuts[cut_index] == v;
                if (expected != ((shared_[v] & 3u) > 1u))
                    throw std::invalid_argument(
                        "wide query block membership differs from BLOCKCUT: vertex=" +
                        std::to_string(v) + " expected=" + std::to_string(expected) +
                        " shared=" + std::to_string(shared_[v]) +
                        " first_block=" + std::to_string(first_block_[v]));
                const bool trash = (data_.nodes[v].flags & tv::node_trash_flag) != 0;
                data_.nodes[v].flags |= (!trash && signs_[v] != 3u ? tv::node_tip_flag : 0u) |
                                        (expected ? tv::node_cut_flag : 0u);
                data_.nodes[v].reserved = tv::node_snarl_ready_valid_mask;
                first_block_[v] = UINT32_MAX;
                if (expected)
                {
                    first_block_[v] = static_cast<std::uint32_t>(cut_index++);
                    data_.cuts.push_back({v, 0u, 0u, 0u});
                }
            }
            if (cut_index != expected_cuts.size())
                throw std::invalid_argument("wide query BLOCKCUT vertex outside component");
            for (auto v : data_.block_nodes)
                if (first_block_[v] != UINT32_MAX)
                    ++data_.cuts[first_block_[v]].incidence_end;
            std::uint64_t offset = 0;
            for (auto &cut : data_.cuts)
            {
                const auto count = cut.incidence_end;
                cut.incidence_begin = offset;
                offset += count;
                cut.incidence_end = offset;
            }
            data_.cut_incidences.resize(offset);
            std::vector<std::uint64_t> cursor;
            cursor.reserve(data_.cuts.size());
            for (const auto &cut : data_.cuts)
                cursor.push_back(cut.incidence_begin);
            for (const auto &block : data_.blocks)
                for (auto p = block.node_begin; p < block.node_end; ++p)
                {
                    const auto v = data_.block_nodes[p];
                    if (first_block_[v] == UINT32_MAX)
                        continue;
                    data_.cut_incidences[cursor[first_block_[v]]++] = {
                        block.block, static_cast<std::uint32_t>(p - block.node_begin)};
                    const auto code = data_.block_node_degree_codes[p];
                    if (tv::decode_block_node_degree_plus(code) &&
                        tv::decode_block_node_degree_minus(code))
                    {
                        auto &meta = data_.nodes[v].reserved;
                        const auto count = (meta >> tv::node_snarl_ready_bad_class_shift) & 3u;
                        meta = tv::node_snarl_ready_valid_mask |
                               (std::min(2u, count + 1u) << tv::node_snarl_ready_bad_class_shift) |
                               (count == 0u ? block.block : 0u);
                    }
                }
            std::vector<std::uint32_t>().swap(first_block_);
            std::vector<std::uint8_t>().swap(signs_);
            std::vector<std::uint8_t>().swap(shared_);
            // CSR offsets need u64, because 2*edges can pass UINT32_MAX even if each edge id fits
            data_.csr_offsets.assign(data_.nodes.size() + 1u, 0u);
            for (const auto &e : data_.edges)
            {
                ++data_.csr_offsets[e.source + 1u];
                ++data_.csr_offsets[e.target + 1u];
            }
            for (std::size_t v = 1; v < data_.csr_offsets.size(); ++v)
                data_.csr_offsets[v] += data_.csr_offsets[v - 1];
            data_.csr_arcs.resize(data_.csr_offsets.back());
            cursor = data_.csr_offsets;
            for (std::uint32_t e = 0; e < data_.edges.size(); ++e)
            {
                const auto &edge = data_.edges[e];
                const bool loop = edge.source == edge.target;
                if (loop)
                    data_.flags |= tv::has_self_loop_incidences_flag;
                data_.csr_arcs[cursor[edge.source]++] = {
                    edge.target,
                    e,
                    static_cast<std::uint8_t>(loop ? tv::arc_self_loop_first_flag : 0u),
                    0u,
                    0u,
                    0u};
                data_.csr_arcs[cursor[edge.target]++] = {
                    edge.source,
                    e,
                    static_cast<std::uint8_t>(loop ? tv::arc_self_loop_second_flag : 0u),
                    0u,
                    0u,
                    0u};
            }
            data_.components.push_back({0u, data_.nodes.size(), 0u, data_.edges.size(), 0u,
                                        data_.blocks.size(), 0u, data_.cuts.size()});
            // Not linked to a file yet. bind_owned_once() checks it later against the caller's mapped file
            return std::move(data_);
        }
    };

    // Lets queries read the big components of a split index.
    // Each component graph is built once and the rest is read in place.
    namespace wide_query_detail
    {
        class InputBuffer final : public std::streambuf
        {
            pos_type seekoff(off_type offset, std::ios_base::seekdir dir,
                             std::ios_base::openmode mode) override
            {
                if (!(mode & std::ios_base::in))
                    return pos_type(off_type(-1));
                const auto size = egptr() - eback();
                const auto base = dir == std::ios_base::beg   ? 0
                                  : dir == std::ios_base::cur ? gptr() - eback()
                                  : dir == std::ios_base::end ? size
                                                              : -1;
                if (base < 0 || offset < -base || offset > size - base)
                    return pos_type(off_type(-1));
                setg(eback(), eback() + base + offset, egptr());
                return pos_type(base + offset);
            }
            pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
            {
                return seekoff(off_type(position), std::ios_base::beg, mode);
            }

          public:
            explicit InputBuffer(MappedOuterV4Index::ByteSpan bytes)
            {
                if (bytes.size > std::uint64_t(PTRDIFF_MAX))
                    throw std::overflow_error("wide query input span");
                auto *p = const_cast<char *>(reinterpret_cast<const char *>(bytes.data));
                setg(p, p, p + bytes.size);
            }
        };
        template <class Function> auto read(MappedOuterV4Index::ByteSpan bytes, Function function)
        {
            InputBuffer buffer(bytes);
            std::istream input(&buffer);
            auto value = function(input);
            if (input.peek() != std::char_traits<char>::eof())
                throw std::invalid_argument("wide query section trailing bytes");
            return value;
        }
        inline bool has_complete_components(const MappedOuterV4Index &index)
        {
            for (const auto &section : index.sections())
                if (section.descriptor.type == wide_graph_component_section_type)
                    return true;
            return false;
        }
        struct CompleteComponentView
        {
            MappedOuterV4Index::ByteSpan bytes;
            std::uint64_t root = 0, nodes = 0, edges = 0, cuts = 0, cut_offset = 0, edge_offset = 0,
                          global_nodes = 0;
            bool identity = false;
            std::uint64_t u64(std::uint64_t offset) const
            {
                return MappedOuterV4Index::read_u64(bytes, offset, "wide component query");
            }
            CompleteComponentView(MappedOuterV4Index::ByteSpan input, std::uint64_t global)
                : bytes(input), global_nodes(global)
            {
                if (bytes.size < 48 || std::memcmp(bytes.data, "BFWCOMP\0", 8) != 0 ||
                    MappedOuterV4Index::read_u32(bytes, 8, "wide component query") != 1u)
                    throw std::invalid_argument("invalid complete wide query component header");
                const auto flags = MappedOuterV4Index::read_u32(bytes, 12, "wide component query");
                if (flags > 1u)
                    throw std::invalid_argument("invalid complete wide query component flags");
                identity = flags != 0u;
                root = u64(16);
                nodes = u64(24);
                edges = u64(32);
                cuts = u64(40);
                id32(nodes);
                id32(edges);
                if (!nodes || !edges || nodes > global || cuts > nodes || root >= global ||
                    (identity && root >= nodes))
                    throw std::invalid_argument("invalid complete wide query component counts");
                cut_offset = 48u + (identity ? 0u : 8u * nodes);
                edge_offset = cut_offset + 8u * cuts;
                if (edge_offset > bytes.size || edges > (bytes.size - edge_offset) / 17u ||
                    edge_offset + edges * 17u != bytes.size)
                    throw std::invalid_argument("invalid complete wide query component size");
            }
            std::uint64_t global(std::uint64_t v) const
            {
                if (v >= nodes)
                    throw std::out_of_range("wide component query vertex");
                const auto g = identity ? v : u64(48u + 8u * v);
                if (g >= global_nodes)
                    throw std::out_of_range("wide component query global vertex");
                return g;
            }
            std::array<std::uint64_t, 3> edge(std::uint64_t e) const
            {
                if (e >= edges)
                    throw std::out_of_range("wide component query edge");
                const auto p = edge_offset + 17u * e;
                return {u64(p), u64(p + 8u), bytes.at(p + 16u)};
            }
        };
    }

    // Experimental. Builds each block cut component once and reads the other index parts in place
    class WidePartitionQuerySource
    {
        const MappedPartitionViews &mapped_;
        std::uint64_t trash_begin_;
        BlockCutManifest manifest_;
        std::vector<wide_query_detail::CompleteComponentView> complete_;
        std::vector<std::size_t> full_for_component_;
        struct Entry
        {
            bool component;
            std::uint64_t ordinal;
            bool tree_only = false;
        };
        std::vector<Entry> entries_;

      public:
        struct Owner
        {
            topology_view::TopologyViewData data;
            std::vector<std::uint64_t> mapping;
            std::vector<std::unique_ptr<spqr_view::SpqrTreeBlockData>> owned_trees;
            std::vector<spqr_view::BorrowedSpqrTree> trees;
        };
        struct Shard
        {
            std::optional<MappedPartitionViews::ShardViews> ordinary;
            std::shared_ptr<Owner> owner;
            topology_view::MappedTopologyView topology;
            ShardDescriptor descriptor;
            std::uint64_t bridge_blocks = 0u;
            std::optional<spqr_view::BorrowedSpqrTree> tree(std::uint32_t block,
                                                            std::uint64_t ordinal) const
            {
                if (owner)
                {
                    const auto &t = owner->trees.at(block);
                    if (t.valid())
                        return t;
                    return std::nullopt;
                }
                const auto records = ordinary->spqr.tree_blocks();
                const auto stored = ordinal < records.size && records.at(ordinal).block == block
                                        ? ordinary->spqr.block(ordinal)
                                        : ordinary->spqr.find_block(block);
                if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                    stored.traversal_preorder().empty())
                    return std::nullopt;
                return spqr_view::BorrowedSpqrTree::bind(stored);
            }
        };

        explicit WidePartitionQuerySource(const MappedPartitionViews &mapped,
                                          std::uint64_t trash_begin)
            : mapped_(mapped), trash_begin_(trash_begin)
        {
            const auto &index = mapped_.index();
            const auto *section = index.find_unique_section(block_cut_section_type);
            if (section)
            {
                const auto bytes = index.section_payload(*section);
                manifest_ =
                    wide_query_detail::read(bytes, [&](std::istream &input)
                                            { return BlockCutManifest::read(input, bytes.size); });
            }
            std::vector<std::uint64_t> counts;
            for (const auto &shard : index.shards())
                counts.push_back(shard.descriptor.counts.nodes);
            manifest_.validate(index.global_counts().nodes, counts);
            for (const auto &section : index.sections())
                if (section.descriptor.type == wide_graph_component_section_type)
                    complete_.emplace_back(index.section_payload(section),
                                           index.global_counts().nodes);
            if (!section && complete_.empty())
                throw std::invalid_argument(
                    "wide query requires BLOCKCUT or complete tree components");
            // Components that are trees (no cycle) have no block cut entry. The others keep their order
            for (std::size_t c = 0; c < complete_.size(); ++c)
                if (complete_[c].edges + 1u != complete_[c].nodes)
                    full_for_component_.push_back(c);
            if (!complete_.empty() && full_for_component_.size() != manifest_.components.size())
                throw std::invalid_argument("wide query component/manifest count mismatch");
            std::vector<std::uint64_t> component_by_shard(counts.size(), UINT64_MAX);
            for (std::size_t c = 0; c < manifest_.components.size(); ++c)
            {
                const auto &component = manifest_.components[c];
                for (auto b = component.first_block;
                     b < component.first_block + component.block_count; ++b)
                {
                    const auto shard = manifest_.blocks.at(b).shard;
                    if (component_by_shard.at(shard) != UINT64_MAX)
                        throw std::invalid_argument("wide query repeated manifest shard");
                    component_by_shard[shard] = c;
                }
            }
            std::vector<std::uint8_t> seen(manifest_.components.size());
            for (std::size_t s = 0; s < counts.size(); ++s)
            {
                const auto c = component_by_shard[s];
                if (c == UINT64_MAX)
                    entries_.push_back({false, s});
                else if (!seen[c])
                {
                    seen[c] = 1u;
                    entries_.push_back({true, c});
                }
            }
            for (std::size_t c = 0; c < complete_.size(); ++c)
                if (complete_[c].edges + 1u == complete_[c].nodes)
                    entries_.push_back({true, c, true});
        }
        std::size_t shard_count() const { return entries_.size(); }

        Shard bind_shard(std::size_t ordinal) const
        {
            const auto &entry = entries_.at(ordinal);
            if (!entry.component)
            {
                auto ordinary = mapped_.bind_shard(entry.ordinal);
                return {ordinary, {}, ordinary.topology, ordinary.shard->descriptor};
            }
            namespace tv = topology_view;
            using wide_query_detail::id32;
            const auto &index = mapped_.index();
            const BlockCutComponent empty_component{};
            const auto &component =
                entry.tree_only ? empty_component : manifest_.components.at(entry.ordinal);
            const auto *full =
                complete_.empty()
                    ? nullptr
                    : &complete_.at(entry.tree_only ? entry.ordinal
                                                    : full_for_component_.at(entry.ordinal));
            id32(index.global_counts().nodes);
            auto owner = std::make_shared<Owner>();
            std::vector<std::uint32_t> inverse(index.global_counts().nodes, UINT32_MAX);
            if (full)
            {
                owner->mapping.reserve(full->nodes);
                for (std::uint64_t v = 0; v < full->nodes; ++v)
                {
                    const auto g = full->global(v);
                    if (inverse[g] != UINT32_MAX)
                        throw std::invalid_argument("wide query complete mapping duplicate");
                    inverse[g] = id32(v);
                    owner->mapping.push_back(g);
                }
                if (inverse[full->root] == UINT32_MAX)
                    throw std::invalid_argument("wide complete component root is not mapped");
            }
            const auto global = [&](std::uint64_t shard, std::uint64_t local)
            {
                const auto &record = index.shard(shard);
                if (local >= record.descriptor.counts.nodes)
                    throw std::out_of_range("wide query shard-local vertex");
                return record.identity_mapping ? local : index.shard_mapping(record).at(local);
            };
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
            {
                const auto shard = manifest_.blocks.at(b).shard;
                for (std::uint64_t local = 0; local < index.shard(shard).descriptor.counts.nodes;
                     ++local)
                {
                    const auto raw = global(shard, local);
                    if (raw >= inverse.size())
                        throw std::out_of_range("wide query global mapping");
                    if (inverse[raw] == UINT32_MAX)
                    {
                        if (full)
                            throw std::invalid_argument(
                                "wide cyclic shard outside complete component");
                        inverse[raw] = id32(owner->mapping.size());
                        owner->mapping.push_back(raw);
                    }
                }
            }
            WideQueryTopologyBuilder context(owner->mapping.size());
            for (std::uint32_t v = 0; v < owner->mapping.size(); ++v)
                if (owner->mapping[v] >= trash_begin_)
                    context.mark_trash(v);
            std::vector<std::uint32_t> expected_cuts;
            for (const auto &cut : manifest_.cuts)
            {
                bool belongs = false;
                for (auto i = cut.first_incidence; i < cut.first_incidence + cut.incidence_count;
                     ++i)
                {
                    const auto incidence = manifest_.incidences.at(i);
                    if (incidence.block < component.first_block ||
                        incidence.block >= component.first_block + component.block_count)
                        continue;
                    belongs = true;
                    if (global(manifest_.blocks.at(incidence.block).shard, incidence.local_node) !=
                        cut.global_node)
                        throw std::invalid_argument(
                            "wide query BLOCKCUT endpoint identity mismatch");
                }
                if (belongs)
                    expected_cuts.push_back(inverse.at(cut.global_node));
            }
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
            {
                const auto record = manifest_.blocks.at(b);
                const auto &shard = index.shard(record.shard);
                if (record.flags & block_cut_wide_spqr_flag)
                {
                    auto payload =
                        wide_query_detail::read(index.shard_payload(shard), [](std::istream &input)
                                                { return WideSpqrPayload::read(input); });
                    if (payload.source_node_count != shard.descriptor.counts.nodes ||
                        payload.source_edge_count != shard.descriptor.counts.edges)
                        throw std::invalid_argument("wide query payload/source binding");
                    project_wide_query_to_source(payload);
                    std::vector<std::uint32_t> vertices;
                    vertices.reserve(payload.source_node_count);
                    for (std::uint64_t v = 0; v < payload.source_node_count; ++v)
                        vertices.push_back(inverse.at(global(record.shard, v)));
                    const auto block = context.append(vertices, payload.sources, payload.targets,
                                                      payload.orientations);
                    auto tree = std::make_unique<spqr_view::SpqrTreeBlockData>(
                        make_wide_query_tree(payload, block));
                    owner->trees.push_back(spqr_view::BorrowedSpqrTree::bind_owned(*tree));
                    owner->owned_trees.push_back(std::move(tree));
                }
                else
                {
                    const auto bound = mapped_.bind_shard(record.shard);
                    for (std::uint64_t i = 0; i < bound.topology.cuts().size; ++i)
                        expected_cuts.push_back(inverse.at(
                            bound.topology.global_node(bound.topology.cuts().at(i).node)));
                    for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                    {
                        const auto block = bound.topology.blocks().at(i);
                        std::vector<std::uint32_t> vertices, sources, targets;
                        std::vector<std::uint8_t> orientations;
                        for (auto v = block.node_begin; v < block.node_end; ++v)
                            vertices.push_back(inverse.at(
                                bound.topology.global_node(bound.topology.block_nodes().at(v))));
                        for (auto e = block.input_edge_begin; e < block.input_edge_end; ++e)
                        {
                            const auto pair = bound.topology.block_input_endpoints().at(e);
                            sources.push_back(pair.source);
                            targets.push_back(pair.target);
                            orientations.push_back(bound.topology.block_input_orientations().at(e));
                        }
                        const auto query_block =
                            context.append(vertices, sources, targets, orientations);
                        const auto stored = bound.spqr.find_block(block.block);
                        if (stored.valid() && !stored.empty())
                            owner->trees.push_back(
                                spqr_view::BorrowedSpqrTree::bind(stored).with_query_block_id(
                                    query_block));
                        else
                            owner->trees.emplace_back();
                    }
                }
            }
            std::sort(expected_cuts.begin(), expected_cuts.end());
            expected_cuts.erase(std::unique(expected_cuts.begin(), expected_cuts.end()),
                                expected_cuts.end());
            const auto cyclic_blocks = owner->trees.size();
            if (full)
            {
                std::vector<std::uint32_t> full_cuts;
                full_cuts.reserve(full->cuts);
                for (std::uint64_t c = 0; c < full->cuts; ++c)
                {
                    const auto v = full->u64(full->cut_offset + 8u * c);
                    if (v >= full->nodes || (!full_cuts.empty() && v <= full_cuts.back()))
                        throw std::invalid_argument("wide complete component cut order");
                    full_cuts.push_back(id32(v));
                }
                if (!std::includes(full_cuts.begin(), full_cuts.end(), expected_cuts.begin(),
                                   expected_cuts.end()))
                    throw std::invalid_argument("wide cyclic cuts outside complete component");
                expected_cuts = std::move(full_cuts);
                context.append_missing_bridges(full->edges,
                                               [&](std::uint64_t e) { return full->edge(e); });
            }
            std::vector<std::uint32_t>().swap(inverse);
            owner->data = context.finish(std::move(expected_cuts));
            owner->trees.resize(owner->data.blocks.size()); // bridges have no SPQR tree
            tv::LiveTopologyLogicalBinding binding;
            binding.shard_index = ordinal;
            binding.global_node_count = index.global_counts().nodes;
            binding.counts = {owner->data.nodes.size(), owner->data.edges.size(), 1u,
                              owner->data.blocks.size()};
            binding.local_to_global = {owner->mapping.data(), owner->mapping.size()};
            const auto topology = tv::MappedTopologyView::bind_owned_once(owner->data, binding);
            return {
                {}, owner, topology, {0u, 0u, binding.counts}, owner->trees.size() - cyclic_blocks};
        }
    };
}
