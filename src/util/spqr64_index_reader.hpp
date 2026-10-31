// Reads the stored SPQR trees and topology of very big blocks, whose ids do not fit in 32 bits. Normal blocks keep
// 32 bit ids to save memory, so only these blocks pay for 64 bit ids.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iosfwd>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include "util/spqr_partition_views.hpp"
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

    // Turns the stored SPQR data of a big block into the tree type queries use. Ids must fit in 32 bits.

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
