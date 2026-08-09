// Reads the stored SPQR trees and topology of very big blocks, whose ids do not fit in 32 bits. Normal blocks keep
// 32 bit ids to save memory, so only these blocks pay for 64 bit ids.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <vector>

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

}
