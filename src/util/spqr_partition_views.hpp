// Reads the parts of a .spqri file in place with mmap, without copying them into memory. This keeps memory low on
// big graphs, because a query reads only the parts it needs. There are views for the node names, the topology, the
// SPQR trees, the graph with both orientations of each node and the compressed SPQR trees, and a walk that visits a
// tree from a chosen root.
#pragma once

#include <array>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <string>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"

// Node names of the whole graph, and graph components too big for 32 bit ids, as stored in a split index.
namespace spqr_partition_index
{

    inline constexpr SectionType global_node_names_section_type = {'G', 'L', 'O', 'B',
                                                                   'N', 'A', 'M', 'E'};
    inline constexpr SectionType residual_graph_edges_section_type = {'R', 'E', 'S', 'E',
                                                                      'D', 'G', 'E', 'S'};
    inline constexpr SectionType wide_graph_component_section_type = {'W', 'I', 'D', 'E',
                                                                      'C', 'O', 'M', 'P'};
    inline constexpr SectionType graph_profile_section_type = {'G', 'R', 'A', 'P',
                                                               'H', 'V', 'I', 'E'};
    inline constexpr SectionType oriented_shards_section_type = {'O', 'R', 'I', 'E',
                                                                 'N', 'T', 'E', 'D'};

    struct WideGraphComponent
    {
        std::uint64_t root = 0;
        std::uint64_t node_count = 0;
        bool identity_mapping = false;
        std::vector<std::uint64_t> local_to_global;
        gfa_wide::EdgeColumns edges;
        std::vector<std::uint64_t> cut_vertices;
    };

    struct GlobalNodeNames
    {
        gfa_wide::NodeNameMode mode = gfa_wide::NodeNameMode::stored;
        std::uint64_t count = 0;
        std::uint64_t numeric_base = 0;
        std::uint64_t trash_begin = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> offsets;
        std::vector<char> bytes;

        void validate() const;
        std::string get(std::uint64_t node) const;
        static GlobalNodeNames read(std::istream &in);
        static GlobalNodeNames read(std::istream &in, std::uint64_t size);
    };

    void write_global_node_names(std::ostream &out, const gfa_wide::Graph &graph);
    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::uint64_t *cut_vertices, std::uint64_t cut_count);
    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::vector<std::uint64_t> &cut_vertices);
    WideGraphComponent read_wide_graph_component(std::istream &in, std::uint64_t size,
                                                 std::uint64_t global_nodes);

}
