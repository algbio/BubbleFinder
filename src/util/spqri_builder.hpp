// Builds a partitioned .spqri index from a graph, one block at a time so memory stays low, and stores the haplotype
// paths when the input has them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "io/partitioned_input.hpp"

// Builds partitioned SPQR index files from GFA or GBZ graphs.
namespace spqr_index
{

    std::vector<std::uint8_t> build_component_fragment(const gfa_wide::Graph &graph,
                                                       const gfa_wide::Partition &partition,
                                                       std::size_t component, std::uint32_t threads,
                                                       std::uint64_t *block_count = nullptr);

    void build_partitioned_spqri(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                 const std::string &output_path, std::uint32_t threads,
                                 std::uint32_t max_component_workers = 0);

    void build_partitioned_spqri(gfa_wide::Graph &graph, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers = 0);

    void build_partitioned_spqri(const std::string &gfa_path, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers = 0);

}
