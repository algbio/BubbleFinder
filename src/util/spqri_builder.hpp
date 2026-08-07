// Builds a partitioned .spqri index from a graph, one block at a time so memory stays low, and stores the haplotype
// paths when the input has them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/spqr64_index_reader.hpp"

// Builds partitioned SPQR index files from GFA or GBZ graphs.
struct SpqrGraphFFI64;

namespace spqr_index
{

    struct WideGraphDeleter
    {
        void operator()(SpqrGraphFFI64 *graph) const;
    };

    struct WideSnarlBlock
    {
        std::vector<std::uint64_t> local_to_global;
        bool identity_mapping = false;
        spqr_partition_index::WideSpqrGraph graph;
        std::unique_ptr<SpqrGraphFFI64, WideGraphDeleter> spqr_graph;
    };

    struct WideSnarlBlocks
    {
        std::vector<WideSnarlBlock> blocks;
        spqr_partition_index::BlockCutManifest manifest;
    };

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

    WideSnarlBlocks build_wide_snarl_blocks(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                            std::size_t component, std::uint32_t threads);

    spqr_partition_index::WideSpqrPayload
    build_wide_snarl_payload(WideSnarlBlock &block, spqr_partition_index::WideSpqrGraph graph);

}
