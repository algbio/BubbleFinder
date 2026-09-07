// Builds a partitioned .spqri index from a graph, one block at a time so memory stays low, and stores the haplotype
// paths when the input has them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqr64_index_reader.hpp"

// Builds partitioned SPQR index files from GFA or GBZ graphs.
struct SpqrGraphFFI64;

namespace spqr_index
{

    class DirSpqrSuperbubbleCertificateSink
    {
      public:
        virtual ~DirSpqrSuperbubbleCertificateSink() = default;
        virtual void
        push(std::uint64_t shard_index,
             const haplobubble::spqr_topology::SuperbubbleKernelCertificate &certificate) = 0;
    };

    // State for one index part, used by one thread. A set hook needs all three pointers
    struct DirSpqrSuperbubbleHook
    {
        haplobubble::spqr_topology::SuperbubbleWorkspace *workspace = nullptr;
        haplobubble::spqr_topology::DirectedRawSuperbubbleSink *directed_sink = nullptr;
        DirSpqrSuperbubbleCertificateSink *certificate_sink = nullptr;
    };

    void apply_wide_spqr_profile(gfa_wide::Graph &graph, std::string_view profile,
                                 std::uint32_t threads);

    bool wide_block_needs_wide_payload(std::uint64_t nodes, std::uint64_t edges) noexcept;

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
        std::vector<std::uint64_t> cut_vertices;
        std::vector<std::uint8_t> cut_degrees;
        std::vector<std::uint8_t> manifest_degrees;
    };

    std::vector<std::uint8_t> build_component_fragment(const gfa_wide::Graph &graph,
                                                       const gfa_wide::Partition &partition,
                                                       std::size_t component, std::uint32_t threads,
                                                       std::uint64_t *block_count = nullptr,
                                                       std::string_view profile = "raw",
                                                       bool macro_tree_cache = false);

    void build_partitioned_spqri(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                 const std::string &output_path, std::uint32_t threads,
                                 std::uint32_t max_component_workers = 0,
                                 std::string_view profile = "raw", bool macro_tree_cache = false,
                                 bool build_dir_spqr = false,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook = nullptr,
                                 bool build_top_view = false);

    void build_partitioned_spqri(gfa_wide::Graph &graph, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers = 0,
                                 std::string_view profile = "raw", bool macro_tree_cache = false,
                                 bool build_dir_spqr = false,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook = nullptr,
                                 bool build_top_view = false);

    void build_partitioned_spqri(const std::string &gfa_path, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers = 0,
                                 std::string_view profile = "raw", bool macro_tree_cache = false,
                                 bool retain_source_metadata = false, bool build_dir_spqr = false,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook = nullptr,
                                 bool build_top_view = false);

    // Builds a temporary index when a command runs straight on GFA. Saving a .spqri uses the full builder
    void build_transient_top_view_spqri(const std::string &gfa_path, const std::string &output_path,
                                        std::uint32_t threads,
                                        std::uint32_t max_component_workers = 0,
                                        std::string_view profile = "raw",
                                        bool macro_tree_cache = false,
                                        bool retain_source_metadata = false);

    void build_partitioned_gbz_spqri(const std::string &gbz_path, const std::string &output_path,
                                     std::uint32_t threads, std::uint32_t max_component_workers = 0,
                                     std::string_view profile = "raw",
                                     bool macro_tree_cache = false, bool build_dir_spqr = false,
                                     const DirSpqrSuperbubbleHook *dir_sb_hook = nullptr,
                                     bool build_top_view = false);

    WideSnarlBlocks build_wide_snarl_blocks(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                            std::size_t component, std::uint32_t threads);

    spqr_partition_index::WideSpqrPayload
    build_wide_snarl_payload(WideSnarlBlock &block, spqr_partition_index::WideSpqrGraph graph);

}
