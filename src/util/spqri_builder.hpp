// Builds a partitioned .spqri index from a graph, one block at a time so memory stays low, and stores the haplotype
// paths when the input has them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/index_haplotypes.hpp"
#include "util/top_view.hpp"
#include "util/spqr64_index_reader.hpp"
#include "util/all_topology.hpp"
#include "util/spqr_partition_views.hpp"

// Builds partitioned SPQR index files from GFA or GBZ graphs.
struct SpqrGraphFFI64;
namespace bfcore::spqr_live
{
    class Writer;
}

namespace spqr_partition_index
{
    namespace spqr_view
    {
        class BorrowedSpqrTree;
    }
    namespace topology_view
    {
        class MappedTopologyView;
    }
    namespace split_view
    {
        class SplitView;
    }
    namespace top_view::writer
    {
        class CanonicalNameNamespaceStorage;
        class ValidatedCanonicalNameNamespaceView;
    }
}

namespace spqr_index
{

    // Set before block workers start and restored after they finish. Reading is not affected
    class ScopedSpReductionPolicy final
    {
      public:
        explicit ScopedSpReductionPolicy(bool enabled);
        ~ScopedSpReductionPolicy();
        ScopedSpReductionPolicy(const ScopedSpReductionPolicy &) = delete;
        ScopedSpReductionPolicy &operator=(const ScopedSpReductionPolicy &) = delete;

      private:
        bool previous_;
    };

    // Set before workers start, restored after they all finish
    class ScopedMacroSnarlRunner final
    {
      public:
        explicit ScopedMacroSnarlRunner(haplobubble::spqr_topology::MacroSnarlRunner runner);
        ~ScopedMacroSnarlRunner();
        ScopedMacroSnarlRunner(const ScopedMacroSnarlRunner &) = delete;
        ScopedMacroSnarlRunner &operator=(const ScopedMacroSnarlRunner &) = delete;

      private:
        haplobubble::spqr_topology::MacroSnarlRunner previous_;
    };

    struct NativeStructuralReadyRequest
    {
        std::string input_path;
        // Only its parent folder is used, for temp files. Nothing is written to this path
        std::string scratch_anchor_path;
        std::uint32_t threads = 1u;
        bool include_haplotypes = false;
        bool include_directed = false;
        // Test switch to keep source paths and profile data for later serialization
        bool retain_serialization_state = false;
        // Allow components with 64 bit ids. They are saved without the directed SPQR data
        bool allow_wide_components = false;
    };

    struct NativeStructuralReadyCertificate
    {
        std::uint32_t version = 1u;
        std::uint64_t graph_nodes = 0u;
        std::uint64_t graph_edges = 0u;
        std::uint64_t graph_components = 0u;
        std::uint64_t isolated_components = 0u;
        std::uint64_t shards = 0u;
        std::uint64_t raw_blocks = 0u;
        std::uint64_t raw_tree_blocks = 0u;
        std::uint64_t raw_tree_nodes = 0u;
        std::uint64_t directed_blocks = 0u;
        std::uint64_t directed_tree_nodes = 0u;
        std::uint64_t canonical_names = 0u;
        std::uint64_t profile_count = 0u;
        std::uint64_t eligible_groups = 0u;
        std::uint64_t raw_observer_calls = 0u;
        std::uint64_t wide_components = 0u;
        std::uint64_t wide_blocks = 0u;
        // Components with 64 bit ids skip the optional directed SPQR data, as spqri-create does
        std::uint64_t directed_omitted_wide_components = 0u;
        bool include_haplotypes = false;
        bool include_directed = false;
        bool structural_bindings_validated = false;
        bool source_transients_released = false;
        // Building the index runs no bubble search
        std::uint64_t bubble_kernel_calls = 0u;
        std::uint64_t serialized_index_bytes = 0u;
    };

    // Moving this handle never moves the data. Pointers into it must not outlive it
    class NativeStructuralReady final
    {
      public:
        NativeStructuralReady();
        ~NativeStructuralReady();
        NativeStructuralReady(NativeStructuralReady &&) noexcept;
        NativeStructuralReady &operator=(NativeStructuralReady &&) noexcept;
        NativeStructuralReady(const NativeStructuralReady &) = delete;
        NativeStructuralReady &operator=(const NativeStructuralReady &) = delete;

        bool valid() const noexcept;
        // Writes the index from prepared data (no graph read, no bubble search). No fsync
        void write_partitioned(const std::string &path, std::uint32_t threads) const;
        const NativeStructuralReadyCertificate &certificate() const;
        const gfa_wide::Graph &graph_names() const;
        const spqr_partition_index::haplotype_postings::PreparedProfileView &profiles() const;
        const spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage &
        canonical_names() const;
        std::size_t shard_count() const;
        const spqr_partition_index::topology_view::MappedTopologyView &
        topology(std::size_t shard) const;
        // An invalid tree means a trivial block
        spqr_partition_index::spqr_view::BorrowedSpqrTree raw_tree(std::size_t shard,
                                                                   std::uint32_t block) const;
        // Throws unless include_directed was set
        spqr_partition_index::split_view::SplitView directed(std::size_t shard) const;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        const Impl &require_impl() const;
        friend NativeStructuralReady
        build_native_gfa_structural_ready(const NativeStructuralReadyRequest &request,
                                          std::unique_ptr<gfa_wide::Graph> parsed_graph,
                                          std::unique_ptr<gfa_wide::Partition> prepared_partition);
    };

    // GFA only (plain .gfa/.gfa1/.gfa2). Builds the structure, with no bubbles and no output
    // An optional prepared partition must come from the same parsed graph
    NativeStructuralReady build_native_gfa_structural_ready(
        const NativeStructuralReadyRequest &request,
        std::unique_ptr<gfa_wide::Graph> parsed_graph = nullptr,
        std::unique_ptr<gfa_wide::Partition> prepared_partition = nullptr);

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

    // Superbubbles only, no profiles or index. Callbacks run before it returns
    bool
    compute_gfa_superbubbles(const std::string &path, std::uint32_t threads,
                             haplobubble::spqr_topology::DirectedRawSuperbubbleSink &sink,
                             const std::function<void(const gfa_wide::Graph &)> &consume_names);

    bool compute_gfa_ultrabubbles(const std::string &path, std::uint32_t threads,
                                  haplobubble::spqr_topology::SignedRawUltrabubbleSink &sink,
                                  const std::function<void(const gfa_wide::Graph &)> &consume_names,
                                  bool synchronous_single_worker_sink = false);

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

    // Prepared columns, not bytes. Building this does not write an index
    struct PreparedWideSerializationComponent
    {
        WideSnarlBlocks forest;
        std::vector<spqr_partition_index::WideSpqrPayload> payloads;
        // Trivial blocks have no SPQR tree, so they keep a plain topology record instead
        std::vector<std::optional<spqr_partition_index::topology_view::TopologyViewData>>
            trivial_topologies;
    };
    PreparedWideSerializationComponent
    prepare_wide_serialization_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                         std::size_t component_index, std::uint32_t threads);

    // The whole input component, kept for the queries. Temporary, it does not cache answers
    struct PreparedWideQueryComponent
    {
        std::vector<std::uint64_t> mapping;
        spqr_partition_index::topology_view::TopologyViewData topology_data;
        std::optional<spqr_partition_index::topology_view::MappedTopologyView> topology;
        std::vector<spqr_partition_index::spqr_view::SpqrTreeBlockData> trees;
    };

    std::unique_ptr<PreparedWideQueryComponent>
    build_wide_query_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                               std::size_t component, std::uint32_t threads,
                               std::uint64_t logical_shard);

    void
    compute_wide_ultrabubble_component(const PreparedWideQueryComponent &component,
                                       haplobubble::spqr_topology::SignedRawUltrabubbleSink &sink);

    spqr_partition_index::top_view::TopViewData compute_wide_top_view_component(
        PreparedWideQueryComponent &component,
        const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView &names,
        std::uint64_t shard_index, std::uint32_t workers);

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
                                 bool build_top_view = false,
                                 bfcore::spqr_live::Writer *progress = nullptr);

    // Optional. Also saves the haplotype path data
    // Costs one more read of the source and more peak memory. Needs the profile "raw"
    void build_partitioned_spqri_with_source_carriers(
        const std::string &gfa_path, const std::string &output_path, std::uint32_t threads,
        std::uint32_t max_component_workers = 0, std::string_view profile = "raw",
        bool macro_tree_cache = false, bool build_dir_spqr = false,
        const DirSpqrSuperbubbleHook *dir_sb_hook = nullptr, bool build_top_view = false,
        bfcore::spqr_live::Writer *progress = nullptr);

    // Builds a temporary index when a command runs straight on GFA. Saving a .spqri uses the full builder
    void build_transient_top_view_spqri(const std::string &gfa_path, const std::string &output_path,
                                        std::uint32_t threads,
                                        std::uint32_t max_component_workers = 0,
                                        std::string_view profile = "raw",
                                        bool macro_tree_cache = false,
                                        bool retain_source_metadata = false);

    // The callback may use the graph names, results and profiles only during the call
    using TransientTopViewConsumer =
        std::function<void(const gfa_wide::Graph &,
                           const spqr_partition_index::haplotype_postings::PreparedProfileView &,
                           const std::vector<spqr_partition_index::top_view::TopViewData> &)>;

    void build_transient_top_view_in_memory(
        const std::string &gfa_path, const std::string &descriptor_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool retain_source_metadata, const TransientTopViewConsumer &consumer,
        // Query only, called when there are no haplotypes. Not used when saving
        const std::function<void()> &empty_haplotype_consumer = {});

    void build_partitioned_gbz_spqri(const std::string &gbz_path, const std::string &output_path,
                                     std::uint32_t threads, std::uint32_t max_component_workers = 0,
                                     std::string_view profile = "raw",
                                     bool macro_tree_cache = false, bool build_dir_spqr = false,
                                     const DirSpqrSuperbubbleHook *dir_sb_hook = nullptr,
                                     bool build_top_view = false,
                                     bfcore::spqr_live::Writer *progress = nullptr);

    WideSnarlBlocks build_wide_snarl_blocks(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                            std::size_t component, std::uint32_t threads,
                                            bool include_bridges = false);

    spqr_partition_index::WideSpqrPayload
    build_wide_snarl_payload(WideSnarlBlock &block, spqr_partition_index::WideSpqrGraph graph);

}
