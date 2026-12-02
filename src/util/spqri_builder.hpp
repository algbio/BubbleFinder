// Builds a partitioned .spqri index from a graph, one block at a time so memory stays low, and stores the haplotype
// paths when the input has them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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
    namespace logical_haplotypes
    {
        struct LogicalHaplotypePartition;
    }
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

    // Each S/P reduced block keeps the cheaper of its compressed form and the full tree
    // always_compact keeps them all compressed (for tests)
    class ScopedWideCompactRetention final
    {
      public:
        explicit ScopedWideCompactRetention(bool always_compact);
        ~ScopedWideCompactRetention();
        ScopedWideCompactRetention(const ScopedWideCompactRetention &) = delete;
        ScopedWideCompactRetention &operator=(const ScopedWideCompactRetention &) = delete;

      private:
        bool previous_;
    };

    // Set before workers start, restored after they all finish
    class ScopedMacroSnarlRunner final
    {
      public:
        // Keep the lookup table unless the snarl runner says it does not need it
        explicit ScopedMacroSnarlRunner(haplobubble::spqr_topology::MacroSnarlRunner runner,
                                        bool requires_core_owner_index = true);
        ~ScopedMacroSnarlRunner();
        ScopedMacroSnarlRunner(const ScopedMacroSnarlRunner &) = delete;
        ScopedMacroSnarlRunner &operator=(const ScopedMacroSnarlRunner &) = delete;

      private:
        haplobubble::spqr_topology::MacroSnarlRunner previous_;
        bool previous_requires_core_owner_index_;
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

    namespace detail
    {
        // Test only. Writes the data of one block with 64 bit ids, not a full index file
        void
        write_single_wide_block_payload_for_testing(gfa_wide::Graph &graph, std::ostream &out,
                                                    std::uint32_t threads,
                                                    bfcore::spqr_live::Writer *progress = nullptr);
    }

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

    struct WidePayloadResultDeleter
    {
        void operator()(SpqrPayloadResult64 *result) const;
    };

    // Keeps the packed Rust data and stores endpoints once, so no C++ tree is built
    struct PreparedWideSerializationPayload
    {
        std::uint64_t source_node_count = 0;
        std::uint64_t source_edge_count = 0;
        std::uint64_t node_count = 0;
        std::uint64_t tree_node_count = 0;
        gfa_wide::EdgeColumns graph;
        std::unique_ptr<SpqrPayloadResult64, WidePayloadResultDeleter> result;

        void write(std::ostream &out) const;
    };

    // Prepared columns, not bytes. Building this does not write an index
    struct PreparedWideSerializationComponent
    {
        WideSnarlBlocks forest;
        // Trivial blocks get no tree data
        std::vector<std::unique_ptr<PreparedWideSerializationPayload>> payloads;
        // Trivial blocks have no SPQR tree, so they keep a plain topology record instead
        std::vector<std::unique_ptr<spqr_partition_index::topology_view::TopologyViewData>>
            trivial_topologies;
    };
    PreparedWideSerializationComponent
    prepare_wide_serialization_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                         std::size_t component_index, std::uint32_t threads);

    // The whole input component, kept for the queries. Temporary, it does not cache answers
    struct PreparedWideQueryEdge64;
    // Slots are allocated only when used, so a bridge costs 8 bytes, not a whole tree
    template <class T> class SparseSlots
    {
      public:
        using Tree = T;
        std::size_t size() const noexcept { return slots_.size(); }
        bool empty() const noexcept { return slots_.empty(); }
        void reserve(std::size_t count) { slots_.reserve(count); }
        void resize(std::size_t count)
        {
            if (!slots_.empty())
                throw std::logic_error("sparse slots resized twice");
            slots_.resize(count);
        }
        const T &operator[](std::size_t block) const
        {
            static const T absent{};
            const auto &slot = slots_[block];
            return slot ? *slot : absent;
        }
        const T &at(std::size_t block) const
        {
            if (block >= slots_.size())
                throw std::out_of_range("sparse slot");
            return (*this)[block];
        }
        T *get(std::size_t block) { return slots_.at(block).get(); }
        const T *find(std::size_t block) const { return slots_.at(block).get(); }
        void emplace(std::size_t block, T &&value)
        {
            auto &slot = slots_.at(block);
            if (slot)
                throw std::logic_error("sparse slot bound twice");
            slot = std::make_unique<T>(std::move(value));
        }
        void reset(std::size_t block) { slots_.at(block).reset(); }
        void push_back(T &&value) { slots_.push_back(std::make_unique<T>(std::move(value))); }
        void push_back(std::unique_ptr<T> value) { slots_.push_back(std::move(value)); }
        std::unique_ptr<T> take(std::size_t block) { return std::move(slots_.at(block)); }
        void push_back_absent() { slots_.emplace_back(); }
        class const_iterator
        {
          public:
            const_iterator(const SparseSlots *owner, std::size_t index)
                : owner_(owner), index_(index)
            {
            }
            const T &operator*() const { return (*owner_)[index_]; }
            const_iterator &operator++()
            {
                ++index_;
                return *this;
            }
            bool operator!=(const const_iterator &other) const { return index_ != other.index_; }

          private:
            const SparseSlots *owner_;
            std::size_t index_;
        };
        const_iterator begin() const { return {this, 0u}; }
        const_iterator end() const { return {this, slots_.size()}; }

      private:
        std::vector<std::unique_ptr<T>> slots_;
    };
    using CompactTreeSlots = SparseSlots<spqr_partition_index::spqr_view::CompactSpqrTree>;
    using TreeSlots = SparseSlots<spqr_partition_index::spqr_view::SpqrTreeBlockData>;

    struct PreparedWideQueryComponent
    {
        PreparedWideQueryComponent();
        ~PreparedWideQueryComponent();
        std::vector<std::uint64_t> mapping;
        spqr_partition_index::topology_view::TopologyViewData topology_data;
        std::optional<spqr_partition_index::topology_view::MappedTopologyView> topology;
        // Bridges and blocks stored in compact_trees have no tree object here
        TreeSlots trees;
        // Query only, same order as trees. Saving an index does not use them
        CompactTreeSlots compact_trees;
        // Stats of reduced blocks that keep the full tree, sorted by block
        std::vector<std::pair<std::uint64_t, SpCompressStats>> developed_reduction_stats;
        // Only for 64 bit edge ids. Normal 32 bit components keep the compressed tree
        std::unique_ptr<PreparedWideQueryEdge64> edge64;
        spqr_partition_index::ShardCounts counts() const;
        std::pair<std::uint64_t, std::uint64_t> raw_tree_counts() const;
        const SpCompressStats64 *edge64_block_stats(std::size_t block) const;
        // S/P reduction stats of a 32 bit block, whatever form it kept. Null if it was not reduced
        const SpCompressStats *compressed_block_stats(std::size_t block) const;
    };

    // May take the edge arrays from partition. The result keeps the rows that queries need
    std::unique_ptr<PreparedWideQueryComponent>
    build_wide_query_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                               std::size_t component, std::uint32_t threads,
                               std::uint64_t logical_shard, bool use_query_compression = false);

    // Builder for components with 64 bit edge ids, used in normal runs and in tests
    std::unique_ptr<PreparedWideQueryComponent> build_wide_query_component_edge64(
        gfa_wide::Graph &graph, gfa_wide::Partition &partition, std::size_t component,
        std::uint32_t threads, std::uint64_t logical_shard, bool use_query_compression = false);

    void
    compute_wide_ultrabubble_component(const PreparedWideQueryComponent &component,
                                       haplobubble::spqr_topology::SignedRawUltrabubbleSink &sink);

    // Finds snarl groups for a whole component. Never expands cliques or writes to disk
    void compute_wide_snarl_component(const PreparedWideQueryComponent &component,
                                      haplobubble::spqr_topology::RawTopologySink &sink,
                                      std::uint32_t threads);

    spqr_partition_index::top_view::TopViewData compute_wide_top_view_component(
        PreparedWideQueryComponent &component,
        const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView &names,
        std::uint64_t shard_index, std::uint32_t workers);

    // Takes the component and frees it before the factor buffers are finalized
    spqr_partition_index::top_view::TopViewData compute_wide_top_view_component(
        std::unique_ptr<PreparedWideQueryComponent> component,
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

    // Optional phase tracking for prepartitioned input
    void build_partitioned_spqri(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                 const std::string &output_path, std::uint32_t threads,
                                 std::uint32_t max_component_workers, std::string_view profile,
                                 bool macro_tree_cache, bool build_dir_spqr,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook, bool build_top_view,
                                 bfcore::spqr_live::Writer *progress);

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

    // Optional query hook, run before the SPQR build, so keep only what you need later
    using TransientLogicalHaplotypeConsumer = std::function<void(
        const gfa_wide::Graph &,
        const spqr_partition_index::logical_haplotypes::LogicalHaplotypePartition &)>;

    void build_transient_top_view_in_memory(
        const std::string &gfa_path, const std::string &descriptor_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool retain_source_metadata, const TransientTopViewConsumer &consumer,
        // Query only, called when there are no haplotypes. Not used when saving
        const std::function<void()> &empty_haplotype_consumer = {});

    void build_transient_top_view_in_memory(
        const std::string &gfa_path, const std::string &descriptor_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool retain_source_metadata, const TransientTopViewConsumer &consumer,
        const std::function<void()> &empty_haplotype_consumer,
        const TransientLogicalHaplotypeConsumer &logical_haplotype_consumer);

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
