// Files that describe a run, written next to its output. Live progress, time and memory of each step, and the
// bubble metrics counted while solving. They let a user follow a long run and check its numbers later.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../../external/spqr-rust/include/sp_compress.h"

// Writes live progress of an SPQR run so another program can read it.
namespace bfcore::spqr_live
{

    struct Metadata
    {
        std::string operation;
        std::vector<std::string> argv;
        std::string watchdog_mode;
        std::uint64_t watchdog_ceiling_seconds = 0;
        std::string pilot_policy_sha256;
        std::string source_sha256;
        std::string artifact_magic_hex;
        std::optional<std::uint32_t> artifact_version;
        std::string durability_owner;
    };

    struct Snapshot
    {
        std::string operation;
        std::string phase;
        std::string argv_sha256;
        std::uint64_t heartbeat_sequence = 0;
        std::uint64_t phase_activity_sequence = 0;
        std::uint64_t progress_sequence = 0;
        std::uint64_t heartbeat_unix_ns = 0;
        std::uint64_t elapsed_monotonic_ns = 0;
        std::uint64_t last_progress_elapsed_ns = 0;
        std::uint64_t blocks_processed = 0;
        std::uint64_t nodes_processed = 0;
        std::uint64_t edges_processed = 0;
        std::uint64_t blocks_total = 0;
        std::uint64_t native_u32_blocks = 0;
        std::uint64_t wide_u64_blocks = 0;
        std::uint64_t cpu_user_ns = 0;
        std::uint64_t cpu_system_ns = 0;
        std::uint64_t rss_bytes = 0;
        bool completed = false;
        std::map<std::string, std::uint64_t> phase_timings_ns;
    };

    std::string canonical_argv_sha256(const std::vector<std::string> &argv);
    std::string watchdog_policy_sha256(std::uint64_t ceiling_seconds);
    Snapshot read_snapshot(const std::string &path);
    std::string snapshot_json_value(const Snapshot &snapshot);

    class Writer
    {
      public:
        Writer(std::string path, Metadata metadata,
               std::optional<std::uint64_t> blocks_total = std::nullopt,
               std::chrono::seconds heartbeat_interval = std::chrono::seconds(60),
               bool coalesce_work_samples = false);
        ~Writer();

        Writer(const Writer &) = delete;
        Writer &operator=(const Writer &) = delete;

        void set_phase(const std::string &phase);
        bool records_work_intervals() const noexcept;
        // Called by any worker when it starts or stops reducing. Overlapping times are merged, not summed
        void reduction_activity(bool entering);
        // Sets the phase for the heartbeat thread without doing I/O here
        void set_phase_deferred(const std::string &phase);
        // Optional work counters kept in memory. The periodic progress writer saves them
        void set_work_deferred(const std::string &phase, const std::string &scope,
                               const std::string &unit, std::uint64_t completed,
                               std::uint64_t total);
        void advance_work_deferred(std::uint64_t amount = 1);
        void add_phase_time(const std::string &phase, std::uint64_t elapsed_ns);
        void advance(std::uint64_t blocks, std::uint64_t nodes, std::uint64_t edges);
        void record_native_u32_block();
        void record_wide_u64_block();
        // Parent process only. Copies a helper process's progress into the main progress file
        void mirror_worker_snapshot(const Snapshot &snapshot);
        void finish();

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}

// Copies an input file safely with its SHA256 hash. If the copy stops half way, the result says at which step.
namespace bfcore::spqr_raw_evidence
{

    struct CopyOptions
    {
        // No limit in normal runs. Tests set a small value to check a partial copy
        std::uint64_t fail_after_bytes = std::numeric_limits<std::uint64_t>::max();
    };

    struct CopyResult
    {
        std::string source_path;
        std::string requested_name;
        std::string published_name;
        std::string partial_name;

        bool complete = false;
        bool source_opened = false;
        bool source_regular = false;
        bool source_eof = false;
        bool source_stable = false;
        bool source_hash_complete = false;
        bool destination_created = false;
        bool destination_hash_complete = false;
        bool destination_synced = false;
        bool destination_published = false;
        bool directory_synced = false;

        std::uint64_t source_size_before = 0;
        std::uint64_t source_size_after = 0;
        std::uint64_t bytes_read = 0;
        std::uint64_t bytes_written = 0;
        std::uint64_t destination_size = 0;
        std::string source_sha256;
        std::string destination_sha256;

        std::string error_stage;
        int error_number = 0;
        std::string error_message;
    };

    // Copy into a private folder. The target is never overwritten (O_EXCL, linkat)
    // On failure the copied part stays under partial_name
    CopyResult preserve(const std::string &source_path, const std::string &evidence_directory,
                        const std::string &destination_name, const CopyOptions &options = {});

    std::string receipt_json(const CopyResult &result, bool source_retained);

    // Write the file with fsync and no overwrite. On failure the .partial file stays
    void write_receipt_no_clobber(const std::string &evidence_directory,
                                  const std::string &receipt_name, const std::string &contents);

}

// Writes timing and run details of a benchmark run to a side file, one phase at a time.
namespace bfcore
{

    struct BenchmarkRun
    {
        std::string run_id;
        std::string command;
        std::string input_mode;
    };

    class BenchmarkSidecar
    {
      public:
        class Phase;

        explicit BenchmarkSidecar(const std::filesystem::path &path, const BenchmarkRun &run);
        BenchmarkSidecar(const BenchmarkSidecar &) = delete;
        BenchmarkSidecar &operator=(const BenchmarkSidecar &) = delete;
        BenchmarkSidecar(BenchmarkSidecar &&) noexcept;
        BenchmarkSidecar &operator=(BenchmarkSidecar &&) noexcept;
        ~BenchmarkSidecar();

        Phase begin_phase(std::string phase);
        void counter(std::string_view name, std::uint64_t value, std::string_view unit = "count");
        void unavailable(std::string_view name, std::string_view reason);
        void finish(std::string_view status = "ok");

      private:
        struct State;
        std::shared_ptr<State> state_;
    };

    class BenchmarkSidecar::Phase
    {
      public:
        Phase() = default;
        Phase(const Phase &) = delete;
        Phase &operator=(const Phase &) = delete;
        Phase(Phase &&other) noexcept;
        Phase &operator=(Phase &&other) noexcept;
        ~Phase();

        void finish(std::string_view status = "ok");

      private:
        friend class BenchmarkSidecar;
        Phase(std::shared_ptr<State> state, std::string phase, std::uint64_t started_ns);

        std::shared_ptr<State> state_;
        std::string phase_;
        std::uint64_t started_ns_ = 0;
        bool finished_ = true;
    };

}

// Counters and options for timing and memory of a run.
namespace bfcore::native_metrics
{

    bool active() noexcept;

    // only stats compression builds this, env variables can't turn it on
    struct RunOptions
    {
        std::string mode, report, input_sha256, binary_sha256;
        std::string edge_counts_output;
        bool collect_reduced_edge_counts = true;
    };

    void prepare_query_blocks(std::string_view mode);
    void cancel_query_blocks() noexcept;
    bool query_blocks_active() noexcept;
    void query_blocks_graph_ready(std::uint64_t vertices, std::uint64_t edges);
    void query_blocks_begin_backend();
    void query_blocks_finish_backend(std::uint64_t elapsed_ns);
    void query_blocks_solve_finished();
    std::string query_blocks_json();

    class QueryBackendProbe
    {
      public:
        QueryBackendProbe();
        ~QueryBackendProbe();
        QueryBackendProbe(const QueryBackendProbe &) = delete;
        QueryBackendProbe &operator=(const QueryBackendProbe &) = delete;
        void finish();

      private:
        bool active_ = false;
        std::chrono::steady_clock::time_point start_{};
    };

    struct RawTopologySummary
    {
        std::uint64_t graph_input_nodes = 0;
        std::uint64_t graph_input_edges = 0;
        std::uint64_t unitig_count = 0;
        std::uint64_t cyclic_unitig_count = 0;
        std::uint64_t unitig_internal_edges = 0;
        std::uint64_t unitig_residual_edges = 0;
        std::uint64_t original_nodes_in_non_singleton_unitigs = 0;
        std::uint64_t unknown_segment_count = 0;
        std::uint64_t unknown_unitig_count = 0;
        std::uint64_t source_record_count = 0;
        std::uint64_t path_count = 0;
        std::uint64_t gbwt_lf_cache_hits = 0;
        std::uint64_t gbwt_lf_cache_misses = 0;
        std::uint64_t gbwt_lf_cache_bytes = 0;
        std::uint64_t gbwt_lf_cache_slot_bytes = 0;
        std::uint64_t gbwt_lf_run_window_hits = 0;
        std::uint64_t gbwt_lf_run_window_misses = 0;
        std::uint64_t decomposition_ns = 0;
        bool gbwt_second_load_elided = false;
        bool bp_lengths_complete = false;
        std::vector<std::uint64_t> nodes_per_unitig;
        std::vector<std::uint64_t> distinct_nodes_per_unitig;
        std::vector<std::uint64_t> bp_per_unitig;
        std::string unitig_multiset_sha256;
    };

    struct BlockMetrics
    {
        std::uint64_t input_nodes = 0;
        std::uint64_t input_edges = 0;
        std::uint64_t spqr_edges = 0;
        std::uint64_t largest_block_nodes = 0;
        std::uint64_t largest_block_edges = 0;
    };

    // Call each once, in order. Prepare, topology, solve, publish.
    // Mapping records must already be sorted
    void prepare_run(const RunOptions &options);
    void append_source_record(std::string_view canonical_record);
    void begin_source_record(char category, std::uint64_t canonical_bytes);
    void append_source_record_bytes(std::string_view canonical_bytes);
    void finish_source_record();
    void finish_raw_topology(RawTopologySummary summary);
    void begin_solve();
    void finish_solve();

    void record_uncompressed_block(std::uint64_t input_nodes, std::uint64_t input_edges);
    void record_uncompressed_block_metrics(const BlockMetrics &metrics);
    void record_compressed_block(std::uint64_t input_nodes, std::uint64_t input_edges,
                                 std::uint64_t core_nodes, std::uint64_t core_edges,
                                 std::uint64_t macro_count, std::uint64_t series_reductions,
                                 std::uint64_t parallel_reductions);
    void record_compressed_block_metrics(const BlockMetrics &metrics, std::uint64_t core_nodes,
                                         std::uint64_t core_edges, std::uint64_t macro_count,
                                         std::uint64_t series_reductions,
                                         std::uint64_t parallel_reductions,
                                         const SpCompressTreeView *snapshot = nullptr);
    // Reads the SP compressor's arrays during the call without copying them to 64 bit
    void record_compressed_block_metrics(const BlockMetrics &metrics, std::uint64_t core_nodes,
                                         std::uint64_t core_edges, std::uint64_t macro_count,
                                         std::uint64_t series_reductions,
                                         std::uint64_t parallel_reductions,
                                         const SpCompressNativeMacroView &native);
    // Same histograms for graphs with 64 bit edge ids. Nothing is cut to 32 bits
    void record_compressed_block_metrics(const BlockMetrics &metrics, std::uint64_t core_nodes,
                                         std::uint64_t core_edges, std::uint64_t macro_count,
                                         std::uint64_t series_reductions,
                                         std::uint64_t parallel_reductions,
                                         const SpCompressTreeView64 &native);

    void begin_scientific_output();
    // clique lines count records, not unique pairs, and get their own hash
    void begin_scientific_clique_output();
    void record_scientific_clique(const std::vector<std::string> &endpoints);
    void record_scientific_pair(std::string_view first, std::string_view second);
    void finish_scientific_output(std::size_t expected_pair_count);

    void publish_success();

}

// Types for the topology metrics that are computed while haplotype paths stream in.
struct BiGraph;

namespace gfa_wide
{
    struct Graph;
}

namespace bfcore::metrics_topology
{

    // Write only the unitigs, with no SPQR, haplotype or bubble work
    // One edge unitigs are included. Keep rows with unitig_edges > 1 to see real merges
    void write_unitigs(const gfa_wide::Graph &graph, std::ostream &out, bool include_paths = false);
    void write_unitigs(const BiGraph &graph, std::ostream &out, bool include_paths = false);

    // One GBZ path. Each handle is node * 2 + reverse
    // Paths are sent after the U and E records, so the GBZ index and work buffers never use memory together
    struct StreamedHaplotypePath
    {
        char kind = 'G';
        std::uint64_t input_ordinal = 0;
        std::string name;
        std::string sample;
        std::string locus;
        std::string metadata;
        std::uint64_t haplotype = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t phase_block = std::numeric_limits<std::uint64_t>::max();
        std::uint8_t sense = 0;
        std::uint64_t range_begin = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t range_end = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> handles;
    };

    // Speed counters only. They are not written to the output
    struct StreamedHaplotypeStats
    {
        std::uint64_t lf_cache_hits = 0;
        std::uint64_t lf_cache_misses = 0;
        std::uint64_t lf_cache_bytes = 0;
        std::uint64_t lf_cache_slot_bytes = 0;
        std::uint64_t lf_run_window_hits = 0;
        std::uint64_t lf_run_window_misses = 0;
        bool second_gbwt_load_elided = false;
    };

    using StreamedHaplotypeConsumer = std::function<void(const StreamedHaplotypePath &)>;
    using StreamedHaplotypeProducer =
        std::function<StreamedHaplotypeStats(const StreamedHaplotypeConsumer &)>;

    // Call on the input graph before any change, and call only one of these per run
    void record(const BiGraph &graph);
    void record(const gfa_wide::Graph &graph);
    void record(const BiGraph &graph, const StreamedHaplotypeProducer &paths);
    void record(const gfa_wide::Graph &graph, const StreamedHaplotypeProducer &paths);

}
