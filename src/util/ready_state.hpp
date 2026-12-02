// Builds the index from the input graph or loads it from a .spqri file,
// and measures the time and memory this takes.
#pragma once

#include "util/spqr_index.hpp"
#include "util/spqri_builder.hpp"
#include "stats/current_rss_monitor.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace bfcore::ready_state
{

    enum class InputFormat
    {
        Gfa,
        Gbz,
        Spqri
    };

    enum class Route
    {
        NativeSource,
        SpqriLoad
    };

    struct ReadyStateRequest
    {
        std::string dataset_id;
        std::string input_path;
        std::string report_path;
        std::uint32_t threads = 1;
        InputFormat input_format = InputFormat::Gfa;
        // Generic stats callers get the format from the input, not a dataset ID
        bool generic_contract = false;
        bool include_haplotypes = true;
        // Only generic stats may set this
        bool allow_partitioned_native = false;
    };

    struct Measurement
    {
        std::uint64_t wall_ns = 0;
        std::size_t current_rss_bytes_before_t0 = 0;
        std::size_t peak_rss_bytes_before_t0 = 0;
        std::size_t current_rss_bytes_after_t1 = 0;
        std::size_t peak_rss_bytes_after_t1 = 0;
        std::size_t sampled_peak_current_rss_bytes = 0;
        bool current_rss_monitored = false;
    };

    // Make this before parsing, call begin_native() right before readGraphDynamic(),
    // and finish_native() only after all source only data is freed
    struct ReadyState;

    class NativeBuildWindow
    {
      public:
        explicit NativeBuildWindow(ReadyStateRequest request);

        NativeBuildWindow(const NativeBuildWindow &) = delete;
        NativeBuildWindow &operator=(const NativeBuildWindow &) = delete;
        NativeBuildWindow(NativeBuildWindow &&) = default;
        NativeBuildWindow &operator=(NativeBuildWindow &&) = default;

      private:
        friend void begin_native(NativeBuildWindow &window);
        friend struct ReadyState;
        friend ReadyState finish_native(std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                                        NativeBuildWindow window);
        friend ReadyState
        finish_native_partitioned(std::unique_ptr<spqr_index::NativeStructuralReady> index,
                                  NativeBuildWindow window);

        ReadyStateRequest request_;
        std::chrono::steady_clock::time_point t0_{};
        std::size_t current_rss_bytes_before_t0_ = 0;
        std::size_t peak_rss_bytes_before_t0_ = 0;
        bool started_ = false;
        std::unique_ptr<bubblefinder::stats::CurrentRssMonitor> rss_monitor_;
    };

    struct ReadyState
    {
        ReadyStateRequest request;
        Route route = Route::NativeSource;
        Measurement measurement;
        std::unique_ptr<spqr_index::IndexedSpqrTree> index;
        std::unique_ptr<spqr_index::NativeStructuralReady> partitioned_index;
        bool source_transients_released_before_t1 = false;
    };

    void begin_native(NativeBuildWindow &window);

    // Builds the graph component section that save_binary() would add. Call it before freeing data
    void materialize_native_ready_sections(spqr_index::IndexedSpqrTree &index);

    ReadyState finish_native(std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                             NativeBuildWindow window);

    ReadyState finish_native_partitioned(std::unique_ptr<spqr_index::NativeStructuralReady> index,
                                         NativeBuildWindow window);

    // Loads the index with graph components, haplotypes and all standard sections
    ReadyState load_spqri(ReadyStateRequest request);

    // Hash the whole state while streaming it, then write the result file. Never overwrites a file.
    // Call only after the loader has returned
    void write_receipt(const ReadyState &state);
    // Same checks, but returns the JSON instead of writing a file
    std::string receipt_json(const ReadyState &state);

    const char *input_format_name(InputFormat format) noexcept;
    const char *route_name(Route route) noexcept;

}
