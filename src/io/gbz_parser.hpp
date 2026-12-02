#pragma once

#include "gfa_parser.hpp"
#include "partitioned_input.hpp"
#include "util/haplobubble.hpp"
#include "util/run_reports.hpp"

#include <gbwtgraph/gbz.h>
#include <gbwtgraph/gbwtgraph.h>
#include <gbwtgraph/utils.h>
#include <handlegraph/path_metadata.hpp>
#include <sdsl/simple_sds.hpp>

#include <algorithm>
#include <fstream>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <variant>
#include <ios>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gbz_parser_detail {

// Mark empty cache slots with the GBWT invalid node, because UINT32_MAX can be a real node
using LFCacheNode = gbwt::node_type;
inline constexpr LFCacheNode LF_CACHE_EMPTY_NODE = gbwt::invalid_node();
static_assert(
    static_cast<LFCacheNode>(std::numeric_limits<gbwt::short_type>::max()) !=
        LF_CACHE_EMPTY_NODE,
    "the bounded LF cache requires a sentinel outside the serialized node domain");

struct LFRunWindow {
    gbwt::edge_type at_begin = gbwt::invalid_edge();
    gbwt::short_type begin = 1u;
    gbwt::short_type end = 0u;

    void clear() noexcept {
        at_begin = gbwt::invalid_edge();
        begin = 1u;
        end = 0u;
    }
};

struct LFRunLookup {
    gbwt::edge_type result;
    bool derived_from_window;
};

// Same result as the GBWT LF step, but tries the cached run first and calls exact_lf only on a miss
template<class ExactLF>
LFRunLookup lookup_lf_run_window(
    LFRunWindow& window, gbwt::short_type offset, ExactLF&& exact_lf) {
    if (window.begin <= offset && offset <= window.end) {
        gbwt::edge_type result = window.at_begin;
        const gbwt::short_type delta = offset - window.begin;
        if (delta <= std::numeric_limits<gbwt::short_type>::max() -
                         result.second) {
            result.second += delta;
            return {result, true};
        }
    }

    gbwt::range_type run(0u, 0u);
    gbwt::size_type run_id = 0u;
    const gbwt::edge_type result = std::forward<ExactLF>(exact_lf)(
        offset, run, run_id);
    window.clear();
    if (result != gbwt::invalid_edge() &&
        run.first <= offset && offset <= run.second &&
        run.second <= std::numeric_limits<gbwt::short_type>::max()) {
        const gbwt::size_type delta =
            static_cast<gbwt::size_type>(offset) - run.first;
        if (delta <= result.second) {
            window.begin = static_cast<gbwt::short_type>(run.first);
            window.end = static_cast<gbwt::short_type>(run.second);
            window.at_begin = result;
            window.at_begin.second -= static_cast<gbwt::short_type>(delta);
        }
    }
    return {result, false};
}

}

class GBZParser {
public:
    using ParsedGraph = std::variant<BiGraph, gfa_wide::Graph>;
    using StreamedPathSource = std::shared_ptr<gbwtgraph::GBZ>;
    struct StrictDirectResult {
        ParsedGraph graph;
        haplobubble::CompactEvidence evidence;
    };
    struct StreamedParseResult {
        ParsedGraph graph;
        StreamedPathSource path_source;
    };

    static gbwtgraph::GBZ load_topology_file(const std::string& path,
                                             int threads = 1,
                                             bool load_haplotypes = false,
                                             bool retain_graph_sequences = false) {
        gbwtgraph::GBZ gbz;
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open GBZ file: " + path);
        if (load_haplotypes) {
            gbz.simple_sds_load(in);
        } else {
            load_gbz_topology_only(
                gbz, in, threads, retain_graph_sequences, true, false);
        }
        return gbz;
    }

    static BiGraph parse_file(const std::string& path,
                              int threads = 1,
                              bool load_haplotypes = false) {
        ParsedGraph parsed = parse_dynamic_file(path, threads, load_haplotypes);
        if (std::holds_alternative<gfa_wide::Graph>(parsed)) {
            throw std::runtime_error("GBZ exceeds the current 32-bit graph backend limit");
        }
        return std::get<BiGraph>(std::move(parsed));
    }

    // Loads the whole graph into memory with every path step,
    // unlike the streaming GBZ reader
    static gfa_wide::Graph parse_owned_wide_file(const std::string& path,
                                               int threads, bool haplotypes) {
        auto gbz = load_topology_file(path, threads, haplotypes);
        auto parsed = parse_loaded_gbz(gbz, threads, haplotypes, false, true);
        return std::get<gfa_wide::Graph>(std::move(parsed));
    }

    static ParsedGraph parse_dynamic_file(const std::string& path,
                                           int threads = 1,
                                           bool load_haplotypes = false,
                                           bool direct_u32_only = false) {
        gbwtgraph::GBZ gbz = load_topology_file(path, threads, load_haplotypes);
        return parse_loaded_gbz(gbz, threads, load_haplotypes, direct_u32_only);
    }

    // Keeps the paths it already read and frees the length table early, so the GBWT is loaded only once
    static StreamedParseResult parse_dynamic_streamed_file(
        const std::string& path, int threads = 1,
        bool direct_u32_only = false, bool keep_path_metadata = true,
        bool keep_da_samples = false,
        bool trim_graph_for_targeted_presence = false) {
        StreamedParseResult result;
        result.path_source = std::make_shared<gbwtgraph::GBZ>();
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open GBZ file: " + path);
        const bool retain_sequence_lengths = !direct_u32_only;
        load_gbz_topology_only(
            *result.path_source, in, threads, false, retain_sequence_lengths,
            keep_path_metadata, keep_da_samples);
        result.graph = parse_loaded_gbz(
            *result.path_source, threads, false, direct_u32_only);
        if (trim_graph_for_targeted_presence) {
            release_graph_payload_for_targeted_presence(result.path_source->graph);
        } else {
            release_graph_sequence_lengths(result.path_source->graph);
        }
        return result;
    }

    // Reuses the GBZ loaded for the paths. Only the graph is converted, paths are not expanded
    static gfa_wide::Graph parse_partitioned_source(
        const StreamedPathSource& source, int threads = 1) {
        if (!source) {
            throw std::invalid_argument(
                "GBZ partitioned path source is empty");
        }
        ParsedGraph parsed = parse_loaded_gbz(
            *source, threads, false, false, true);
        if (!std::holds_alternative<gfa_wide::Graph>(parsed)) {
            throw std::runtime_error(
                "GBZ partitioned source did not select the wide backend");
        }
        gfa_wide::Graph result =
            std::get<gfa_wide::Graph>(std::move(parsed));
        collect_haplotype_metadata(source->graph, result);
        release_graph_sequence_lengths(source->graph);
        return result;
    }

    static StrictDirectResult parse_strict_direct_file(
        const std::string& path, int threads = 1) {
        gbwtgraph::GBZ gbz =
            load_topology_file(path, threads, false, false);
        StrictDirectResult result;
        result.evidence = haplobubble::extract_gbz_compact_evidence(gbz);
        result.graph = parse_loaded_gbz(gbz, threads, false, true);
        return result;
    }

    static haplobubble::CompactIndex build_strict_compact_index_file(
        const std::string& path, int threads,
        haplobubble::CompactIdCandidates candidates,
        haplobubble::CompactSelection selection, bool include_trivial,
        bool include_superbubbles, bool include_ultrabubbles,
        bool presence_only_for_tsv = false) {
        gbwtgraph::GBZ gbz = load_path_file(path, threads);
        if (presence_only_for_tsv) {
            release_graph_payload_for_targeted_presence(gbz.graph);
        }
        return haplobubble::build_gbz_compact_index_targeted(
            gbz, std::move(candidates), selection, include_trivial,
            include_superbubbles, include_ultrabubbles, presence_only_for_tsv);
    }

    static bfcore::metrics_topology::StreamedHaplotypeStats
    stream_haplotype_paths_file(
        const std::string& path, int threads, const BiGraph& expected,
        const bfcore::metrics_topology::StreamedHaplotypeConsumer& consumer) {
        gbwtgraph::GBZ gbz = load_path_file(path, threads);
        return stream_loaded_haplotype_paths(gbz, expected, consumer, false);
    }

    static bfcore::metrics_topology::StreamedHaplotypeStats
    stream_haplotype_paths_file(
        const std::string& path, int threads, const gfa_wide::Graph& expected,
        const bfcore::metrics_topology::StreamedHaplotypeConsumer& consumer) {
        gbwtgraph::GBZ gbz = load_path_file(path, threads);
        return stream_loaded_haplotype_paths(gbz, expected, consumer, false);
    }

    static bfcore::metrics_topology::StreamedHaplotypeStats
    stream_haplotype_paths_source(
        const StreamedPathSource& source, const BiGraph& expected,
        const bfcore::metrics_topology::StreamedHaplotypeConsumer& consumer) {
        if (!source) throw std::invalid_argument("GBZ streamed path source is empty");
        return stream_loaded_haplotype_paths(*source, expected, consumer, true);
    }

    static bfcore::metrics_topology::StreamedHaplotypeStats
    stream_haplotype_paths_source(
        const StreamedPathSource& source, const gfa_wide::Graph& expected,
        const bfcore::metrics_topology::StreamedHaplotypeConsumer& consumer) {
        if (!source) throw std::invalid_argument("GBZ streamed path source is empty");
        return stream_loaded_haplotype_paths(*source, expected, consumer, true);
    }

private:

    static ParsedGraph parse_loaded_gbz(gbwtgraph::GBZ& gbz, int threads,
                                        bool load_haplotypes,
                                        bool direct_u32_only,
                                        bool force_wide_backend = false) {

        if (threads < 1) {
            throw std::invalid_argument("GBZ parser thread count must be positive");
        }

        auto& graph = gbz.graph;
        const std::uint64_t nodes = static_cast<std::uint64_t>(graph.get_node_count());
        if (nodes == 0) {
            if (force_wide_backend) return gfa_wide::Graph{};
            return BiGraph{};
        }
        const bool has_segment_names = graph.has_segment_names();
        const bool skip_dense_node_edge_prescan =
            direct_u32_only && !has_segment_names && threads <= 1 &&
            graph.index != nullptr && !graph.index->empty() &&
            !graph.real_nodes.empty();
        const bool edge_count_known = !skip_dense_node_edge_prescan;
        const std::size_t edge_count = edge_count_known
            ? (has_segment_names
                   ? count_segment_boundary_edges(graph)
                   : count_node_edges_from_gbwt(graph))
            : 0u;
        const std::uint64_t edges = edge_count_known
            ? static_cast<std::uint64_t>(edge_count)
            : 0u;
        const auto min_node = graph.min_node_id();
        const auto max_node = graph.max_node_id();
        const std::uint64_t span = gbz_parser_detail::node_span(min_node, max_node);
        std::size_t map_entries = has_segment_names
            ? graph.segments.size() : graph.get_node_count();
        std::uint64_t output_nodes = has_segment_names
            ? static_cast<std::uint64_t>(graph.segments.size()) : nodes;
        auto needs_wide = [&]() {
            return max_node == std::numeric_limits<handlegraph::nid_t>::max() ||
                   gfa_wide::needs_wide_ids(output_nodes, edges) ||
                   gbz_parser_detail::sparse_node_map(span, map_entries);
        };
        if (has_segment_names && (force_wide_backend || needs_wide())) {
            output_nodes = 0;
            for_each_segment(graph, [&](gbwt::size_type, handlegraph::nid_t,
                                        handlegraph::nid_t) {
                add_wide_count(output_nodes, 1, "GBZ has too many segments");
            });
            map_entries = wide_size(output_nodes, "GBZ has too many segments");
        }
        if (force_wide_backend || needs_wide()) {
            if (direct_u32_only) {
                throw std::runtime_error(
                    "GBZ strict bubble mode requires a dense 32-bit graph; "
                    "this GBZ would use the wide/sparse backend");
            }
            if (has_segment_names) {
                return build_wide_from_segments(
                    graph, map_entries, threads, load_haplotypes);
            }
            return build_wide_from_nodes(
                graph, edge_count, threads, load_haplotypes);
        }
        BiGraph bg;

        if (has_segment_names) {
            build_from_segments(graph, bg, map_entries, edge_count, threads, load_haplotypes);
        } else {
            build_from_nodes(graph, bg, edge_count, edge_count_known, threads, load_haplotypes);
        }
        if (direct_u32_only &&
            gfa_wide::needs_wide_ids(static_cast<std::uint64_t>(bg.n_nodes),
                                     static_cast<std::uint64_t>(bg.links.size()))) {
            throw std::runtime_error(
                "GBZ strict bubble mode requires a dense 32-bit graph; "
                "this GBZ exceeded the dense edge budget while loading");
        }

        return bg;
    }

    static size_t checked_size_mul(size_t left, size_t right, const char* what) {
        if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
            throw sdsl::simple_sds::InvalidData(what);
        }
        return left * right;
    }

    static size_t checked_size_add(size_t left, size_t right, const char* what) {
        if (right > std::numeric_limits<size_t>::max() - left) {
            throw sdsl::simple_sds::InvalidData(what);
        }
        return left + right;
    }

    static void skip_stream_bytes(std::istream& in, size_t bytes) {
        const std::streampos pos = in.tellg();
        if (pos != std::streampos(-1)) {
            while (bytes != 0) {
                const size_t chunk = std::min<size_t>(
                    bytes, static_cast<size_t>(std::numeric_limits<std::streamoff>::max()));
                in.seekg(static_cast<std::streamoff>(chunk), std::ios_base::cur);
            if (!in) {
                throw sdsl::simple_sds::InvalidData("GBZ topology load: failed to seek over data");
            }
                bytes -= chunk;
            }
            return;
        }
        while (bytes != 0) {
            const size_t chunk = std::min<size_t>(
                bytes, static_cast<size_t>(std::numeric_limits<std::streamsize>::max()));
            in.ignore(static_cast<std::streamsize>(chunk));
        if (!in) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: failed to skip data");
        }
            bytes -= chunk;
        }
    }

    static void skip_simple_sds_data(std::istream& in, size_t bytes) {
        constexpr size_t width = sizeof(sdsl::simple_sds::element_type);
        const size_t elements = bytes / width + (bytes % width != 0);
        const size_t padded_bytes = checked_size_mul(
            elements, width, "GBZ topology load: serialized data size overflow");
        skip_stream_bytes(in, padded_bytes);
    }

    static void skip_simple_sds_option_seekable(std::istream& in) {
        const size_t size = sdsl::simple_sds::load_value<size_t>(in);
        skip_stream_bytes(in, checked_size_mul(
            size, sizeof(sdsl::simple_sds::element_type),
            "GBZ topology load: option size overflow"));
    }

    template<typename Item>
    static void skip_simple_sds_vector(std::istream& in) {
        static_assert(sizeof(Item) == 1 || sizeof(Item) % sizeof(sdsl::simple_sds::element_type) == 0,
                      "The size of an item must be 1 byte or a multiple of the Simple-SDS element size");
        const size_t n = sdsl::simple_sds::load_value<size_t>(in);
        skip_simple_sds_data(in, checked_size_mul(
            n, sizeof(Item), "GBZ topology load: vector size overflow"));
    }

    static size_t load_zstd_even_string_array_index(
        std::istream& in, gbwt::StringArray* sequence_lengths) {
        sdsl::sd_vector<> offsets;
        offsets.simple_sds_load(in);
        const size_t string_size = sdsl::simple_sds::load_value<size_t>(in);

        if (offsets.ones() > std::numeric_limits<size_t>::max() / 2) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: sequence count overflow");
        }
        if (string_size > std::numeric_limits<size_t>::max() / 2) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: sequence length overflow");
        }
        const size_t sequence_count = 2 * offsets.ones();

        if (sequence_lengths != nullptr) {
            const size_t doubled_string_size = 2 * string_size;
            sequence_lengths->index = sdsl::int_vector<>(
                sequence_count + 1, 0, sdsl::bits::length(doubled_string_size));
            sequence_lengths->strings.clear();

            auto iter = offsets.one_begin();
            size_t output = 1;
            while (iter != offsets.one_end()) {
                const size_t current = iter->second;
                ++iter;
                const size_t next = (iter == offsets.one_end())
                    ? string_size : static_cast<size_t>(iter->second);
                if (current > next || next > string_size) {
                    throw sdsl::simple_sds::InvalidData(
                        "GBZ topology load: invalid sequence length index");
                }
                const size_t length = next - current;
                sequence_lengths->index[output] =
                    sequence_lengths->index[output - 1] + length;
                ++output;
                sequence_lengths->index[output] =
                    sequence_lengths->index[output - 1] + length;
                ++output;
            }
            if (output != sequence_count + 1 ||
                sequence_lengths->index[sequence_count] != doubled_string_size) {
                throw sdsl::simple_sds::InvalidData(
                    "GBZ topology load: invalid sequence length index");
            }
        }

        skip_simple_sds_vector<char>(in);
        return sequence_count;
    }

    static void determine_real_nodes(gbwtgraph::GBWTGraph& graph,
                                     const gbwt::GBWT& index) {
        graph.header.nodes = 0;
        if (index.empty()) {
            graph.real_nodes = sdsl::bit_vector();
            return;
        }

        if (index.header.offset == std::numeric_limits<gbwt::node_type>::max()) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: invalid GBWT alphabet");
        }
        const gbwt::node_type first = index.header.offset + 1;
        const gbwt::node_type sigma = index.sigma();
        if (sigma < first || ((sigma - first) & 1u) != 0) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: invalid GBWT alphabet");
        }
        const gbwt::node_type potential = (sigma - first) / 2;
        if (potential > std::numeric_limits<size_t>::max()) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: alphabet is too large");
        }
        const size_t potential_nodes = static_cast<size_t>(potential);
        graph.real_nodes = sdsl::bit_vector(potential_nodes, 0);
        for (gbwt::node_type node = first; node < sigma;) {
            if (!index.empty(node)) {
                graph.real_nodes[(node - first) / 2] = 1;
                graph.header.nodes++;
            }
            if (sigma - node <= 2) break;
            node += 2;
        }
    }

    static void validate_gbz_graph_topology(const gbwtgraph::GBWTGraph& graph,
                                            const gbwt::GBWT& index,
                                            bool derived_real_nodes) {
        size_t potential = graph.sequences.size();
        if (!index.empty()) {
            const gbwt::node_type first = index.firstNode();
            const gbwt::node_type sigma = index.sigma();
            if (sigma < first || ((sigma - first) & 1u) != 0 ||
                sigma - first > std::numeric_limits<size_t>::max()) {
                throw sdsl::simple_sds::InvalidData("GBZ topology load: invalid GBWT alphabet");
            }
            potential = static_cast<size_t>(sigma - first);
            if (graph.sequences.size() != potential) {
                throw sdsl::simple_sds::InvalidData("GBZ topology load: sequence count mismatch");
            }
        }
        if (graph.real_nodes.size() != potential / 2) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: real-node range mismatch");
        }
        if (!derived_real_nodes && sdsl::util::cnt_one_bits(graph.real_nodes) != graph.header.nodes) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: real-node count mismatch");
        }
        if (graph.node_to_segment.ones() != graph.segments.size() ||
            (graph.segments.size() > 0 && graph.node_to_segment.size() < index.sigma() / 2) ||
            graph.header.get(gbwtgraph::GBWTGraph::Header::FLAG_TRANSLATION) !=
                (graph.segments.size() > 0)) {
            throw sdsl::simple_sds::InvalidData("GBZ topology load: invalid translation");
        }
    }

    static void load_gbz_graph_topology_only(gbwtgraph::GBWTGraph& graph,
                                             const gbwt::GBWT& index,
                                             std::istream& in,
                                             int threads,
                                             bool retain_sequences,
                                             bool retain_sequence_lengths) {
        graph.set_gbwt_address(index);

        gbwtgraph::GBWTGraph::Header h =
            sdsl::simple_sds::load_value<gbwtgraph::GBWTGraph::Header>(in);
        h.check();
        const bool use_zstd = (h.version >= gbwtgraph::GBWTGraph::Header::ZSTD_VERSION);
        const bool simple_sds = h.get(gbwtgraph::GBWTGraph::Header::FLAG_SIMPLE_SDS);
        h.unset(gbwtgraph::GBWTGraph::Header::FLAG_SIMPLE_SDS);
        h.set_version();
        graph.header = h;

        if (simple_sds) {
            if (threads > 1) {
                std::exception_ptr real_nodes_error;
                std::thread real_nodes_thread([&]() {
                    try {
                        determine_real_nodes(graph, index);
                    } catch (...) {
                        real_nodes_error = std::current_exception();
                    }
                });
                auto join_real_nodes = [&]() {
                    if (real_nodes_thread.joinable()) real_nodes_thread.join();
                    if (real_nodes_error) std::rethrow_exception(real_nodes_error);
                };

                try {
                    if (use_zstd && !retain_sequences) {
                        const size_t sequence_count = load_zstd_even_string_array_index(
                            in, retain_sequence_lengths ? &graph.sequences : nullptr);
                        if (sequence_count == std::numeric_limits<size_t>::max()) {
                            throw sdsl::simple_sds::InvalidData(
                                "GBZ topology load: sequence count overflow");
                        }
                        if (!retain_sequence_lengths) {
                            graph.sequences.index =
                                sdsl::int_vector<>(sequence_count + 1, 0, 1);
                            graph.sequences.strings.clear();
                        }
                    } else if (use_zstd) {
                        graph.sequences.simple_sds_decompress_duplicate(
                            in, gbwtgraph::reverse_complement);
                    } else {
                        graph.sequences.simple_sds_load_duplicate(in, gbwtgraph::reverse_complement);
                    }
                    graph.segments.simple_sds_load(in);
                    graph.node_to_segment.simple_sds_load(in);
                } catch (...) {
                    if (real_nodes_thread.joinable()) real_nodes_thread.join();
                    throw;
                }
                join_real_nodes();
            } else {
                if (use_zstd && !retain_sequences) {
                    const size_t sequence_count = load_zstd_even_string_array_index(
                        in, retain_sequence_lengths ? &graph.sequences : nullptr);
                    if (sequence_count == std::numeric_limits<size_t>::max()) {
                        throw sdsl::simple_sds::InvalidData(
                            "GBZ topology load: sequence count overflow");
                    }
                    if (!retain_sequence_lengths) {
                        graph.sequences.index =
                            sdsl::int_vector<>(sequence_count + 1, 0, 1);
                        graph.sequences.strings.clear();
                    }
                } else if (use_zstd) {
                    graph.sequences.simple_sds_decompress_duplicate(
                        in, gbwtgraph::reverse_complement);
                } else {
                    graph.sequences.simple_sds_load_duplicate(in, gbwtgraph::reverse_complement);
                }
                determine_real_nodes(graph, index);
                graph.segments.simple_sds_load(in);
                graph.node_to_segment.simple_sds_load(in);
            }
        } else {
            graph.sequences.load(in);
            graph.real_nodes.load(in);
            if (graph.header.get(gbwtgraph::GBWTGraph::Header::FLAG_TRANSLATION)) {
                graph.segments.load(in);
                graph.node_to_segment.load(in);
            }
        }
        validate_gbz_graph_topology(graph, index, simple_sds);
    }

    static void load_gbwt_topology_only(gbwt::GBWT& index, std::istream& in,
                                        bool retain_path_metadata,
                                        bool retain_da_samples = false) {
        const std::streampos start = in.tellg();
        gbwt::GBWTHeader h = sdsl::simple_sds::load_value<gbwt::GBWTHeader>(in);
        h.check();
        const bool simple_sds = h.get(gbwt::GBWTHeader::FLAG_SIMPLE_SDS);
        const bool has_tags = h.version >= 5;
        bool source_is_familiar = false;

        if (!simple_sds) {
            if (start == std::streampos(-1)) {
                throw sdsl::simple_sds::InvalidData(
                    "GBZ topology load: non-simple-sds GBWT cannot be rewound");
            }
            in.clear();
            in.seekg(start);
            index.load(in);
            return;
        }

        h.unset(gbwt::GBWTHeader::FLAG_SIMPLE_SDS);
        h.setVersion();
        index.header = h;

        if (has_tags) {
            index.tags.simple_sds_load(in);
            const std::string source = index.tags.get(gbwt::Version::SOURCE_KEY);
            source_is_familiar =
                (source == gbwt::Version::SOURCE_VALUE ||
                 source == gbwt::Version::SOURCE_GBWT_RS);
        } else {
            index.tags.clear();
        }

        index.bwt.simple_sds_load(in);
        if (index.bwt.size() != index.effective()) {
            throw sdsl::simple_sds::InvalidData(
                "GBZ topology load: GBWT BWT record count / alphabet size mismatch");
        }

        if (!index.empty()) {
            index.endmarker_record = gbwt::DecompressedRecord(index.record(gbwt::ENDMARKER));
        }

        if (retain_da_samples) {
            bool found_samples = false;
            if (source_is_familiar) {
                found_samples = sdsl::simple_sds::load_option(index.da_samples, in);
            } else {
                skip_simple_sds_option_seekable(in);
            }
            if (!found_samples) {
                index.resample(1024);
            }
            if (index.da_samples.records() != index.effective()) {
                throw sdsl::simple_sds::InvalidData(
                    "GBZ path load: DA sample record count / alphabet size mismatch");
            }
        } else {
            skip_simple_sds_option_seekable(in);
            index.da_samples = gbwt::DASamples();
        }

        if (retain_path_metadata) {
            const bool loaded = sdsl::simple_sds::load_option(index.metadata, in);
            if (loaded != index.hasMetadata()) {
                throw sdsl::simple_sds::InvalidData(
                    "GBZ path load: invalid metadata flag");
            }
            if (index.hasMetadata() && index.metadata.hasPathNames()) {
                const gbwt::size_type expected_paths = index.bidirectional()
                    ? index.sequences() / 2u : index.sequences();
                if (index.metadata.paths() != expected_paths) {
                    throw sdsl::simple_sds::InvalidData(
                        "GBZ path load: path name / sequence count mismatch");
                }
            }
        } else {
            skip_simple_sds_option_seekable(in);
            index.clearMetadata();
        }
    }

    static void load_gbz_topology_only(gbwtgraph::GBZ& gbz, std::istream& in,
                                       int threads, bool retain_sequences,
                                       bool retain_sequence_lengths,
                                       bool retain_path_metadata,
                                       bool retain_da_samples = false) {
        gbz.header = sdsl::simple_sds::load_value<gbwtgraph::GBZ::Header>(in);
        gbz.header.check();
        gbz.header.set_version();

        gbz.tags.simple_sds_load(in);
        load_gbwt_topology_only(gbz.index, in, retain_path_metadata,
                                 retain_da_samples);
        load_gbz_graph_topology_only(
            gbz.graph, gbz.index, in, threads, retain_sequences,
            retain_sequence_lengths);
    }

    static gbwtgraph::GBZ load_path_file(const std::string& path, int threads) {
        gbwtgraph::GBZ gbz;
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open GBZ file: " + path);
        const char* presence_locate_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PRESENCE_LOCATE");
        const char* range_lf_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PRESENCE_RANGE_LF");
        const char* batch_da_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PRESENCE_BATCH_DA");
        const bool retain_da_samples = (presence_locate_env != nullptr &&
             !(presence_locate_env[0] == '0' && presence_locate_env[1] == '\0')) ||
            (range_lf_env != nullptr &&
             !(range_lf_env[0] == '0' && range_lf_env[1] == '\0')) ||
            (batch_da_env != nullptr &&
             !(batch_da_env[0] == '0' && batch_da_env[1] == '\0'));
        load_gbz_topology_only(gbz, in, threads, false, false, true, retain_da_samples);
        return gbz;
    }

    static void release_graph_sequence_lengths(gbwtgraph::GBWTGraph& graph) {
        const std::size_t sequence_count = graph.sequences.size();
        if (sequence_count == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("GBZ sequence-count sentinel overflow");
        }
        graph.sequences.index = sdsl::int_vector<>(sequence_count + 1u, 0u, 1u);
        std::vector<char>().swap(graph.sequences.strings);
    }

    static void release_graph_payload_for_targeted_presence(
        gbwtgraph::GBWTGraph& graph) {
        // Without segment names, node names are just GBWT ids, so the graph data can be freed
        if (!graph.has_segment_names()) {
            gbwtgraph::GBWTGraph empty;
            graph.swap(empty);
            return;
        }
        // With segment names, keep only the node to segment table
        release_graph_sequence_lengths(graph);
        graph.real_nodes = sdsl::bit_vector();
        graph.named_paths.clear();
        graph.name_to_path.clear();
        graph.id_to_path.clear();
        graph.reference_samples.clear();
    }

    static void set_worker_count(int threads) {
#ifdef _OPENMP
        if (threads > 1) omp_set_num_threads(threads);
#else
        (void)threads;
#endif
    }

    static bool parse_canonical_u64(std::string_view s, uint64_t& out) {
        if (s.empty()) return false;
        if (s.size() > 1 && s.front() == '0') return false;
        uint64_t v = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            const uint64_t digit = static_cast<uint64_t>(c - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
                return false;
            }
            v = v * 10 + digit;
        }
        out = v;
        return true;
    }

    static BiHaplotypePath make_haplotype_path(BiGraph&)
    {
        return {};
    }

    static gfa_wide::HaplotypePath make_haplotype_path(gfa_wide::Graph&)
    {
        return {};
    }

    static void append_haplotype_step(BiGraph& graph,
                                      std::uint64_t node,
                                      std::uint8_t reverse)
    {
        if (node > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("GBZ haplotype step exceeds 32-bit graph storage");
        }
        graph.haplotype_steps.push_back(
            {static_cast<std::uint32_t>(node), reverse});
    }

    static void append_haplotype_step(gfa_wide::Graph& graph,
                                      std::uint64_t node,
                                      std::uint8_t reverse)
    {
        graph.haplotype_steps.push_back(node, reverse);
    }

    static std::uint64_t encode_optional_path_number(std::size_t value) {
        if (value == gbwtgraph::GBWTGraph::NO_PHASE ||
            value == handlegraph::PathMetadata::NO_HAPLOTYPE ||
            value == handlegraph::PathMetadata::NO_PHASE_BLOCK) {
            return std::numeric_limits<std::uint64_t>::max();
        }
        return static_cast<std::uint64_t>(value);
    }

    template <typename PathRecord>
    static void populate_haplotype_metadata(
        gbwtgraph::GBWTGraph& graph,
        const handlegraph::path_handle_t& path,
        std::uint64_t input_ordinal,
        PathRecord& rec) {
        rec.kind = 'G';
        rec.input_ordinal = input_ordinal;
        rec.name = graph.get_path_name(path);
        rec.sample = graph.get_sample_name(path);
        rec.locus = graph.get_locus_name(path);
        rec.haplotype =
            encode_optional_path_number(graph.get_haplotype(path));
        rec.phase_block =
            encode_optional_path_number(graph.get_phase_block(path));
        rec.sense = static_cast<std::uint8_t>(graph.get_sense(path));
        const auto subrange = graph.get_subrange(path);
        rec.range_begin = encode_optional_path_number(subrange.first);
        rec.range_end = encode_optional_path_number(subrange.second);
    }

    static void collect_haplotype_metadata(
        gbwtgraph::GBWTGraph& graph,
        gfa_wide::Graph& result) {
        if (!result.haplotype_paths.empty() ||
            !result.haplotype_steps.empty()) {
            throw std::runtime_error(
                "GBZ partitioned metadata destination is not empty");
        }
        if (graph.index == nullptr) {
            throw std::runtime_error(
                "GBZ partitioned metadata has no GBWT index");
        }
        const gbwt::size_type sequences = graph.index->sequences();
        if (!graph.index->bidirectional() || (sequences & 1u) != 0u) {
            throw std::runtime_error(
                "GBZ partitioned metadata requires a bidirectional GBWT");
        }
        const gbwt::size_type physical_paths = sequences / 2u;
        if (physical_paths > static_cast<gbwt::size_type>(
                                 std::numeric_limits<std::size_t>::max())) {
            throw std::overflow_error(
                "GBZ partitioned metadata path count exceeds memory");
        }
        result.haplotype_paths.reserve(
            static_cast<std::size_t>(physical_paths));

        if (graph.index->hasMetadata() &&
            graph.index->metadata.hasPathNames()) {
            if (graph.index->metadata.paths() != physical_paths) {
                throw std::runtime_error(
                    "GBZ metadata path count does not match forward paths");
            }
            graph.for_each_path_handle(
                [&](const handlegraph::path_handle_t& path) {
                    const auto input_ordinal =
                        static_cast<gbwt::size_type>(
                            result.haplotype_paths.size());
                    if (graph.handle_to_path(path) != input_ordinal) {
                        throw std::runtime_error(
                            "GBZ metadata enumeration changed path ordinal");
                    }
                    auto rec = make_haplotype_path(result);
                    populate_haplotype_metadata(
                        graph, path, static_cast<std::uint64_t>(input_ordinal),
                        rec);
                    rec.step_begin = 0;
                    rec.step_end = 0;
                    result.haplotype_paths.push_back(std::move(rec));
                    return true;
                });
            if (result.haplotype_paths.size() !=
                static_cast<std::size_t>(physical_paths)) {
                throw std::runtime_error(
                    "GBZ metadata enumeration changed path count");
            }
            return;
        }

        // No path names, so keep one unnamed record per forward path
        for (gbwt::size_type path = 0; path != physical_paths; ++path) {
            auto rec = make_haplotype_path(result);
            rec.kind = 'G';
            rec.input_ordinal = static_cast<std::uint64_t>(path);
            rec.step_begin = 0;
            rec.step_end = 0;
            rec.eligible = true;
            result.haplotype_paths.push_back(std::move(rec));
        }
    }

    template <typename Result, typename MapNodeFn>
    static void collect_haplotype_paths(gbwtgraph::GBWTGraph& graph,
                                        Result& result,
                                        MapNodeFn&& map_node,
                                        bool collapse_consecutive) {
        graph.for_each_path_handle(
            [&](const handlegraph::path_handle_t& path) {
                auto rec = make_haplotype_path(result);
                populate_haplotype_metadata(
                    graph, path,
                    static_cast<std::uint64_t>(
                        result.haplotype_paths.size()),
                    rec);
                rec.step_begin = static_cast<uint64_t>(result.haplotype_steps.size());

                std::uint64_t last_node = std::numeric_limits<std::uint64_t>::max();
                uint8_t last_orientation = 2u;
                handlegraph::nid_t last_raw_node = 0;
                bool have_last_raw_node = false;
                graph.for_each_step_in_path(
                    path,
                    [&](const handlegraph::step_handle_t& step) {
                        const handlegraph::handle_t handle =
                            graph.get_handle_of_step(step);
                        const handlegraph::nid_t raw_node = graph.get_id(handle);
                        std::uint64_t node = std::numeric_limits<std::uint64_t>::max();
                        if (!map_node(raw_node, node)) {
                            throw std::runtime_error("GBZ haplotype step has an unknown node");
                        }
                        const uint8_t is_reverse =
                            graph.get_is_reverse(handle) ? 1u : 0u;
                        const bool continues_segment =
                            have_last_raw_node && node == last_node &&
                            is_reverse == last_orientation &&
                            ((!is_reverse &&
                              last_raw_node != std::numeric_limits<handlegraph::nid_t>::max() &&
                              raw_node == last_raw_node + 1) ||
                             (is_reverse &&
                              last_raw_node != std::numeric_limits<handlegraph::nid_t>::min() &&
                              raw_node == last_raw_node - 1));
                        last_raw_node = raw_node;
                        have_last_raw_node = true;
                        if (collapse_consecutive && continues_segment) {
                            return true;
                        }
                        append_haplotype_step(result, node, is_reverse);
                        last_node = node;
                        last_orientation = is_reverse;
                        return true;
                    });

                rec.step_end = static_cast<uint64_t>(result.haplotype_steps.size());
                result.haplotype_paths.push_back(std::move(rec));
                return true;
            });
    }

    static bool expected_node_name_matches(const BiGraph& graph,
                                           std::uint64_t node,
                                           std::string_view name) {
        const std::size_t index = wide_size(node, "GBZ streamed node id overflow");
        if (index < graph.node_names.size() && !graph.node_names[index].empty()) {
            return graph.node_names[index] == name;
        }
        if (index < graph.numeric_node_name_valid.size() &&
            graph.numeric_node_name_valid[index] != 0u &&
            index < graph.numeric_node_names.size()) {
            std::uint64_t numeric = 0;
            return parse_canonical_u64(name, numeric) &&
                   numeric == graph.numeric_node_names[index];
        }
        if (node <= std::numeric_limits<std::uint32_t>::max()) {
            const auto found = std::lower_bound(
                graph.string_node_names.begin(), graph.string_node_names.end(),
                static_cast<std::uint32_t>(node),
                [](const auto& item, std::uint32_t value) { return item.first < value; });
            if (found != graph.string_node_names.end() && found->first == node) {
                return found->second == name;
            }
        }
        std::uint64_t numeric = 0;
        return parse_canonical_u64(name, numeric) && numeric == node;
    }

    static bool expected_node_name_matches(const gfa_wide::Graph& graph,
                                           std::uint64_t node,
                                           std::string_view name) {
        if (graph.node_has_numeric_name(node)) {
            std::uint64_t numeric = 0;
            return parse_canonical_u64(name, numeric) &&
                   numeric == graph.numeric_node_name(node);
        }
        return graph.node_name(node) == name;
    }

    static bool expected_numeric_node_name_matches(const BiGraph& graph,
                                                   std::uint64_t node,
                                                   std::uint64_t name) {
        const std::size_t index = wide_size(node, "GBZ streamed node id overflow");
        if (index < graph.numeric_node_name_valid.size() &&
            graph.numeric_node_name_valid[index] != 0u &&
            index < graph.numeric_node_names.size()) {
            return graph.numeric_node_names[index] == name;
        }
        if (index < graph.node_names.size() && !graph.node_names[index].empty()) {
            std::uint64_t numeric = 0;
            return parse_canonical_u64(graph.node_names[index], numeric) && numeric == name;
        }
        return false;
    }

    static bool expected_numeric_node_name_matches(const gfa_wide::Graph& graph,
                                                   std::uint64_t node,
                                                   std::uint64_t name) {
        if (graph.node_has_numeric_name(node)) return graph.numeric_node_name(node) == name;
        std::uint64_t numeric = 0;
        return parse_canonical_u64(graph.node_name(node), numeric) && numeric == name;
    }

    static std::uint64_t expected_node_count(const BiGraph& graph) {
        return graph.n_nodes;
    }

    static std::uint64_t expected_node_count(const gfa_wide::Graph& graph) {
        return graph.node_count();
    }

    // Fixed size cache for GBWT LF steps. CachedGBWT grows with every node and gets too big on large graphs.
    // Each slot also keeps one LF run so it is not scanned again. At most 480 MiB and 2^22 slots
    class BoundedLFCache {
    public:
        BoundedLFCache(const gbwt::GBWT& index, std::size_t raw_nodes)
            : index_(index), set_count_(choose_set_count(raw_nodes)),
              set_mask_(set_count_ - 1u), slots_(set_count_ * 2u),
              victims_(set_count_, 0u) {
            cache_bytes_ = static_cast<std::uint64_t>(slots_.size()) * sizeof(Slot) +
                           static_cast<std::uint64_t>(victims_.size());
            peak_cache_bytes_ = cache_bytes_;
            if (cache_bytes_ > kCacheBudgetBytes) {
                throw std::logic_error("GBZ LF cache base exceeds its memory envelope");
            }
        }

        template<class EncodeHandle>
        std::pair<std::uint64_t, gbwt::edge_type> advance(
            gbwt::edge_type position, EncodeHandle&& encode_handle) {
            if (position.first == gbwt::ENDMARKER) {
                throw std::logic_error("GBZ LF cache cannot advance the endmarker");
            }
            const std::size_t set = static_cast<std::size_t>(
                gbwt::wang_hash_64(position.first)) & set_mask_;
            Slot& first = slots_[set * 2u];
            Slot& second = slots_[set * 2u + 1u];
            if (first.node == position.first) {
                increment(hits_, "GBZ LF cache hit counter overflow");
                return {first.output_handle, cached_lf(first, position.second)};
            }
            if (second.node == position.first) {
                increment(hits_, "GBZ LF cache hit counter overflow");
                return {second.output_handle, cached_lf(second, position.second)};
            }

            increment(misses_, "GBZ LF cache miss counter overflow");
            const std::uint64_t output_handle = encode_handle(position.first);
            gbwt::CompressedRecord decoded = index_.record(position.first);
            const std::uint64_t decoded_charge = record_charge(decoded);
            Slot* selected = nullptr;
            if (first.node == gbz_parser_detail::LF_CACHE_EMPTY_NODE) {
                selected = &first;
            } else if (second.node == gbz_parser_detail::LF_CACHE_EMPTY_NODE) {
                selected = &second;
            }
            else selected = (victims_[set] == 0u ? &first : &second);

            const std::uint64_t selected_charge = record_charge(selected->record);
            if (decoded_charge <= kCacheBudgetBytes -
                                      (cache_bytes_ - selected_charge)) {
                cache_bytes_ = cache_bytes_ - selected_charge + decoded_charge;
                selected->record = std::move(decoded);
                selected->node = position.first;
                selected->output_handle = output_handle;
                selected->clear_window();
                victims_[set] ^= 1u;
                peak_cache_bytes_ = std::max(peak_cache_bytes_, cache_bytes_);
                return {output_handle, cached_lf(*selected, position.second)};
            }
            return {output_handle, decoded.LF(position.second)};
        }

        bfcore::metrics_topology::StreamedHaplotypeStats stats(
            bool second_load_elided) const {
            bfcore::metrics_topology::StreamedHaplotypeStats result;
            result.lf_cache_hits = hits_;
            result.lf_cache_misses = misses_;
            result.lf_cache_bytes = peak_cache_bytes_;
            result.lf_cache_slot_bytes = sizeof(Slot);
            result.lf_run_window_hits = run_window_hits_;
            if (hits_ > std::numeric_limits<std::uint64_t>::max() - misses_) {
                throw std::overflow_error("GBZ LF query counter overflow");
            }
            const std::uint64_t queries = hits_ + misses_;
            if (run_window_hits_ > queries) {
                throw std::logic_error("GBZ LF run-window counters are inconsistent");
            }
            result.lf_run_window_misses = queries - run_window_hits_;
            result.second_gbwt_load_elided = second_load_elided;
            return result;
        }

    private:
        static constexpr std::uint64_t kCacheBudgetBytes = 480ull * 1024ull * 1024ull;
        static constexpr std::size_t kMaximumSets = 1u << 21u;
        static constexpr std::uint64_t kAllocationChargeBytes = 32u;

        struct Slot {
            gbwt::CompressedRecord record;
            std::uint64_t output_handle = 0;
            gbz_parser_detail::LFRunWindow window;
            gbz_parser_detail::LFCacheNode node =
                gbz_parser_detail::LF_CACHE_EMPTY_NODE;

            void clear_window() noexcept {
                window.clear();
            }
        };

        static std::size_t choose_set_count(std::size_t raw_nodes) {
            std::size_t wanted = kMaximumSets;
            if (raw_nodes <= kMaximumSets / 2u) {
                wanted = std::max<std::size_t>(1u, raw_nodes * 2u);
            }
            std::size_t result = 1u;
            while (result < wanted) result <<= 1u;
            return result;
        }

        static std::uint64_t record_charge(const gbwt::CompressedRecord& record) {
            const std::uint64_t capacity =
                static_cast<std::uint64_t>(record.outgoing.capacity());
            if (capacity == 0u) return 0u;
            if (capacity > (std::numeric_limits<std::uint64_t>::max() -
                            kAllocationChargeBytes) / sizeof(gbwt::edge_type)) {
                throw std::overflow_error("GBZ LF cache record size overflow");
            }
            return capacity * sizeof(gbwt::edge_type) + kAllocationChargeBytes;
        }

        gbwt::edge_type cached_lf(Slot& slot, gbwt::short_type offset) {
            const gbz_parser_detail::LFRunLookup lookup =
                gbz_parser_detail::lookup_lf_run_window(
                    slot.window, offset,
                    [&](gbwt::short_type exact_offset, gbwt::range_type& run,
                        gbwt::size_type& run_id) {
                        return slot.record.LF(exact_offset, run, run_id);
                    });
            if (lookup.derived_from_window) {
                increment(run_window_hits_,
                          "GBZ LF run-window hit counter overflow");
            }
            return lookup.result;
        }

        static void increment(std::uint64_t& value, const char* message) {
            if (value == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error(message);
            }
            ++value;
        }

        const gbwt::GBWT& index_;
        std::size_t set_count_;
        std::size_t set_mask_;
        std::vector<Slot> slots_;
        std::vector<std::uint8_t> victims_;
        std::uint64_t cache_bytes_ = 0;
        std::uint64_t peak_cache_bytes_ = 0;
        std::uint64_t hits_ = 0;
        std::uint64_t misses_ = 0;
        std::uint64_t run_window_hits_ = 0;
    };

    template<class ExpectedGraph>
    static bfcore::metrics_topology::StreamedHaplotypeStats
    stream_loaded_haplotype_paths(
        gbwtgraph::GBZ& gbz, const ExpectedGraph& expected,
        const bfcore::metrics_topology::StreamedHaplotypeConsumer& consumer,
        bool second_load_elided) {
        using nid_t = handlegraph::nid_t;
        if (!consumer) throw std::invalid_argument("GBZ streamed path consumer is empty");

        gbwtgraph::GBWTGraph& graph = gbz.graph;
        gbwt::GBWT& index = gbz.index;
        const std::uint64_t output_nodes = expected_node_count(expected);
        if (output_nodes > std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("GBZ streamed graph has too many nodes for this host");
        }

        const bool collapse_consecutive = graph.has_segment_names();
        gfa_wide::PackedEdgeIndices segment_ordinals;
        if (collapse_consecutive) {
            if (output_nodes == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error("GBZ streamed segment ordinal overflow");
            }
            segment_ordinals.resize(graph.segments.size(), output_nodes);
            std::uint64_t ordinal = 0;
            for_each_segment(graph, [&](gbwt::size_type segment_id, nid_t,
                                        nid_t) {
                if (ordinal >= output_nodes || segment_id >= segment_ordinals.size()) {
                    throw std::runtime_error("GBZ topology changed before path streaming");
                }
                const std::string_view name = graph.segments.view(segment_id);
                if (!expected_node_name_matches(expected, ordinal, name)) {
                    throw std::runtime_error(
                        "GBZ segment names changed before path streaming");
                }
                segment_ordinals[static_cast<std::size_t>(segment_id)] = ordinal + 1u;
                ++ordinal;
            });
            if (ordinal != output_nodes) {
                throw std::runtime_error("GBZ segment count changed before path streaming");
            }
        } else {
            std::uint64_t ordinal = 0;
            graph.for_each_handle([&](const handlegraph::handle_t& handle) {
                const nid_t raw_node = graph.get_id(handle);
                if (raw_node < 0 || ordinal >= output_nodes ||
                    !expected_numeric_node_name_matches(
                        expected, ordinal, static_cast<std::uint64_t>(raw_node))) {
                    throw std::runtime_error(
                        "GBZ node names changed before path streaming");
                }
                ++ordinal;
                return true;
            });
            if (ordinal != output_nodes) {
                throw std::runtime_error("GBZ node count changed before path streaming");
            }
        }

        sdsl::bit_vector::rank_1_type real_node_rank(&graph.real_nodes);
        const nid_t min_nid = graph.min_node_id();
        const auto map_node = [&](nid_t raw_node, std::uint64_t& node) -> bool {
            if (collapse_consecutive) {
                if (raw_node < 0) return false;
                const auto segment = graph.node_to_segment.predecessor(raw_node);
                if (segment == graph.node_to_segment.one_end() ||
                    segment->first >= segment_ordinals.size()) return false;
                const std::uint64_t encoded =
                    segment_ordinals[static_cast<std::size_t>(segment->first)];
                if (encoded == 0u) return false;
                node = encoded - 1u;
                return node < output_nodes;
            }
            if (raw_node < min_nid || raw_node < 0) return false;
            const std::uint64_t raw_offset =
                static_cast<std::uint64_t>(raw_node) - static_cast<std::uint64_t>(min_nid);
            if (raw_offset >= graph.real_nodes.size()) return false;
            const std::size_t offset = static_cast<std::size_t>(raw_offset);
            if (graph.real_nodes[offset] == 0u) return false;
            node = static_cast<std::uint64_t>(real_node_rank(offset));
            return node < output_nodes;
        };
        const auto encode_handle = [&](gbwt::node_type oriented_node) -> std::uint64_t {
            const nid_t raw_node = static_cast<nid_t>(gbwt::Node::id(oriented_node));
            std::uint64_t node = std::numeric_limits<std::uint64_t>::max();
            if (!map_node(raw_node, node)) {
                throw std::runtime_error("GBZ haplotype step has an unknown node");
            }
            if (node > (std::numeric_limits<std::uint64_t>::max() >> 1u)) {
                throw std::overflow_error("GBZ streamed path handle overflow");
            }
            return node * 2u + (gbwt::Node::is_reverse(oriented_node) ? 1u : 0u);
        };

        if (!index.hasMetadata() || !index.metadata.hasPathNames()) {
            bfcore::metrics_topology::StreamedHaplotypeStats result;
            result.second_gbwt_load_elided = second_load_elided;
            return result;
        }
        const gbwtgraph::sample_name_set reference_samples =
            gbwtgraph::parse_reference_samples_tag(index);
        BoundedLFCache lf_cache(index, graph.get_node_count());
        bfcore::metrics_topology::StreamedHaplotypePath path;
        for (gbwt::size_type path_id = 0; path_id < index.metadata.paths(); ++path_id) {
            const gbwt::PathName& structured = index.metadata.path(path_id);
            const handlegraph::PathSense sample_sense = gbwtgraph::get_sample_sense(
                index.metadata, structured.sample, reference_samples);
            const bool named_path_cacheable =
                index.metadata.hasSampleNames() && index.metadata.hasContigNames() &&
                sample_sense != handlegraph::PathSense::HAPLOTYPE;
            const handlegraph::PathSense sense = named_path_cacheable
                ? sample_sense : handlegraph::PathSense::HAPLOTYPE;
            path.kind = 'G';
            path.input_ordinal = static_cast<std::uint64_t>(path_id);
            path.name = gbwtgraph::compose_path_name(index.metadata, structured, sense);
            path.sample = gbwtgraph::get_path_sample_name(index.metadata, structured, sense);
            path.locus = gbwtgraph::get_path_locus_name(index.metadata, structured, sense);
            path.metadata.clear();
            path.haplotype = encode_optional_path_number(
                gbwtgraph::get_path_haplotype(index.metadata, structured, sense));
            path.phase_block = encode_optional_path_number(
                gbwtgraph::get_path_phase_block(index.metadata, structured, sense));
            path.sense = static_cast<std::uint8_t>(sense);
            const handlegraph::subrange_t subrange =
                gbwtgraph::get_path_subrange(index.metadata, structured, sense);
            path.range_begin = encode_optional_path_number(subrange.first);
            path.range_end = encode_optional_path_number(subrange.second);
            path.handles.clear();

            std::uint64_t last_node = std::numeric_limits<std::uint64_t>::max();
            std::uint8_t last_orientation = 2u;
            nid_t last_raw_node = 0;
            bool have_last_raw_node = false;
            gbwt::edge_type position = index.start(gbwt::Path::encode(path_id, false));
            while (position.first != gbwt::ENDMARKER) {
                const nid_t raw_node = static_cast<nid_t>(gbwt::Node::id(position.first));
                const auto advanced = lf_cache.advance(position, encode_handle);
                const std::uint64_t handle = advanced.first;
                const std::uint64_t node = handle >> 1u;
                const std::uint8_t is_reverse = static_cast<std::uint8_t>(handle & 1u);
                const bool continues_segment =
                    have_last_raw_node && node == last_node &&
                    is_reverse == last_orientation &&
                    ((!is_reverse &&
                      last_raw_node != std::numeric_limits<nid_t>::max() &&
                      raw_node == last_raw_node + 1) ||
                     (is_reverse &&
                      last_raw_node != std::numeric_limits<nid_t>::min() &&
                      raw_node == last_raw_node - 1));
                last_raw_node = raw_node;
                have_last_raw_node = true;
                if (!collapse_consecutive || !continues_segment) {
                    path.handles.push_back(handle);
                    last_node = node;
                    last_orientation = is_reverse;
                }
                position = advanced.second;
            }
            consumer(path);
        }
        return lf_cache.stats(second_load_elided);
    }

    static std::size_t wide_size(std::uint64_t value, const char* what) {
        if (value > std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error(what);
        }
        return static_cast<std::size_t>(value);
    }

    static std::size_t wide_size_with_sentinel(std::uint64_t value, const char* what) {
        if (value == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error(what);
        }
        return wide_size(value + 1, what);
    }

    static void add_wide_count(std::uint64_t& total,
                               std::uint64_t value,
                               const char* what) {
        if (value > std::numeric_limits<std::uint64_t>::max() - total) {
            throw std::overflow_error(what);
        }
        total += value;
    }

    template<class Function>
    static void for_each_segment(gbwtgraph::GBWTGraph& graph, Function&& function) {
        auto segment = graph.node_to_segment.one_begin();
        while (segment != graph.node_to_segment.one_end()) {
            const gbwt::size_type segment_id = segment->first;
            const handlegraph::nid_t first = segment->second;
            ++segment;
            const handlegraph::nid_t last = segment->second;
            if (last < first) throw std::runtime_error("invalid GBZ segment range");
            if (last == first) {
                // Empty segments are allowed. Skip them
                if (graph.segments.view(segment_id).empty()) continue;
                throw std::runtime_error("invalid GBZ segment range");
            }
            if (!graph.has_node(first)) continue;
            function(segment_id, first, last);
        }
    }

    static std::size_t count_segment_boundary_edges(gbwtgraph::GBWTGraph& graph) {
        std::size_t edge_count = 0;
        gbwt::CachedGBWT cache = graph.get_single_cache();
        for_each_segment(graph, [&](gbwt::size_type, handlegraph::nid_t first,
                                    handlegraph::nid_t last) {
            const handlegraph::handle_t tail = graph.get_handle(last - 1, false);
            graph.cached_follow_edges(cache, tail, false,
                [&](const handlegraph::handle_t& next) {
                    if (graph.get_id(next) >= last - 1) {
                        edge_count = checked_size_add(
                            edge_count, 1, "GBZ has too many links");
                    }
                    return true;
                });
            const handlegraph::handle_t head = graph.get_handle(first, true);
            graph.cached_follow_edges(cache, head, false,
                [&](const handlegraph::handle_t& next) {
                    const handlegraph::nid_t next_id = graph.get_id(next);
                    if (next_id > first ||
                        (next_id == first && !graph.get_is_reverse(next))) {
                        edge_count = checked_size_add(
                            edge_count, 1, "GBZ has too many links");
                    }
                    return true;
                });
        });
        return edge_count;
    }

    static std::size_t count_node_edges_from_gbwt(gbwtgraph::GBWTGraph& graph) {
        if (graph.index == nullptr || graph.index->empty() || graph.real_nodes.size() == 0) {
            return graph.get_edge_count();
        }

        const gbwt::node_type first_node = graph.index->firstNode();
        const gbwt::node_type sigma = graph.index->sigma();
        if (sigma < first_node) {
            throw std::runtime_error("invalid GBZ alphabet while counting edges");
        }

        sdsl::bit_vector::select_1_type real_select(&graph.real_nodes);
        const std::size_t real_node_count = sdsl::util::cnt_one_bits(graph.real_nodes);
        std::size_t edge_count = 0;

        for (std::size_t rank_i = 1; rank_i <= real_node_count; ++rank_i) {
            const std::size_t rel = real_select(rank_i);
            const gbwt::node_type node = first_node + static_cast<gbwt::node_type>(2 * rel);
            if (node >= sigma) {
                throw std::runtime_error("invalid GBZ real-node select while counting edges");
            }
            const handlegraph::nid_t nid = static_cast<handlegraph::nid_t>(gbwt::Node::id(node));

            gbwt::CompressedRecord record = graph.index->record(node);
            const gbwt::size_type outdegree = record.outdegree();
            for (gbwt::size_type outrank = 0; outrank < outdegree; ++outrank) {
                const gbwt::node_type next = record.successor(outrank);
                if (next == gbwt::ENDMARKER) continue;
                const handlegraph::nid_t next_nid = static_cast<handlegraph::nid_t>(gbwt::Node::id(next));
                if (nid <= next_nid) {
                    edge_count = checked_size_add(
                        edge_count, 1, "GBZ has too many links");
                }
            }

            const gbwt::node_type rev_node = gbwt::Node::reverse(node);
            record = graph.index->record(rev_node);
            const gbwt::size_type indegree = record.outdegree();
            for (gbwt::size_type outrank = 0; outrank < indegree; ++outrank) {
                gbwt::node_type prev = record.successor(outrank);
                if (prev == gbwt::ENDMARKER) continue;
                prev = gbwt::Node::reverse(prev);
                const handlegraph::nid_t prev_nid = static_cast<handlegraph::nid_t>(gbwt::Node::id(prev));
                if (nid < prev_nid ||
                    (nid == prev_nid && gbwt::Node::is_reverse(prev))) {
                    edge_count = checked_size_add(
                        edge_count, 1, "GBZ has too many links");
                }
            }
        }
        return edge_count;
    }

    static void store_wide_segment_names(gbwtgraph::GBWTGraph& graph,
                                         const gbz_parser_detail::NodeMap<handlegraph::nid_t>& ids,
                                         gfa_wide::Graph& result,
                                         std::uint64_t name_bytes) {
        result.node_name_offsets.resize(wide_size_with_sentinel(
            result.node_count(), "GBZ has too many segment names"));
        result.node_name_bytes.resize(wide_size(name_bytes, "GBZ segment names are too large"));
        std::uint64_t offset = 0;
        for_each_segment(graph, [&](gbwt::size_type segment_id,
                                    handlegraph::nid_t first,
                                    handlegraph::nid_t) {
            const std::uint64_t node = ids.at(first);
            const std::string_view name = graph.segments.view(segment_id);
            result.node_name_offsets[wide_size(node, "GBZ has too many segments")] = offset;
            std::memcpy(result.node_name_bytes.data() +
                            wide_size(offset, "GBZ segment names are too large"),
                        name.data(), name.size());
            add_wide_count(offset, static_cast<std::uint64_t>(name.size()),
                           "GBZ segment names are too large");
        });
        if (offset != name_bytes) throw std::runtime_error("GBZ segment names changed while reading");
        result.node_name_offsets.back() = name_bytes;
    }

    static void store_wide_node_names(gbwtgraph::GBWTGraph& graph,
                                      const gbz_parser_detail::NodeMap<handlegraph::nid_t>& ids,
                                      gfa_wide::Graph& result,
                                      std::uint64_t name_bytes) {
        result.node_name_offsets.resize(wide_size_with_sentinel(
            result.node_count(), "GBZ has too many node names"));
        result.node_name_bytes.resize(wide_size(name_bytes, "GBZ node names are too large"));
        std::uint64_t offset = 0;
        graph.for_each_handle([&](const handlegraph::handle_t& handle) {
            const handlegraph::nid_t nid = graph.get_id(handle);
            const std::uint64_t node = ids.at(nid);
            const std::string name = std::to_string(nid);
            result.node_name_offsets[wide_size(node, "GBZ has too many nodes")] = offset;
            std::memcpy(result.node_name_bytes.data() +
                            wide_size(offset, "GBZ node names are too large"),
                        name.data(), name.size());
            add_wide_count(offset, static_cast<std::uint64_t>(name.size()),
                           "GBZ node names are too large");
            return true;
        });
        if (offset != name_bytes) throw std::runtime_error("GBZ node names changed while reading");
        result.node_name_offsets.back() = name_bytes;
    }

    static gfa_wide::Graph build_wide_from_segments(gbwtgraph::GBWTGraph& graph,
                                                     std::size_t segment_count,
                                                     int threads,
                                                     bool load_haplotypes) {
        set_worker_count(threads);
        using nid_t = handlegraph::nid_t;
        const nid_t min_nid = graph.min_node_id();
        const nid_t max_nid = graph.max_node_id();
        gbz_parser_detail::NodeMap<nid_t> ids(
            min_nid, max_nid, segment_count, segment_count);

        std::uint64_t nodes = 0;
        std::uint64_t name_bytes = 0;
        bool dense_numeric = true;
        std::uint64_t numeric_base = 0;
        for_each_segment(graph, [&](gbwt::size_type segment_id, nid_t first, nid_t last) {
            const std::string_view name = graph.segments.view(segment_id);
            std::uint64_t numeric_name = 0;
            const bool numeric = parse_canonical_u64(name, numeric_name);
            if (nodes == 0) {
                numeric_base = numeric_name;
            } else if (numeric_base > std::numeric_limits<std::uint64_t>::max() - nodes ||
                       numeric_name != numeric_base + nodes) {
                dense_numeric = false;
            }
            dense_numeric = dense_numeric && numeric;
            add_wide_count(name_bytes, static_cast<std::uint64_t>(name.size()),
                           "GBZ segment names are too large");
            ids.add(first, last - 1, nodes);
            add_wide_count(nodes, 1, "GBZ has too many segments");
        });
        if (nodes > segment_count) throw std::runtime_error("GBZ segment count changed while reading");
        ids.finish();

        gfa_wide::Graph result;
        result.nodes = nodes;
        if (dense_numeric) result.set_dense_numeric_names(numeric_base);
        else store_wide_segment_names(graph, ids, result, name_bytes);
        result.node_bp_lengths.resize(wide_size(nodes, "GBZ has too many segments"), 0);
        result.node_bp_length_known.resize(wide_size(nodes, "GBZ has too many segments"), 0);
        // Loads that need only the graph shape keep the node lengths but not the bases
        const bool have_sequence_lengths = !graph.sequences.empty();
        std::atomic<bool> length_overflow{false};
        std::atomic<bool> invalid_length_mapping{false};
        const gbwt::size_type boundaries = graph.node_to_segment.ones();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
        for (gbwt::size_type boundary = 0;
             boundary < boundaries; ++boundary) {
            const auto current =
                graph.node_to_segment.select_iter(boundary + 1u);
            const auto next = boundary + 1u < boundaries
                ? graph.node_to_segment.select_iter(boundary + 2u)
                : graph.node_to_segment.one_end();
            const nid_t first = current->second;
            const nid_t last = next->second;
            if (last <= first || !graph.has_node(first)) continue;
            std::uint64_t output = 0;
            if (!ids.find(first, output) ||
                output >= result.node_bp_lengths.size()) {
                invalid_length_mapping.store(true, std::memory_order_relaxed);
                continue;
            }
            std::uint64_t length = 0;
            if (have_sequence_lengths) {
                for (nid_t nid = first; nid < last; ++nid) {
                    if (!graph.has_node(nid)) continue;
                    const std::uint64_t node_length =
                        static_cast<std::uint64_t>(graph.get_length(
                            graph.get_handle(nid, false)));
                    if (node_length >
                        std::numeric_limits<std::uint64_t>::max() - length) {
                        length_overflow.store(true, std::memory_order_relaxed);
                        break;
                    }
                    length += node_length;
                }
            }
            const std::size_t output_index =
                static_cast<std::size_t>(output);
            result.node_bp_lengths[output_index] = length;
            result.node_bp_length_known[output_index] =
                have_sequence_lengths ? 1u : 0u;
        }
        if (invalid_length_mapping.load(std::memory_order_relaxed)) {
            throw std::runtime_error(
                "GBZ segment mapping changed during parallel length scan");
        }
        if (length_overflow.load(std::memory_order_relaxed)) {
            throw std::overflow_error("GBZ segment sequence is too long");
        }

        const auto for_each_boundary_edge = [&](auto&& emit) {
            gbwt::CachedGBWT cache = graph.get_single_cache();
            for_each_segment(graph, [&](gbwt::size_type, nid_t first, nid_t last) {
                const handlegraph::handle_t tail = graph.get_handle(last - 1, false);
                graph.cached_follow_edges(cache, tail, false,
                    [&](const handlegraph::handle_t& next) {
                        if (graph.get_id(next) >= last - 1) emit(tail, next);
                        return true;
                    });
                const handlegraph::handle_t head = graph.get_handle(first, true);
                graph.cached_follow_edges(cache, head, false,
                    [&](const handlegraph::handle_t& next) {
                        const nid_t next_id = graph.get_id(next);
                        if (next_id > first ||
                            (next_id == first && !graph.get_is_reverse(next))) {
                            emit(head, next);
                        }
                        return true;
                    });
            });
        };

        std::uint64_t edges = 0;
        for_each_boundary_edge([&](const auto&, const auto&) {
            add_wide_count(edges, 1, "GBZ has too many links");
        });
        result.edges.resize(wide_size(edges, "GBZ has too many links"),
                            nodes == 0 ? 0 : nodes - 1);
        std::size_t edge = 0;
        for_each_boundary_edge([&](const auto& from, const auto& to) {
            result.edges.source[edge] = ids.at(graph.get_id(from));
            result.edges.target[edge] = ids.at(graph.get_id(to));
            result.edges.orientation[edge] = static_cast<std::uint8_t>(
                (graph.get_is_reverse(from) ? 1u : 0u) |
                (graph.get_is_reverse(to) ? 2u : 0u));
            ++edge;
        });
        if (edge != result.edges.orientation.size()) {
            throw std::runtime_error("GBZ links changed while reading");
        }
        if (load_haplotypes) {
            result.haplotype_steps.nodes.resize(0, nodes == 0 ? 0 : nodes - 1);
            auto map_node = [&](nid_t nid, std::uint64_t& out) {
                return ids.find(nid, out);
            };
            collect_haplotype_paths(graph, result, map_node, true);
        }
        return result;
    }

    static gfa_wide::Graph build_wide_from_nodes(gbwtgraph::GBWTGraph& graph,
                                                  std::size_t edge_count,
                                                  int threads,
                                                  bool load_haplotypes) {
        set_worker_count(threads);
        using nid_t = handlegraph::nid_t;
        const nid_t min_nid = graph.min_node_id();
        const nid_t max_nid = graph.max_node_id();
        gbz_parser_detail::NodeMap<nid_t> ids(
            min_nid, max_nid, graph.get_node_count(), graph.get_node_count());

        std::uint64_t nodes = 0;
        std::uint64_t name_bytes = 0;
        bool dense_numeric = true;
        std::uint64_t numeric_base = 0;
        graph.for_each_handle([&](const handlegraph::handle_t& handle) {
            const nid_t nid = graph.get_id(handle);
            const std::uint64_t numeric_name = static_cast<std::uint64_t>(nid);
            if (nodes == 0) {
                numeric_base = numeric_name;
            } else if (numeric_base > std::numeric_limits<std::uint64_t>::max() - nodes ||
                       numeric_name != numeric_base + nodes) {
                dense_numeric = false;
            }
            ids.add(nid, nid, nodes);
            add_wide_count(name_bytes,
                           static_cast<std::uint64_t>(std::to_string(nid).size()),
                           "GBZ node names are too large");
            add_wide_count(nodes, 1, "GBZ has too many nodes");
            return true;
        });
        ids.finish();

        gfa_wide::Graph result;
        result.nodes = nodes;
        if (dense_numeric) result.set_dense_numeric_names(numeric_base);
        else store_wide_node_names(graph, ids, result, name_bytes);
        result.node_bp_lengths.resize(wide_size(nodes, "GBZ has too many nodes"), 0);
        result.node_bp_length_known.resize(wide_size(nodes, "GBZ has too many nodes"), 0);
        const bool have_sequence_lengths = !graph.sequences.empty();
        std::atomic<bool> invalid_node_mapping{false};
        graph.for_each_handle([&](const handlegraph::handle_t& handle) {
            std::uint64_t output = 0;
            if (!ids.find(graph.get_id(handle), output) ||
                output >= result.node_bp_lengths.size()) {
                invalid_node_mapping.store(true, std::memory_order_relaxed);
                return true;
            }
            const std::size_t node = static_cast<std::size_t>(output);
            if (have_sequence_lengths) {
                result.node_bp_lengths[node] = static_cast<std::uint64_t>(
                    graph.get_length(handle));
                result.node_bp_length_known[node] = 1u;
            }
            return true;
        }, threads > 1);
        if (invalid_node_mapping.load(std::memory_order_relaxed)) {
            throw std::runtime_error(
                "GBZ node mapping changed during parallel length scan");
        }

        result.edges.resize(wide_size(static_cast<std::uint64_t>(edge_count),
                                      "GBZ has too many links"),
                            nodes == 0 ? 0 : nodes - 1);
        std::size_t edge = 0;
        graph.for_each_edge([&](const handlegraph::edge_t& current) {
            result.edges.source[edge] = ids.at(graph.get_id(current.first));
            result.edges.target[edge] = ids.at(graph.get_id(current.second));
            result.edges.orientation[edge] = static_cast<std::uint8_t>(
                (graph.get_is_reverse(current.first) ? 1u : 0u) |
                (graph.get_is_reverse(current.second) ? 2u : 0u));
            ++edge;
            return true;
        });
        if (edge != result.edges.orientation.size()) {
            throw std::runtime_error("GBZ links changed while reading");
        }
        if (load_haplotypes) {
            result.haplotype_steps.nodes.resize(0, nodes == 0 ? 0 : nodes - 1);
            auto map_node = [&](nid_t nid, std::uint64_t& out) {
                return ids.find(nid, out);
            };
            collect_haplotype_paths(graph, result, map_node, false);
        }
        return result;
    }

    static void build_from_segments(gbwtgraph::GBWTGraph& graph,
                                    BiGraph& bg,
                                    std::size_t segment_count,
                                    std::size_t edge_count,
                                    int threads,
                                    bool load_haplotypes) {
        using nid_t = handlegraph::nid_t;

        nid_t min_nid = graph.min_node_id();
        nid_t max_nid = graph.max_node_id();
        const size_t range = wide_size(
            gbz_parser_detail::node_span(min_nid, max_nid),
            "GBZ node id range is too large");
        const auto node_offset = [&](nid_t node) {
            return gbz_parser_detail::node_offset(node, min_nid, range);
        };

        std::vector<uint32_t> nid_to_seg(range, UINT32_MAX);
        const auto map_segment = [&](nid_t node, uint32_t& segment) noexcept {
            if (node < min_nid || node > max_nid) return false;
            segment = nid_to_seg[static_cast<std::size_t>(
                static_cast<std::uint64_t>(node) - static_cast<std::uint64_t>(min_nid))];
            return segment != UINT32_MAX;
        };
        std::vector<std::pair<nid_t, nid_t>> seg_ranges;
        seg_ranges.reserve(segment_count);
        uint32_t seg_count = 0;
        bg.numeric_node_names.reserve(segment_count);
        bg.numeric_node_name_valid.reserve(segment_count);
        bg.node_bp_lengths.reserve(segment_count);
        bg.node_bp_length_known.reserve(segment_count);
        const bool have_sequence_lengths = !graph.sequences.empty();

        for_each_segment(graph, [&](gbwt::size_type segment_id, nid_t start, nid_t limit) {
            uint32_t id = seg_count++;
            std::string_view name = graph.segments.view(segment_id);
            uint64_t parsed = 0;
            if (parse_canonical_u64(name, parsed)) {
                bg.numeric_node_names.push_back(parsed);
                bg.numeric_node_name_valid.push_back(1);
            } else {
                bg.numeric_node_names.push_back(0);
                bg.numeric_node_name_valid.push_back(0);
                bg.string_node_names.emplace_back(
                    id, std::string(name.data(), name.size()));
            }
            std::pair<nid_t, nid_t> nodes(start, limit);
            seg_ranges.push_back(nodes);
            std::uint64_t sequence_length = 0;
            if (have_sequence_lengths) {
                for (nid_t node = start; node < limit; ++node) {
                    if (!graph.has_node(node)) continue;
                    add_wide_count(sequence_length,
                        static_cast<std::uint64_t>(
                            graph.get_length(graph.get_handle(node, false))),
                        "GBZ segment sequence is too long");
                }
            }
            bg.node_bp_lengths.push_back(sequence_length);
            bg.node_bp_length_known.push_back(have_sequence_lengths ? 1u : 0u);
            for (nid_t n = nodes.first; n < nodes.second; n++) {
                nid_to_seg[node_offset(n)] = id;
        }
        });

        const uint32_t seg_total = seg_count;
        if (seg_total > segment_count) {
            throw std::runtime_error("GBZ segment count changed while reading");
        }
        if (threads > 1) {
            set_worker_count(threads);
        }
        auto collect_haplotypes_if_requested = [&]() {
            if (!load_haplotypes) return;
            auto map_node = [&](nid_t nid, std::uint64_t& out) -> bool {
                uint32_t segment = 0;
                if (!map_segment(nid, segment)) return false;
                out = segment;
                return true;
            };
            collect_haplotype_paths(graph, bg, map_node, true);
        };

        if (threads <= 1) {
            bg.links.reserve(edge_count);
            gbwt::CachedGBWT cache = graph.get_single_cache();
            constexpr uint32_t cache_chunk_segments = 65536;

            auto emit = [&](const handlegraph::handle_t& from,
                            const handlegraph::handle_t& to) {
                nid_t from_nid = graph.get_id(from);
                nid_t to_nid   = graph.get_id(to);

                uint32_t src = 0, dst = 0;
                if (!map_segment(from_nid, src) || !map_segment(to_nid, dst)) {
                    throw std::runtime_error("GBZ edge has an unknown segment");
                }

                char o1 = graph.get_is_reverse(from) ? '-' : '+';
                char o2 = graph.get_is_reverse(to)   ? '-' : '+';

                bg.links.push_back({src, dst, o1, o2});
            };

            for (uint32_t sid = 0; sid < seg_total; ++sid) {
                // Stop the cache from growing with the input.
                if (sid != 0 && sid % cache_chunk_segments == 0) {
                    cache.clearCache();
                }
                const auto nodes = seg_ranges[sid];

                handlegraph::handle_t last = graph.get_handle(nodes.second - 1, false);
                graph.cached_follow_edges(cache, last, false, [&](const handlegraph::handle_t& next) {
                    nid_t next_id = graph.get_id(next);
                    if (next_id >= nodes.second - 1) {
                        emit(last, next);
                    }
                    return true;
                });

                handlegraph::handle_t first = graph.get_handle(nodes.first, true);
                graph.cached_follow_edges(cache, first, false, [&](const handlegraph::handle_t& next) {
                    nid_t next_id = graph.get_id(next);
                    if (next_id > nodes.first ||
                        (next_id == nodes.first && !(graph.get_is_reverse(next)))) {
                        emit(first, next);
                    }
                    return true;
                });
            }

            bg.n_nodes = seg_total;
            collect_haplotypes_if_requested();
            return;
        }

        std::atomic<bool> invalid_mapping{false};
        auto append_links_for_segment = [&](uint32_t sid,
                                            std::vector<BiLink>& out_links,
                                            gbwt::CachedGBWT& cache) {
            const auto nodes = seg_ranges[sid];

            auto emit = [&](const handlegraph::handle_t& from,
                            const handlegraph::handle_t& to) {
                nid_t from_nid = graph.get_id(from);
                nid_t to_nid   = graph.get_id(to);

                uint32_t src = 0, dst = 0;
                if (!map_segment(from_nid, src) || !map_segment(to_nid, dst)) {
                    invalid_mapping.store(true, std::memory_order_relaxed);
                    return;
                }

                char o1 = graph.get_is_reverse(from) ? '-' : '+';
                char o2 = graph.get_is_reverse(to)   ? '-' : '+';

                out_links.push_back({src, dst, o1, o2});
            };

            handlegraph::handle_t last = graph.get_handle(nodes.second - 1, false);
            graph.cached_follow_edges(cache, last, false, [&](const handlegraph::handle_t& next) {
                nid_t next_id = graph.get_id(next);
                if (next_id >= nodes.second - 1) {
                    emit(last, next);
                }
                return true;
            });

            handlegraph::handle_t first = graph.get_handle(nodes.first, true);
            graph.cached_follow_edges(cache, first, false, [&](const handlegraph::handle_t& next) {
                nid_t next_id = graph.get_id(next);
                if (next_id > nodes.first ||
                    (next_id == nodes.first && !(graph.get_is_reverse(next)))) {
                    emit(first, next);
                }
                return true;
            });
        };

        const size_t chunk_segments = 65536;
        const size_t chunk_count =
            (static_cast<size_t>(seg_total) + chunk_segments - 1) / chunk_segments;

        std::vector<std::vector<BiLink>> chunks(chunk_count);

        #pragma omp parallel for schedule(dynamic, 1) if(threads > 1 && chunk_count > 1)
        for (int64_t ci_i = 0; ci_i < static_cast<int64_t>(chunk_count); ++ci_i) {
            const size_t ci = static_cast<size_t>(ci_i);
            const uint32_t begin = static_cast<uint32_t>(ci * chunk_segments);
            const uint32_t end = static_cast<uint32_t>(
                std::min(static_cast<size_t>(seg_total), (ci + 1) * chunk_segments));
            std::vector<BiLink>& local = chunks[ci];
            local.reserve(static_cast<size_t>(end - begin) * 2);
            gbwt::CachedGBWT cache = graph.get_single_cache();
            for (uint32_t sid = begin; sid < end; ++sid) {
                append_links_for_segment(sid, local, cache);
            }
        }

        if (invalid_mapping.load(std::memory_order_relaxed)) {
            throw std::runtime_error("GBZ edge has an unknown segment");
        }
        std::vector<size_t> chunk_offsets(chunk_count + 1, 0);
        for (size_t ci = 0; ci < chunk_count; ++ci) {
            chunk_offsets[ci + 1] = checked_size_add(
                chunk_offsets[ci], chunks[ci].size(), "GBZ has too many links");
        }
        bg.links.resize(chunk_offsets[chunk_count]);

        #pragma omp parallel for schedule(static) if(threads > 1 && chunk_count > 1)
        for (int64_t ci_i = 0; ci_i < static_cast<int64_t>(chunk_count); ++ci_i) {
            const size_t ci = static_cast<size_t>(ci_i);
            std::copy(chunks[ci].begin(), chunks[ci].end(),
                      bg.links.begin() + static_cast<std::ptrdiff_t>(chunk_offsets[ci]));
        }

        bg.n_nodes = seg_total;
        collect_haplotypes_if_requested();
    }

    static void build_from_nodes(gbwtgraph::GBWTGraph& graph,
                                 BiGraph& bg,
                                 std::size_t edge_count,
                                 bool edge_count_known,
                                 int threads,
                                 bool load_haplotypes) {
        using nid_t = handlegraph::nid_t;

        nid_t min_nid = graph.min_node_id();
        nid_t max_nid = graph.max_node_id();
        const size_t range = wide_size(
            gbz_parser_detail::node_span(min_nid, max_nid),
            "GBZ node id range is too large");
        const auto node_offset = [&](nid_t node) {
            return gbz_parser_detail::node_offset(node, min_nid, range);
        };

        if (threads > 1) set_worker_count(threads);

        std::unique_ptr<uint32_t[]> nid_to_id(new uint32_t[range]());
        const auto map_node_id = [&](nid_t node, uint32_t& id) noexcept {
            if (node < min_nid || node > max_nid) return false;
            const uint32_t encoded = nid_to_id[static_cast<std::size_t>(
                static_cast<std::uint64_t>(node) - static_cast<std::uint64_t>(min_nid))];
            if (encoded == 0) return false;
            id = encoded - 1;
            return true;
        };
        std::atomic<bool> invalid_mapping{false};
        uint32_t next_id = 0;

        const bool use_real_node_select =
            graph.index != nullptr && !graph.index->empty() && !graph.real_nodes.empty();
        std::unique_ptr<sdsl::bit_vector::rank_1_type> real_rank;
        std::unique_ptr<sdsl::bit_vector::select_1_type> real_select;
        if (use_real_node_select) {
            real_rank = std::make_unique<sdsl::bit_vector::rank_1_type>(&graph.real_nodes);
            real_select = std::make_unique<sdsl::bit_vector::select_1_type>(&graph.real_nodes);
        }

        bool built_mapping_from_real_nodes = false;
        if (use_real_node_select) {
            const size_t real_node_count = (*real_rank)(graph.real_nodes.size());
            if (real_node_count <= static_cast<size_t>(UINT32_MAX)) {
                bg.numeric_node_names.resize(real_node_count);
                bg.numeric_node_name_valid.assign(real_node_count, 1);

                const gbwt::node_type first_node = graph.index->firstNode();
                #pragma omp parallel for schedule(static) if(threads > 1 && real_node_count > 4096)
                for (int64_t rank_i_i = 0;
                     rank_i_i < static_cast<int64_t>(real_node_count);
                     ++rank_i_i) {
                    const size_t rank_i = static_cast<size_t>(rank_i_i) + 1;
                    const size_t rel = (*real_select)(rank_i);
                    const gbwt::node_type node =
                        first_node + static_cast<gbwt::node_type>(2 * rel);
                    const nid_t nid = static_cast<nid_t>(gbwt::Node::id(node));
                    const uint32_t id = static_cast<uint32_t>(rank_i - 1);
                    nid_to_id[node_offset(nid)] = id + 1;
                    bg.numeric_node_names[id] = static_cast<uint64_t>(nid);
                }

                next_id = static_cast<uint32_t>(real_node_count);
                built_mapping_from_real_nodes = true;
            }
        }

        if (!built_mapping_from_real_nodes) {
            graph.for_each_handle([&](const handlegraph::handle_t& h) {
                nid_t nid = graph.get_id(h);
                size_t idx = node_offset(nid);
                if (nid_to_id[idx] == 0) {
                    nid_to_id[idx] = ++next_id;
                    bg.node_names.push_back(std::to_string(nid));
                }
                return true;
            });
        }

        auto append_edge = [&](const handlegraph::handle_t& from,
                               const handlegraph::handle_t& to,
                               std::vector<BiLink>& out_links) {
            nid_t from_nid = graph.get_id(from);
            nid_t to_nid   = graph.get_id(to);

            uint32_t src = 0, dst = 0;
            if (!map_node_id(from_nid, src) || !map_node_id(to_nid, dst)) {
                invalid_mapping.store(true, std::memory_order_relaxed);
                return;
            }

            char o1 = graph.get_is_reverse(from) ? '-' : '+';
            char o2 = graph.get_is_reverse(to)   ? '-' : '+';

            out_links.push_back({src, dst, o1, o2});
        };

        auto append_gbwt_edge = [&](gbwt::node_type from,
                                    gbwt::node_type to,
                                    std::vector<BiLink>& out_links) {
            const nid_t from_nid = static_cast<nid_t>(gbwt::Node::id(from));
            const nid_t to_nid = static_cast<nid_t>(gbwt::Node::id(to));

            uint32_t src = 0, dst = 0;
            if (!map_node_id(from_nid, src) || !map_node_id(to_nid, dst)) {
                invalid_mapping.store(true, std::memory_order_relaxed);
                return;
            }

            char o1 = gbwt::Node::is_reverse(from) ? '-' : '+';
            char o2 = gbwt::Node::is_reverse(to) ? '-' : '+';

            out_links.push_back({src, dst, o1, o2});
        };

        auto append_edges_for_gbwt_node = [&](gbwt::node_type node,
                                              std::vector<BiLink>& out_links) {
            const nid_t nid = static_cast<nid_t>(gbwt::Node::id(node));

            gbwt::CompressedRecord record = graph.index->record(node);
            const gbwt::size_type outdegree = record.outdegree();
            for (gbwt::size_type outrank = 0; outrank < outdegree; ++outrank) {
                gbwt::node_type next = record.successor(outrank);
                if (next == gbwt::ENDMARKER) continue;

                const nid_t next_nid = static_cast<nid_t>(gbwt::Node::id(next));
                if (nid <= next_nid) {
                    append_gbwt_edge(node, next, out_links);
                }
            }

            const gbwt::node_type rev_node = gbwt::Node::reverse(node);
            record = graph.index->record(rev_node);
            const gbwt::size_type indegree = record.outdegree();
            for (gbwt::size_type outrank = 0; outrank < indegree; ++outrank) {
                gbwt::node_type prev = record.successor(outrank);
                if (prev == gbwt::ENDMARKER) continue;
                prev = gbwt::Node::reverse(prev);

                const nid_t prev_nid = static_cast<nid_t>(gbwt::Node::id(prev));
                if (nid < prev_nid ||
                    (nid == prev_nid && gbwt::Node::is_reverse(prev))) {
                    append_gbwt_edge(prev, node, out_links);
                }
            }
        };

        auto append_edges_for_handle_checked = [&](const handlegraph::handle_t& handle,
                                                   std::vector<BiLink>& out_links,
                                                   gbwt::CachedGBWT& cache,
                                                   nid_t job_begin,
                                                   nid_t job_end,
                                                   std::atomic<bool>* invalid_job) {
            auto emit = [&](const handlegraph::handle_t& from,
                            const handlegraph::handle_t& to) {
                if (invalid_job != nullptr) {
                    const nid_t from_nid = graph.get_id(from);
                    const nid_t to_nid = graph.get_id(to);
                    if (from_nid < job_begin || from_nid >= job_end ||
                        to_nid < job_begin || to_nid >= job_end) {
                        invalid_job->store(true, std::memory_order_relaxed);
                    }
                }
                append_edge(from, to, out_links);
            };

            graph.cached_follow_edges(cache, handle, false, [&](const handlegraph::handle_t& next) {
                if (graph.get_id(handle) <= graph.get_id(next)) {
                    emit(handle, next);
                }
                return true;
            });

            graph.cached_follow_edges(cache, handle, true, [&](const handlegraph::handle_t& prev) {
                if (graph.get_id(handle) < graph.get_id(prev) ||
                    (graph.get_id(handle) == graph.get_id(prev) && graph.get_is_reverse(prev))) {
                    emit(prev, handle);
                }
                return true;
            });
        };

        if (threads <= 1) {
            if (edge_count_known) {
                bg.links.reserve(edge_count);
            } else {
                std::size_t heuristic_edges = graph.get_node_count() >
                        (std::numeric_limits<std::size_t>::max() / 2u)
                    ? graph.get_node_count()
                    : graph.get_node_count() * 2u;
                const std::uint64_t node_budget =
                    static_cast<std::uint64_t>(bg.n_nodes) +
                    static_cast<std::uint64_t>(bg.node_names.size());
                const std::uint64_t max_links_without_wide =
                    node_budget >= (std::numeric_limits<std::uint32_t>::max() >> 1u)
                        ? 0u
                        : (((std::numeric_limits<std::uint32_t>::max() >> 1u) -
                            node_budget) / 2u);
                if (static_cast<std::uint64_t>(heuristic_edges) > max_links_without_wide) {
                    heuristic_edges = static_cast<std::size_t>(max_links_without_wide);
                }
                bg.links.reserve(heuristic_edges);
            }
            if (use_real_node_select) {
                const gbwt::node_type first_node = graph.index->firstNode();
                const std::size_t real_node_count = (*real_rank)(graph.real_nodes.size());
                for (std::size_t rank_i = 1; rank_i <= real_node_count; ++rank_i) {
                    const std::size_t rel = (*real_select)(rank_i);
                    const gbwt::node_type node =
                        first_node + static_cast<gbwt::node_type>(2 * rel);
                    append_edges_for_gbwt_node(node, bg.links);
                }
            } else {
                graph.for_each_edge([&](const handlegraph::edge_t& edge) {
                    append_edge(edge.first, edge.second, bg.links);
                    return true;
                });
            }
        } else {
            auto append_edges_for_node_range = [&](nid_t begin,
                                                   nid_t end,
                                                   std::vector<BiLink>& out_links,
                                                   gbwt::CachedGBWT& cache,
                                                   std::atomic<bool>* invalid_job) {
                if (!use_real_node_select) {
                    for (nid_t nid = begin; nid < end; ++nid) {
                        if (!graph.has_node(nid)) continue;
                        append_edges_for_handle_checked(graph.get_handle(nid, false),
                                                        out_links, cache,
                                                        begin, end, invalid_job);
                    }
                    return;
                }

                const gbwt::node_type first_node = graph.index->firstNode();
                const gbwt::node_type sigma = graph.index->sigma();
                gbwt::node_type first = gbwt::Node::encode(begin, false);
                gbwt::node_type limit = gbwt::Node::encode(end, false);
                if (limit <= first_node || first >= sigma) return;
                first = std::max(first, first_node);
                limit = std::min(limit, sigma);

                const size_t rel_begin =
                    static_cast<size_t>((first - first_node) / 2);
                const size_t rel_limit =
                    static_cast<size_t>((limit - first_node) / 2);
                const size_t rank_begin = (*real_rank)(rel_begin);
                const size_t rank_end = (*real_rank)(rel_limit);
                for (size_t rank_i = rank_begin; rank_i < rank_end; ++rank_i) {
                    const size_t rel = (*real_select)(rank_i + 1);
                    const gbwt::node_type node =
                        first_node + static_cast<gbwt::node_type>(2 * rel);
                    if (invalid_job == nullptr) {
                        append_edges_for_gbwt_node(node, out_links);
                    } else {
                        append_edges_for_handle_checked(
                            gbwtgraph::GBWTGraph::node_to_handle(node),
                            out_links, cache, begin, end, invalid_job);
                    }
                }
            };

            const size_t chunk_nodes = 1 << 20;
            const size_t node_span = range;
            const size_t chunk_count = node_span / chunk_nodes + (node_span % chunk_nodes != 0);
            const size_t chunk_reserve = std::min(
                chunk_nodes, edge_count / chunk_count + (edge_count % chunk_count != 0));
            std::vector<std::vector<BiLink>> chunks(chunk_count);

            #pragma omp parallel for schedule(dynamic, 1) if(threads > 1 && chunk_count > 1)
            for (int64_t ci_i = 0; ci_i < static_cast<int64_t>(chunk_count); ++ci_i) {
                const size_t ci = static_cast<size_t>(ci_i);
                const size_t begin_offset = ci * chunk_nodes;
                const size_t end_offset = std::min(node_span, begin_offset + chunk_nodes);
                const nid_t begin = min_nid + static_cast<nid_t>(begin_offset);
                const nid_t end = min_nid + static_cast<nid_t>(end_offset);
                std::vector<BiLink>& local = chunks[ci];
                local.reserve(chunk_reserve);
                gbwt::CachedGBWT cache = graph.get_single_cache();
                append_edges_for_node_range(begin, end, local, cache, nullptr);
            }

            auto move_chunks_to_graph = [&](std::vector<std::vector<BiLink>>& chunks) {
                std::vector<size_t> chunk_offsets(chunks.size() + 1, 0);
                for (size_t ci = 0; ci < chunks.size(); ++ci) {
                    chunk_offsets[ci + 1] = checked_size_add(
                        chunk_offsets[ci], chunks[ci].size(), "GBZ has too many links");
                }
                bg.links.resize(chunk_offsets[chunks.size()]);

                #pragma omp parallel for schedule(static) if(threads > 1 && chunks.size() > 1)
                for (int64_t ci_i = 0; ci_i < static_cast<int64_t>(chunks.size()); ++ci_i) {
                    const size_t ci = static_cast<size_t>(ci_i);
                    std::copy(chunks[ci].begin(), chunks[ci].end(),
                              bg.links.begin() + static_cast<std::ptrdiff_t>(chunk_offsets[ci]));
                }
            };
            move_chunks_to_graph(chunks);
        }

        if (invalid_mapping.load(std::memory_order_relaxed)) {
            throw std::runtime_error("GBZ edge has an unknown node");
        }
        bg.n_nodes = next_id;
        const bool have_sequence_lengths = !graph.sequences.strings.empty();
        if (have_sequence_lengths) {
            bg.node_bp_lengths.assign(next_id, 0);
            bg.node_bp_length_known.assign(next_id, 0);
            graph.for_each_handle([&](const handlegraph::handle_t& handle) {
                uint32_t node = 0;
                if (!map_node_id(graph.get_id(handle), node) || node >= next_id) {
                    throw std::runtime_error("GBZ sequence has an unknown node");
                }
                bg.node_bp_lengths[node] = static_cast<std::uint64_t>(
                    graph.get_length(handle));
                bg.node_bp_length_known[node] = 1u;
                return true;
            });
        }
        if (load_haplotypes) {
            auto map_node = [&](nid_t nid, std::uint64_t& out) -> bool {
                uint32_t id = 0;
                if (!map_node_id(nid, id)) return false;
                out = id;
                return true;
            };
            collect_haplotype_paths(graph, bg, map_node, false);
        }
    }
};
