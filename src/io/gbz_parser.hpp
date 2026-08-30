// Reads nodes, lengths and links from a GBZ graph.
// Keeps the edge directions and uses larger ids when the graph needs them.
#pragma once

#include "gfa_parser.hpp"
#include "partitioned_input.hpp"

#include <gbwtgraph/gbz.h>
#include <gbwtgraph/gbwtgraph.h>
#include <gbwtgraph/utils.h>
#include <sdsl/simple_sds.hpp>

#include <algorithm>
#include <fstream>
#include <atomic>
#include <cstddef>
#include <cstring>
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

    static size_t checked_size_mul(size_t left, size_t right, const char* what) {
        if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
            throw sdsl::simple_sds::InvalidData(what);
        }
        return left * right;
    }

class GBZParser {
public:
    static gbwtgraph::GBZ load_topology_file(const std::string& path,
                                             int threads = 1,
                                             bool load_haplotypes = false) {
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
        gbwtgraph::GBZ gbz = load_topology_file(path, threads, load_haplotypes);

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

        if (graph.has_segment_names()) {
            build_from_segments(graph, bg, threads, load_haplotypes);
        } else {
            build_from_nodes(graph, bg, threads, load_haplotypes);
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
            const size_t length = next - current;
            sequence_lengths.index[output] =
                sequence_lengths.index[output - 1] + length;
            ++output;
            sequence_lengths.index[output] =
                sequence_lengths.index[output - 1] + length;
            ++output;
        }
        if (output != sequence_count + 1 ||
            sequence_lengths.index[sequence_count] != doubled_string_size) {
            throw sdsl::simple_sds::InvalidData(
                "GBZ topology load: invalid sequence length index");
        }

        skip_simple_sds_vector<char>(in);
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

        if (!simple_sds) {
            if (start == std::streampos(-1)) {
                throw sdsl::simple_sds::InvalidData(
                    "GBZ topology load: non-simple-sds GBWT cannot be rewound");
            }
            in.clear();
            in.seekg(start);
            index.load(in);
            index.da_samples = gbwt::DASamples();
            index.clearMetadata();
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
        load_gbwt_topology_only(gbz.index, in);
        load_gbz_graph_topology_only(gbz.graph, gbz.index, in, threads);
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

    template <typename MapNodeFn>
    static void collect_haplotype_paths(gbwtgraph::GBWTGraph& graph,
                                        Result& result,
                                        MapNodeFn&& map_node,
                                        bool collapse_consecutive) {
        auto encode_optional_path_number = [](size_t value) -> uint64_t {
            if (value == gbwtgraph::GBWTGraph::NO_PHASE ||
                value == handlegraph::PathMetadata::NO_HAPLOTYPE ||
                value == handlegraph::PathMetadata::NO_PHASE_BLOCK) {
                return std::numeric_limits<uint64_t>::max();
            }
            return static_cast<uint64_t>(value);
        };
        graph.for_each_path_of_sense(
            handlegraph::PathSense::HAPLOTYPE,
            [&](const handlegraph::path_handle_t& path) {
                BiHaplotypePath rec;
                rec.name = graph.get_path_name(path);
                rec.sample = graph.get_sample_name(path);
                rec.locus = graph.get_locus_name(path);
                rec.haplotype =
                    encode_optional_path_number(graph.get_haplotype(path));
                rec.phase_block =
                    encode_optional_path_number(graph.get_phase_block(path));
                rec.sense = 2u;
                rec.step_begin = static_cast<uint64_t>(bg.haplotype_steps.size());

                std::uint64_t last_node = std::numeric_limits<std::uint64_t>::max();
                uint8_t last_orientation = 2u;
                handlegraph::nid_t last_raw_node = 0;
                bool have_last_raw_node = false;
                graph.for_each_step_in_path(
                    path,
                    [&](const handlegraph::step_handle_t& step) {
                        const handlegraph::handle_t handle =
                            graph.get_handle_of_step(step);
                        uint32_t node = UINT32_MAX;
                        if (!map_node(graph.get_id(handle), node)) return true;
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
                        return true;
                    });
            });
        };

                rec.step_end = static_cast<uint64_t>(bg.haplotype_steps.size());
                if (rec.step_end > rec.step_begin) {
                    bg.haplotype_paths.push_back(std::move(rec));
                }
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
        if (load_haplotypes) {
            #pragma omp parallel for schedule(static) if(threads > 1 && range > 4096)
            for (int64_t i = 0; i < static_cast<int64_t>(range); ++i) {
                nid_to_id[static_cast<size_t>(i)] = UINT32_MAX;
            }
        }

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
            });
        }
    }
};
