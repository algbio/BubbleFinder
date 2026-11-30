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

class GBZParser {
public:
    using ParsedGraph = std::variant<BiGraph, gfa_wide::Graph>;

    static gbwtgraph::GBZ load_topology_file(const std::string& path, int threads = 1) {
        gbwtgraph::GBZ gbz;
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open GBZ file: " + path);
        load_gbz_topology_only(gbz, in, threads);
        return gbz;
    }

    static gfa_wide::Graph parse_owned_wide_file(const std::string& path, int threads) {
        auto gbz = load_topology_file(path, threads);
        return std::get<gfa_wide::Graph>(parse_loaded_gbz(gbz, threads, true));
    }

    static ParsedGraph parse_dynamic_file(const std::string& path, int threads = 1) {
        auto gbz = load_topology_file(path, threads);
        return parse_loaded_gbz(gbz, threads);
    }

private:
    static ParsedGraph parse_loaded_gbz(gbwtgraph::GBZ& gbz, int threads,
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
        const std::size_t edge_count = has_segment_names
            ? count_segment_boundary_edges(graph)
            : count_node_edges_from_gbwt(graph);
        const auto edges = static_cast<std::uint64_t>(edge_count);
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
            if (has_segment_names) {
                return build_wide_from_segments(
                    graph, map_entries, threads);
            }
            return build_wide_from_nodes(
                graph, edge_count, threads);
        }
        BiGraph bg;

        if (has_segment_names) {
            build_from_segments(graph, bg, map_entries, edge_count, threads);
        } else {
            build_from_nodes(graph, bg, edge_count, threads);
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
                    throw sdsl::simple_sds::InvalidData(
                        "GBZ topology load: failed to seek over data");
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

    static void load_zstd_even_string_array_index(
        std::istream& in, gbwt::StringArray& sequence_lengths) {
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

        const size_t doubled_string_size = 2 * string_size;
        sequence_lengths.index = sdsl::int_vector<>(
            sequence_count + 1, 0, sdsl::bits::length(doubled_string_size));
        sequence_lengths.strings.clear();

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
                                             int threads) {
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
                    if (use_zstd) {
                        load_zstd_even_string_array_index(in, graph.sequences);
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
                if (use_zstd) {
                    load_zstd_even_string_array_index(in, graph.sequences);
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

    static void load_gbwt_topology_only(gbwt::GBWT& index, std::istream& in) {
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

        // Edge queries do not need the path positions or names.
        skip_simple_sds_option_seekable(in);
        index.da_samples = gbwt::DASamples();
        skip_simple_sds_option_seekable(in);
        index.clearMetadata();
    }

    static void load_gbz_topology_only(gbwtgraph::GBZ& gbz, std::istream& in, int threads) {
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
                                                     int threads) {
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
        return result;
    }

    static gfa_wide::Graph build_wide_from_nodes(gbwtgraph::GBWTGraph& graph,
                                                  std::size_t edge_count,
                                                  int threads) {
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
        return result;
    }

    static void build_from_segments(gbwtgraph::GBWTGraph& graph,
                                    BiGraph& bg,
                                    std::size_t segment_count,
                                    std::size_t edge_count,
                                    int threads) {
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
                                 int threads) {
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
            bg.links.reserve(edge_count);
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
    }
};
