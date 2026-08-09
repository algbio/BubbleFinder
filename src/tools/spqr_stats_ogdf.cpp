// Small tool that builds the SPQR tree of a block with OGDF and writes stats about it.
#include "util/spqr_stats_io.hpp"

#include <ogdf/basic/Graph.h>
#include <ogdf/decomposition/StaticSPQRTree.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv)
{
    try
    {
        if (argc != 3)
        {
            std::cerr << "usage: BubbleFinder-spqr-ogdf <blocks.bin> <result.bin>\n";
            return 2;
        }
        std::ifstream in(argv[1], std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open SPQR stats block stream");
        const std::uint64_t block_count = spqr_stats_io::read_header(in);
        std::fstream out(argv[2],
                         std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        if (!out)
            throw std::runtime_error("cannot create OGDF SPQR stats result");
        spqr_stats_io::write_result_header(out, {});

        std::uint64_t result_count = 0;
        spqr_stats_io::DecompositionMeter meter;
        for (std::uint64_t block = 0; block < block_count; ++block)
        {
            const auto [node_count, edge_count] = spqr_stats_io::read_block_header(in);
            if (!spqr_stats_io::eligible(node_count, edge_count))
            {
                spqr_stats_io::skip_edges(in, edge_count);
                continue;
            }
            if (node_count > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
                edge_count > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                throw std::overflow_error("an SPQR block exceeds OGDF's int-sized graph limit");

            ogdf::Graph graph;
            std::vector<ogdf::node> nodes;
            nodes.reserve(static_cast<std::size_t>(node_count));
            for (std::uint64_t i = 0; i < node_count; ++i)
                nodes.push_back(graph.newNode());
            for (std::uint64_t i = 0; i < edge_count; ++i)
            {
                const std::uint64_t source = spqr_stats_io::read_u64(in);
                const std::uint64_t target = spqr_stats_io::read_u64(in);
                if (source >= node_count || target >= node_count || source == target)
                    throw std::runtime_error("invalid edge in SPQR stats block stream");
                graph.newEdge(nodes[static_cast<std::size_t>(source)],
                              nodes[static_cast<std::size_t>(target)]);
            }
            std::vector<ogdf::node>().swap(nodes);

            meter.begin();
            const auto started = std::chrono::steady_clock::now();
            auto tree = std::make_unique<ogdf::StaticSPQRTree>(graph);
            const auto elapsed = std::chrono::steady_clock::now() - started;
            meter.end(elapsed);

            const std::uint64_t s = tree->numberOfSNodes();
            const std::uint64_t p = tree->numberOfPNodes();
            const std::uint64_t r = tree->numberOfRNodes();
            const std::uint64_t tree_nodes = s + p + r;
            const std::uint64_t tree_edges = tree->tree().numberOfEdges();
            if (tree_nodes == 0 || tree_edges + 1u != tree_nodes)
                throw std::runtime_error("OGDF returned a non-tree SPQR decomposition");
            spqr_stats_io::write_block_result(out,
                                              {block, node_count, edge_count, s, p, r, tree_edges});
            spqr_stats_io::add(result_count, 1, "SPQR block results");
        }
        if (in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing data in SPQR stats block stream");

        out.seekp(0);
        spqr_stats_io::write_result_header(out, {meter.elapsed_ns(), meter.peak_rss_bytes(),
                                                 meter.peak_rss_delta_bytes(), result_count});
        out.close();
        if (!out)
            throw std::runtime_error("cannot finish OGDF SPQR stats result");
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "OGDF SPQR stats error: " << error.what() << '\n';
        return 1;
    }
}
