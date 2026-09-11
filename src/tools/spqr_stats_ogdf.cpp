// Small tool that builds the SPQR tree of a block with OGDF and writes stats about it.
#include "util/spqr_stats_io.hpp"
#include "stats/commands.hpp"

#include <ogdf/basic/Graph.h>
#include <ogdf/decomposition/StaticSPQRTree.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace
{

    // Kept apart from the solve code. Input is read and checked before the timed build
    int prepare_only(const char *input_path, const char *result_path)
    {
        bubblefinder::stats::BlockReader input(input_path);
        const auto blocks = input.header();
        std::uint64_t prepared = 0, skipped = 0, conversion_ns = 0;
        for (std::uint64_t block = 0; block < blocks; ++block)
        {
            const auto [n, e] = input.block_header();
            if (!spqr_stats_io::eligible(n, e))
            {
                input.validate_edges(n, e);
                ++skipped;
                continue;
            }
            if (n > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
                e > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                throw std::overflow_error("an SPQR block exceeds OGDF's int-sized graph limit");
            std::vector<std::uint64_t> sources, targets;
            input.arrays(n, e, sources, targets);
            const auto started = std::chrono::steady_clock::now();
            ogdf::Graph graph;
            std::vector<ogdf::node> nodes;
            nodes.reserve(static_cast<std::size_t>(n));
            for (std::uint64_t i = 0; i < n; ++i)
                nodes.push_back(graph.newNode());
            for (std::uint64_t i = 0; i < e; ++i)
                graph.newEdge(nodes[sources[i]], nodes[targets[i]]);
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
            if (elapsed < 0)
                throw std::runtime_error("preparation clock moved backwards");
            if (static_cast<std::uint64_t>(graph.numberOfNodes()) != n ||
                static_cast<std::uint64_t>(graph.numberOfEdges()) != e)
                throw std::runtime_error("OGDF preparation graph counts differ from input");
            spqr_stats_io::add(conversion_ns, static_cast<std::uint64_t>(elapsed),
                               "OGDF preparation nanoseconds");
            ++prepared;
        }
        input.finish();
        // The CLI keeps this temp path and publishes the JSON only after checking it
        std::ofstream out(result_path, std::ios::trunc);
        out << "BFSPQRP 1 ogdf " << blocks << ' ' << prepared << ' ' << skipped << " 0 0 "
            << conversion_ns << " 0\n";
        out.close();
        if (!out)
            throw std::runtime_error("cannot finish OGDF preparation receipt");
        return 0;
    }

    bfcore::spqr::NodeKind node_kind(ogdf::SPQRTree::NodeType type)
    {
        switch (type)
        {
        case ogdf::SPQRTree::NodeType::SNode:
            return bfcore::spqr::NodeKind::S;
        case ogdf::SPQRTree::NodeType::PNode:
            return bfcore::spqr::NodeKind::P;
        case ogdf::SPQRTree::NodeType::RNode:
            return bfcore::spqr::NodeKind::R;
        }
        throw std::runtime_error("semantic_divergence: OGDF returned an unknown SPQR node type");
    }

    bfcore::spqr::Block structural_block(std::uint64_t block_id, const ogdf::Graph &graph,
                                         const ogdf::StaticSPQRTree &tree)
    {
        bfcore::spqr::Block result;
        result.block_id = std::to_string(block_id);
        for (ogdf::edge edge : graph.edges)
        {
            result.original_edges.push_back({static_cast<std::uint64_t>(edge->index()),
                                             std::to_string(edge->source()->index()),
                                             std::to_string(edge->target()->index())});
        }

        std::vector<ogdf::node> tree_nodes;
        std::unordered_map<ogdf::node, std::uint64_t> tree_ids;
        for (ogdf::node node : tree.tree().nodes)
        {
            tree_ids.emplace(node, tree_nodes.size());
            tree_nodes.push_back(node);
        }
        std::unordered_map<ogdf::edge, std::pair<std::uint64_t, std::uint64_t>> locations;
        result.tree_nodes.reserve(tree_nodes.size());
        for (std::size_t index = 0; index < tree_nodes.size(); ++index)
        {
            const auto tree_node = tree_nodes[index];
            const auto &skeleton = tree.skeleton(tree_node);
            const auto &skeleton_graph = skeleton.getGraph();
            bfcore::spqr::TreeNode item;
            item.backend_id = index;
            item.kind = node_kind(tree.typeOf(tree_node));
            for (ogdf::node node : skeleton_graph.nodes)
            {
                const ogdf::node original = skeleton.original(node);
                if (original == nullptr)
                    throw std::runtime_error(
                        "semantic_divergence: OGDF skeleton vertex has no original");
                item.original_vertices.push_back(std::to_string(original->index()));
            }
            for (ogdf::edge edge : skeleton_graph.edges)
            {
                const ogdf::node first = skeleton.original(edge->source());
                const ogdf::node second = skeleton.original(edge->target());
                if (first == nullptr || second == nullptr)
                    throw std::runtime_error(
                        "semantic_divergence: OGDF skeleton pole has no original");
                bfcore::spqr::SkeletonEdge skeleton_edge;
                skeleton_edge.first = std::to_string(first->index());
                skeleton_edge.second = std::to_string(second->index());
                if (skeleton.isVirtual(edge))
                {
                    locations.emplace(edge, std::make_pair(static_cast<std::uint64_t>(index),
                                                           static_cast<std::uint64_t>(
                                                               item.skeleton_edges.size())));
                }
                else
                {
                    const ogdf::edge original = skeleton.realEdge(edge);
                    if (original == nullptr)
                        throw std::runtime_error(
                            "semantic_divergence: OGDF real skeleton edge has no original");
                    skeleton_edge.original_edge_id = static_cast<std::uint64_t>(original->index());
                }
                item.skeleton_edges.push_back(std::move(skeleton_edge));
            }
            result.tree_nodes.push_back(std::move(item));
        }

        for (std::size_t index = 0; index < tree_nodes.size(); ++index)
        {
            const auto &skeleton = tree.skeleton(tree_nodes[index]);
            const auto &skeleton_graph = skeleton.getGraph();
            std::size_t edge_index = 0;
            for (ogdf::edge edge : skeleton_graph.edges)
            {
                if (skeleton.isVirtual(edge))
                {
                    const ogdf::edge twin = skeleton.twinEdge(edge);
                    const auto found = locations.find(twin);
                    if (twin == nullptr || found == locations.end())
                        throw std::runtime_error(
                            "semantic_divergence: OGDF virtual edge has no exact twin");
                    auto &target = result.tree_nodes[index].skeleton_edges[edge_index];
                    target.twin_node_id = found->second.first;
                    target.twin_edge_index = found->second.second;
                }
                ++edge_index;
            }
        }
        return result;
    }

}

int main(int argc, char **argv)
{
    try
    {
        if (argc == 4 && std::string(argv[1]) == "--prepare-only")
            return prepare_only(argv[2], argv[3]);
        const bool measure_conversion = argc == 4 && std::string(argv[3]) == "--measure-conversion";
        if (argc != 3 && !measure_conversion)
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
        spqr_stats_io::write_result_header(out, {0, 0, 0, 0, 0, measure_conversion});

        std::uint64_t result_count = 0;
        std::uint64_t conversion_ns = 0;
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

            std::vector<std::uint64_t> sources, targets;
            if (measure_conversion)
            {
                sources.resize(static_cast<std::size_t>(edge_count));
                targets.resize(static_cast<std::size_t>(edge_count));
                for (std::size_t i = 0; i < sources.size(); ++i)
                {
                    sources[i] = spqr_stats_io::read_u64(in);
                    targets[i] = spqr_stats_io::read_u64(in);
                    if (sources[i] >= node_count || targets[i] >= node_count ||
                        sources[i] == targets[i])
                        throw std::runtime_error("invalid edge in SPQR stats block stream");
                }
            }
            const auto graph_started = measure_conversion ? std::chrono::steady_clock::now()
                                                          : std::chrono::steady_clock::time_point{};
            ogdf::Graph graph;
            std::vector<ogdf::node> nodes;
            nodes.reserve(static_cast<std::size_t>(node_count));
            for (std::uint64_t i = 0; i < node_count; ++i)
                nodes.push_back(graph.newNode());
            for (std::uint64_t i = 0; i < edge_count; ++i)
            {
                const std::uint64_t source =
                    measure_conversion ? sources[i] : spqr_stats_io::read_u64(in);
                const std::uint64_t target =
                    measure_conversion ? targets[i] : spqr_stats_io::read_u64(in);
                if (!measure_conversion &&
                    (source >= node_count || target >= node_count || source == target))
                    throw std::runtime_error("invalid edge in SPQR stats block stream");
                graph.newEdge(nodes[static_cast<std::size_t>(source)],
                              nodes[static_cast<std::size_t>(target)]);
            }
            if (measure_conversion)
            {
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - graph_started)
                                    .count();
                if (ns < 0)
                    throw std::runtime_error("OGDF conversion clock moved backwards");
                spqr_stats_io::add(conversion_ns, static_cast<std::uint64_t>(ns),
                                   "OGDF conversion time");
            }
            std::vector<std::uint64_t>().swap(sources);
            std::vector<std::uint64_t>().swap(targets);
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
            try
            {
                spqr_stats_io::write_structural_block(out, structural_block(block, graph, *tree));
            }
            catch (const std::exception &error)
            {
                spqr_stats_io::write_semantic_divergence(out, error.what());
            }
            spqr_stats_io::add(result_count, 1, "SPQR block results");
        }
        if (in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing data in SPQR stats block stream");

        out.seekp(0);
        spqr_stats_io::write_result_header(out, {meter.elapsed_ns(), meter.peak_rss_bytes(),
                                                 meter.peak_rss_delta_bytes(), result_count,
                                                 conversion_ns, measure_conversion});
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
