#pragma once

#include "io/partitioned_input.hpp"
#include "util/spqr_rust_all.hpp"
#include "util/context.hpp"
#include "util/spqr64_bubbles.hpp"

#include <memory>
#include <optional>
#include <iosfwd>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct BiGraph;

namespace GraphIO {

    using WideBubbleEndpoint = wide_bubbles::Endpoint;
    using WideBubbleRecord = wide_bubbles::Bubble;

    enum class WideBubbleOutput {
        Directed,
        Bidirected,
        OrientedDirected,
        OrientedBidirected,
        Ultrabubble,
    };

    void readGraph();
    std::optional<gfa_wide::Graph> readGraphDynamic();
    std::string decompressInputToTempFile(const std::string& path,
                                          Context::Compression compression);
    void buildGfaGraph(BiGraph& graph);
    // Builds the graph data one analysis needs. The shared index is not changed
    void materializeRawReadySpqrIndex(
        const std::shared_ptr<spqr_index::IndexedSpqrTree>& index);
    void initializeGraphState();

    void readStandard(); // "graph" text format: n m, then m lines u v
    void readGFA();      
    
    void drawGraph(const spqr_compat::Graph& G, const std::string& file);

    void writeSuperbubbles();
    void writeSuperbubbles(std::ostream& output);
    std::uint64_t writeBubbleRecords(std::ostream& output);
    std::uint64_t writeWideBubbleRecords(std::ostream& output,
                                         const gfa_wide::Graph& graph,
                                         std::vector<WideBubbleRecord> records,
                                         WideBubbleOutput kind);
    std::vector<std::pair<std::string, std::string>> compactBubbleOutputChains(
        std::vector<std::pair<std::string, std::string>> records);
    std::string contextGraphNodeName(const Context& context, spqr_compat::node node);
}
