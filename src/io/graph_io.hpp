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

    std::pair<std::string, std::string> canonicalBidirectedBubblePair(
        std::string first, std::string second);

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
    BiGraph materializeWideGraphAsLegacy(gfa_wide::Graph&& graph,
                                         int threads);
    std::string decompressInputToTempFile(const std::string& path,
                                          Context::Compression compression);
    void buildGfaGraph(BiGraph& graph);
    // Takes the whole SPQR index and keeps it for one run. No shared Context is needed
    void consumeRawReadySpqrIndex(std::unique_ptr<spqr_index::IndexedSpqrTree> index);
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
