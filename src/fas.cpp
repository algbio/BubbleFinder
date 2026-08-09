#include "fas.h"

static std::pair<int, int> cyclic_components(
    const spqr_compat::Graph& graph,
    const spqr_compat::NodeArray<int>& comp,
    int count
) {
    std::vector<uint8_t> cyclic(count, 0);
    std::vector<uint32_t> size(count, 0);
    for (spqr_compat::node v : graph.nodes) ++size[comp[v]];
    for (int i = 0; i < count; ++i) cyclic[i] = size[i] > 1;
    for (spqr_compat::edge e : graph.edges) {
        if (graph.source(e) == graph.target(e)) cyclic[comp[graph.source(e)]] = 1;
    }
    int total = 0, index = -1;
    for (int i = 0; i < count; ++i) if (cyclic[i]) { ++total; index = i; }
    return {total, index};
}

void FeedbackArcSet::run_fas(const spqr_compat::Graph &graph,
                             std::vector<spqr_compat::edge> &result)
{
    if (graph.numberOfNodes() == 0) return;
    spqr_compat::NodeArray<int> disc(graph, 0), dfsNum(graph, 0), discDfs(graph, 0), fin(graph, 0);
    spqr_compat::NodeArray<char> colour(graph, 0);
    spqr_compat::NodeArray<spqr_compat::node> parent(graph, nullptr);
    spqr_compat::EdgeArray<EdgeType> etype(graph);
    int discTimer = 0, dfsIndex = 0, timeCounter = 0;
    std::vector<spqr_compat::node> dfsNumInverse(graph.numberOfNodes(), nullptr), postorder;
    postorder.reserve(graph.numberOfNodes());
    spqr_compat::edge singleBackEdge = nullptr;
    struct Frame { spqr_compat::node u; uint32_t cursor; };
    std::vector<Frame> stack;
    stack.reserve(graph.numberOfNodes());
    auto enter = [&](spqr_compat::node u) {
        colour[u] = 1;
        disc[u]  = ++discTimer;
        discDfs[u] = ++timeCounter;
            dfsNum[u] = dfsIndex;
        dfsNumInverse[dfsIndex++] = u;
        stack.push_back({u, graph.adjCursor(u)});
    };
    const spqr_compat::node root = graph.firstNode();
    enter(root);
    while (!stack.empty()) {
        Frame& frame = stack.back();
        spqr_compat::node v;
        spqr_compat::edge e;
        uint32_t next;
        if (graph.adjNext(frame.cursor, v, e, next)) {
            frame.cursor = next;
            if (graph.source(e) != frame.u) continue;
            if (colour[v] == 0) {
                etype[e] = TREE;
                parent[v] = frame.u;
                enter(v);
            } else if (colour[v] == 1) {
                etype[e] = BACK;
            } else {
                etype[e] = disc[frame.u] < disc[v] ? FORWARD : CROSS;
            }
        } else {
            colour[frame.u] = 2;
            fin[frame.u] = ++timeCounter;
            postorder.push_back(frame.u);
            stack.pop_back();
            }
    }

    spqr_compat::NodeArray<uint64_t> backedgeTailSubtreeCount(graph, 0);
    uint64_t backEdgeCount = 0;
    spqr_compat::node y = nullptr;
    for (spqr_compat::edge e : graph.edges) {
        const spqr_compat::node u = graph.source(e);
        const spqr_compat::node v = graph.target(e);
        if (etype[e] == BACK) {
            singleBackEdge = e;
            ++backEdgeCount;
            ++backedgeTailSubtreeCount[u];
            if (y == nullptr || dfsNum[v] > dfsNum[y]) y = v;
        }
    }
    if (backEdgeCount == 0 || y == nullptr) return;
    if (backEdgeCount == 1) result.push_back(singleBackEdge);

    for (size_t i = dfsNumInverse.size(); i-- > 1;) {
        const spqr_compat::node u = dfsNumInverse[i];
        backedgeTailSubtreeCount[parent[u]] += backedgeTailSubtreeCount[u];
    }
    spqr_compat::node z = root;
    for (spqr_compat::node u : dfsNumInverse) {
        if (backedgeTailSubtreeCount[u] == backEdgeCount) z = u;
    }
    if (dfsNum[y] > dfsNum[z]) return;

    {
        spqr_compat::Graph Gp;
        spqr_compat::NodeArray<spqr_compat::node> mapToGp(graph, nullptr);
        for (spqr_compat::node v : graph.nodes) mapToGp[v] = Gp.newNode();
        for (spqr_compat::edge e : graph.edges) {
            const spqr_compat::node u = graph.source(e);
            const spqr_compat::node v = graph.target(e);
            const bool inU = dfsNum[y] <= dfsNum[u] && dfsNum[u] <= dfsNum[z];
            const bool inV = dfsNum[y] <= dfsNum[v] && dfsNum[v] <= dfsNum[z];
            if (inU && inV && etype[e] == TREE) continue;
            Gp.newEdge(mapToGp[u], mapToGp[v]);
        }
        if (!isAcyclic(Gp)) return;
    }

    spqr_compat::NodeArray<bool> loop(graph, false);
    spqr_compat::NodeArray<int> maxi(graph, 0);
    for (spqr_compat::node u : postorder) {
                graph.forEachAdj(u, [&](node v, edge e) {
            if (graph.source(e) != u || etype[e] == BACK) return;
            if (dfsNum[y] <= dfsNum[u] && dfsNum[u] < dfsNum[z] && dfsNum[u] + 1 == dfsNum[v]) return;
            maxi[u] = std::max(maxi[u], dfsNum[v] <= dfsNum[z] ? dfsNum[v] : maxi[v]);
                });
        if (z != u && discDfs[z] < discDfs[u] && fin[u] < fin[z]) {
                loop[u] = true;
            } else {
                graph.forEachAdj(u, [&](node v, edge e) {
                if (graph.source(e) == u && etype[e] != BACK)
                        loop[u] = loop[u] || (dfsNum[v] > dfsNum[z] && loop[v]);
                });
            }
        }

    spqr_compat::node v = y;
    int maxitest = -1;
    for (int i = 0; i < dfsNum[y]; ++i) maxitest = std::max(maxitest, maxi[dfsNumInverse[i]]);
    while (true) {
        if (loop[v]) break;
        maxitest = std::max(maxitest, maxi[v]);
        if (maxitest <= dfsNum[v]) {
            int        cntVnext   = 0;
            spqr_compat::edge edgeToAdd  = nullptr;
            graph.forEachAdj(v, [&](node v2, edge e) {
                if (graph.source(e) != v || dfsNum[v] + 1 != dfsNum[v2]) return;
                if (edgeToAdd != nullptr) edgeToAdd = nullptr;
                else edgeToAdd = e;
                    ++cntVnext;
            });
            if (cntVnext == 1 && edgeToAdd != nullptr) result.push_back(edgeToAdd);
        }
        if (dfsNum[v] < dfsNum[z] - 1) v = dfsNumInverse[dfsNum[v] + 1];
        else break;
    }
}


void FeedbackArcSet::find_feedback_arcs(
    std::vector<spqr_compat::edge> &result,
    const spqr_compat::NodeArray<bool> &toRemove
) {
    spqr_compat::Graph newG;
    spqr_compat::NodeArray<spqr_compat::node> orig2copy(G, nullptr);
    spqr_compat::EdgeArray<spqr_compat::edge> copy2origE(newG, nullptr);

    for (spqr_compat::node v : G.nodes) {
        if (!toRemove[v]) {
            orig2copy[v] = newG.newNode();
        }
    }

    for (spqr_compat::edge e : G.edges) {
        spqr_compat::node u  = G.source(e);
        spqr_compat::node w  = G.target(e);
        spqr_compat::node uC = orig2copy[u];
        spqr_compat::node wC = orig2copy[w];
        if (uC && wC) {
            spqr_compat::edge f = newG.newEdge(uC, wC);
            copy2origE[f] = e;
        }
    }

    std::vector<spqr_compat::edge> copyResult;
    run_fas(newG, copyResult);

    result.clear();
    result.reserve(copyResult.size());
    for (spqr_compat::edge f : copyResult) {
        result.push_back(copy2origE[f]);
    }
}


std::vector<spqr_compat::edge> FeedbackArcSet::run() {
    spqr_compat::NodeArray<int> comp(this->G);
    int sccs = strongComponents(this->G, comp);

    auto [nonTrivial, ntIdx] = cyclic_components(this->G, comp, sccs);

    if (nonTrivial >= 2) {
        return {};
    } else if (nonTrivial == 1) {
        spqr_compat::NodeArray<bool> toRemove(this->G, false);
        for (spqr_compat::node v : this->G.nodes) {
            if (comp[v] != ntIdx) toRemove[v] = true;
        }

        std::vector<spqr_compat::edge> res;
        this->find_feedback_arcs(res, toRemove);
        return res;
    } else {
        std::vector<spqr_compat::edge> res;
        for (spqr_compat::edge e : this->G.edges) res.push_back(e);
        return res;
    }
}

bool FeedbackArcSet::run_or_acyclic(std::vector<spqr_compat::edge> &out) {
    spqr_compat::NodeArray<int> comp(this->G);
    int sccs = strongComponents(this->G, comp);

    auto [nonTrivial, ntIdx] = cyclic_components(this->G, comp, sccs);

    if (nonTrivial >= 2) {
        out.clear();
        return false;
    } else if (nonTrivial == 1) {
        spqr_compat::NodeArray<bool> toRemove(this->G, false);
        for (spqr_compat::node v : this->G.nodes) {
            if (comp[v] != ntIdx) toRemove[v] = true;
        }

        out.clear();
        this->find_feedback_arcs(out, toRemove);
        return false;
    } else {
        out.clear();
        return true;
    }
}
