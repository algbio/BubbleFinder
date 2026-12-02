// Experimental shortcut for a small simple cycle. It uses the same rules as solveS, the S node case
__attribute__((noinline)) bool trySolveCompressedSmallCycle(BlockData &blk, const CcData &cc)
{
    const auto n = blockNodeCount(blk);
    if (n < 3u || n >= 64u || blockEdgeCount(blk) != n)
        return false;
    spqr_compat::edge edges[64];
    unsigned degree[64];
    std::fill_n(degree, n, 0u);
    unsigned incident[64][2];
    unsigned eu[64], ev[64];
    unsigned count = 0;
    bool valid = true;
    forEachBlockEdge(blk,
                     [&](spqr_compat::edge e)
                     {
                         const auto u = blockEdgeSource(blk, e).idx;
                         const auto v = blockEdgeTarget(blk, e).idx;
                         if (count >= n || u >= n || v >= n || u == v || degree[u] >= 2 ||
                             degree[v] >= 2)
                         {
                             valid = false;
                             return;
                         }
                         edges[count] = e;
                         eu[count] = u;
                         ev[count] = v;
                         incident[u][degree[u]++] = count;
                         incident[v][degree[v]++] = count;
                         ++count;
                     });
    if (!valid || count != n)
        return false;
    for (unsigned u = 0; u < n; ++u)
        if (degree[u] != 2)
            return false;
    const auto other = [&](unsigned e, unsigned u) { return eu[e] == u ? ev[e] : eu[e]; };
    unsigned vertices[64], ordered[64];
    std::uint64_t visited = 0;
    unsigned u = 0, previous = n;
    for (unsigned i = 0; i < n; ++i)
    {
        if (visited & (std::uint64_t{1} << u))
            return false;
        visited |= std::uint64_t{1} << u;
        vertices[i] = u;
        const auto e = incident[u][0] == previous ? incident[u][1] : incident[u][0];
        ordered[i] = e;
        u = other(e, u);
        previous = e;
    }
    if (u != 0)
        return false;
    spqr_compat::node local[64], original[64];
    for (unsigned i = 0; i < n; ++i)
    {
        local[i] = blockNodeToCc(blk, spqr_compat::node{i});
        if (!local[i])
            return false;
        original[i] = ccNodeToOrig(cc, local[i]);
        if (!original[i])
            return false;
    }
    // Handles mixed self loops the same way as solveS
    std::vector<CutSides> cuts;
    cuts.reserve(n);
    for (unsigned i = 0; i < n; ++i)
    {
        const auto u = vertices[i];
        const auto t0 =
            getBlockNodeEdgeType(blk, spqr_compat::node{u}, edges[ordered[i == 0 ? n - 1 : i - 1]]);
        const auto t1 = getBlockNodeEdgeType(blk, spqr_compat::node{u}, edges[ordered[i]]);
        if ((!ccIsCutNode(cc, local[u]) || ccBadCutCount(cc, local[u]) == 1) &&
            t0 != EdgePartType::NONE && t1 != EdgePartType::NONE && t0 != t1)
            cuts.push_back(
                CutSides{SnarlEndpoint{original[u], t0}, SnarlEndpoint{original[u], t1}});
    }
    if (cuts.size() > 1)
    {
        for (std::size_t i = 0; i < cuts.size(); ++i)
        {
            const auto &left = cuts[i].next_side;
            const auto &right = cuts[(i + 1) % cuts.size()].prev_side;
            addSnarlTaggedPairNodes("S", left.node, left.sign, right.node, right.sign);
        }
        emitMixedSelfLoopComposedS(cuts, true,
                                   [&](const SnarlEndpoint &a, const SnarlEndpoint &b) {
                                       addSnarlTaggedPairNodes("S", a.node, a.sign, b.node, b.sign);
                                   });
    }
    const auto badOutside = [&](unsigned u)
    {
        return ccIsCutNode(cc, local[u]) &&
               (ccBadCutCount(cc, local[u]) >= 2 ||
                (ccBadCutCount(cc, local[u]) == 1 && ccLastBad(cc, local[u]) != blk.bNode));
    };
    for (unsigned i = 0; i < n; ++i)
    {
        const auto u = eu[i], v = ev[i];
        if (isTrashOriginalNode(original[u]) || isTrashOriginalNode(original[v]) ||
            ccIsTip(cc, local[u]) || ccIsTip(cc, local[v]) || badOutside(u) || badOutside(v))
            continue;
        // On a simple cycle, the E case (a pair joined by one edge) needs one plus and one minus edge at each pole
        if (blockDegPlus(blk, spqr_compat::node{u}) != 1 ||
            blockDegMinus(blk, spqr_compat::node{u}) != 1 ||
            blockDegPlus(blk, spqr_compat::node{v}) != 1 ||
            blockDegMinus(blk, spqr_compat::node{v}) != 1)
            continue;
        const auto signs = blockEdgePartTypes(blk, edges[i]);
        addSnarlTaggedPairNodes("E", original[u], signs.first, original[v], signs.second);
    }
    return true;
}
