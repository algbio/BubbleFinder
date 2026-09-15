// Writes the allowed snarl pairs as groups of endpoints, so pairs are not listed one by one.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace bubblefinder::io_detail
{

    // Writes the allowed pairs as cliques of endpoints, not one line per pair.
    // Each endpoint has at most 2 forbidden partners, and output lines may overlap
    template <class Endpoint, class Emit>
    void
    emit_nontrivial_clique_cover(const std::vector<Endpoint> &endpoints,
                                 std::vector<std::pair<std::uint32_t, std::uint32_t>> forbidden,
                                 Emit &&emit)
    {
        if (endpoints.size() < 2)
            return;
        if (forbidden.empty())
        {
            emit(endpoints);
            return;
        }
        if (endpoints.size() > std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("snarl clique local index overflow");
        const auto n = static_cast<std::uint32_t>(endpoints.size());
        for (auto &edge : forbidden)
        {
            if (edge.first >= n || edge.second >= n || edge.first == edge.second)
                throw std::logic_error("invalid snarl clique exclusion");
            if (edge.second < edge.first)
                std::swap(edge.first, edge.second);
        }
        std::sort(forbidden.begin(), forbidden.end());
        forbidden.erase(std::unique(forbidden.begin(), forbidden.end()), forbidden.end());
        std::vector<std::array<std::uint32_t, 2>> neighbors(n);
        std::vector<std::uint8_t> degree(n, 0), color(n, 3);
        for (auto [a, b] : forbidden)
        {
            if (degree[a] == 2 || degree[b] == 2)
                throw std::logic_error("snarl trivial exclusion degree exceeds two");
            neighbors[a][degree[a]++] = b;
            neighbors[b][degree[b]++] = a;
        }
        std::array<std::vector<std::uint32_t>, 3> classes;
        std::vector<std::uint32_t> position(n);
        for (std::uint32_t v = 0; v < n; ++v)
        {
            std::uint8_t used = 0;
            for (std::uint8_t i = 0; i < degree[v]; ++i)
                if (color[neighbors[v][i]] < 3)
                    used |= 1u << color[neighbors[v][i]];
            std::uint8_t c = 0;
            while (used & (1u << c))
                ++c;
            if (c >= 3)
                throw std::logic_error("invalid snarl exclusion coloring");
            color[v] = c;
            position[v] = static_cast<std::uint32_t>(classes[c].size());
            classes[c].push_back(v);
        }
        for (const auto &group : classes)
            if (group.size() > 1)
            {
                std::vector<Endpoint> factor;
                factor.reserve(group.size());
                for (auto v : group)
                    factor.push_back(endpoints[v]);
                emit(std::move(factor));
            }
        // Endpoints are split into 3 colors with no forbidden pair inside one color.
        // Between two colors, cover the allowed ranges with blocks whose size is a power of two
        for (std::uint8_t a = 0; a < 3; ++a)
            for (std::uint8_t b = a + 1; b < 3; ++b)
            {
                if (classes[a].empty() || classes[b].empty())
                    continue;
                std::size_t base = 1;
                while (base < classes[b].size())
                    base *= 2;
                std::vector<std::vector<std::uint32_t>> groups(2 * base);
                auto add_range = [&](std::size_t lo, std::size_t hi, std::uint32_t v)
                {
                    for (lo += base, hi += base; lo < hi; lo /= 2, hi /= 2)
                    {
                        if (lo & 1u)
                            groups[lo++].push_back(v);
                        if (hi & 1u)
                            groups[--hi].push_back(v);
                    }
                };
                for (auto v : classes[a])
                {
                    std::array<std::uint32_t, 2> excluded{};
                    std::size_t count = 0;
                    for (std::uint8_t i = 0; i < degree[v]; ++i)
                    {
                        const auto neighbor = neighbors[v][i];
                        if (color[neighbor] == b)
                            excluded[count++] = position[neighbor];
                    }
                    if (count == 2 && excluded[1] < excluded[0])
                        std::swap(excluded[0], excluded[1]);
                    std::size_t begin = 0;
                    for (std::size_t i = 0; i < count; ++i)
                    {
                        add_range(begin, excluded[i], v);
                        begin = static_cast<std::size_t>(excluded[i]) + 1;
                    }
                    add_range(begin, classes[b].size(), v);
                }
                for (std::size_t first = 1, width = base; width; first *= 2, width /= 2)
                {
                    for (std::size_t node = first; node < 2 * first; ++node)
                    {
                        if (groups[node].empty())
                            continue;
                        const std::size_t begin = (node - first) * width;
                        const std::size_t end = std::min(begin + width, classes[b].size());
                        if (begin >= end)
                            throw std::logic_error("empty snarl cover rectangle");
                        std::vector<Endpoint> factor;
                        factor.reserve(groups[node].size() + end - begin);
                        for (auto v : groups[node])
                            factor.push_back(endpoints[v]);
                        for (auto i = begin; i < end; ++i)
                            factor.push_back(endpoints[classes[b][i]]);
                        emit(std::move(factor));
                    }
                }
            }
    }

    // The same endpoint may appear several times. Skip a pair only if every copy is trivial
    template <class Side, class Emit>
    void emit_signed_snarl_clique(const Side *sides, std::size_t count, bool include_trivial,
                                  Emit &&emit)
    {
        constexpr auto invalid = std::numeric_limits<std::uint32_t>::max();
        struct Item
        {
            std::uint64_t key;
            std::uint32_t local, neighbor;
        };
        std::vector<Item> items;
        items.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto &s = sides[i];
            if (s.sign > 1 || s.local_node == invalid ||
                s.raw_node > (std::numeric_limits<std::uint64_t>::max() >> 1))
                throw std::logic_error("invalid signed snarl clique side");
            items.push_back({(s.raw_node << 1) | s.sign, s.local_node, s.unique_neighbor});
        }
        std::sort(items.begin(), items.end(),
                  [](const auto &a, const auto &b) {
                      return std::tie(a.key, a.local, a.neighbor) <
                             std::tie(b.key, b.local, b.neighbor);
                  });
        std::vector<std::uint64_t> keys;
        std::vector<std::uint32_t> local, neighbor;
        std::vector<std::pair<std::uint64_t, std::uint32_t>> lookup;
        for (const auto &item : items)
        {
            if (keys.empty() || keys.back() != item.key)
            {
                if (keys.size() == invalid)
                    throw std::overflow_error("signed snarl clique size");
                keys.push_back(item.key);
                local.push_back(item.local);
                neighbor.push_back(item.neighbor);
            }
            else if (local.back() != item.local)
            {
                local.back() = invalid;
                neighbor.back() = invalid;
            }
            else if (neighbor.back() != item.neighbor)
            {
                throw std::logic_error("inconsistent signed snarl neighbor");
            }
            lookup.emplace_back((std::uint64_t{item.local} << 1) | (item.key & 1u),
                                static_cast<std::uint32_t>(keys.size() - 1));
        }
        if (keys.size() < 2)
            return;
        if (include_trivial)
        {
            emit(std::move(keys));
            return;
        }
        std::sort(lookup.begin(), lookup.end());
        lookup.erase(std::unique(lookup.begin(), lookup.end()), lookup.end());
        for (std::size_t i = 1; i < lookup.size(); ++i)
            if (lookup[i - 1].first == lookup[i].first)
                throw std::logic_error("inconsistent signed snarl raw projection");
        std::vector<std::pair<std::uint32_t, std::uint32_t>> excluded;
        for (std::uint32_t i = 0; i < keys.size(); ++i)
        {
            if (local[i] == invalid || neighbor[i] == invalid)
                continue;
            for (std::uint64_t sign = 0; sign < 2; ++sign)
            {
                const auto key = (std::uint64_t{neighbor[i]} << 1) | sign;
                const auto found = std::lower_bound(lookup.begin(), lookup.end(),
                                                    std::make_pair(key, std::uint32_t{0}));
                if (found == lookup.end() || found->first != key)
                    continue;
                const auto j = found->second;
                if (i < j && local[j] == neighbor[i] && neighbor[j] == local[i])
                    excluded.emplace_back(i, j);
            }
        }
        emit_nontrivial_clique_cover(keys, std::move(excluded), std::forward<Emit>(emit));
    }

}
