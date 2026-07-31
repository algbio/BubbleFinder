// Finds snarls, superbubbles and ultrabubbles in very big blocks whose ids need 64 bits. Same search as
// spqr_bubbles.hpp, kept apart so that normal blocks keep their smaller 32 bit ids.
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "spqr_tree.h"

// Small C++ wrapper that reads the block cut tree arrays from the Rust code, with 64 bit ids
namespace spqr_index
{

    inline std::size_t wide_bc_size(std::uint64_t value, const char *what)
    {
        if (value > std::numeric_limits<std::size_t>::max())
        {
            throw std::overflow_error(what);
        }
        return static_cast<std::size_t>(value);
    }

    struct WideArray
    {
        const std::uint64_t *values = nullptr;
        const std::uint32_t *low = nullptr;
        const std::uint8_t *high = nullptr;
        std::uint64_t length = 0;
        std::uint64_t identity_prefix = 0;

        std::size_t size() const { return wide_bc_size(length, "too many BC-tree values"); }
        bool empty() const noexcept { return length == 0; }
        std::uint64_t operator[](std::size_t index) const noexcept
        {
            if (static_cast<std::uint64_t>(index) < identity_prefix)
                return index;
            index -= static_cast<std::size_t>(identity_prefix);
            if (low == nullptr)
                return values[index];
            return static_cast<std::uint64_t>(low[index]) |
                   (static_cast<std::uint64_t>(high[index]) << 32);
        }
    };

    struct WideBlocks
    {
        using Tree = std::unique_ptr<SpqrWideBCTreeFFI, decltype(&spqr_wide_bc_tree_free_u64)>;

        WideBlocks() : tree(nullptr, spqr_wide_bc_tree_free_u64) {}
        WideBlocks(WideBlocks &&) = default;
        WideBlocks &operator=(WideBlocks &&) = default;
        WideBlocks(const WideBlocks &) = delete;
        WideBlocks &operator=(const WideBlocks &) = delete;

        Tree tree;
        std::uint64_t component_count = 0;
        std::vector<std::uint64_t> node_offsets;
        WideArray nodes;
        bool derived_nodes = false;
        std::vector<std::uint64_t> edge_offsets;
        WideArray edges;
        WideArray cut_vertices;
    };

    inline WideBlocks build_wide_blocks(std::uint64_t node_count, const std::uint32_t *source_low,
                                        const std::uint8_t *source_high,
                                        const std::uint32_t *target_low,
                                        const std::uint8_t *target_high, std::uint64_t edge_count,
                                        bool compact = false)
    {
        SpqrWideBCTreeFFI *raw =
            compact ? spqr_wide_bc_tree_from_packed_arrays_compact_u40(
                          node_count, source_low, source_high, target_low, target_high, edge_count)
                    : spqr_wide_bc_tree_from_packed_arrays_u40(node_count, source_low, source_high,
                                                               target_low, target_high, edge_count);
        if (raw == nullptr)
        {
            throw std::runtime_error("wide BC-tree construction failed");
        }

        std::uint64_t block_count = 0;
        std::uint64_t block_nodes = 0;
        std::uint64_t block_edges = 0;
        std::uint64_t cut_count = 0;
        WideBlocks result;
        result.tree.reset(raw);
        spqr_wide_bc_tree_get_sizes_u64(raw, &result.component_count, &block_count, &block_nodes,
                                        &block_edges, &cut_count);

        if (block_count == std::numeric_limits<std::uint64_t>::max())
        {
            throw std::overflow_error("too many BC-tree blocks");
        }
        result.node_offsets.resize(wide_bc_size(block_count + 1, "too many BC-tree blocks"));
        result.edge_offsets.resize(wide_bc_size(block_count + 1, "too many BC-tree blocks"));
        if (!spqr_wide_bc_tree_bulk_export_u64(raw, result.node_offsets.data(), nullptr,
                                               result.edge_offsets.data(), nullptr, nullptr))
        {
            throw std::runtime_error("cannot export wide BC-tree offsets");
        }
        result.derived_nodes = compact;
        if (!compact)
        {
            const std::uint64_t node_identity_prefix =
                spqr_wide_bc_tree_identity_node_prefix_u64(raw);
            if (node_identity_prefix > block_nodes)
            {
                throw std::runtime_error("invalid implicit BC-tree node range");
            }
            const std::uint32_t *node_low = nullptr;
            const std::uint8_t *node_high = nullptr;
            std::uint64_t stored_nodes = 0;
            if (spqr_wide_bc_tree_nodes_u40(raw, &node_low, &node_high, &stored_nodes))
            {
                if (stored_nodes != block_nodes - node_identity_prefix)
                {
                    throw std::runtime_error("invalid packed BC-tree node range");
                }
                result.nodes = {nullptr, node_low, node_high, block_nodes, node_identity_prefix};
            }
            else
            {
                const std::uint64_t *node_values = spqr_wide_bc_tree_nodes_u64(raw, &stored_nodes);
                if (stored_nodes != block_nodes - node_identity_prefix)
                {
                    throw std::runtime_error("invalid BC-tree node range");
                }
                result.nodes = {node_values, nullptr, nullptr, block_nodes, node_identity_prefix};
            }
        }
        const std::uint64_t edge_identity_prefix = spqr_wide_bc_tree_identity_edge_prefix_u64(raw);
        if (edge_identity_prefix > block_edges)
        {
            throw std::runtime_error("invalid implicit BC-tree edge range");
        }
        const std::uint32_t *edge_low = nullptr;
        const std::uint8_t *edge_high = nullptr;
        std::uint64_t stored_edges = 0;
        if (spqr_wide_bc_tree_edges_u40(raw, &edge_low, &edge_high, &stored_edges))
        {
            if (stored_edges != block_edges - edge_identity_prefix)
            {
                throw std::runtime_error("invalid packed BC-tree edge range");
            }
            result.edges = {nullptr, edge_low, edge_high, block_edges, edge_identity_prefix};
        }
        else
        {
            const std::uint64_t *edge_values = spqr_wide_bc_tree_edges_u64(raw, &stored_edges);
            if (stored_edges != block_edges - edge_identity_prefix)
            {
                throw std::runtime_error("invalid BC-tree edge range");
            }
            result.edges = {edge_values, nullptr, nullptr, block_edges, edge_identity_prefix};
        }
        result.cut_vertices = {spqr_wide_bc_tree_cut_vertices_u64(raw, &cut_count), nullptr,
                               nullptr, cut_count, 0};
        return result;
    }

}
