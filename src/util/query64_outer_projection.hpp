// Turns node ids local to one block into node ids of the whole input graph, for the two node cut search.
#pragma once
#include "util/spqr64_index_reader.hpp"
#include "util/all_topology.hpp"
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
namespace haplobubble::query64
{
    namespace topov = spqr_partition_index::topology_view;
    [[noreturn]] inline void projection_fail(std::string_view what)
    {
        throw std::runtime_error(std::string("invalid mapped 2sep adapter: ") + std::string(what));
    }
    inline std::uint64_t block_node_count(const topov::TopologyBlockRecord &block)
    {
        if (block.node_end < block.node_begin)
            projection_fail("block node range");
        return block.node_end - block.node_begin;
    }
    struct QueryOuterProjectionStorage
    {
        const spqr_partition_index::topology_view::QueryMappedTopologyView64 *topology = nullptr;
        spqr_partition_index::topology_view::TopologyBlockRecord block{};
        const std::uint32_t *block_nodes = nullptr;
        std::uint64_t block_node_values = 0;
        const spqr_partition_index::topology_view::TopologyNodeRecord *nodes = nullptr;
        std::uint64_t topology_nodes = 0;
        std::uint64_t raw_nodes = 0;
    };
    inline std::uint64_t outer_to_raw(const void *state, std::uint32_t block_local)
    {
        const auto &storage = *static_cast<const QueryOuterProjectionStorage *>(state);
        const std::uint64_t local_nodes = block_node_count(storage.block);
        if (block_local >= local_nodes)
            projection_fail("SPQR mapping is outside topology block");
        if (storage.block_nodes == nullptr ||
            storage.block.node_begin > std::numeric_limits<std::uint64_t>::max() - block_local)
        {
            projection_fail("topology block-node storage");
        }
        const std::uint64_t block_node_index = storage.block.node_begin + block_local;
        if (block_node_index >= storage.block_node_values)
        {
            projection_fail("topology block-node storage");
        }
        const std::uint32_t shard_local =
            storage.block_nodes[static_cast<std::size_t>(block_node_index)];
        if (shard_local >= storage.topology_nodes || storage.nodes == nullptr)
        {
            projection_fail("topology block node is outside shard");
        }
        if ((storage.nodes[shard_local].flags & topov::node_trash_flag) != 0)
        {
            throw std::runtime_error("strict 2sep projected topology pole is trash");
        }
        const std::uint64_t raw_global = storage.topology->global_node(shard_local);
        if (raw_global >= storage.raw_nodes)
        {
            projection_fail("topology mapping is outside raw graph");
        }
        return raw_global;
    }

    inline bool outer_invalid_raw(const void *, std::uint64_t)
    {
        // Here every node is an input graph node. Helper (trash) nodes are checked earlier, while the local id is known
        return false;
    }

    inline TwoSepNodeProjection
    make_query64_outer_raw_projection(const topov::QueryMappedTopologyView64 &topology,
                                      const topov::TopologyBlockRecord &block,
                                      std::uint64_t raw_nodes, QueryOuterProjectionStorage &storage)
    {
        if (!topology.valid())
            projection_fail("TOPOLOGY projection owner is not bound");
        const auto block_nodes = topology.block_nodes();
        const auto nodes = topology.nodes();
        const std::uint64_t local_nodes = block_node_count(block);
        if (block.node_end > block_nodes.size ||
            local_nodes > std::numeric_limits<std::uint32_t>::max() ||
            nodes.size != topology.header().node_count ||
            (local_nodes != 0 && block_nodes.data == nullptr) ||
            (nodes.size != 0 && nodes.data == nullptr))
        {
            projection_fail("TOPOLOGY projection columns");
        }

        storage.topology = &topology;
        storage.block = block;
        storage.block_nodes = block_nodes.data;
        storage.block_node_values = block_nodes.size;
        storage.nodes = nodes.data;
        storage.topology_nodes = nodes.size;
        storage.raw_nodes = raw_nodes;

        TwoSepNodeProjection projection;
        projection.state = &storage;
        projection.block_nodes = local_nodes;
        projection.raw_nodes = raw_nodes;
        projection.to_raw_global = outer_to_raw;
        projection.invalid_raw = outer_invalid_raw;
        return projection;
    }

}
