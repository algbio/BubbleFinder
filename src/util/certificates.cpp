// Certificates check that SPQR trees are right without trusting the code that built them. A certificate is a
// SHA 256 hash of the SPQR trees written in one standard form, so it does not depend on node ids or on the order the
// trees were built in. Two runs, two builders or two .spqri files give the same certificate only when they hold the
// same SPQR trees.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "util/certificates.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_stats_io.hpp"
#include "util/spqr_index.hpp"
#include "util/spqr_partition_index.hpp"

// Sorts and loops in parallel and gives the same result on every run.
namespace bfcore::deterministic_parallel
{

    inline std::size_t task_count(std::size_t items, std::uint32_t threads,
                                  std::size_t minimum_items_per_task)
    {
        if (items == 0u)
            return 0u;
        const std::size_t minimum = std::max<std::size_t>(1u, minimum_items_per_task);
        const std::size_t useful = 1u + (items - 1u) / minimum;
        return std::max<std::size_t>(
            1u, std::min<std::size_t>(useful, std::max<std::uint32_t>(1u, threads)));
    }

    inline std::size_t balanced_offset(std::size_t items, std::size_t parts, std::size_t part)
    {
        const std::size_t base = items / parts;
        const std::size_t remainder = items % parts;
        return base * part + std::min(part, remainder);
    }

    // Runs each task once, and if several fail, rethrows the one with the lowest number
    template <class Function>
    void for_each_index(std::size_t count, std::uint32_t threads, Function function)
    {
        if (count == 0u)
            return;
        const std::size_t workers =
            std::min<std::size_t>(count, std::max<std::uint32_t>(1u, threads));
        if (workers == 1u)
        {
            for (std::size_t index = 0; index < count; ++index)
                function(index);
            return;
        }

        std::atomic<std::size_t> next{0u};
        std::size_t failure_index = std::numeric_limits<std::size_t>::max();
        std::exception_ptr failure;
        std::mutex failure_mutex;
        std::vector<std::thread> pool;
        pool.reserve(workers);
        try
        {
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                pool.emplace_back(
                    [&]
                    {
                        for (;;)
                        {
                            const std::size_t index = next.fetch_add(1u, std::memory_order_relaxed);
                            if (index >= count)
                                break;
                            try
                            {
                                function(index);
                            }
                            catch (...)
                            {
                                std::lock_guard<std::mutex> lock(failure_mutex);
                                if (index < failure_index)
                                {
                                    failure_index = index;
                                    failure = std::current_exception();
                                }
                            }
                        }
                    });
            }
        }
        catch (...)
        {
            for (auto &worker : pool)
                worker.join();
            throw;
        }
        for (auto &worker : pool)
            worker.join();
        if (failure)
            std::rethrow_exception(failure);
    }

    // Same result for any thread count, by sorting fixed runs, then merging in a fixed order
    // Extra memory is O(n), not O(n * threads)
    template <class RandomAccessIterator, class Compare>
    void sort(RandomAccessIterator first, RandomAccessIterator last, std::uint32_t threads,
              Compare compare, std::size_t minimum_items_per_run = 4096u)
    {
        using difference_type =
            typename std::iterator_traits<RandomAccessIterator>::difference_type;
        const difference_type distance = last - first;
        if (distance <= 1)
            return;
        const std::size_t items = static_cast<std::size_t>(distance);
        const std::size_t runs = task_count(items, threads, minimum_items_per_run);
        if (runs <= 1u)
        {
            std::sort(first, last, compare);
            return;
        }
        const auto boundary = [&](std::size_t run)
        { return first + static_cast<difference_type>(balanced_offset(items, runs, run)); };
        for_each_index(runs, threads, [&](std::size_t run)
                       { std::sort(boundary(run), boundary(run + 1u), compare); });
        for (std::size_t width = 1u; width < runs; width *= 2u)
        {
            const std::size_t stride = width * 2u;
            const std::size_t merges = (runs + stride - 1u) / stride;
            for_each_index(merges, threads,
                           [&](std::size_t merge)
                           {
                               const std::size_t left = merge * stride;
                               const std::size_t middle = std::min(runs, left + width);
                               const std::size_t right = std::min(runs, left + stride);
                               if (middle < right)
                               {
                                   std::inplace_merge(boundary(left), boundary(middle),
                                                      boundary(right), compare);
                               }
                           });
        }
    }

}

// Makes a standard form of SPQR blocks and computes its SHA 256 hash, so two runs can be compared.
namespace bfcore::spqr
{
    namespace
    {

        constexpr std::string_view kSchema = "bubblefinder-spqr-certificate/1.0.0";
        constexpr std::size_t kParallelChunkItems = 4096u;
        using Pole = std::pair<std::string, std::string>;

        Pole pole(std::string first, std::string second)
        {
            if (second < first)
            {
                std::swap(first, second);
            }
            return {std::move(first), std::move(second)};
        }

        std::string kind_name(NodeKind kind)
        {
            switch (kind)
            {
            case NodeKind::S:
                return "S";
            case NodeKind::P:
                return "P";
            case NodeKind::R:
                return "R";
            }
            throw std::invalid_argument("invalid SPQR node kind");
        }

        std::string json_string(std::string_view value)
        {
            std::ostringstream output;
            output << '"';
            for (const unsigned char character : value)
            {
                switch (character)
                {
                case '"':
                    output << "\\\"";
                    break;
                case '\\':
                    output << "\\\\";
                    break;
                case '\n':
                    output << "\\n";
                    break;
                case '\r':
                    output << "\\r";
                    break;
                case '\t':
                    output << "\\t";
                    break;
                default:
                    if (character < 0x20U)
                    {
                        output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                               << static_cast<unsigned int>(character) << std::dec;
                    }
                    else
                    {
                        output << static_cast<char>(character);
                    }
                }
            }
            output << '"';
            return output.str();
        }

        struct TreeArc
        {
            std::size_t neighbor = 0;
            Pole poles;
        };

        struct PreparedBlock
        {
            std::vector<std::string> local_labels;
            std::vector<std::vector<TreeArc>> adjacency;
            std::size_t original_vertex_count = 0u;
        };

        std::string local_node_label(const TreeNode &node, std::uint32_t threads)
        {
            std::vector<std::string_view> vertices;
            vertices.reserve(node.original_vertices.size());
            for (const auto &vertex : node.original_vertices)
                vertices.emplace_back(vertex);
            deterministic_parallel::sort(vertices.begin(), vertices.end(), threads, std::less<>{},
                                         kParallelChunkItems);
            if (std::adjacent_find(vertices.begin(), vertices.end()) != vertices.end())
            {
                throw std::invalid_argument("duplicate original vertex in an SPQR tree node");
            }

            // Sort row indices, not copies of name pairs. The low bit stores the pole order
            // Row indices are small enough to leave that bit free
            std::vector<std::size_t> real_edges;
            std::vector<std::size_t> virtual_edges;
            const std::size_t chunks = deterministic_parallel::task_count(
                node.skeleton_edges.size(), threads, kParallelChunkItems);
            std::vector<std::size_t> real_offsets(chunks, 0u);
            std::vector<std::size_t> virtual_offsets(chunks, 0u);
            deterministic_parallel::for_each_index(
                chunks, threads,
                [&](std::size_t chunk)
                {
                    const std::size_t begin = deterministic_parallel::balanced_offset(
                        node.skeleton_edges.size(), chunks, chunk);
                    const std::size_t end = deterministic_parallel::balanced_offset(
                        node.skeleton_edges.size(), chunks, chunk + 1u);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        if (node.skeleton_edges[edge].original_edge_id.has_value())
                        {
                            ++real_offsets[chunk];
                        }
                        else
                        {
                            ++virtual_offsets[chunk];
                        }
                    }
                });
            std::size_t real_count = 0u;
            std::size_t virtual_count = 0u;
            for (std::size_t chunk = 0; chunk < chunks; ++chunk)
            {
                const std::size_t chunk_real = real_offsets[chunk];
                const std::size_t chunk_virtual = virtual_offsets[chunk];
                real_offsets[chunk] = real_count;
                virtual_offsets[chunk] = virtual_count;
                real_count += chunk_real;
                virtual_count += chunk_virtual;
            }
            real_edges.resize(real_count);
            virtual_edges.resize(virtual_count);
            deterministic_parallel::for_each_index(
                chunks, threads,
                [&](std::size_t chunk)
                {
                    const std::size_t begin = deterministic_parallel::balanced_offset(
                        node.skeleton_edges.size(), chunks, chunk);
                    const std::size_t end = deterministic_parallel::balanced_offset(
                        node.skeleton_edges.size(), chunks, chunk + 1u);
                    std::size_t real = real_offsets[chunk];
                    std::size_t virtual_edge = virtual_offsets[chunk];
                    for (std::size_t edge_index = begin; edge_index < end; ++edge_index)
                    {
                        const auto &edge = node.skeleton_edges[edge_index];
                        if (edge.first.empty() || edge.second.empty() || edge.first == edge.second)
                        {
                            throw std::invalid_argument(
                                "SPQR skeleton edge poles must be distinct names");
                        }
                        const std::size_t oriented =
                            edge_index * 2u + static_cast<std::size_t>(edge.second < edge.first);
                        if (edge.original_edge_id.has_value())
                        {
                            real_edges[real++] = oriented;
                        }
                        else
                        {
                            virtual_edges[virtual_edge++] = oriented;
                        }
                    }
                });
            const auto poles = [&](std::size_t index)
            {
                const auto &edge = node.skeleton_edges[index / 2u];
                std::string_view first = edge.first, second = edge.second;
                if ((index & 1u) != 0u)
                    std::swap(first, second);
                return std::make_pair(first, second);
            };
            const auto framed_less = [&](std::size_t a, std::size_t b)
            {
                const auto first = poles(a), second = poles(b);
                if (first.first.size() != second.first.size())
                    return first.first.size() < second.first.size();
                const int first_order = first.first.compare(second.first);
                if (first_order != 0)
                    return first_order < 0;
                if (first.second.size() != second.second.size())
                    return first.second.size() < second.second.size();
                return first.second < second.second;
            };
            deterministic_parallel::sort(real_edges.begin(), real_edges.end(), threads, framed_less,
                                         kParallelChunkItems);
            deterministic_parallel::sort(virtual_edges.begin(), virtual_edges.end(), threads,
                                         framed_less, kParallelChunkItems);

            std::string label;
            std::size_t bytes = 11u; // Size of the kind field and the two separators
            const auto add_bytes = [&](std::size_t extra)
            {
                if (extra > label.max_size() - bytes)
                    throw std::length_error("SPQR local label is too large");
                bytes += extra;
            };
            for (const auto vertex : vertices)
            {
                add_bytes(8u);
                add_bytes(vertex.size());
            }
            for (const auto &edge : node.skeleton_edges)
            {
                add_bytes(24u);
                add_bytes(edge.first.size());
                add_bytes(edge.second.size());
            }
            label.reserve(bytes);
            append_framed(label, kind_name(node.kind));
            for (const auto &vertex : vertices)
            {
                append_framed(label, vertex);
            }
            label.push_back('\0');
            const auto append_edge = [&](std::size_t index)
            {
                const auto names = poles(index);
                const std::uint64_t size = 16u + names.first.size() + names.second.size();
                for (unsigned shift = 64u; shift != 0u; shift -= 8u)
                    label.push_back(static_cast<char>(size >> (shift - 8u)));
                append_framed(label, names.first);
                append_framed(label, names.second);
            };
            for (const auto edge : real_edges)
                append_edge(edge);
            label.push_back('\1');
            for (const auto edge : virtual_edges)
                append_edge(edge);
            return label;
        }

        PreparedBlock prepare(const Block &block, std::uint32_t threads)
        {
            if (block.block_id.empty())
            {
                throw std::invalid_argument("SPQR block id must not be empty");
            }
            if (block.tree_nodes.empty())
            {
                throw std::invalid_argument("SPQR block must contain a tree node");
            }

            const bool dense_node_ids = [&]
            {
                for (std::size_t index = 0; index < block.tree_nodes.size(); ++index)
                    if (block.tree_nodes[index].backend_id != index)
                        return false;
                return true;
            }();
            const bool dense_edge_ids = [&]
            {
                for (std::size_t index = 0; index < block.original_edges.size(); ++index)
                    if (block.original_edges[index].id != index)
                        return false;
                return true;
            }();
            PreparedBlock result;
            result.local_labels.resize(block.tree_nodes.size());
            result.adjacency.resize(block.tree_nodes.size());
            // Dense ids. Skip the hash tables and endpoint copies on the main path
            {
                std::unordered_map<std::uint64_t, std::size_t> node_by_id;
                for (std::size_t index = 0; index < block.tree_nodes.size(); ++index)
                {
                    if (!dense_node_ids &&
                        !node_by_id.emplace(block.tree_nodes[index].backend_id, index).second)
                    {
                        throw std::invalid_argument("duplicate backend SPQR node id");
                    }
                }

                std::unordered_map<std::uint64_t, std::size_t> original_by_id;
                for (std::size_t index = 0; index < block.original_edges.size(); ++index)
                {
                    const auto &edge = block.original_edges[index];
                    if (edge.first.empty() || edge.second.empty() || edge.first == edge.second)
                    {
                        throw std::invalid_argument(
                            "original block edges must have distinct named endpoints");
                    }
                    if (!dense_edge_ids && !original_by_id.emplace(edge.id, index).second)
                    {
                        throw std::invalid_argument("duplicate original block edge id");
                    }
                }

                std::vector<std::uint8_t> seen_real_edges(
                    block.original_edges.size() / 8u + (block.original_edges.size() % 8u != 0u),
                    0u);
                std::size_t seen_real_count = 0u;
                std::unordered_set<std::string_view> original_vertices;
                const auto same_poles = [](const auto &first, const auto &second)
                {
                    return (first.first == second.first && first.second == second.second) ||
                           (first.first == second.second && first.second == second.first);
                };
                for (std::size_t node_index = 0; node_index < block.tree_nodes.size(); ++node_index)
                {
                    const auto &node = block.tree_nodes[node_index];
                    for (const auto &vertex : node.original_vertices)
                    {
                        original_vertices.insert(vertex);
                    }
                    for (std::size_t edge_index = 0; edge_index < node.skeleton_edges.size();
                         ++edge_index)
                    {
                        const auto &edge = node.skeleton_edges[edge_index];
                        const bool real = edge.original_edge_id.has_value();
                        const bool has_twin =
                            edge.twin_node_id.has_value() && edge.twin_edge_index.has_value();
                        if (real == has_twin)
                        {
                            throw std::invalid_argument(
                                "each skeleton edge must be exactly real or virtual");
                        }
                        if (real)
                        {
                            std::size_t original_index = block.original_edges.size();
                            if (dense_edge_ids)
                            {
                                if (*edge.original_edge_id < block.original_edges.size())
                                    original_index =
                                        static_cast<std::size_t>(*edge.original_edge_id);
                            }
                            else
                            {
                                const auto found = original_by_id.find(*edge.original_edge_id);
                                if (found != original_by_id.end())
                                    original_index = found->second;
                            }
                            if (original_index == block.original_edges.size() ||
                                !same_poles(block.original_edges[original_index], edge))
                            {
                                throw std::invalid_argument(
                                    "real skeleton edge does not match original edge");
                            }
                            const auto bit = static_cast<std::uint8_t>(1u << (original_index % 8u));
                            if ((seen_real_edges[original_index / 8u] & bit) != 0u)
                            {
                                throw std::invalid_argument(
                                    "original edge occurs in more than one skeleton");
                            }
                            seen_real_edges[original_index / 8u] |= bit;
                            ++seen_real_count;
                            continue;
                        }

                        std::size_t twin_node_index = block.tree_nodes.size();
                        if (dense_node_ids)
                        {
                            if (*edge.twin_node_id < block.tree_nodes.size())
                                twin_node_index = static_cast<std::size_t>(*edge.twin_node_id);
                        }
                        else
                        {
                            const auto found = node_by_id.find(*edge.twin_node_id);
                            if (found != node_by_id.end())
                                twin_node_index = found->second;
                        }
                        if (twin_node_index == block.tree_nodes.size())
                        {
                            throw std::invalid_argument(
                                "virtual edge references an unknown SPQR node");
                        }
                        const auto &twin_edges = block.tree_nodes[twin_node_index].skeleton_edges;
                        if (*edge.twin_edge_index >= twin_edges.size())
                        {
                            throw std::invalid_argument("virtual edge twin index is out of range");
                        }
                        const auto &twin = twin_edges[*edge.twin_edge_index];
                        if (twin.original_edge_id.has_value() || !twin.twin_node_id.has_value() ||
                            !twin.twin_edge_index.has_value() ||
                            *twin.twin_node_id != node.backend_id ||
                            *twin.twin_edge_index != edge_index || !same_poles(twin, edge))
                        {
                            throw std::invalid_argument(
                                "virtual edge twin relation is not reciprocal");
                        }
                        if (twin_node_index == node_index)
                        {
                            throw std::invalid_argument("SPQR virtual edge cannot be a self-loop");
                        }
                        if (node.backend_id < *edge.twin_node_id)
                        {
                            const auto edge_pole = pole(edge.first, edge.second);
                            result.adjacency[node_index].push_back({twin_node_index, edge_pole});
                            result.adjacency[twin_node_index].push_back({node_index, edge_pole});
                        }
                    }
                }

                if (seen_real_count != block.original_edges.size())
                {
                    throw std::invalid_argument(
                        "real skeleton edges do not partition original block edges");
                }
                result.original_vertex_count = original_vertices.size();
            } // free lookup memory before making local labels
            std::uint64_t adjacency_sum = 0;
            for (const auto &adjacent : result.adjacency)
            {
                adjacency_sum += static_cast<std::uint64_t>(adjacent.size());
            }
            const auto tree_edges = adjacency_sum / 2U;
            if (tree_edges + 1U != block.tree_nodes.size())
            {
                throw std::invalid_argument("virtual twins do not form an SPQR tree");
            }

            std::vector<bool> visited(block.tree_nodes.size(), false);
            std::queue<std::size_t> queue;
            queue.push(0);
            visited[0] = true;
            while (!queue.empty())
            {
                const auto node = queue.front();
                queue.pop();
                for (const auto &arc : result.adjacency[node])
                {
                    if (!visited[arc.neighbor])
                    {
                        visited[arc.neighbor] = true;
                        queue.push(arc.neighbor);
                    }
                }
            }
            if (std::find(visited.begin(), visited.end(), false) != visited.end())
            {
                throw std::invalid_argument("SPQR tree is disconnected");
            }

            threads = std::max<std::uint32_t>(1u, threads);
            std::size_t dominant = 0u;
            std::size_t dominant_weight = 0u;
            std::size_t total_weight = 0u;
            for (std::size_t node = 0; node < block.tree_nodes.size(); ++node)
            {
                const std::size_t weight = block.tree_nodes[node].original_vertices.size() +
                                           block.tree_nodes[node].skeleton_edges.size();
                total_weight += weight;
                if (weight > dominant_weight)
                {
                    dominant = node;
                    dominant_weight = weight;
                }
            }
            if (threads > 1u && dominant_weight >= kParallelChunkItems &&
                dominant_weight >= total_weight - dominant_weight)
            {
                for (std::size_t node = 0; node < block.tree_nodes.size(); ++node)
                {
                    if (node != dominant)
                    {
                        result.local_labels[node] = local_node_label(block.tree_nodes[node], 1u);
                    }
                }
                result.local_labels[dominant] =
                    local_node_label(block.tree_nodes[dominant], threads);
            }
            else
            {
                deterministic_parallel::for_each_index(
                    block.tree_nodes.size(), threads, [&](std::size_t node)
                    { result.local_labels[node] = local_node_label(block.tree_nodes[node], 1u); });
            }
            return result;
        }

        std::vector<std::size_t> centers(const std::vector<std::vector<TreeArc>> &adjacency)
        {
            if (adjacency.size() <= 2)
            {
                std::vector<std::size_t> result(adjacency.size());
                for (std::size_t index = 0; index < adjacency.size(); ++index)
                {
                    result[index] = index;
                }
                return result;
            }
            std::vector<std::size_t> degree;
            std::queue<std::size_t> leaves;
            degree.reserve(adjacency.size());
            for (std::size_t index = 0; index < adjacency.size(); ++index)
            {
                degree.push_back(adjacency[index].size());
                if (degree.back() <= 1)
                {
                    leaves.push(index);
                }
            }
            std::size_t remaining = adjacency.size();
            while (remaining > 2)
            {
                const auto layer = leaves.size();
                remaining -= layer;
                for (std::size_t count = 0; count < layer; ++count)
                {
                    const auto leaf = leaves.front();
                    leaves.pop();
                    degree[leaf] = 0;
                    for (const auto &arc : adjacency[leaf])
                    {
                        if (degree[arc.neighbor] > 0 && --degree[arc.neighbor] == 1)
                        {
                            leaves.push(arc.neighbor);
                        }
                    }
                }
            }
            std::vector<std::size_t> result;
            while (!leaves.empty())
            {
                result.push_back(leaves.front());
                leaves.pop();
            }
            return result;
        }

        std::string rooted_encoding(const PreparedBlock &block, std::size_t node,
                                    std::size_t parent)
        {
            std::vector<std::string> children;
            for (const auto &arc : block.adjacency[node])
            {
                if (arc.neighbor == parent)
                {
                    continue;
                }
                std::string child;
                append_framed(child, arc.poles.first);
                append_framed(child, arc.poles.second);
                append_framed(child, rooted_encoding(block, arc.neighbor, node));
                children.push_back(std::move(child));
            }
            std::sort(children.begin(), children.end());
            std::string result;
            append_framed(result, block.local_labels[node]);
            for (const auto &child : children)
            {
                append_framed(result, child);
            }
            return result;
        }

        std::string canonical_block_encoding(const PreparedBlock &block)
        {
            std::vector<std::string> candidates;
            for (const auto center : centers(block.adjacency))
            {
                candidates.push_back(rooted_encoding(block, center, block.adjacency.size()));
            }
            return *std::min_element(candidates.begin(), candidates.end());
        }

        std::string canonical_block_sha256(const PreparedBlock &block)
        {
            if (block.adjacency.size() == 1u)
            {
                // One label only, so stream it into the hash instead of making a second huge copy
                Sha256 digest;
                digest.update_u64_be(block.local_labels.front().size());
                digest.update(block.local_labels.front());
                return digest.finish_hex();
            }
            return sha256_hex(canonical_block_encoding(block));
        }

        BlockCertificate summarize_block(const Block &block, const PreparedBlock &prepared)
        {
            BlockCertificate item;
            item.block_id = block.block_id;
            item.original_vertex_count = prepared.original_vertex_count;
            item.original_edge_count = block.original_edges.size();
            for (const auto &node : block.tree_nodes)
            {
                switch (node.kind)
                {
                case NodeKind::S:
                    ++item.s_count;
                    break;
                case NodeKind::P:
                    ++item.p_count;
                    break;
                case NodeKind::R:
                    ++item.r_count;
                    break;
                }
            }
            item.tree_edge_count = block.tree_nodes.size() - 1U;
            item.semantic_sha256 = canonical_block_sha256(prepared);
            return item;
        }

    }

    BlockCertificate canonicalize_block_summary(const Block &block, std::uint32_t threads)
    {
        const auto prepared = prepare(block, threads);
        return summarize_block(block, prepared);
    }

    BlockCertificate canonicalize_block(const Block &block, std::uint32_t threads)
    {
        auto prepared = prepare(block, threads);
        auto item = summarize_block(block, prepared);
        // Hash each label once in place, because rehashing per edge is quadratic on big P/R nodes
        for (std::size_t node = 0; node < prepared.adjacency.size(); ++node)
        {
            if (!prepared.adjacency[node].empty())
                prepared.local_labels[node] = sha256_hex(prepared.local_labels[node]);
        }
        std::set<Pole> separation_pairs;
        for (std::size_t node = 0; node < prepared.adjacency.size(); ++node)
        {
            for (const auto &arc : prepared.adjacency[node])
            {
                if (node >= arc.neighbor)
                    continue;
                auto first_hash = prepared.local_labels[node];
                auto second_hash = prepared.local_labels[arc.neighbor];
                if (second_hash < first_hash)
                    std::swap(first_hash, second_hash);
                item.virtual_incidences.push_back({arc.poles.first, arc.poles.second,
                                                   std::move(first_hash), std::move(second_hash)});
                separation_pairs.insert(arc.poles);
            }
        }
        std::sort(item.virtual_incidences.begin(), item.virtual_incidences.end(),
                  [](const auto &first, const auto &second)
                  {
                      return std::tie(first.first, first.second, first.first_node_sha256,
                                      first.second_node_sha256) <
                             std::tie(second.first, second.second, second.first_node_sha256,
                                      second.second_node_sha256);
                  });
        for (const auto &separator : separation_pairs)
        {
            item.separation_pairs.push_back({separator.first, separator.second});
        }
        return item;
    }

    BlockCertificate canonicalize_block(const Block &block)
    {
        return canonicalize_block(block, 1u);
    }

    Certificate canonicalize_block_certificates(std::vector<BlockCertificate> blocks,
                                                bool boundedMemory)
    {
        const auto encode_record = [](const BlockCertificate &item, std::string &global)
        {
            append_framed(global, item.block_id);
            append_framed(global, item.semantic_sha256);
            append_framed(global, std::to_string(item.original_vertex_count));
            append_framed(global, std::to_string(item.original_edge_count));
            append_framed(global, std::to_string(item.s_count));
            append_framed(global, std::to_string(item.p_count));
            append_framed(global, std::to_string(item.r_count));
            append_framed(global, std::to_string(item.tree_edge_count));
        };
        if (boundedMemory)
        {
            std::sort(blocks.begin(), blocks.end(),
                      [](const auto &a, const auto &b) { return a.block_id < b.block_id; });
            if (std::adjacent_find(blocks.begin(), blocks.end(), [](const auto &a, const auto &b)
                                   { return a.block_id == b.block_id; }) != blocks.end())
                throw std::invalid_argument("duplicate SPQR block id");
            std::vector<std::size_t> order(blocks.size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            // Records start with [8 byte length][id], so sort by (length, id)
            std::sort(order.begin(), order.end(),
                      [&](auto a, auto b)
                      {
                          const auto &first = blocks[a].block_id;
                          const auto &second = blocks[b].block_id;
                          return first.size() != second.size() ? first.size() < second.size()
                                                               : first < second;
                      });
            Sha256 digest;
            std::string record;
            for (const auto index : order)
            {
                record.clear();
                encode_record(blocks[index], record);
                digest.update_framed(record);
            }
            Certificate certificate;
            certificate.blocks = std::move(blocks);
            certificate.semantic_sha256 = digest.finish_hex();
            return certificate;
        }
        std::set<std::string> block_ids;
        std::vector<std::string> global_records;
        global_records.reserve(blocks.size());
        for (const auto &item : blocks)
        {
            if (!block_ids.insert(item.block_id).second)
                throw std::invalid_argument("duplicate SPQR block id");
            std::string global;
            encode_record(item, global);
            global_records.push_back(std::move(global));
        }
        std::sort(blocks.begin(), blocks.end(), [](const auto &first, const auto &second)
                  { return first.block_id < second.block_id; });
        std::sort(global_records.begin(), global_records.end());
        std::string corpus;
        for (const auto &record : global_records)
        {
            append_framed(corpus, record);
        }
        Certificate certificate;
        certificate.blocks = std::move(blocks);
        certificate.semantic_sha256 = sha256_hex(corpus);
        return certificate;
    }

    Certificate canonicalize(const std::vector<Block> &blocks)
    {
        std::vector<BlockCertificate> prepared;
        prepared.reserve(blocks.size());
        for (const auto &block : blocks)
        {
            prepared.push_back(canonicalize_block(block));
        }
        return canonicalize_block_certificates(std::move(prepared));
    }

    namespace
    {

        void append_quoted_number(std::string &record, std::uint64_t value)
        {
            char text[20];
            const auto end = std::to_chars(text, text + sizeof(text), value).ptr;
            record.push_back('"');
            record.append(text, static_cast<std::size_t>(end - text));
            record.push_back('"');
        }

        void append_quoted_digest(std::string &record, const Sha256Digest &digest)
        {
            const auto text = sha256_hex_chars(digest);
            record.push_back('"');
            record.append(text.data(), text.size());
            record.push_back('"');
        }

        void write_numeric_certificate_incidences(
            std::ostream &stream, const std::vector<BlockCertificate::NumericIncidence> &rows)
        {
            std::string record;
            record.reserve(256);
            for (const auto &item : rows)
            {
                record = &item == rows.data() ? "{\"separator\":[" : ",{\"separator\":[";
                append_quoted_number(record, item.first);
                record.push_back(',');
                append_quoted_number(record, item.second);
                record += "],\"incident_node_sha256\":[";
                append_quoted_digest(record, item.first_node_sha256);
                record.push_back(',');
                append_quoted_digest(record, item.second_node_sha256);
                record += "]}";
                stream.write(record.data(), static_cast<std::streamsize>(record.size()));
            }
            stream << "],\"separation_pairs\":[";
            const BlockCertificate::NumericIncidence *previous = nullptr;
            for (const auto &item : rows)
            {
                if (previous && previous->first == item.first && previous->second == item.second)
                    continue;
                record = previous ? ",[" : "[";
                append_quoted_number(record, item.first);
                record.push_back(',');
                append_quoted_number(record, item.second);
                record.push_back(']');
                stream.write(record.data(), static_cast<std::streamsize>(record.size()));
                previous = &item;
            }
        }

        std::string quote_certificate_string(std::string_view value, bool fastStrings)
        {
            // Ids and hashes are quoted as is. Strings that need escaping use json_string
            if (!fastStrings || std::any_of(value.begin(), value.end(), [](unsigned char c)
                                            { return c < 0x20U || c == '"' || c == '\\'; }))
                return json_string(value);
            std::string result;
            result.reserve(value.size() + 2);
            result.push_back('"');
            result.append(value);
            result.push_back('"');
            return result;
        }

    }

    void write_certificate_json_incidence_fields(std::ostream &stream,
                                                 const BlockCertificate &block, bool fastStrings)
    {
        const auto quote = [fastStrings](std::string_view value)
        { return quote_certificate_string(value, fastStrings); };
        stream << "\"virtual_incidences\":[";
        if (!block.numeric_incidences.empty())
        {
            write_numeric_certificate_incidences(stream, block.numeric_incidences);
            stream << ']';
            return;
        }
        for (std::size_t incidence = 0; incidence < block.virtual_incidences.size(); ++incidence)
        {
            if (incidence != 0)
            {
                stream << ',';
            }
            const auto &item = block.virtual_incidences[incidence];
            stream << "{\"separator\":[" << quote(item.first) << ',' << quote(item.second)
                   << "],\"incident_node_sha256\":[" << quote(item.first_node_sha256) << ','
                   << quote(item.second_node_sha256) << "]}";
        }
        stream << "],\"separation_pairs\":[";
        for (std::size_t separator = 0; separator < block.separation_pairs.size(); ++separator)
        {
            if (separator != 0)
            {
                stream << ',';
            }
            stream << '[' << quote(block.separation_pairs[separator].first) << ','
                   << quote(block.separation_pairs[separator].second) << ']';
        }
        stream << ']';
    }

    void write_certificate_json_value(std::ostream &stream, const Certificate &certificate,
                                      bool fastStrings)
    {
        const auto quote = [fastStrings](std::string_view value)
        { return quote_certificate_string(value, fastStrings); };
        stream << "{\"schema\":" << quote(kSchema)
               << ",\"semantic_sha256\":" << quote(certificate.semantic_sha256) << ",\"blocks\":[";
        for (std::size_t index = 0; index < certificate.blocks.size(); ++index)
        {
            if (index != 0)
            {
                stream << ',';
            }
            const auto &block = certificate.blocks[index];
            stream << "{\"block_id\":" << quote(block.block_id)
                   << ",\"original_vertex_count\":" << block.original_vertex_count
                   << ",\"original_edge_count\":" << block.original_edge_count
                   << ",\"s_count\":" << block.s_count << ",\"p_count\":" << block.p_count
                   << ",\"r_count\":" << block.r_count
                   << ",\"tree_edge_count\":" << block.tree_edge_count
                   << ",\"semantic_sha256\":" << quote(block.semantic_sha256) << ',';
            write_certificate_json_incidence_fields(stream, block, fastStrings);
            stream << '}';
        }
        stream << "]}";
        if (!stream)
        {
            throw std::runtime_error("SPQR certificate JSON write failed");
        }
    }

}

// Checks the SPQR stats of a block by rebuilding the numbers from the saved data.
namespace spqr_stats_io
{
    namespace
    {

        using U64 = std::uint64_t;
        using Kind = bfcore::spqr::NodeKind;
        constexpr U64 absent = std::numeric_limits<U64>::max();

        [[noreturn]] void fail(const char *reason)
        {
            throw std::runtime_error(
                std::string("semantic_divergence: Rust numeric certificate: ") + reason);
        }

        void require(bool value, const char *reason)
        {
            if (!value)
                fail(reason);
        }

        U64 sum(U64 first, U64 second)
        {
            require(second <= absent - first, "encoding/count overflow");
            return first + second;
        }

        std::size_t size(U64 value)
        {
            require(value <= std::numeric_limits<std::size_t>::max(),
                    "count exceeds address space");
            return static_cast<std::size_t>(value);
        }

        unsigned digits(U64 value)
        {
            unsigned count = 1;
            while (value >= 10)
            {
                value /= 10;
                ++count;
            }
            return count;
        }

        U64 name(std::istream &input, U64 vertex_limit)
        {
            const auto length = read_u64(input);
            require(length > 0 && length <= 20, "non-numeric vertex name");
            std::array<char, 20> bytes{};
            input.read(bytes.data(), static_cast<std::streamsize>(length));
            require(static_cast<bool>(input), "truncated vertex name");
            require(length == 1 || bytes[0] != '0', "non-canonical decimal vertex name");
            U64 value = 0;
            const auto parsed = std::from_chars(bytes.data(), bytes.data() + length, value);
            require(parsed.ec == std::errc{} && parsed.ptr == bytes.data() + length,
                    "invalid decimal vertex name");
            require(value < vertex_limit, "vertex name outside block-local domain");
            return value;
        }

        void append_be(std::string &output, U64 value)
        {
            for (unsigned shift = 64; shift != 0; shift -= 8)
                output.push_back(static_cast<char>(value >> (shift - 8)));
        }

        void append_name(std::string &output, U64 value)
        {
            std::array<char, 20> buffer{};
            const auto converted =
                std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
            require(converted.ec == std::errc{}, "decimal encoding failed");
            bfcore::append_framed(
                output, std::string_view(buffer.data(),
                                         static_cast<std::size_t>(converted.ptr - buffer.data())));
        }

        class Bits
        {
          public:
            explicit Bits(U64 count) : values_(size(count / 64 + (count % 64 != 0)), 0) {}
            bool insert(U64 value)
            {
                auto &word = values_.at(size(value / 64));
                const U64 mask = U64{1} << (value % 64);
                const bool fresh = (word & mask) == 0;
                word |= mask;
                return fresh;
            }

          private:
            std::vector<U64> values_;
        };

        // Byte order of "0".."N-1" (so "10" < "2"), built in linear time
        class NameOrder
        {
          public:
            explicit NameOrder(U64 count)
            {
                require(count != 0, "empty local vertex domain");
                if (count <= std::numeric_limits<std::uint32_t>::max())
                    small_.resize(size(count));
                else
                    large_.resize(size(count));
                U64 current = 1;
                for (U64 rank = 1; rank < count; ++rank)
                {
                    if (small_.empty())
                        large_[size(current)] = rank;
                    else
                        small_[size(current)] = static_cast<std::uint32_t>(rank);
                    if (current <= (count - 1) / 10)
                        current *= 10;
                    else
                    {
                        while (current % 10 == 9 || current + 1 >= count)
                            current /= 10;
                        ++current;
                    }
                }
            }
            U64 rank(U64 value) const
            {
                return small_.empty() ? large_.at(size(value)) : small_.at(size(value));
            }
            std::pair<U64, U64> poles(U64 first, U64 second) const
            {
                if (rank(second) < rank(first))
                    std::swap(first, second);
                return {first, second};
            }
            void restore_vertices(
                std::vector<bfcore::spqr::BlockCertificate::NumericIncidence> &rows) const
            {
                if (small_.empty())
                    restore(rows, large_);
                else
                    restore(rows, small_);
            }

          private:
            template <typename Id>
            static void restore(std::vector<bfcore::spqr::BlockCertificate::NumericIncidence> &rows,
                                const std::vector<Id> &ranks)
            {
                std::vector<Id> vertices(ranks.size());
                for (std::size_t vertex = 0; vertex < ranks.size(); ++vertex)
                    vertices[ranks[vertex]] = static_cast<Id>(vertex);
                for (auto &row : rows)
                {
                    row.first = vertices[size(row.first)];
                    row.second = vertices[size(row.second)];
                }
            }
            std::vector<std::uint32_t> small_;
            std::vector<U64> large_;
        };

        struct Edge
        {
            U64 first = 0, second = 0, relation = 0, twin_edge = absent;
            bool real() const { return twin_edge == absent; }
        };
        static_assert(sizeof(Edge) == 32, "numeric skeleton edge must stay packed");

        struct Node
        {
            Kind kind = Kind::R;
            std::vector<U64> vertices;
            std::vector<Edge> edges;
        };

        struct Arc
        {
            std::size_t neighbor = 0;
            U64 first = 0, second = 0;
        };

        struct Adjacency
        {
            struct Range
            {
                std::vector<Arc>::const_iterator first, last;
                auto begin() const { return first; }
                auto end() const { return last; }
                std::size_t size() const { return static_cast<std::size_t>(last - first); }
            };

            std::vector<Arc> arcs;
            std::vector<std::size_t> offsets;
            std::size_t size() const { return offsets.size() - 1; }
            Range operator[](std::size_t node) const
            {
                return {arcs.begin() + offsets[node], arcs.begin() + offsets[node + 1]};
            }
        };

        struct Prepared
        {
            std::vector<std::string> labels;
            Adjacency adjacency;
            std::array<U64, 3> kinds{};
            U64 vertex_count = 0;
        };

        std::string label(Node &node, const NameOrder &order, std::vector<std::size_t> &indices)
        {
            std::sort(node.vertices.begin(), node.vertices.end(),
                      [&](U64 a, U64 b) { return order.rank(a) < order.rank(b); });
            require(std::adjacent_find(node.vertices.begin(), node.vertices.end()) ==
                        node.vertices.end(),
                    "duplicate original vertex in skeleton");
            U64 bytes = 11; // one byte kind (framed) plus two separators
            for (auto value : node.vertices)
                bytes = sum(bytes, 8 + digits(value));
            for (const auto &edge : node.edges)
                bytes = sum(bytes, 24 + digits(edge.first) + digits(edge.second));
            std::string result;
            require(bytes <= result.max_size(), "local label exceeds string domain");
            result.reserve(size(bytes));
            const auto kind = node.kind == Kind::S ? "S" : node.kind == Kind::P ? "P" : "R";
            bfcore::append_framed(result, kind);
            for (auto value : node.vertices)
                append_name(result, value);
            result.push_back('\0');

            indices.resize(node.edges.size());
            std::iota(indices.begin(), indices.end(), std::size_t{0});
            std::sort(indices.begin(), indices.end(),
                      [&](auto a, auto b)
                      {
                          const auto &first = node.edges[a];
                          const auto &second = node.edges[b];
                          return std::make_tuple(!first.real(), first.first, first.second) <
                                 std::make_tuple(!second.real(), second.first, second.second);
                      });
            bool virtual_section = false;
            for (auto index : indices)
            {
                const auto &edge = node.edges[index];
                if (!edge.real() && !virtual_section)
                {
                    result.push_back('\1');
                    virtual_section = true;
                }
                append_be(result, 16 + digits(edge.first) + digits(edge.second));
                append_name(result, edge.first);
                append_name(result, edge.second);
            }
            if (!virtual_section)
                result.push_back('\1');
            require(result.size() == bytes, "local label framing length changed");
            return result;
        }

        // Keep edge positions until all twins are checked. Any twin check is O(1)
        template <typename Slot, typename Vertex>
        void read_skeletons(std::istream &input, U64 vertices, U64 count,
                            std::vector<std::pair<Vertex, Vertex>> &originals, U64 slots,
                            U64 half_edges, const NameOrder &order, Prepared &prepared)
        {
            constexpr auto missing = std::numeric_limits<Slot>::max();
            auto &adjacency = prepared.adjacency;
            adjacency.offsets.reserve(size(count + 1));
            adjacency.offsets.push_back(0);
            adjacency.arcs.reserve(size(half_edges));
            prepared.labels.reserve(size(count));

            const auto original_edges = originals.size();
            const bool track_twins = half_edges != 0;
            std::vector<Slot> skeleton_offsets, slots_to_arcs, twin_edges;
            if (track_twins)
            {
                skeleton_offsets.reserve(size(count + 1));
                skeleton_offsets.push_back(0);
                slots_to_arcs.reserve(size(slots));
                twin_edges.reserve(size(half_edges));
            }
            Bits seen_edges(original_edges), seen_vertices(vertices);
            U64 edge_occurrences = 0;
            Node node;
            std::vector<std::size_t> label_order;
            for (U64 index = 0; index < count; ++index)
            {
                require(read_u64(input) == index, "Rust tree node IDs are not dense");
                const auto kind = read_u32(input);
                require(kind <= static_cast<std::uint32_t>(Kind::R), "invalid tree node kind");
                node.kind = static_cast<Kind>(kind);
                ++prepared.kinds[kind];

                const auto vertex_count = read_count(input, "skeleton vertices");
                require(vertex_count <= vertices, "skeleton vertex count exceeds block domain");
                node.vertices.clear();
                node.vertices.reserve(size(vertex_count));
                for (U64 v = 0; v < vertex_count; ++v)
                {
                    const auto vertex = name(input, vertices);
                    node.vertices.push_back(vertex);
                    if (seen_vertices.insert(vertex))
                        ++prepared.vertex_count;
                }
                const auto edge_count = read_count(input, "skeleton edges");
                require(edge_count <= slots - slots_to_arcs.size(),
                        "skeleton edge count exceeds block domain");
                node.edges.clear();
                node.edges.reserve(size(edge_count));
                for (U64 e = 0; e < edge_count; ++e)
                {
                    Edge edge;
                    const auto first = name(input, vertices), second = name(input, vertices);
                    require(first != second, "skeleton edge has identical poles");
                    std::tie(edge.first, edge.second) = order.poles(first, second);
                    const auto edge_kind = read_u32(input);
                    edge.relation = read_u64(input);
                    if (edge_kind == 0)
                    {
                        require(edge.relation < original_edges,
                                "real edge ID outside original domain");
                        require(seen_edges.insert(edge.relation), "duplicate real skeleton edge");
                        const auto &original = originals[size(edge.relation)];
                        require(original.first == edge.first && original.second == edge.second,
                                "real skeleton edge differs from original edge");
                        ++edge_occurrences;
                        if (track_twins)
                            slots_to_arcs.push_back(missing);
                    }
                    else
                    {
                        require(edge_kind == 1, "invalid skeleton edge kind");
                        edge.twin_edge = read_u64(input);
                        require(edge.relation < count && edge.relation != index &&
                                    edge.twin_edge < slots,
                                "invalid virtual twin node/edge");
                        require(adjacency.arcs.size() < half_edges,
                                "too many virtual edges for SPQR tree");
                        slots_to_arcs.push_back(static_cast<Slot>(adjacency.arcs.size()));
                        twin_edges.push_back(static_cast<Slot>(edge.twin_edge));
                        adjacency.arcs.push_back({size(edge.relation), edge.first, edge.second});
                    }
                    node.edges.push_back(edge);
                }
                if (track_twins)
                    skeleton_offsets.push_back(static_cast<Slot>(slots_to_arcs.size()));
                adjacency.offsets.push_back(adjacency.arcs.size());
                if (edge_occurrences == original_edges && !originals.empty())
                    std::vector<std::pair<Vertex, Vertex>>().swap(originals);
                prepared.labels.push_back(label(node, order, label_order));
            }
            require(edge_occurrences == original_edges,
                    "skeletons do not partition original edges");
            require(adjacency.arcs.size() == half_edges, "virtual twins do not form a tree");
            if (!track_twins)
                return;

            node = {};
            std::vector<std::size_t>().swap(label_order);
            for (std::size_t index = 0; index < size(count); ++index)
            {
                const auto start = skeleton_offsets[index];
                for (auto position = start; position < skeleton_offsets[index + 1]; ++position)
                {
                    const auto row = slots_to_arcs[position];
                    if (row == missing)
                        continue;
                    const auto &arc = adjacency.arcs[row];
                    const auto twin_begin = skeleton_offsets[arc.neighbor];
                    require(twin_edges[row] < skeleton_offsets[arc.neighbor + 1] - twin_begin,
                            "twin edge index out of range");
                    const auto mate = slots_to_arcs[twin_begin + twin_edges[row]];
                    require(mate != missing, "virtual twin points to a real skeleton edge");
                    const auto &twin = adjacency.arcs[mate];
                    require(twin.neighbor == index && twin_edges[mate] == position - start &&
                                twin.first == arc.first && twin.second == arc.second,
                            "virtual twin relation is not reciprocal");
                }
            }
        }

        template <typename Vertex>
        void read_block(std::istream &input, U64 vertices, U64 edges, const NameOrder &order,
                        Prepared &prepared)
        {
            std::vector<std::pair<Vertex, Vertex>> originals;
            originals.reserve(size(edges));
            for (U64 index = 0; index < edges; ++index)
            {
                require(read_u64(input) == index, "Rust original edge IDs are not dense");
                const auto first = name(input, vertices), second = name(input, vertices);
                require(first != second, "original edge has identical poles");
                const auto poles = order.poles(first, second);
                originals.emplace_back(static_cast<Vertex>(poles.first),
                                       static_cast<Vertex>(poles.second));
            }
            const auto count = read_count(input, "tree nodes");
            require(count != 0, "empty SPQR tree");
            const auto half_edges = sum(count - 1, count - 1);
            const auto slots = sum(edges, half_edges);
            if (slots <= std::numeric_limits<std::uint32_t>::max())
                read_skeletons<std::uint32_t>(input, vertices, count, originals, slots, half_edges,
                                              order, prepared);
            else
                read_skeletons<U64>(input, vertices, count, originals, slots, half_edges, order,
                                    prepared);
        }

        Prepared read_prepared(std::istream &input, U64 vertices, U64 edges, const NameOrder &order)
        {
            Prepared prepared;
            if (vertices <= std::numeric_limits<std::uint32_t>::max())
                read_block<std::uint32_t>(input, vertices, edges, order, prepared);
            else
                read_block<U64>(input, vertices, edges, order, prepared);

            const auto nodes = prepared.labels.size();
            std::vector<std::size_t> queue;
            queue.reserve(nodes);
            queue.push_back(0);
            Bits visited(nodes);
            visited.insert(0);
            for (std::size_t index = 0; index < queue.size(); ++index)
                for (const auto &arc : prepared.adjacency[queue[index]])
                    if (visited.insert(arc.neighbor))
                        queue.push_back(arc.neighbor);
            require(queue.size() == nodes, "SPQR tree is disconnected");
            return prepared;
        }

        std::vector<std::size_t> centers(const Prepared &prepared)
        {
            const auto count = prepared.adjacency.size();
            if (count <= 2)
            {
                std::vector<std::size_t> result(count);
                std::iota(result.begin(), result.end(), std::size_t{0});
                return result;
            }
            std::vector<std::size_t> degree(count), leaves;
            leaves.reserve(count);
            for (std::size_t node = 0; node < count; ++node)
            {
                degree[node] = prepared.adjacency[node].size();
                if (degree[node] <= 1)
                    leaves.push_back(node);
            }
            auto remaining = count;
            std::size_t begin = 0;
            while (remaining > 2)
            {
                const auto end = leaves.size();
                require(end > begin, "tree has no center");
                remaining -= end - begin;
                for (; begin < end; ++begin)
                {
                    const auto leaf = leaves[begin];
                    degree[leaf] = 0;
                    for (const auto &arc : prepared.adjacency[leaf])
                        if (degree[arc.neighbor] && --degree[arc.neighbor] == 1)
                            leaves.push_back(arc.neighbor);
                }
            }
            return {leaves.begin() + static_cast<std::ptrdiff_t>(begin), leaves.end()};
        }

        struct RootPlan
        {
            const Prepared *prepared = nullptr;
            std::size_t root = 0;
            std::vector<std::size_t> offsets;
            std::vector<Arc> children;
            std::vector<U64> lengths;
        };

        // Streams rooted_encoding bytes in pieces with a stack, so nothing big is copied
        class Encoding
        {
          public:
            Encoding(const RootPlan &plan, std::size_t root) : plan_(plan)
            {
                stack_.push_back({root, plan.offsets[root], 0});
            }
            std::string_view next()
            {
                while (!stack_.empty())
                {
                    auto &frame = stack_.back();
                    if (frame.phase == 0)
                    {
                        frame.phase = 1;
                        return integer(plan_.prepared->labels[frame.node].size());
                    }
                    if (frame.phase == 1)
                    {
                        frame.phase = 2;
                        return plan_.prepared->labels[frame.node];
                    }
                    if (frame.child == plan_.offsets[frame.node + 1])
                    {
                        stack_.pop_back();
                        continue;
                    }
                    const auto &child = plan_.children[frame.child];
                    if (frame.phase == 2)
                    {
                        frame.phase = 3;
                        return integer(sum(24 + digits(child.first) + digits(child.second),
                                           plan_.lengths[child.neighbor]));
                    }
                    if (frame.phase == 3)
                    {
                        frame.phase = 4;
                        return framed_name(child.first);
                    }
                    if (frame.phase == 4)
                    {
                        frame.phase = 5;
                        return framed_name(child.second);
                    }
                    if (frame.phase == 5)
                    {
                        frame.phase = 6;
                        return integer(plan_.lengths[child.neighbor]);
                    }
                    const auto node = child.neighbor;
                    frame.phase = 2;
                    ++frame.child;
                    stack_.push_back({node, plan_.offsets[node], 0});
                }
                return {};
            }

          private:
            struct Frame
            {
                std::size_t node, child;
                unsigned phase;
            };
            const RootPlan &plan_;
            std::vector<Frame> stack_;
            std::array<char, 32> buffer_{};
            std::string_view integer(U64 value)
            {
                for (unsigned i = 0; i < 8; ++i)
                    buffer_[i] = static_cast<char>(value >> (56 - 8 * i));
                return {buffer_.data(), 8};
            }
            std::string_view framed_name(U64 value)
            {
                const auto encoded =
                    std::to_chars(buffer_.data() + 8, buffer_.data() + buffer_.size(), value);
                require(encoded.ec == std::errc{}, "decimal pole encoding failed");
                const auto length = static_cast<U64>(encoded.ptr - buffer_.data() - 8);
                for (unsigned i = 0; i < 8; ++i)
                    buffer_[i] = static_cast<char>(length >> (56 - 8 * i));
                return {buffer_.data(), static_cast<std::size_t>(length + 8)};
            }
        };

        int compare(const RootPlan &first, std::size_t a, const RootPlan &second, std::size_t b)
        {
            if (&first == &second && a == b)
                return 0;
            const auto &al = first.prepared->labels[a];
            const auto &bl = second.prepared->labels[b];
            if (al.size() != bl.size())
                return al.size() < bl.size() ? -1 : 1;
            const auto local_order = al.compare(bl);
            if (local_order)
                return local_order < 0 ? -1 : 1;
            const bool a_leaf = first.offsets[a] == first.offsets[a + 1];
            const bool b_leaf = second.offsets[b] == second.offsets[b + 1];
            if (a_leaf || b_leaf)
                return a_leaf ? (b_leaf ? 0 : -1) : 1;
            Encoding left(first, a), right(second, b);
            auto l = left.next(), r = right.next();
            while (!l.empty() && !r.empty())
            {
                const auto count = std::min(l.size(), r.size());
                const auto order = std::memcmp(l.data(), r.data(), count);
                if (order)
                    return order < 0 ? -1 : 1;
                l.remove_prefix(count);
                r.remove_prefix(count);
                if (l.empty())
                    l = left.next();
                if (r.empty())
                    r = right.next();
            }
            return l.empty() ? (r.empty() ? 0 : -1) : 1;
        }

        RootPlan root_plan(const Prepared &prepared, std::size_t root)
        {
            const auto count = prepared.labels.size();
            RootPlan plan;
            plan.prepared = &prepared;
            plan.root = root;
            plan.offsets.resize(count + 1);
            plan.lengths.resize(count);
            plan.children.reserve(count - 1);
            std::vector<std::size_t> parents(count, count), order;
            parents[root] = root;
            order.reserve(count);
            order.push_back(root);
            for (std::size_t at = 0; at < order.size(); ++at)
            {
                const auto node = order[at];
                for (const auto &arc : prepared.adjacency[node])
                {
                    if (arc.neighbor == parents[node])
                        continue;
                    require(parents[arc.neighbor] == count, "canonical traversal found a cycle");
                    parents[arc.neighbor] = node;
                    order.push_back(arc.neighbor);
                }
            }
            require(order.size() == count, "canonical traversal did not cover tree");
            for (std::size_t node = 0; node < count; ++node)
            {
                plan.offsets[node] = plan.children.size();
                for (const auto &arc : prepared.adjacency[node])
                    if (arc.neighbor != parents[node])
                        plan.children.push_back(arc);
            }
            plan.offsets[count] = plan.children.size();
            for (auto at = order.rbegin(); at != order.rend(); ++at)
            {
                const auto node = *at;
                U64 length = sum(8, prepared.labels[node].size());
                const auto begin = plan.children.begin() + plan.offsets[node];
                const auto end = plan.children.begin() + plan.offsets[node + 1];
                for (auto child = begin; child != end; ++child)
                    length = sum(length, sum(32 + digits(child->first) + digits(child->second),
                                             plan.lengths[child->neighbor]));
                plan.lengths[node] = length;
                std::sort(begin, end,
                          [&](const Arc &a, const Arc &b)
                          {
                              if (a.first != b.first)
                                  return a.first < b.first;
                              if (a.second != b.second)
                                  return a.second < b.second;
                              const auto al = plan.lengths[a.neighbor],
                                         bl = plan.lengths[b.neighbor];
                              if (al != bl)
                                  return al < bl;
                              return compare(plan, a.neighbor, plan, b.neighbor) < 0;
                          });
            }
            return plan;
        }

        std::string tree_digest(const Prepared &prepared)
        {
            auto roots = centers(prepared);
            require(!roots.empty() && roots.size() <= 2, "invalid tree centers");
            if (roots.size() == 2)
            {
                const auto &a = prepared.labels[roots[0]];
                const auto &b = prepared.labels[roots[1]];
                if (a.size() != b.size() || a != b)
                {
                    const bool first = a.size() != b.size() ? a.size() < b.size() : a < b;
                    roots = {roots[first ? 0 : 1]};
                }
            }
            auto first = root_plan(prepared, roots[0]);
            auto second = roots.size() == 2 ? root_plan(prepared, roots[1]) : RootPlan{};
            const auto &chosen =
                roots.size() == 2 && compare(first, first.root, second, second.root) > 0 ? second
                                                                                         : first;
            bfcore::Sha256 digest;
            Encoding stream(chosen, chosen.root);
            for (auto part = stream.next(); !part.empty(); part = stream.next())
                digest.update(part);
            return digest.finish_hex();
        }

    }

    bfcore::spqr::BlockCertificate
    read_rust_numeric_certificate(std::istream &input, U64 expected_block, U64 expected_vertices,
                                  U64 expected_edges, NumericCertificateTimings *timings)
    {
        using Clock = std::chrono::steady_clock;
        Clock::time_point started;
        if (timings)
            started = Clock::now();
        // Check status and header before allocating tables of size V
        const auto status = read_u32(input);
        if (status == 2)
            throw std::runtime_error("semantic_divergence: " + read_string(input));
        require(status == 1, "invalid structural status");
        require(read_string(input) == std::to_string(expected_block), "block identity changed");
        require(read_count(input, "original edges") == expected_edges,
                "original edge count changed");
        NameOrder names(expected_vertices);
        auto prepared = read_prepared(input, expected_vertices, expected_edges, names);
        if (timings)
        {
            const auto readDone = Clock::now();
            add(timings->read_validate_prepare_ns,
                static_cast<U64>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(readDone - started)
                        .count()),
                "numeric certificate read/validation timing");
            started = readDone;
        }
        const auto finishTiming = [&]
        {
            if (timings)
                add(timings->canonicalization_ns,
                    static_cast<U64>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started)
                            .count()),
                    "numeric certificate canonicalization timing");
        };
        bfcore::spqr::BlockCertificate result;
        result.block_id = std::to_string(expected_block);
        result.original_vertex_count = prepared.vertex_count;
        result.original_edge_count = expected_edges;
        result.s_count = prepared.kinds[static_cast<std::size_t>(Kind::S)];
        result.p_count = prepared.kinds[static_cast<std::size_t>(Kind::P)];
        result.r_count = prepared.kinds[static_cast<std::size_t>(Kind::R)];
        result.tree_edge_count = prepared.labels.size() - 1;
        result.semantic_sha256 = tree_digest(prepared);
        if (result.tree_edge_count == 0)
        {
            finishTiming();
            return result;
        }

        auto &rows = result.numeric_incidences;
        {
            std::vector<bfcore::Sha256Digest> hashes(prepared.labels.size());
            for (std::size_t node = 0; node < prepared.labels.size(); ++node)
            {
                hashes[node] = bfcore::sha256_bytes(prepared.labels[node]);
                std::string{}.swap(prepared.labels[node]);
            }
            std::vector<std::string>().swap(prepared.labels);
            rows.reserve(size(result.tree_edge_count));
            for (std::size_t node = 0; node < prepared.adjacency.size(); ++node)
            {
                for (const auto &arc : prepared.adjacency[node])
                {
                    if (node >= arc.neighbor)
                        continue;
                    const auto &first = hashes[node], &second = hashes[arc.neighbor];
                    const bool reverse = second < first;
                    rows.push_back({names.rank(arc.first), names.rank(arc.second),
                                    reverse ? second : first, reverse ? first : second});
                }
            }
        }
        prepared.adjacency = {};
        // Same order as sorting the strings, without building them
        std::sort(rows.begin(), rows.end(),
                  [](const auto &a, const auto &b)
                  {
                      return std::tie(a.first, a.second, a.first_node_sha256,
                                      a.second_node_sha256) <
                             std::tie(b.first, b.second, b.first_node_sha256, b.second_node_sha256);
                  });
        names.restore_vertices(rows);
        finishTiming();
        return result;
    }

}

// Builds a hash summary of the SPQR trees in a .spqri index that does not depend on id order,
// so two indexes can be compared. Big blocks use several threads.
namespace bfcore::spqri_certificate
{
    namespace
    {

        constexpr std::uint64_t kIntraBlockParallelMinimumEdges = 16384u;

        void require_range(std::uint32_t begin, std::uint32_t end, std::size_t size,
                           const char *what)
        {
            if (begin > end || static_cast<std::uint64_t>(end) > size)
            {
                throw std::runtime_error(std::string("semantic_divergence: invalid stored SPQRI ") +
                                         what);
            }
        }

        spqr::NodeKind node_kind(std::uint8_t value)
        {
            switch (static_cast<char>(value))
            {
            case 'S':
                return spqr::NodeKind::S;
            case 'P':
                return spqr::NodeKind::P;
            case 'R':
                return spqr::NodeKind::R;
            default:
                throw std::runtime_error(
                    "semantic_divergence: stored SPQRI tree node has unknown type");
            }
        }

        std::uint32_t virtual_edge_at(const spqr_index::IndexedSpqrTree &index,
                                      std::uint32_t offset)
        {
            if (offset >= index.tree_node_virtual_edges.size())
            {
                throw std::runtime_error(
                    "semantic_divergence: stored SPQRI virtual-edge incidence is missing");
            }
            const std::uint32_t edge = index.tree_node_virtual_edges[offset];
            if (edge >= index.virtual_edge_count())
            {
                throw std::runtime_error(
                    "semantic_divergence: stored SPQRI virtual-edge incidence is out of range");
            }
            return edge;
        }

        struct Ownership
        {
            std::vector<std::uint32_t> block;
            std::vector<std::uint32_t> tree;
            std::vector<std::uint32_t> tree_node_block;
            std::uint64_t block_count = 0;
            std::uint64_t tree_count = 0;
            std::uint64_t residual_count = 0;
            std::uint64_t raw_tree_incidences = 0;
            std::uint64_t self_loops = 0;
            std::uint64_t scientific_non_loops = 0;
            std::string digest;
        };

        struct BlockDiagnostics
        {
            std::uint64_t virtual_incidences_checked = 0;
            std::uint64_t self_loop_twin_index_adjustments = 0;
            std::optional<FastVirtualTwinDiagnostic> first_adjustment;
        };

        Ownership validate_ownership(const spqr_index::IndexedSpqrTree &index)
        {
            if (!spqr_index::graph_profile_is_raw(index.graph_view))
            {
                throw std::runtime_error(
                    "semantic_divergence: exact SPQRI certificate reconstruction "
                    "requires an unpartitioned raw graph profile");
            }
            if (index.block_input_edge_offsets.size() != index.block_count() + 1U ||
                index.block_input_edge_local_endpoints.size() != index.block_input_edges.size())
            {
                throw std::runtime_error(
                    "semantic_divergence: SPQRI lacks the stored block-local input "
                    "proof required for exact certificate reconstruction");
            }

            Ownership out;
            const std::uint32_t real_count = index.real_edge_count();
            out.block.assign(real_count, spqr_index::invalid_id);
            out.tree.assign(real_count, spqr_index::invalid_id);
            out.tree_node_block.assign(index.tree_node_count(), spqr_index::invalid_id);

            for (std::uint32_t bi = 0; bi < index.block_count(); ++bi)
            {
                const auto block = index.block_at(bi);
                require_range(block.node_begin, block.node_end, index.block_nodes.size(),
                              "block-node range");
                if (block.real_edge_begin > block.real_edge_end || block.real_edge_end > real_count)
                {
                    throw std::runtime_error(
                        "semantic_divergence: invalid stored SPQRI block real-edge range");
                }
                for (std::uint32_t edge = block.real_edge_begin; edge < block.real_edge_end; ++edge)
                {
                    if (out.block[edge] != spqr_index::invalid_id)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI real edge has multiple block owners");
                    }
                    if (out.tree[edge] != spqr_index::invalid_id)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI real edge is both block-owned and SPQR-owned");
                    }
                    out.block[edge] = bi;
                    ++out.block_count;
                }
                if (block.spqr_begin > block.spqr_end)
                {
                    throw std::runtime_error(
                        "semantic_divergence: invalid stored SPQRI block/tree range");
                }
                for (std::uint32_t p = block.spqr_begin; p < block.spqr_end; ++p)
                {
                    const std::uint32_t node = index.block_tree_node_at(p);
                    if (node >= index.tree_node_count() ||
                        out.tree_node_block[node] != spqr_index::invalid_id)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI tree node has invalid or duplicate ownership");
                    }
                    out.tree_node_block[node] = bi;
                    const auto tree_node = index.tree_node_at(node);
                    require_range(tree_node.node_begin, tree_node.node_end,
                                  index.tree_node_original_nodes.size(),
                                  "tree-node original-vertex range");
                    if (tree_node.real_edge_begin > tree_node.real_edge_end ||
                        tree_node.virtual_edge_begin > tree_node.virtual_edge_end ||
                        tree_node.virtual_edge_end > index.tree_node_virtual_edges.size())
                    {
                        throw std::runtime_error(
                            "semantic_divergence: invalid stored SPQRI skeleton ranges");
                    }
                    for (std::uint32_t q = tree_node.real_edge_begin; q < tree_node.real_edge_end;
                         ++q)
                    {
                        const std::uint32_t edge = index.tree_node_real_edge_at(node, q);
                        if (edge >= real_count)
                        {
                            throw std::runtime_error(
                                "semantic_divergence: stored SPQRI real-edge sentinel is not an input edge");
                        }
                        if (out.block[edge] != spqr_index::invalid_id)
                        {
                            throw std::runtime_error(
                                "semantic_divergence: stored SPQRI real edge is both block-owned and SPQR-owned");
                        }
                        if (out.tree[edge] != spqr_index::invalid_id)
                        {
                            throw std::runtime_error(
                                "semantic_divergence: stored SPQRI real edge has duplicate SPQR ownership");
                        }
                        out.tree[edge] = bi;
                        ++out.tree_count;
                        ++out.raw_tree_incidences;
                    }
                }
            }
            for (std::uint32_t node = 0; node < index.tree_node_count(); ++node)
            {
                if (out.tree_node_block[node] == spqr_index::invalid_id)
                {
                    throw std::runtime_error(
                        "semantic_divergence: stored SPQRI tree node is not covered by a block");
                }
            }

            Sha256 ownership_digest;
            ownership_digest.update_framed("bubblefinder-spqri-ownership/1.0.0");
            ownership_digest.update_u64_be(real_count);
            for (std::uint32_t edge = 0; edge < real_count; ++edge)
            {
                const auto endpoints = index.real_edge_endpoint_at(edge);
                if (endpoints.src >= index.graph_node_count() ||
                    endpoints.dst >= index.graph_node_count())
                {
                    throw std::runtime_error(
                        "semantic_divergence: stored SPQRI real edge endpoint is out of range");
                }
                std::uint64_t owner_kind = 0;
                std::uint64_t owner = 0;
                if (out.block[edge] != spqr_index::invalid_id)
                {
                    owner_kind = 1;
                    owner = out.block[edge];
                }
                else if (out.tree[edge] != spqr_index::invalid_id)
                {
                    owner_kind = 2;
                    owner = out.tree[edge];
                }
                else
                {
                    owner_kind = 3;
                    ++out.residual_count;
                }
                if (endpoints.src == endpoints.dst)
                {
                    ++out.self_loops;
                }
                else if (owner_kind == 2)
                {
                    ++out.scientific_non_loops;
                }
                ownership_digest.update_u64_be(edge);
                ownership_digest.update_u64_be(owner_kind);
                ownership_digest.update_u64_be(owner);
                ownership_digest.update_u64_be(endpoints.src);
                ownership_digest.update_u64_be(endpoints.dst);
            }
            out.digest = ownership_digest.finish_hex();
            return out;
        }

        std::optional<spqr::Block> materialize_block(const spqr_index::IndexedSpqrTree &index,
                                                     const Ownership &ownership,
                                                     std::uint32_t block_index,
                                                     BlockDiagnostics *diagnostics = nullptr,
                                                     std::uint32_t sort_threads = 1u)
        {
            const auto stored_block = index.block_at(block_index);
            std::vector<std::uint32_t> global_tree_nodes;
            std::unordered_map<std::uint32_t, std::uint64_t> local_tree_node;
            global_tree_nodes.reserve(stored_block.spqr_end - stored_block.spqr_begin);
            for (std::uint32_t offset = stored_block.spqr_begin; offset < stored_block.spqr_end;
                 ++offset)
            {
                const std::uint32_t global = index.block_tree_node_at(offset);
                if (global >= index.tree_node_count() ||
                    ownership.tree_node_block[global] != block_index ||
                    !local_tree_node.emplace(global, global_tree_nodes.size()).second)
                {
                    throw std::runtime_error(
                        "semantic_divergence: stored SPQRI block has invalid tree-node identity");
                }
                global_tree_nodes.push_back(global);
            }
            if (global_tree_nodes.empty())
                return std::nullopt;
            if (stored_block.real_edge_begin != stored_block.real_edge_end)
            {
                throw std::runtime_error(
                    "semantic_divergence: stored SPQRI mixes block-owned boundary edges with an SPQR tree");
            }

            std::unordered_map<std::uint32_t, std::uint32_t> block_local_id;
            block_local_id.reserve(stored_block.node_end - stored_block.node_begin);
            for (std::uint32_t offset = stored_block.node_begin; offset < stored_block.node_end;
                 ++offset)
            {
                const std::uint32_t global_node = index.block_nodes[offset];
                if (global_node >= index.graph_node_count() ||
                    !block_local_id.emplace(global_node, offset - stored_block.node_begin).second)
                {
                    throw std::runtime_error(
                        "semantic_divergence: stored SPQRI block-node mapping is not a bounded bijection");
                }
            }
            const auto local_name = [&](std::uint32_t global_node)
            {
                const auto found = block_local_id.find(global_node);
                if (found == block_local_id.end())
                {
                    throw std::runtime_error(
                        "semantic_divergence: stored SPQRI skeleton node is absent from its block-local namespace");
                }
                return std::to_string(found->second);
            };

            const std::uint64_t input_begin = index.block_input_edge_offsets[block_index];
            const std::uint64_t input_end = index.block_input_edge_offsets[block_index + 1U];
            if (input_begin > input_end || input_end > index.block_input_edges.size())
            {
                throw std::runtime_error(
                    "semantic_divergence: invalid stored SPQRI block-input edge range");
            }
            std::vector<std::pair<std::uint32_t, std::uint32_t>> input_proof;
            input_proof.reserve(static_cast<std::size_t>(input_end - input_begin));
            const std::uint32_t local_node_count = stored_block.node_end - stored_block.node_begin;
            for (std::uint64_t p = input_begin; p < input_end; ++p)
            {
                const auto endpoints = index.block_input_edge_local_endpoints[p];
                if (endpoints.src >= local_node_count || endpoints.dst >= local_node_count ||
                    endpoints.src == endpoints.dst)
                {
                    throw std::runtime_error(
                        "semantic_divergence: invalid stored SPQRI block-local input edge");
                }
                input_proof.emplace_back(std::min(endpoints.src, endpoints.dst),
                                         std::max(endpoints.src, endpoints.dst));
            }
            deterministic_parallel::sort(input_proof.begin(), input_proof.end(), sort_threads,
                                         std::less<>{});

            std::unordered_map<std::uint32_t, std::uint64_t> local_real_edge;
            std::vector<std::uint32_t> scientific_real_edges;
            local_real_edge.reserve(input_proof.size());
            scientific_real_edges.reserve(input_proof.size());
            std::vector<std::uint32_t> scientific_real_edges_by_tree_node(global_tree_nodes.size(),
                                                                          0u);
            std::uint64_t raw_incidences = 0;
            for (std::uint32_t global : global_tree_nodes)
            {
                const auto node = index.tree_node_at(global);
                for (std::uint32_t p = node.real_edge_begin; p < node.real_edge_end; ++p)
                {
                    const std::uint32_t edge = index.tree_node_real_edge_at(global, p);
                    if (edge >= ownership.tree.size() || ownership.tree[edge] != block_index)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI real edge leaves its block ownership");
                    }
                    const auto endpoints = index.real_edge_endpoint_at(edge);
                    if (block_local_id.find(endpoints.src) == block_local_id.end() ||
                        block_local_id.find(endpoints.dst) == block_local_id.end())
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI real edge leaves its block");
                    }
                    ++raw_incidences;
                    if (endpoints.src == endpoints.dst)
                        continue;
                    const std::uint64_t local = scientific_real_edges.size();
                    if (!local_real_edge.emplace(edge, local).second)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI real edge has duplicate local ownership");
                    }
                    ++scientific_real_edges_by_tree_node[static_cast<std::size_t>(
                        local_tree_node.at(global))];
                    scientific_real_edges.push_back(edge);
                }
            }
            const auto stored_counts = index.block_tree_edge_counts(block_index);
            if (stored_counts.first != raw_incidences || scientific_real_edges.empty() ||
                input_proof.size() != scientific_real_edges.size())
            {
                throw std::runtime_error(
                    "semantic_divergence: stored SPQRI real-edge incidence count is inconsistent for block " +
                    std::to_string(block_index));
            }

            spqr::Block block;
            block.block_id = std::to_string(block_index);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> reconstructed;
            block.original_edges.resize(scientific_real_edges.size());
            reconstructed.resize(scientific_real_edges.size());
            const auto &local_real_edge_lookup = local_real_edge;
            const auto &block_local_id_lookup = block_local_id;
            deterministic_parallel::for_each_index(
                scientific_real_edges.size(), sort_threads,
                [&](std::size_t item)
                {
                    const std::uint32_t edge = scientific_real_edges[item];
                    const auto endpoints = index.real_edge_endpoint_at(edge);
                    const auto source = block_local_id_lookup.at(endpoints.src);
                    const auto target = block_local_id_lookup.at(endpoints.dst);
                    const std::uint64_t local = local_real_edge_lookup.at(edge);
                    if (local != item)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: unstable local SPQRI real-edge order");
                    }
                    reconstructed[item] = {std::min(source, target), std::max(source, target)};
                    block.original_edges[item] = {local, std::to_string(source),
                                                  std::to_string(target)};
                });
            deterministic_parallel::sort(reconstructed.begin(), reconstructed.end(), sort_threads,
                                         std::less<>{});
            if (reconstructed != input_proof)
            {
                throw std::runtime_error(
                    "semantic_divergence: stored SPQRI skeleton/input edge multisets disagree");
            }
            // Free these now so they don't sit next to the big skeleton strings built below
            decltype(input_proof)().swap(input_proof);
            decltype(reconstructed)().swap(reconstructed);
            decltype(scientific_real_edges)().swap(scientific_real_edges);

            std::unordered_map<std::uint64_t, std::uint32_t> virtual_position;
            virtual_position.reserve(index.block_tree_edge_counts(block_index).second);
            for (std::uint32_t global : global_tree_nodes)
            {
                const auto node = index.tree_node_at(global);
                for (std::uint32_t p = node.virtual_edge_begin; p < node.virtual_edge_end; ++p)
                {
                    const std::uint32_t edge = virtual_edge_at(index, p);
                    const std::uint64_t key = (static_cast<std::uint64_t>(global) << 32u) | edge;
                    if (!virtual_position.emplace(key, p - node.virtual_edge_begin).second)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI virtual twin is ambiguous");
                    }
                }
            }

            block.tree_nodes.reserve(global_tree_nodes.size());
            for (std::uint32_t global : global_tree_nodes)
            {
                const auto stored_node = index.tree_node_at(global);
                spqr::TreeNode node;
                node.backend_id = local_tree_node.at(global);
                node.kind = node_kind(stored_node.type);
                for (std::uint32_t p = stored_node.node_begin; p < stored_node.node_end; ++p)
                {
                    node.original_vertices.push_back(local_name(index.tree_node_original_nodes[p]));
                }
                for (std::uint32_t p = stored_node.real_edge_begin; p < stored_node.real_edge_end;
                     ++p)
                {
                    const std::uint32_t edge = index.tree_node_real_edge_at(global, p);
                    const auto endpoints = index.real_edge_endpoint_at(edge);
                    if (endpoints.src == endpoints.dst)
                        continue;
                    const auto local = local_real_edge.find(edge);
                    if (local == local_real_edge.end())
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI skeleton references an edge outside its block");
                    }
                    spqr::SkeletonEdge output;
                    output.first = local_name(endpoints.src);
                    output.second = local_name(endpoints.dst);
                    output.original_edge_id = local->second;
                    node.skeleton_edges.push_back(std::move(output));
                }
                for (std::uint32_t p = stored_node.virtual_edge_begin;
                     p < stored_node.virtual_edge_end; ++p)
                {
                    const std::uint32_t edge = virtual_edge_at(index, p);
                    const auto stored_edge = index.virtual_edge_at(edge);
                    std::uint32_t twin_global = spqr_index::invalid_id;
                    if (stored_edge.node1_index == global && stored_edge.node2_index != global)
                    {
                        twin_global = stored_edge.node2_index;
                    }
                    else if (stored_edge.node2_index == global && stored_edge.node1_index != global)
                    {
                        twin_global = stored_edge.node1_index;
                    }
                    else
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI virtual edge has invalid endpoint nodes");
                    }
                    const auto twin_local = local_tree_node.find(twin_global);
                    if (twin_local == local_tree_node.end())
                    {
                        throw std::runtime_error(
                            "semantic_divergence: stored SPQRI virtual edge leaves its block");
                    }
                    const std::uint64_t key =
                        (static_cast<std::uint64_t>(twin_global) << 32u) | edge;
                    const auto twin_position = virtual_position.find(key);
                    if (twin_position == virtual_position.end())
                    {
                        throw std::runtime_error("semantic_divergence: stored SPQRI virtual edge " +
                                                 std::to_string(edge) + " in block " +
                                                 std::to_string(block_index) + ", tree node " +
                                                 std::to_string(global) +
                                                 " has no reciprocal incidence in tree node " +
                                                 std::to_string(twin_global));
                    }
                    const auto twin_node = index.tree_node_at(twin_global);
                    const std::uint32_t raw_twin_real_edge_count =
                        twin_node.real_edge_end - twin_node.real_edge_begin;
                    const std::uint32_t scientific_twin_real_edge_count =
                        scientific_real_edges_by_tree_node[static_cast<std::size_t>(
                            twin_local->second)];
                    const std::uint32_t twin_virtual_position = twin_position->second;
                    const std::uint64_t reconstructed_twin_edge_index =
                        static_cast<std::uint64_t>(scientific_twin_real_edge_count) +
                        twin_virtual_position;
                    const std::uint64_t twin_skeleton_edge_count =
                        static_cast<std::uint64_t>(scientific_twin_real_edge_count) +
                        twin_node.virtual_edge_end - twin_node.virtual_edge_begin;
                    if (reconstructed_twin_edge_index >= twin_skeleton_edge_count)
                    {
                        throw std::runtime_error(
                            "semantic_divergence: reconstructed SPQRI virtual twin index " +
                            std::to_string(reconstructed_twin_edge_index) +
                            " is out of range for block " + std::to_string(block_index) +
                            ", tree node " + std::to_string(global) + ", virtual edge " +
                            std::to_string(edge) + ", twin tree node " +
                            std::to_string(twin_global) + ", twin skeleton size " +
                            std::to_string(twin_skeleton_edge_count));
                    }
                    if (diagnostics != nullptr)
                    {
                        ++diagnostics->virtual_incidences_checked;
                        if (raw_twin_real_edge_count != scientific_twin_real_edge_count)
                        {
                            ++diagnostics->self_loop_twin_index_adjustments;
                            if (!diagnostics->first_adjustment)
                            {
                                diagnostics->first_adjustment = FastVirtualTwinDiagnostic{
                                    block_index,
                                    global,
                                    p - stored_node.virtual_edge_begin,
                                    edge,
                                    twin_global,
                                    raw_twin_real_edge_count,
                                    scientific_twin_real_edge_count,
                                    twin_virtual_position,
                                    static_cast<std::uint64_t>(raw_twin_real_edge_count) +
                                        twin_virtual_position,
                                    reconstructed_twin_edge_index};
                            }
                        }
                    }
                    spqr::SkeletonEdge output;
                    output.first = local_name(stored_edge.pole1);
                    output.second = local_name(stored_edge.pole2);
                    output.twin_node_id = twin_local->second;
                    // Self loops are not real edges here, so the virtual index skips them
                    output.twin_edge_index = reconstructed_twin_edge_index;
                    node.skeleton_edges.push_back(std::move(output));
                }
                block.tree_nodes.push_back(std::move(node));
            }
            return block;
        }

        std::uint64_t block_parallel_items(const spqr_index::IndexedSpqrTree &index,
                                           std::uint32_t block_index)
        {
            const std::uint64_t begin = index.block_input_edge_offsets[block_index];
            const std::uint64_t end = index.block_input_edge_offsets[block_index + 1u];
            if (begin > end || end > index.block_input_edges.size())
            {
                throw std::runtime_error(
                    "semantic_divergence: invalid stored SPQRI block-input edge range");
            }
            return end - begin;
        }

        FastBlockDigest compact(const spqr::BlockCertificate &block)
        {
            return {block.block_id,
                    block.original_vertex_count,
                    block.original_edge_count,
                    block.s_count,
                    block.p_count,
                    block.r_count,
                    block.tree_edge_count,
                    block.semantic_sha256};
        }

        std::string legacy_semantic_digest(const std::vector<FastBlockDigest> &blocks)
        {
            std::vector<std::size_t> order(blocks.size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            // Records start with a unique block id, so sorting by id sorts the whole record
            std::sort(order.begin(), order.end(),
                      [&](auto first, auto second)
                      {
                          const auto &a = blocks[first].block_id;
                          const auto &b = blocks[second].block_id;
                          return a.size() != b.size() ? a.size() < b.size() : a < b;
                      });
            Sha256 digest;
            std::string record;
            for (const auto index : order)
            {
                const auto &block = blocks[index];
                record.clear();
                append_framed(record, block.block_id);
                append_framed(record, block.semantic_sha256);
                append_framed(record, std::to_string(block.original_vertex_count));
                append_framed(record, std::to_string(block.original_edge_count));
                append_framed(record, std::to_string(block.s_count));
                append_framed(record, std::to_string(block.p_count));
                append_framed(record, std::to_string(block.r_count));
                append_framed(record, std::to_string(block.tree_edge_count));
                digest.update_framed(record);
            }
            return digest.finish_hex();
        }

        std::string merkle_root(const std::vector<FastBlockDigest> &blocks)
        {
            std::vector<std::string> level;
            level.reserve(blocks.size());
            for (const auto &block : blocks)
            {
                Sha256 leaf;
                leaf.update_framed("bubblefinder-spqri-merkle-leaf/1.0.0");
                leaf.update_framed(block.block_id);
                leaf.update_framed(block.semantic_sha256);
                leaf.update_u64_be(block.original_vertex_count);
                leaf.update_u64_be(block.original_edge_count);
                leaf.update_u64_be(block.s_count);
                leaf.update_u64_be(block.p_count);
                leaf.update_u64_be(block.r_count);
                leaf.update_u64_be(block.tree_edge_count);
                level.push_back(leaf.finish_hex());
            }
            if (level.empty())
            {
                return sha256_hex("bubblefinder-spqri-merkle-empty/1.0.0");
            }
            while (level.size() > 1)
            {
                std::vector<std::string> parent;
                parent.reserve((level.size() + 1u) / 2u);
                for (std::size_t i = 0; i < level.size(); i += 2u)
                {
                    Sha256 node;
                    node.update_framed("bubblefinder-spqri-merkle-node/1.0.0");
                    node.update_framed(level[i]);
                    if (i + 1u < level.size())
                    {
                        node.update_framed(level[i + 1u]);
                    }
                    else
                    {
                        node.update_framed("bubblefinder-spqri-merkle-no-right-child");
                    }
                    parent.push_back(node.finish_hex());
                }
                level = std::move(parent);
            }
            Sha256 root;
            root.update_framed("bubblefinder-spqri-merkle-root/1.0.0");
            root.update_u64_be(blocks.size());
            root.update_framed(level.front());
            return root.finish_hex();
        }

    }

    spqr::Certificate canonical_certificate_from_index(const spqr_index::IndexedSpqrTree &index)
    {
        const Ownership ownership = validate_ownership(index);
        std::vector<spqr::BlockCertificate> blocks;
        blocks.reserve(index.block_count());
        for (std::uint32_t bi = 0; bi < index.block_count(); ++bi)
        {
            auto block = materialize_block(index, ownership, bi);
            if (block)
                blocks.push_back(spqr::canonicalize_block(*block));
        }
        return spqr::canonicalize_block_certificates(std::move(blocks), true);
    }

    FastCertificate fast_certificate_from_index(const spqr_index::IndexedSpqrTree &index,
                                                std::uint32_t threads)
    {
        const Ownership ownership = validate_ownership(index);
        const std::uint32_t block_count = index.block_count();
        std::vector<std::optional<FastBlockDigest>> slots(block_count);
        std::vector<BlockDiagnostics> block_diagnostics(block_count);
        const std::uint32_t requested_workers = std::max<std::uint32_t>(1u, threads);
        std::optional<std::uint32_t> parallel_block;
        std::uint64_t largest_block_items = 0u;
        if (requested_workers > 1u)
        {
            for (std::uint32_t bi = 0; bi < block_count; ++bi)
            {
                const std::uint64_t items = block_parallel_items(index, bi);
                if (items > largest_block_items)
                {
                    largest_block_items = items;
                    parallel_block = bi;
                }
            }
            if (largest_block_items < kIntraBlockParallelMinimumEdges)
            {
                parallel_block.reset();
            }
        }
        if (parallel_block)
        {
            auto block = materialize_block(index, ownership, *parallel_block,
                                           &block_diagnostics[*parallel_block], requested_workers);
            if (block)
            {
                slots[*parallel_block] =
                    compact(spqr::canonicalize_block_summary(*block, requested_workers));
            }
        }

        std::atomic<std::uint32_t> next{0};
        std::atomic<bool> stop{false};
        std::exception_ptr failure;
        std::mutex failure_mutex;
        const std::uint32_t remaining_blocks = block_count - (parallel_block ? 1u : 0u);
        const std::uint32_t worker_count =
            std::min<std::uint32_t>(requested_workers, remaining_blocks);
        std::vector<std::thread> workers;
        workers.reserve(worker_count);
        for (std::uint32_t worker = 0; worker < worker_count; ++worker)
        {
            workers.emplace_back(
                [&]
                {
                    try
                    {
                        while (!stop.load(std::memory_order_relaxed))
                        {
                            const std::uint32_t bi = next.fetch_add(1u, std::memory_order_relaxed);
                            if (bi >= block_count)
                                break;
                            if (parallel_block && bi == *parallel_block)
                                continue;
                            auto block =
                                materialize_block(index, ownership, bi, &block_diagnostics[bi], 1u);
                            if (block)
                            {
                                slots[bi] = compact(spqr::canonicalize_block_summary(*block));
                            }
                        }
                    }
                    catch (...)
                    {
                        stop.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lock(failure_mutex);
                        if (!failure)
                            failure = std::current_exception();
                    }
                });
        }
        for (auto &worker : workers)
            worker.join();
        if (failure)
            std::rethrow_exception(failure);

        FastCertificate result;
        result.raw_real_edges = index.real_edge_count();
        result.block_owned_real_edges = ownership.block_count;
        result.tree_owned_real_edges = ownership.tree_count;
        result.residual_component_real_edges = ownership.residual_count;
        result.raw_tree_incidences = ownership.raw_tree_incidences;
        result.self_loop_real_edges = ownership.self_loops;
        result.scientific_non_loop_real_edges = ownership.scientific_non_loops;
        result.ownership_sha256 = ownership.digest;
        for (const auto &diagnostic : block_diagnostics)
        {
            result.virtual_incidences_checked += diagnostic.virtual_incidences_checked;
            result.self_loop_twin_index_adjustments += diagnostic.self_loop_twin_index_adjustments;
            if (!result.first_self_loop_twin_index_adjustment && diagnostic.first_adjustment)
            {
                result.first_self_loop_twin_index_adjustment = diagnostic.first_adjustment;
            }
        }
        for (auto &slot : slots)
        {
            if (slot)
                result.blocks.push_back(std::move(*slot));
        }
        std::sort(result.blocks.begin(), result.blocks.end(),
                  [](const auto &left, const auto &right)
                  { return left.block_id < right.block_id; });
        result.legacy_semantic_sha256 = legacy_semantic_digest(result.blocks);
        result.ordered_merkle_sha256 = merkle_root(result.blocks);
        return result;
    }

}

// Fast check of a .spqri file. Reads the index and writes a report.
namespace bfcore::spqri_fast_verify
{
    namespace
    {

        constexpr std::array<unsigned char, 8> kMagic = {'B', 'F', 'S', 'Q', 'R', 'I', 1, 0};
        constexpr std::uint32_t kVersion = 34u;
        constexpr std::uint32_t kRuntimeMagic = 0x31544353u;
        constexpr std::uint32_t kTableMagic = 0x314c4254u;

        std::string json_string(std::string_view value)
        {
            std::ostringstream output;
            output << '"';
            for (unsigned char c : value)
            {
                switch (c)
                {
                case '"':
                    output << "\\\"";
                    break;
                case '\\':
                    output << "\\\\";
                    break;
                case '\n':
                    output << "\\n";
                    break;
                case '\r':
                    output << "\\r";
                    break;
                case '\t':
                    output << "\\t";
                    break;
                default:
                    if (c < 0x20u)
                    {
                        output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                               << static_cast<unsigned>(c) << std::dec;
                    }
                    else
                    {
                        output << static_cast<char>(c);
                    }
                }
            }
            output << '"';
            return output.str();
        }

        template <class T> T read_scalar(std::istream &input, const char *what)
        {
            static_assert(std::is_integral<T>::value, "integral scalar required");
            T value{};
            input.read(reinterpret_cast<char *>(&value), sizeof(value));
            if (!input)
                throw std::runtime_error(std::string("truncated ") + what);
            return value;
        }

        std::string read_string(std::istream &input, std::uint64_t file_size, const char *what)
        {
            const std::uint64_t size = read_scalar<std::uint64_t>(input, what);
            const auto position = input.tellg();
            if (position < 0 || static_cast<std::uint64_t>(position) > file_size ||
                size > file_size - static_cast<std::uint64_t>(position) ||
                size > std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error(std::string("invalid ") + what + " bounds");
            }
            std::string value(static_cast<std::size_t>(size), '\0');
            input.read(value.data(), static_cast<std::streamsize>(value.size()));
            if (!input)
                throw std::runtime_error(std::string("truncated ") + what);
            return value;
        }

        struct ContainerInspection
        {
            std::uint64_t file_size = 0;
            std::uint32_t version = 0;
            std::uint32_t runtime_version = 0;
            std::uint64_t table_offset = 0;
            std::uint64_t section_count = 0;
            std::uint64_t encoded_section_bytes = 0;
            std::uint64_t decoded_section_bytes = 0;
            std::string format_version;
            std::string format_url;
            std::string graph_profile;
        };

        ContainerInspection inspect_container(const std::filesystem::path &path)
        {
            ContainerInspection result;
            std::error_code error;
            result.file_size = std::filesystem::file_size(path, error);
            if (error)
            {
                throw std::runtime_error("cannot stat .spqri: " + error.message());
            }
            std::ifstream input(path, std::ios::in | std::ios::binary);
            if (!input)
                throw std::runtime_error("cannot open .spqri container");
            std::array<unsigned char, 8> magic{};
            input.read(reinterpret_cast<char *>(magic.data()), magic.size());
            if (!input || magic != kMagic)
            {
                throw std::runtime_error("invalid BFSQRI magic");
            }
            result.version = read_scalar<std::uint32_t>(input, "BFSQRI version");
            if (result.version != kVersion)
            {
                throw std::runtime_error("unsupported BFSQRI version");
            }
            result.format_version = read_string(input, result.file_size, "format version");
            result.format_url = read_string(input, result.file_size, "format URL");
            result.graph_profile = read_string(input, result.file_size, "graph profile");
            if (read_scalar<std::uint32_t>(input, "runtime magic") != kRuntimeMagic)
            {
                throw std::runtime_error("invalid BFSQRI runtime magic");
            }
            result.runtime_version = read_scalar<std::uint32_t>(input, "runtime version");
            if (result.runtime_version != 2u)
            {
                throw std::runtime_error("unsupported BFSQRI runtime version");
            }
            (void)read_scalar<std::uint64_t>(input, "runtime flags");
            result.table_offset = read_scalar<std::uint64_t>(input, "section table offset");
            const auto header_end_position = input.tellg();
            if (header_end_position < 0)
            {
                throw std::runtime_error("cannot determine BFSQRI header bounds");
            }
            const std::uint64_t header_end = static_cast<std::uint64_t>(header_end_position);
            constexpr std::uint64_t table_header_size = 16u;
            constexpr std::uint64_t entry_size = 40u;
            if (result.table_offset < header_end || result.table_offset > result.file_size ||
                result.file_size - result.table_offset < table_header_size ||
                result.table_offset >
                    static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
            {
                throw std::runtime_error("invalid BFSQRI section-table bounds");
            }
            input.seekg(static_cast<std::streamoff>(result.table_offset));
            if (!input || read_scalar<std::uint32_t>(input, "table magic") != kTableMagic ||
                read_scalar<std::uint32_t>(input, "table version") != 1u)
            {
                throw std::runtime_error("invalid BFSQRI section table");
            }
            result.section_count = read_scalar<std::uint64_t>(input, "section count");
            const std::uint64_t table_payload =
                result.file_size - result.table_offset - table_header_size;
            if (result.section_count > table_payload / entry_size ||
                result.section_count * entry_size != table_payload)
            {
                throw std::runtime_error("BFSQRI section table has invalid size or trailing bytes");
            }
            std::set<std::uint32_t> ids;
            std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
            ranges.reserve(static_cast<std::size_t>(result.section_count));
            for (std::uint64_t i = 0; i < result.section_count; ++i)
            {
                const std::uint32_t id = read_scalar<std::uint32_t>(input, "section id");
                const std::uint8_t codec = read_scalar<std::uint8_t>(input, "section codec");
                (void)read_scalar<std::uint8_t>(input, "section flags");
                (void)read_scalar<std::uint16_t>(input, "section reserved");
                const std::uint64_t offset = read_scalar<std::uint64_t>(input, "section offset");
                const std::uint64_t encoded =
                    read_scalar<std::uint64_t>(input, "section encoded size");
                const std::uint64_t decoded =
                    read_scalar<std::uint64_t>(input, "section decoded size");
                (void)read_scalar<std::uint64_t>(input, "section checksum");
                if (id == 0u || !ids.insert(id).second || codec > 2u || offset < header_end ||
                    offset > result.table_offset || encoded > result.table_offset - offset ||
                    (codec == 0u && encoded != decoded))
                {
                    throw std::runtime_error("invalid, duplicate, or out-of-bounds BFSQRI section");
                }
                if (encoded >
                        std::numeric_limits<std::uint64_t>::max() - result.encoded_section_bytes ||
                    decoded >
                        std::numeric_limits<std::uint64_t>::max() - result.decoded_section_bytes)
                {
                    throw std::runtime_error("BFSQRI section byte count overflow");
                }
                result.encoded_section_bytes += encoded;
                result.decoded_section_bytes += decoded;
                ranges.emplace_back(offset, offset + encoded);
            }
            std::sort(ranges.begin(), ranges.end());
            for (std::size_t i = 1; i < ranges.size(); ++i)
            {
                if (ranges[i].first < ranges[i - 1u].second)
                {
                    throw std::runtime_error("overlapping BFSQRI sections");
                }
            }
            return result;
        }

        std::string graph_node_name(const spqr_index::IndexedSpqrTree &index, std::uint32_t node)
        {
            if (node >= index.graph_node_count())
            {
                throw std::runtime_error("graph-node ordinal is out of range");
            }
            if (index.has_compact_numeric_graph_node_names() &&
                index.certificate_numeric_graph_node_name_valid(node))
            {
                const std::uint64_t value = index.graph_node_numeric_name_at(node);
                return index.uses_oriented_numeric_graph_node_names()
                           ? spqr_index::IndexedSpqrTree::oriented_numeric_graph_node_name(value)
                           : std::to_string(value);
            }
            const auto sparse = std::lower_bound(
                index.graph_node_string_names.begin(), index.graph_node_string_names.end(), node,
                [](const auto &item, std::uint32_t value) { return item.first < value; });
            if (sparse != index.graph_node_string_names.end() && sparse->first == node)
            {
                return sparse->second;
            }
            if (node < index.node_names.size())
                return index.name(index.node_names[node]);
            throw std::runtime_error("SPQRI graph-node name proof is incomplete");
        }

        struct IndexSummary
        {
            std::string graph_profile;
            std::uint64_t graph_nodes = 0;
            std::uint64_t graph_edges = 0;
            std::uint64_t components = 0;
            std::uint64_t blocks = 0;
            std::uint64_t tree_nodes = 0;
            std::uint64_t virtual_edges = 0;
            std::uint64_t real_edges = 0;
            std::uint64_t graph_self_loops = 0;
            std::string node_names_sha256;
            std::string graph_incidence_sha256;
            spqri_certificate::FastCertificate certificate;
        };

        IndexSummary summarize_index(const std::filesystem::path &path, std::uint32_t threads)
        {
            spqr_index::LoadOptions options;
            options.skip_graph_node_degrees = true;
            options.skip_macro_tree_cache = true;
            options.load_graph_components = true;
            options.strict_linear_direct = true;
            auto index = spqr_index::IndexedSpqrTree::load_binary(path.string(), options);
            IndexSummary result;
            result.graph_profile = spqr_index::canonical_graph_profile(index.graph_view);
            result.graph_nodes = index.graph_node_count();
            result.graph_edges = index.graph_edge_count();
            result.components = index.component_count();
            result.blocks = index.block_count();
            result.tree_nodes = index.tree_node_count();
            result.virtual_edges = index.virtual_edge_count();
            result.real_edges = index.real_edge_count();
            if (index.graph_edges.size() != result.graph_edges)
            {
                throw std::runtime_error("SPQRI graph-edge table is absent or has the wrong count");
            }

            Sha256 names;
            names.update_framed("bubblefinder-spqri-node-order/1.0.0");
            names.update_u64_be(result.graph_nodes);
            for (std::uint32_t node = 0; node < result.graph_nodes; ++node)
            {
                names.update_framed(graph_node_name(index, node));
            }
            result.node_names_sha256 = names.finish_hex();

            Sha256 graph;
            graph.update_framed("bubblefinder-spqri-graph-incidence/1.0.0");
            graph.update_u64_be(result.graph_nodes);
            graph.update_u64_be(result.graph_edges);
            for (std::size_t edge = 0; edge < index.graph_edges.size(); ++edge)
            {
                const auto endpoints = index.graph_edges[edge];
                if (endpoints.src >= result.graph_nodes || endpoints.dst >= result.graph_nodes)
                {
                    throw std::runtime_error("SPQRI graph edge endpoint is out of range");
                }
                if (endpoints.src == endpoints.dst)
                    ++result.graph_self_loops;
                graph.update_u64_be(edge);
                graph.update_u64_be(endpoints.src);
                graph.update_u64_be(endpoints.dst);
                graph.update_u64_be(edge < index.graph_edge_type_pairs.size()
                                        ? index.graph_edge_type_pairs[edge]
                                        : 0u);
                graph.update_u64_be(edge < index.graph_edge_multi_flags.size()
                                        ? index.graph_edge_multi_flags[edge]
                                        : 0u);
            }
            result.graph_incidence_sha256 = graph.finish_hex();
            result.certificate = spqri_certificate::fast_certificate_from_index(index, threads);
            return result;
        }

        struct CliOptions
        {
            std::filesystem::path gfa;
            std::filesystem::path spqri;
            std::filesystem::path output;
            std::filesystem::path temp_parent;
            std::string source_sha256;
            std::uint32_t threads = 1;
            std::size_t max_differences = 8;
        };

        std::uint64_t parse_u64(std::string_view value, const char *what)
        {
            std::uint64_t result = 0;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
            if (value.empty() || parsed.ec != std::errc() ||
                parsed.ptr != value.data() + value.size())
            {
                throw std::runtime_error(std::string("invalid ") + what);
            }
            return result;
        }

        bool valid_sha256(std::string_view value)
        {
            return value.size() == 64u &&
                   std::all_of(value.begin(), value.end(), [](unsigned char c)
                               { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
        }

        void usage()
        {
            std::cout << "Usage: BubbleFinder spqri-verify-fast -g SOURCE.gfa "
                         "-i INDEX.spqri -o RESULT.json --source-sha256 HEX "
                         "[-j THREADS] [--tmp-dir DIR] [--max-differences N]\n"
                      << "Recomputes the direct decomposition, validates the stored container "
                         "and compares exact per-block canonical SHA-256/Merkle summaries.\n";
        }

        CliOptions parse_options(int argc, char **argv, bool &help)
        {
            CliOptions options;
            help = false;
            for (int i = 2; i < argc; ++i)
            {
                const std::string option = argv[i] == nullptr ? "" : argv[i];
                auto value = [&](const char *what) -> std::string
                {
                    if (++i >= argc || argv[i] == nullptr)
                    {
                        throw std::runtime_error(std::string("missing ") + what);
                    }
                    return argv[i];
                };
                if (option == "-h" || option == "--help")
                {
                    help = true;
                }
                else if (option == "-g" || option == "--gfa")
                {
                    options.gfa = value("GFA path");
                }
                else if (option == "-i" || option == "--spqri")
                {
                    options.spqri = value("SPQRI path");
                }
                else if (option == "-o" || option == "--output")
                {
                    options.output = value("output path");
                }
                else if (option == "--source-sha256")
                {
                    options.source_sha256 = value("source SHA-256");
                }
                else if (option == "-j" || option == "--threads")
                {
                    const auto parsed = parse_u64(value("thread count"), "thread count");
                    if (parsed == 0 || parsed > 256u)
                    {
                        throw std::runtime_error("thread count must be in [1, 256]");
                    }
                    options.threads = static_cast<std::uint32_t>(parsed);
                }
                else if (option == "--tmp-dir")
                {
                    options.temp_parent = value("temporary directory");
                }
                else if (option == "--max-differences")
                {
                    const auto parsed =
                        parse_u64(value("maximum difference count"), "maximum difference count");
                    if (parsed > 1024u)
                    {
                        throw std::runtime_error("maximum difference count must be at most 1024");
                    }
                    options.max_differences = static_cast<std::size_t>(parsed);
                }
                else
                {
                    throw std::runtime_error("spqri-verify-fast does not recognize option: " +
                                             option);
                }
            }
            return options;
        }

        void write_all(int fd, std::string_view bytes)
        {
            while (!bytes.empty())
            {
                const ssize_t written = ::write(fd, bytes.data(), bytes.size());
                if (written < 0)
                {
                    if (errno == EINTR)
                        continue;
                    throw std::runtime_error("cannot write verification report: " +
                                             std::string(std::strerror(errno)));
                }
                bytes.remove_prefix(static_cast<std::size_t>(written));
            }
        }

        void publish_json(const std::filesystem::path &output, std::string_view json)
        {
            if (output.empty())
                throw std::runtime_error("missing result JSON path");
            std::filesystem::path parent = output.parent_path();
            if (parent.empty())
                parent = ".";
            std::string temporary = output.string() + ".tmp." + std::to_string(::getpid());
            const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                                  S_IRUSR | S_IWUSR);
            if (fd < 0)
            {
                throw std::runtime_error("cannot create verification report temporary: " +
                                         std::string(std::strerror(errno)));
            }
            try
            {
                write_all(fd, json);
                if (::fsync(fd) != 0)
                {
                    throw std::runtime_error("cannot fsync verification report");
                }
                if (::close(fd) != 0)
                {
                    throw std::runtime_error("cannot close verification report");
                }
                if (::link(temporary.c_str(), output.c_str()) != 0)
                {
                    throw std::runtime_error(
                        "cannot publish verification report without replacement: " +
                        std::string(std::strerror(errno)));
                }
                ::unlink(temporary.c_str());
                const int parent_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
                if (parent_fd < 0 || ::fsync(parent_fd) != 0)
                {
                    if (parent_fd >= 0)
                        ::close(parent_fd);
                    throw std::runtime_error("cannot fsync verification report directory");
                }
                ::close(parent_fd);
            }
            catch (...)
            {
                ::close(fd);
                ::unlink(temporary.c_str());
                throw;
            }
        }

        class TempDirectory
        {
          public:
            explicit TempDirectory(const std::filesystem::path &parent)
            {
                std::filesystem::create_directories(parent);
                std::string pattern = (parent / ".spqri-verify-fast.XXXXXX").string();
                std::vector<char> bytes(pattern.begin(), pattern.end());
                bytes.push_back('\0');
                char *created = ::mkdtemp(bytes.data());
                if (created == nullptr)
                {
                    throw std::runtime_error("cannot create private verification directory: " +
                                             std::string(std::strerror(errno)));
                }
                path_ = created;
            }
            ~TempDirectory()
            {
                std::error_code ignored;
                std::filesystem::remove_all(path_, ignored);
            }
            const std::filesystem::path &path() const { return path_; }

          private:
            std::filesystem::path path_;
        };

        void run_child(const std::vector<std::string> &arguments)
        {
            std::vector<char *> argv;
            argv.reserve(arguments.size() + 1u);
            for (const auto &argument : arguments)
            {
                argv.push_back(const_cast<char *>(argument.c_str()));
            }
            argv.push_back(nullptr);
            const pid_t child = ::fork();
            if (child < 0)
                throw std::runtime_error("cannot fork direct verifier");
            if (child == 0)
            {
                ::execvp(argv[0], argv.data());
                _exit(127);
            }
            int status = 0;
            while (::waitpid(child, &status, 0) < 0)
            {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error("cannot wait for direct verifier");
            }
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
            {
                throw std::runtime_error("direct GFA decomposition failed with child status " +
                                         std::to_string(status));
            }
        }

        bool same_counts(const IndexSummary &left, const IndexSummary &right)
        {
            return std::tie(
                       left.graph_nodes, left.graph_edges, left.components, left.blocks,
                       left.tree_nodes, left.virtual_edges, left.real_edges, left.graph_self_loops,
                       left.certificate.raw_real_edges, left.certificate.block_owned_real_edges,
                       left.certificate.tree_owned_real_edges,
                       left.certificate.residual_component_real_edges,
                       left.certificate.raw_tree_incidences, left.certificate.self_loop_real_edges,
                       left.certificate.scientific_non_loop_real_edges) ==
                   std::tie(right.graph_nodes, right.graph_edges, right.components, right.blocks,
                            right.tree_nodes, right.virtual_edges, right.real_edges,
                            right.graph_self_loops, right.certificate.raw_real_edges,
                            right.certificate.block_owned_real_edges,
                            right.certificate.tree_owned_real_edges,
                            right.certificate.residual_component_real_edges,
                            right.certificate.raw_tree_incidences,
                            right.certificate.self_loop_real_edges,
                            right.certificate.scientific_non_loop_real_edges);
        }

        bool same_block(const spqri_certificate::FastBlockDigest &left,
                        const spqri_certificate::FastBlockDigest &right)
        {
            return std::tie(left.block_id, left.original_vertex_count, left.original_edge_count,
                            left.s_count, left.p_count, left.r_count, left.tree_edge_count,
                            left.semantic_sha256) ==
                   std::tie(right.block_id, right.original_vertex_count, right.original_edge_count,
                            right.s_count, right.p_count, right.r_count, right.tree_edge_count,
                            right.semantic_sha256);
        }

        std::vector<std::string> first_differences(const IndexSummary &direct,
                                                   const IndexSummary &reload, std::size_t limit)
        {
            std::vector<std::string> result;
            const auto append = [&](std::string value)
            {
                if (result.size() < limit)
                    result.push_back(std::move(value));
            };
            if (direct.graph_profile != reload.graph_profile)
                append("graph_profile");
            if (!same_counts(direct, reload))
                append("counts");
            if (direct.node_names_sha256 != reload.node_names_sha256)
                append("node_names_sha256");
            if (direct.graph_incidence_sha256 != reload.graph_incidence_sha256)
                append("graph_incidence_sha256");
            if (direct.certificate.ownership_sha256 != reload.certificate.ownership_sha256)
                append("ownership_sha256");
            if (direct.certificate.legacy_semantic_sha256 !=
                reload.certificate.legacy_semantic_sha256)
                append("legacy_semantic_sha256");
            if (direct.certificate.ordered_merkle_sha256 !=
                reload.certificate.ordered_merkle_sha256)
                append("ordered_merkle_sha256");
            std::size_t i = 0;
            std::size_t j = 0;
            const auto &a = direct.certificate.blocks;
            const auto &b = reload.certificate.blocks;
            while (result.size() < limit && (i < a.size() || j < b.size()))
            {
                if (i == a.size())
                {
                    append("block_missing_direct:" + b[j++].block_id);
                }
                else if (j == b.size())
                {
                    append("block_missing_reload:" + a[i++].block_id);
                }
                else if (a[i].block_id < b[j].block_id)
                {
                    append("block_missing_reload:" + a[i++].block_id);
                }
                else if (b[j].block_id < a[i].block_id)
                {
                    append("block_missing_direct:" + b[j++].block_id);
                }
                else
                {
                    if (!same_block(a[i], b[j]))
                    {
                        append("block_mismatch:" + a[i].block_id);
                    }
                    ++i;
                    ++j;
                }
            }
            return result;
        }

        void write_container_json(std::ostream &out, const ContainerInspection &container)
        {
            out << "{\"magic_hex\":\"4246535152490100\",\"version\":" << container.version
                << ",\"runtime_version\":" << container.runtime_version
                << ",\"file_size_bytes\":" << container.file_size
                << ",\"table_offset\":" << container.table_offset
                << ",\"section_count\":" << container.section_count
                << ",\"encoded_section_bytes\":" << container.encoded_section_bytes
                << ",\"decoded_section_bytes\":" << container.decoded_section_bytes
                << ",\"format_version\":" << json_string(container.format_version)
                << ",\"graph_profile\":" << json_string(container.graph_profile) << '}';
        }

        void write_summary_json(std::ostream &out, const IndexSummary &summary)
        {
            out << "{\"graph_profile\":" << json_string(summary.graph_profile)
                << ",\"counts\":{\"graph_nodes\":" << summary.graph_nodes
                << ",\"graph_edges\":" << summary.graph_edges
                << ",\"components\":" << summary.components << ",\"blocks\":" << summary.blocks
                << ",\"certified_blocks\":" << summary.certificate.blocks.size()
                << ",\"tree_nodes\":" << summary.tree_nodes
                << ",\"virtual_edges\":" << summary.virtual_edges
                << ",\"real_edges\":" << summary.real_edges
                << ",\"graph_self_loops\":" << summary.graph_self_loops
                << ",\"block_owned_real_edges\":" << summary.certificate.block_owned_real_edges
                << ",\"tree_owned_real_edges\":" << summary.certificate.tree_owned_real_edges
                << ",\"residual_component_real_edges\":"
                << summary.certificate.residual_component_real_edges
                << ",\"raw_tree_incidences\":" << summary.certificate.raw_tree_incidences
                << ",\"self_loop_real_edges\":" << summary.certificate.self_loop_real_edges
                << ",\"scientific_non_loop_real_edges\":"
                << summary.certificate.scientific_non_loop_real_edges
                << "},\"structural_diagnostics\":{\"virtual_incidences_checked\":"
                << summary.certificate.virtual_incidences_checked
                << ",\"self_loop_twin_index_adjustments\":"
                << summary.certificate.self_loop_twin_index_adjustments
                << ",\"first_self_loop_twin_index_adjustment\":";
            if (summary.certificate.first_self_loop_twin_index_adjustment)
            {
                const auto &diagnostic = *summary.certificate.first_self_loop_twin_index_adjustment;
                out << "{\"block_index\":" << diagnostic.block_index
                    << ",\"tree_node_index\":" << diagnostic.tree_node_index
                    << ",\"tree_virtual_position\":" << diagnostic.tree_virtual_position
                    << ",\"virtual_edge_index\":" << diagnostic.virtual_edge_index
                    << ",\"twin_tree_node_index\":" << diagnostic.twin_tree_node_index
                    << ",\"raw_twin_real_edge_count\":" << diagnostic.raw_twin_real_edge_count
                    << ",\"scientific_twin_real_edge_count\":"
                    << diagnostic.scientific_twin_real_edge_count
                    << ",\"twin_virtual_position\":" << diagnostic.twin_virtual_position
                    << ",\"legacy_raw_twin_edge_index\":" << diagnostic.legacy_raw_twin_edge_index
                    << ",\"reconstructed_twin_edge_index\":"
                    << diagnostic.reconstructed_twin_edge_index << '}';
            }
            else
            {
                out << "null";
            }
            out << "},\"digests\":{\"node_names_sha256\":" << json_string(summary.node_names_sha256)
                << ",\"graph_incidence_sha256\":" << json_string(summary.graph_incidence_sha256)
                << ",\"ownership_sha256\":" << json_string(summary.certificate.ownership_sha256)
                << ",\"legacy_semantic_sha256\":"
                << json_string(summary.certificate.legacy_semantic_sha256)
                << ",\"ordered_merkle_sha256\":"
                << json_string(summary.certificate.ordered_merkle_sha256) << "}}";
        }

        std::string make_report(const CliOptions &options, std::string_view actual_source_sha,
                                const ContainerInspection &direct_container,
                                const ContainerInspection &reload_container,
                                const IndexSummary &direct, const IndexSummary &reload)
        {
            const bool profile_equal = direct.graph_profile == reload.graph_profile;
            const bool counts_equal = same_counts(direct, reload);
            const bool names_equal = direct.node_names_sha256 == reload.node_names_sha256;
            const bool graph_equal = direct.graph_incidence_sha256 == reload.graph_incidence_sha256;
            const bool ownership_equal =
                direct.certificate.ownership_sha256 == reload.certificate.ownership_sha256;
            const bool legacy_equal = direct.certificate.legacy_semantic_sha256 ==
                                      reload.certificate.legacy_semantic_sha256;
            const bool merkle_equal = direct.certificate.ordered_merkle_sha256 ==
                                      reload.certificate.ordered_merkle_sha256;
            const auto differences = first_differences(direct, reload, options.max_differences);
            const bool equal = profile_equal && counts_equal && names_equal && graph_equal &&
                               ownership_equal && legacy_equal && merkle_equal &&
                               differences.empty();
            std::ostringstream out;
            out << "{\"schema\":\"bubblefinder-spqri-fast-verification/1.0.0\","
                   "\"report_version\":\"1\",\"completed\":true,"
                   "\"verdict\":"
                << json_string(equal ? "equal" : "different")
                << ",\"exact_scientific_contract\":true,"
                   "\"ordered_non_commutative_merkle\":true,"
                   "\"source\":{\"gfa\":"
                << json_string(options.gfa.string())
                << ",\"spqri\":" << json_string(options.spqri.string())
                << ",\"expected_sha256\":" << json_string(options.source_sha256)
                << ",\"actual_sha256\":" << json_string(actual_source_sha)
                << ",\"sha256_equal\":true},\"threads\":" << options.threads
                << ",\"containers\":{\"direct\":";
            write_container_json(out, direct_container);
            out << ",\"reload\":";
            write_container_json(out, reload_container);
            out << "},\"direct\":";
            write_summary_json(out, direct);
            out << ",\"reload\":";
            write_summary_json(out, reload);
            out << ",\"comparison\":{\"graph_profile_equal\":" << (profile_equal ? "true" : "false")
                << ",\"counts_equal\":" << (counts_equal ? "true" : "false")
                << ",\"node_names_equal\":" << (names_equal ? "true" : "false")
                << ",\"graph_incidence_equal\":" << (graph_equal ? "true" : "false")
                << ",\"ownership_equal\":" << (ownership_equal ? "true" : "false")
                << ",\"legacy_certificate_equal\":" << (legacy_equal ? "true" : "false")
                << ",\"ordered_merkle_equal\":" << (merkle_equal ? "true" : "false")
                << "},\"first_differences\":[";
            for (std::size_t i = 0; i < differences.size(); ++i)
            {
                if (i != 0)
                    out << ',';
                out << json_string(differences[i]);
            }
            out << "]}\n";
            return out.str();
        }

        class SummaryStageError : public std::runtime_error
        {
          public:
            SummaryStageError(std::string role, std::filesystem::path path, std::string cause)
                : std::runtime_error("cannot summarize " + role + " SPQRI: " + cause),
                  role_(std::move(role)), path_(std::move(path)), cause_(std::move(cause))
            {
            }
            const std::string &role() const noexcept { return role_; }
            const std::filesystem::path &path() const noexcept { return path_; }
            const std::string &cause() const noexcept { return cause_; }

          private:
            std::string role_;
            std::filesystem::path path_;
            std::string cause_;
        };

        IndexSummary summarize_index_for_role(const std::filesystem::path &path,
                                              std::uint32_t threads, const char *role)
        {
            try
            {
                return summarize_index(path, threads);
            }
            catch (const std::exception &error)
            {
                throw SummaryStageError(role, path, error.what());
            }
        }

        std::string failure_report(const std::exception &error)
        {
            std::ostringstream out;
            out << "{\"schema\":\"bubblefinder-spqri-fast-verification/1.0.0\","
                   "\"report_version\":\"1\",\"completed\":false,"
                   "\"verdict\":\"error\",\"error\":"
                << json_string(error.what()) << ",\"diagnostic\":";
            if (const auto *stage = dynamic_cast<const SummaryStageError *>(&error))
            {
                out << "{\"stage\":\"semantic_summary\",\"container_role\":"
                    << json_string(stage->role())
                    << ",\"path\":" << json_string(stage->path().string())
                    << ",\"cause\":" << json_string(stage->cause()) << '}';
            }
            else
            {
                out << "{\"stage\":\"setup_creation_or_publication\","
                       "\"container_role\":null,\"path\":null,\"cause\":"
                    << json_string(error.what()) << '}';
            }
            out << "}\n";
            return out.str();
        }

        int run(const CliOptions &options, const char *executable)
        {
            if (options.gfa.empty() || options.spqri.empty() || options.output.empty() ||
                !valid_sha256(options.source_sha256))
            {
                throw std::runtime_error(
                    "spqri-verify-fast requires GFA, SPQRI, output and lowercase source SHA-256");
            }
            if (std::filesystem::exists(options.output))
            {
                throw std::runtime_error("spqri-verify-fast refuses to replace its result JSON");
            }
            if (spqr_partition_index::is_partitioned(options.spqri.string()))
            {
                throw std::runtime_error(
                    "partitioned .spqri is outside the exact unpartitioned certificate contract");
            }
            const std::string actual_source_sha = sha256_file_hex(options.gfa);
            if (actual_source_sha != options.source_sha256)
            {
                throw std::runtime_error("source SHA-256 mismatch: expected " +
                                         options.source_sha256 + ", observed " + actual_source_sha);
            }
            const ContainerInspection reload_container = inspect_container(options.spqri);

            std::filesystem::path temp_parent = options.temp_parent;
            if (temp_parent.empty())
            {
                temp_parent = options.output.parent_path();
                if (temp_parent.empty())
                    temp_parent = ".";
            }
            TempDirectory temporary(temp_parent);
            const auto direct_path = temporary.path() / "direct.spqri";
            const auto sidecar_path = temporary.path() / "direct.live.json";
            run_child({executable == nullptr ? "BubbleFinder" : executable, "spqri-create", "-g",
                       options.gfa.string(), "-o", direct_path.string(), "-j",
                       std::to_string(options.threads), "--progress-sidecar", sidecar_path.string(),
                       "--watchdog-mode", "pilot", "--watchdog-ceiling-seconds", "259200",
                       "--source-sha256", options.source_sha256, "--no-spqr-haplotypes"});
            const ContainerInspection direct_container = inspect_container(direct_path);

            // Each call loads and frees one index, so both are never in memory at once
            const IndexSummary direct =
                summarize_index_for_role(direct_path, options.threads, "direct");
            const IndexSummary reload =
                summarize_index_for_role(options.spqri, options.threads, "reload");
            const std::string report = make_report(options, actual_source_sha, direct_container,
                                                   reload_container, direct, reload);
            const bool equal = report.find("\"verdict\":\"equal\"") != std::string::npos;
            publish_json(options.output, report);
            return equal ? 0 : 2;
        }

    }

    int maybe_run_cli(int argc, char **argv)
    {
        if (argc < 2 || argv[1] == nullptr || std::strcmp(argv[1], "spqri-verify-fast") != 0)
        {
            return -1;
        }
        CliOptions options;
        try
        {
            bool help = false;
            options = parse_options(argc, argv, help);
            if (help)
            {
                usage();
                return 0;
            }
            return run(options, argc > 0 ? argv[0] : nullptr);
        }
        catch (const std::exception &error)
        {
            if (!options.output.empty() && !std::filesystem::exists(options.output))
            {
                try
                {
                    publish_json(options.output, failure_report(error));
                }
                catch (const std::exception &publication_error)
                {
                    std::cerr << "spqri-verify-fast report error: " << publication_error.what()
                              << '\n';
                }
            }
            std::cerr << "spqri-verify-fast: " << error.what() << '\n';
            return 2;
        }
    }

}
