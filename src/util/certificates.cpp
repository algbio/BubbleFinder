// Certificates check that SPQR trees are right without trusting the code that built them. A certificate is a
// SHA 256 hash of the SPQR trees written in one standard form, so it does not depend on node ids or on the order the
// trees were built in. Two runs, two builders or two .spqri files give the same certificate only when they hold the
// same SPQR trees.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "util/spqr_canonical_certificate.hpp"
#include "util/safe_files.hpp"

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
            std::set<std::string> original_vertices;
        };

        std::string local_node_label(const TreeNode &node, std::uint32_t threads)
        {
            std::vector<std::string> vertices = node.original_vertices;
            deterministic_parallel::sort(vertices.begin(), vertices.end(), threads, std::less<>{},
                                         kParallelChunkItems);
            if (std::adjacent_find(vertices.begin(), vertices.end()) != vertices.end())
            {
                throw std::invalid_argument("duplicate original vertex in an SPQR tree node");
            }

            std::vector<std::string> real_edges;
            std::vector<std::string> virtual_edges;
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
                        const std::string *first = &edge.first;
                        const std::string *second = &edge.second;
                        if (*second < *first)
                            std::swap(first, second);
                        std::string encoded;
                        append_framed(encoded, *first);
                        append_framed(encoded, *second);
                        if (edge.original_edge_id.has_value())
                        {
                            real_edges[real++] = std::move(encoded);
                        }
                        else
                        {
                            virtual_edges[virtual_edge++] = std::move(encoded);
                        }
                    }
                });
            deterministic_parallel::sort(real_edges.begin(), real_edges.end(), threads,
                                         std::less<>{}, kParallelChunkItems);
            deterministic_parallel::sort(virtual_edges.begin(), virtual_edges.end(), threads,
                                         std::less<>{}, kParallelChunkItems);

            std::string label;
            append_framed(label, kind_name(node.kind));
            for (const auto &vertex : vertices)
            {
                append_framed(label, vertex);
            }
            label.push_back('\0');
            for (const auto &edge : real_edges)
            {
                append_framed(label, edge);
            }
            label.push_back('\1');
            for (const auto &edge : virtual_edges)
            {
                append_framed(label, edge);
            }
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

            std::unordered_map<std::uint64_t, std::size_t> node_by_id;
            for (std::size_t index = 0; index < block.tree_nodes.size(); ++index)
            {
                if (!node_by_id.emplace(block.tree_nodes[index].backend_id, index).second)
                {
                    throw std::invalid_argument("duplicate backend SPQR node id");
                }
            }

            std::unordered_map<std::uint64_t, Pole> originals;
            for (const auto &edge : block.original_edges)
            {
                if (edge.first.empty() || edge.second.empty() || edge.first == edge.second)
                {
                    throw std::invalid_argument(
                        "original block edges must have distinct named endpoints");
                }
                if (!originals.emplace(edge.id, pole(edge.first, edge.second)).second)
                {
                    throw std::invalid_argument("duplicate original block edge id");
                }
            }

            PreparedBlock result;
            result.local_labels.resize(block.tree_nodes.size());
            result.adjacency.resize(block.tree_nodes.size());
            std::set<std::uint64_t> seen_real_edges;
            for (std::size_t node_index = 0; node_index < block.tree_nodes.size(); ++node_index)
            {
                const auto &node = block.tree_nodes[node_index];
                for (const auto &vertex : node.original_vertices)
                {
                    result.original_vertices.insert(vertex);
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
                    const auto edge_pole = pole(edge.first, edge.second);
                    if (real)
                    {
                        const auto original = originals.find(*edge.original_edge_id);
                        if (original == originals.end() || original->second != edge_pole)
                        {
                            throw std::invalid_argument(
                                "real skeleton edge does not match original edge");
                        }
                        if (!seen_real_edges.insert(*edge.original_edge_id).second)
                        {
                            throw std::invalid_argument(
                                "original edge occurs in more than one skeleton");
                        }
                        continue;
                    }

                    const auto twin_node = node_by_id.find(*edge.twin_node_id);
                    if (twin_node == node_by_id.end())
                    {
                        throw std::invalid_argument("virtual edge references an unknown SPQR node");
                    }
                    const auto &twin_edges = block.tree_nodes[twin_node->second].skeleton_edges;
                    if (*edge.twin_edge_index >= twin_edges.size())
                    {
                        throw std::invalid_argument("virtual edge twin index is out of range");
                    }
                    const auto &twin = twin_edges[*edge.twin_edge_index];
                    if (twin.original_edge_id.has_value() || !twin.twin_node_id.has_value() ||
                        !twin.twin_edge_index.has_value() ||
                        *twin.twin_node_id != node.backend_id ||
                        *twin.twin_edge_index != edge_index ||
                        pole(twin.first, twin.second) != edge_pole)
                    {
                        throw std::invalid_argument("virtual edge twin relation is not reciprocal");
                    }
                    if (twin_node->second == node_index)
                    {
                        throw std::invalid_argument("SPQR virtual edge cannot be a self-loop");
                    }
                    if (node.backend_id < *edge.twin_node_id)
                    {
                        result.adjacency[node_index].push_back({twin_node->second, edge_pole});
                        result.adjacency[twin_node->second].push_back({node_index, edge_pole});
                    }
                }
            }

            if (seen_real_edges.size() != originals.size())
            {
                throw std::invalid_argument(
                    "real skeleton edges do not partition original block edges");
            }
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

    }

    BlockCertificate canonicalize_block(const Block &block, std::uint32_t threads)
    {
        const auto prepared = prepare(block, threads);
        BlockCertificate item;
        item.block_id = block.block_id;
        item.original_vertex_count = prepared.original_vertices.size();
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
        std::set<Pole> separation_pairs;
        for (std::size_t node = 0; node < prepared.adjacency.size(); ++node)
        {
            for (const auto &arc : prepared.adjacency[node])
            {
                if (node >= arc.neighbor)
                    continue;
                auto first_hash = sha256_hex(prepared.local_labels[node]);
                auto second_hash = sha256_hex(prepared.local_labels[arc.neighbor]);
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

    Certificate canonicalize_block_certificates(std::vector<BlockCertificate> blocks)
    {
        std::set<std::string> block_ids;
        std::vector<std::string> global_records;
        global_records.reserve(blocks.size());
        for (const auto &item : blocks)
        {
            if (!block_ids.insert(item.block_id).second)
            {
                throw std::invalid_argument("duplicate SPQR block id");
            }
            std::string global;
            append_framed(global, item.block_id);
            append_framed(global, item.semantic_sha256);
            append_framed(global, std::to_string(item.original_vertex_count));
            append_framed(global, std::to_string(item.original_edge_count));
            append_framed(global, std::to_string(item.s_count));
            append_framed(global, std::to_string(item.p_count));
            append_framed(global, std::to_string(item.r_count));
            append_framed(global, std::to_string(item.tree_edge_count));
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

    void write_certificate_json_value(std::ostream &stream, const Certificate &certificate)
    {
        stream << "{\"schema\":" << json_string(kSchema)
               << ",\"semantic_sha256\":" << json_string(certificate.semantic_sha256)
               << ",\"blocks\":[";
        for (std::size_t index = 0; index < certificate.blocks.size(); ++index)
        {
            if (index != 0)
            {
                stream << ',';
            }
            const auto &block = certificate.blocks[index];
            stream << "{\"block_id\":" << json_string(block.block_id)
                   << ",\"original_vertex_count\":" << block.original_vertex_count
                   << ",\"original_edge_count\":" << block.original_edge_count
                   << ",\"s_count\":" << block.s_count << ",\"p_count\":" << block.p_count
                   << ",\"r_count\":" << block.r_count
                   << ",\"tree_edge_count\":" << block.tree_edge_count
                   << ",\"semantic_sha256\":" << json_string(block.semantic_sha256)
                   << ",\"virtual_incidences\":[";
            for (std::size_t incidence = 0; incidence < block.virtual_incidences.size();
                 ++incidence)
            {
                if (incidence != 0)
                {
                    stream << ',';
                }
                const auto &item = block.virtual_incidences[incidence];
                stream << "{\"separator\":[" << json_string(item.first) << ','
                       << json_string(item.second) << "],\"incident_node_sha256\":["
                       << json_string(item.first_node_sha256) << ','
                       << json_string(item.second_node_sha256) << "]}";
            }
            stream << "],\"separation_pairs\":[";
            for (std::size_t separator = 0; separator < block.separation_pairs.size(); ++separator)
            {
                if (separator != 0)
                {
                    stream << ',';
                }
                stream << '[' << json_string(block.separation_pairs[separator].first) << ','
                       << json_string(block.separation_pairs[separator].second) << ']';
            }
            stream << "]}";
        }
        stream << "]}";
        if (!stream)
        {
            throw std::runtime_error("SPQR certificate JSON write failed");
        }
    }

}
