// Builds a .spqri index from a graph, one block at a time.
// Only the part being built needs its SPQR trees in memory.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <streambuf>
#include <unordered_map>
#include <utility>

#include "util/spqri_builder.hpp"
#include "spqr_tree.h"
#include "util/spqr_partition_index.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/index_haplotypes.hpp"
#include "util/spqr_index.hpp"
#include "util/spqr64_bubbles.hpp"
#include "util/spqr64_index_reader.hpp"
#include "util/safe_files.hpp"

// Builds the .spqri index from a GFA or GBZ graph.
// Each part of the graph gets its blocks and SPQR trees, and big parts use 64 bit ids.
namespace spqr_index
{
    namespace
    {

        struct DraftTreeNode
        {
            std::uint8_t type = 0;
            std::vector<std::uint32_t> nodes;
            std::vector<std::uint32_t> edges;
        };

        struct DraftVirtualEdge
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint32_t pole1 = 0;
            std::uint32_t pole2 = 0;
        };

        struct BlockDraft
        {
            std::vector<std::uint32_t> nodes;
            std::vector<std::uint32_t> loose_edges;
            std::vector<DraftTreeNode> tree_nodes;
            std::vector<DraftVirtualEdge> virtual_edges;
        };

        class VectorBuffer : public std::streambuf
        {
          public:
            explicit VectorBuffer(std::vector<std::uint8_t> &bytes) : bytes_(bytes) {}

          protected:
            std::streamsize xsputn(const char *data, std::streamsize size) override
            {
                if (size <= 0)
                    return 0;
                const std::size_t count = static_cast<std::size_t>(size);
                if (position_ > std::numeric_limits<std::size_t>::max() - count)
                {
                    throw std::overflow_error("SPQR fragment is too large");
                }
                const std::size_t end = position_ + count;
                if (end > bytes_.size())
                    bytes_.resize(end);
                std::memcpy(bytes_.data() + position_, data, count);
                position_ = end;
                return size;
            }

            int_type overflow(int_type value) override
            {
                if (traits_type::eq_int_type(value, traits_type::eof()))
                {
                    return traits_type::not_eof(value);
                }
                const char byte = traits_type::to_char_type(value);
                return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
            }

            pos_type seekoff(off_type offset, std::ios_base::seekdir direction,
                             std::ios_base::openmode mode) override
            {
                if ((mode & std::ios_base::out) == 0)
                    return pos_type(off_type(-1));
                std::int64_t base = 0;
                if (direction == std::ios_base::cur)
                {
                    base = static_cast<std::int64_t>(position_);
                }
                else if (direction == std::ios_base::end)
                {
                    base = static_cast<std::int64_t>(bytes_.size());
                }
                if ((offset < 0 && base < -offset) ||
                    (offset > 0 &&
                     static_cast<std::uint64_t>(offset) >
                         std::numeric_limits<std::size_t>::max() - static_cast<std::size_t>(base)))
                {
                    return pos_type(off_type(-1));
                }
                position_ = static_cast<std::size_t>(base + offset);
                return pos_type(position_);
            }

            pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
            {
                if ((mode & std::ios_base::out) == 0 || position < 0)
                {
                    return pos_type(off_type(-1));
                }
                position_ = static_cast<std::size_t>(position);
                return position;
            }

          private:
            std::vector<std::uint8_t> &bytes_;
            std::size_t position_ = 0;
        };

        std::uint32_t checked_u32(std::uint64_t value, const char *what)
        {
            if (value > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::uint32_t>(value);
        }

        std::size_t checked_size(std::uint64_t value, const char *what)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::size_t>(value);
        }

        void add_count(std::uint64_t &total, std::uint64_t value, const char *what)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                throw std::overflow_error(what);
            }
            total += value;
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *what)
        {
            add_count(left, right, what);
            return left;
        }

        std::uint64_t checked_multiply(std::uint64_t value, std::uint64_t factor, const char *what)
        {
            if (factor != 0 && value > std::numeric_limits<std::uint64_t>::max() / factor)
            {
                throw std::overflow_error(what);
            }
            return value * factor;
        }

        template <class Function>
        void parallel_ranges(std::size_t count, std::uint32_t threads, Function &&function)
        {
            const std::size_t workers =
                std::max<std::size_t>(1, std::min<std::size_t>(threads, count));
            std::exception_ptr error;
            std::mutex error_mutex;
            util::thread_group pool;
            pool.reserve(workers);
            const std::size_t base = count / workers;
            const std::size_t extra = count % workers;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const std::size_t begin = base * worker + std::min(worker, extra);
                const std::size_t end = begin + base + (worker < extra);
                pool.emplace_back(
                    [&, begin, end]()
                    {
                        try
                        {
                            function(begin, end);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error)
                                error = std::current_exception();
                        }
                    });
            }
            for (auto &thread : pool)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        struct NodePair
        {
            std::uint64_t first = 0;
            std::uint64_t second = 0;

            bool operator==(const NodePair &other) const noexcept
            {
                return first == other.first && second == other.second;
            }
        };

        std::uint16_t pair_digit(const NodePair &pair, unsigned pass, bool wide_ids)
        {
            if (wide_ids)
            {
                const std::uint64_t value = pass < 4 ? pair.second : pair.first;
                return static_cast<std::uint16_t>(value >> ((pass & 3) * 16));
            }
            switch (pass)
            {
            case 0:
                return static_cast<std::uint16_t>(pair.second);
            case 1:
                return static_cast<std::uint16_t>(pair.second >> 16);
            case 2:
                return static_cast<std::uint16_t>(((pair.second >> 32) & 0xffu) |
                                                  ((pair.first & 0xffu) << 8));
            case 3:
                return static_cast<std::uint16_t>(pair.first >> 8);
            default:
                return static_cast<std::uint16_t>(pair.first >> 24);
            }
        }

        template <class PairAt>
        std::vector<std::uint64_t> sort_by_node_pair(std::size_t count, std::uint32_t threads,
                                                     bool wide_ids, PairAt &&pair_at)
        {
            if (count == 0)
                return {};

            constexpr std::size_t radix = std::size_t(1) << 16;
            const std::size_t workers =
                std::max<std::size_t>(1, std::min<std::size_t>(threads, count));
            if (workers > std::numeric_limits<std::size_t>::max() / radix)
            {
                throw std::overflow_error("too many wide SPQR radix workers");
            }
            std::vector<std::uint64_t> order(count);
            std::vector<std::uint64_t> scratch(count);
            parallel_ranges(count, threads,
                            [&](std::size_t begin, std::size_t end) {
                                std::iota(order.begin() + begin, order.begin() + end,
                                          static_cast<std::uint64_t>(begin));
                            });

            std::vector<std::uint64_t> positions(workers * radix);
            const std::size_t range_size = count / workers;
            const std::size_t extra = count % workers;
            const auto range_for = [range_size, extra](std::size_t worker)
            {
                const std::size_t begin = range_size * worker + std::min(worker, extra);
                const std::size_t end = begin + range_size + (worker < extra);
                return std::make_pair(begin, end);
            };

            const unsigned passes = wide_ids ? 8 : 5;
            for (unsigned pass = 0; pass != passes; ++pass)
            {
                parallel_ranges(workers, static_cast<std::uint32_t>(workers),
                                [&](std::size_t worker_begin, std::size_t worker_end)
                                {
                                    for (std::size_t worker = worker_begin; worker < worker_end;
                                         ++worker)
                                    {
                                        auto *bins = positions.data() + worker * radix;
                                        std::fill(bins, bins + radix, 0);
                                        const auto [begin, end] = range_for(worker);
                                        for (std::size_t i = begin; i < end; ++i)
                                        {
                                            ++bins[pair_digit(pair_at(order[i]), pass, wide_ids)];
                                        }
                                    }
                                });

                std::uint64_t next = 0;
                for (std::size_t bucket = 0; bucket < radix; ++bucket)
                {
                    std::uint64_t bucket_total = 0;
                    for (std::size_t worker = 0; worker < workers; ++worker)
                    {
                        bucket_total += positions[worker * radix + bucket];
                    }
                    std::uint64_t start = next;
                    next += bucket_total;
                    for (std::size_t worker = 0; worker < workers; ++worker)
                    {
                        auto &position = positions[worker * radix + bucket];
                        const std::uint64_t size = position;
                        position = start;
                        start += size;
                    }
                }

                parallel_ranges(
                    workers, static_cast<std::uint32_t>(workers),
                    [&](std::size_t worker_begin, std::size_t worker_end)
                    {
                        for (std::size_t worker = worker_begin; worker < worker_end; ++worker)
                        {
                            auto *bins = positions.data() + worker * radix;
                            const auto [begin, end] = range_for(worker);
                            for (std::size_t i = begin; i < end; ++i)
                            {
                                const std::uint64_t edge = order[i];
                                scratch[static_cast<std::size_t>(
                                    bins[pair_digit(pair_at(edge), pass, wide_ids)]++)] = edge;
                            }
                        }
                    });
                order.swap(scratch);
            }
            return order;
        }

        void orient_node_names(gfa_wide::Graph &graph, std::uint64_t source_nodes)
        {
            if (graph.has_numeric_node_names())
            {
                const std::uint64_t base = graph.numeric_name_base();
                if (source_nodes != 0)
                {
                    checked_add(
                        checked_multiply(checked_add(base, source_nodes - 1,
                                                     "oriented graph numeric name overflow"),
                                         2, "oriented graph numeric name overflow"),
                        1, "oriented graph numeric name overflow");
                }
                graph.set_dense_numeric_names(
                    checked_multiply(base, 2, "oriented graph numeric name overflow"));
                return;
            }
            const std::size_t source_count = checked_size(source_nodes, "too many oriented names");
            if (graph.node_name_offsets.size() != source_count + 1 ||
                graph.node_name_offsets.front() != 0 ||
                graph.node_name_offsets.back() != graph.node_name_bytes.size())
            {
                throw std::runtime_error("invalid oriented graph name table");
            }
            auto old_offsets = std::move(graph.node_name_offsets);
            auto old_bytes = std::move(graph.node_name_bytes);
            const std::size_t output_count =
                checked_size(checked_multiply(source_nodes, 2, "too many oriented names"),
                             "too many oriented names");
            graph.node_name_offsets.resize(output_count + 1);
            graph.node_name_bytes.reserve(checked_size(
                checked_add(checked_multiply(old_bytes.size(), 2, "oriented names are too large"),
                            output_count, "oriented names are too large"),
                "oriented names are too large"));
            std::size_t output = 0;
            for (std::size_t node = 0; node < source_count; ++node)
            {
                const std::size_t begin =
                    checked_size(old_offsets[node], "invalid graph name offset");
                const std::size_t end =
                    checked_size(old_offsets[node + 1], "invalid graph name offset");
                if (end < begin || end > old_bytes.size())
                {
                    throw std::runtime_error("invalid oriented graph name table");
                }
                for (char sign : {'+', '-'})
                {
                    graph.node_name_offsets[output++] = graph.node_name_bytes.size();
                    graph.node_name_bytes.insert(graph.node_name_bytes.end(),
                                                 old_bytes.begin() + begin,
                                                 old_bytes.begin() + end);
                    graph.node_name_bytes.push_back(sign);
                }
            }
            graph.node_name_offsets[output] = graph.node_name_bytes.size();
            graph.node_name_mode = gfa_wide::NodeNameMode::stored;
            graph.trash_node_begin = std::numeric_limits<std::uint64_t>::max();
        }

        void transform_parallel_profile(gfa_wide::Graph &graph, std::uint32_t threads)
        {
            const std::size_t edge_count = checked_size(graph.edge_count(), "too many graph edges");
            const auto pair_at = [&](std::uint64_t edge)
            {
                std::uint64_t source = graph.edges.source[static_cast<std::size_t>(edge)];
                std::uint64_t target = graph.edges.target[static_cast<std::size_t>(edge)];
                if (target < source)
                    std::swap(source, target);
                return NodePair{source, target};
            };
            constexpr std::uint64_t packed_max = (std::uint64_t(1) << 40) - 1;
            auto order =
                sort_by_node_pair(edge_count, threads, graph.node_count() > packed_max, pair_at);
            std::vector<std::uint8_t> multi(edge_count, 0);
            for (std::size_t first = 0; first < order.size();)
            {
                std::size_t last = first + 1;
                while (last < order.size() && pair_at(order[last]) == pair_at(order[first]))
                    ++last;
                if (last - first > 1)
                {
                    for (std::size_t i = first; i < last; ++i)
                    {
                        multi[static_cast<std::size_t>(order[i])] = 1;
                    }
                }
                first = last;
            }
            std::vector<std::uint64_t>().swap(order);

            const std::size_t workers =
                std::max<std::size_t>(1, std::min<std::size_t>(threads, edge_count));
            std::vector<std::size_t> bases(workers, 0);
            std::size_t middle_count = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                bases[worker] = middle_count;
                const std::size_t begin = edge_count * worker / workers;
                const std::size_t end = edge_count * (worker + 1) / workers;
                middle_count += static_cast<std::size_t>(
                    std::count(multi.begin() + begin, multi.begin() + end, std::uint8_t(1)));
            }
            const std::uint64_t source_nodes = graph.node_count();
            const std::uint64_t output_nodes =
                checked_add(source_nodes, middle_count, "too many parallel-subdivided graph nodes");
            const std::size_t output_edges =
                checked_size(checked_add(graph.edge_count(), middle_count,
                                         "too many parallel-subdivided graph edges"),
                             "too many parallel-subdivided graph edges");
            gfa_wide::EdgeColumns edges;
            edges.resize(output_edges, output_nodes == 0 ? 0 : output_nodes - 1);
            parallel_ranges(
                workers, static_cast<std::uint32_t>(workers),
                [&](std::size_t worker_begin, std::size_t worker_end)
                {
                    for (std::size_t worker = worker_begin; worker < worker_end; ++worker)
                    {
                        const std::size_t begin = edge_count * worker / workers;
                        const std::size_t end = edge_count * (worker + 1) / workers;
                        std::size_t middle_offset = bases[worker];
                        std::size_t output = begin + middle_offset;
                        for (std::size_t edge = begin; edge < end; ++edge)
                        {
                            std::uint64_t source = graph.edges.source[edge];
                            std::uint64_t target = graph.edges.target[edge];
                            const std::uint8_t orientation = graph.edges.orientation[edge];
                            if (source >= source_nodes || target >= source_nodes || orientation > 3)
                            {
                                throw std::runtime_error("invalid parallel-subdivided graph edge");
                            }
                            std::uint8_t source_sign = orientation & 1u;
                            std::uint8_t target_sign = (orientation & 2u) == 0 ? 1u : 0u;
                            if (target < source)
                            {
                                std::swap(source, target);
                                std::swap(source_sign, target_sign);
                            }
                            if (!multi[edge])
                            {
                                edges.source[output] = source;
                                edges.target[output] = target;
                                edges.orientation[output++] = static_cast<std::uint8_t>(
                                    source_sign | (target_sign == 0 ? 2u : 0u));
                                continue;
                            }
                            const std::uint64_t middle = source_nodes + middle_offset++;
                            edges.source[output] = source;
                            edges.target[output] = middle;
                            edges.orientation[output++] =
                                static_cast<std::uint8_t>(source_sign | 2u);
                            edges.source[output] = middle;
                            edges.target[output] = target;
                            edges.orientation[output++] =
                                static_cast<std::uint8_t>(target_sign == 0 ? 2u : 0u);
                        }
                    }
                });
            graph.edges = std::move(edges);
            graph.nodes = output_nodes;
            if (middle_count != 0)
                graph.trash_node_begin = source_nodes;
        }

        void transform_oriented_profile(gfa_wide::Graph &graph, bool directed,
                                        std::uint32_t threads)
        {
            const std::uint64_t source_nodes = graph.node_count();
            const std::uint64_t output_nodes =
                checked_multiply(source_nodes, 2, "too many oriented graph nodes");
            const std::size_t source_edges =
                checked_size(graph.edge_count(), "too many graph edges");
            if (graph.haplotype_steps.nodes.size() != graph.haplotype_steps.reverse.size())
            {
                throw std::runtime_error("invalid oriented graph haplotype steps");
            }
            const std::uint64_t copies = directed ? 1 : 2;
            const std::size_t candidate_count = checked_size(
                checked_multiply(graph.edge_count(), copies, "too many oriented graph edges"),
                "too many oriented graph edges");
            gfa_wide::EdgeColumns candidates;
            candidates.resize(candidate_count, output_nodes == 0 ? 0 : output_nodes - 1);
            parallel_ranges(source_edges, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t edge = begin; edge < end; ++edge)
                                {
                                    const std::uint8_t orientation = graph.edges.orientation[edge];
                                    const std::uint64_t source_node = graph.edges.source[edge];
                                    const std::uint64_t target_node = graph.edges.target[edge];
                                    if (source_node >= source_nodes ||
                                        target_node >= source_nodes || orientation > 3)
                                    {
                                        throw std::runtime_error("invalid oriented graph edge");
                                    }
                                    const std::uint64_t source =
                                        source_node * 2u + (orientation & 1u);
                                    const std::uint64_t target =
                                        target_node * 2u + ((orientation & 2u) != 0 ? 1u : 0u);
                                    const std::size_t output =
                                        edge * static_cast<std::size_t>(copies);
                                    candidates.source[output] = source;
                                    candidates.target[output] = target;
                                    candidates.orientation[output] = 0;
                                    if (!directed)
                                    {
                                        candidates.source[output + 1] = target ^ 1u;
                                        candidates.target[output + 1] = source ^ 1u;
                                        candidates.orientation[output + 1] = 0;
                                    }
                                }
                            });
            graph.edges.clear();
            const auto pair_at = [&](std::uint64_t edge)
            {
                const std::size_t index = static_cast<std::size_t>(edge);
                return NodePair{candidates.source[index], candidates.target[index]};
            };
            constexpr std::uint64_t packed_max = (std::uint64_t(1) << 40) - 1;
            auto order =
                sort_by_node_pair(candidate_count, threads, output_nodes > packed_max, pair_at);
            std::size_t unique_count = 0;
            for (std::size_t i = 0; i < order.size(); ++i)
            {
                if (i == 0 || !(pair_at(order[i]) == pair_at(order[i - 1])))
                    ++unique_count;
            }
            gfa_wide::EdgeColumns edges;
            edges.resize(unique_count, output_nodes == 0 ? 0 : output_nodes - 1);
            std::size_t output = 0;
            for (std::size_t i = 0; i < order.size(); ++i)
            {
                if (i != 0 && pair_at(order[i]) == pair_at(order[i - 1]))
                    continue;
                const std::size_t edge = static_cast<std::size_t>(order[i]);
                edges.source[output] = candidates.source[edge];
                edges.target[output] = candidates.target[edge];
                edges.orientation[output++] = 0;
            }
            orient_node_names(graph, source_nodes);
            if (!graph.haplotype_steps.empty())
            {
                gfa_wide::PackedEdgeIndices nodes;
                nodes.resize(graph.haplotype_steps.size(),
                             output_nodes == 0 ? 0 : output_nodes - 1);
                for (std::size_t step = 0; step < graph.haplotype_steps.size(); ++step)
                {
                    const std::uint64_t node = graph.haplotype_steps.nodes[step];
                    if (node >= source_nodes || graph.haplotype_steps.reverse[step] > 1u)
                    {
                        throw std::runtime_error("invalid oriented graph haplotype step");
                    }
                    nodes[step] = node * 2u + graph.haplotype_steps.reverse[step];
                    graph.haplotype_steps.reverse[step] = 0;
                }
                graph.haplotype_steps.nodes = std::move(nodes);
            }
            graph.edges = std::move(edges);
            graph.nodes = output_nodes;
            graph.trash_node_begin = std::numeric_limits<std::uint64_t>::max();
        }

        const std::uint64_t *component_nodes(const gfa_wide::Partition &partition,
                                             const gfa_wide::ComponentRange &component)
        {
            const std::size_t begin =
                checked_size(component.node_begin, "too many component nodes");
            const std::size_t count =
                checked_size(component.node_count, "too many component nodes");
            if (begin > partition.local_to_global_nodes.size() ||
                count > partition.local_to_global_nodes.size() - begin)
            {
                throw std::runtime_error("invalid component node mapping");
            }
            return partition.local_to_global_nodes.data() + begin;
        }

        void keep_pending_component_nodes(gfa_wide::Partition &partition)
        {
            std::vector<std::uint64_t> new_begins(partition.components.size(),
                                                  std::numeric_limits<std::uint64_t>::max());
            std::uint64_t total = 0;
            for (std::size_t component = 0; component < partition.components.size(); ++component)
            {
                const auto &range = partition.components[component];
                if (!range.uses_u32_local_ids || range.edge_count == 0)
                    continue;
                new_begins[component] = total;
                add_count(total, range.node_count, "too many pending component nodes");
            }

            std::vector<std::uint64_t> nodes(
                checked_size(total, "too many pending component nodes"));
            for (std::size_t component = 0; component < partition.components.size(); ++component)
            {
                if (new_begins[component] == std::numeric_limits<std::uint64_t>::max())
                    continue;
                auto &range = partition.components[component];
                const std::uint64_t *source = component_nodes(partition, range);
                std::copy_n(source,
                            checked_size(range.node_count, "too many pending component nodes"),
                            nodes.data() + checked_size(new_begins[component],
                                                        "too many pending component nodes"));
                range.node_begin = new_begins[component];
            }
            partition.local_to_global_nodes.swap(nodes);
        }

        std::uint8_t tree_type(std::uint8_t type)
        {
            if (type == SPQR_NODE_TYPE_S)
                return 'S';
            if (type == SPQR_NODE_TYPE_P)
                return 'P';
            if (type == SPQR_NODE_TYPE_R)
                return 'R';
            throw std::runtime_error("unknown SPQR node type");
        }

        BlockDraft build_block(const SpqrBCTreeFFI *bc, std::uint32_t block,
                               const std::uint32_t *component_sources,
                               const std::uint32_t *component_targets)
        {
            std::uint32_t node_count = 0;
            std::uint32_t edge_count = 0;
            const std::uint32_t *nodes = spqr_bc_block_nodes(bc, block, &node_count);
            const std::uint32_t *edges = spqr_bc_block_edges(bc, block, &edge_count);

            BlockDraft draft;
            draft.nodes.assign(nodes, nodes + node_count);
            if (node_count < 3 || edge_count < 2)
            {
                draft.loose_edges.assign(edges, edges + edge_count);
                return draft;
            }

            std::unordered_map<std::uint32_t, std::uint32_t> local;
            local.reserve(static_cast<std::size_t>(node_count) * 2);
            for (std::uint32_t i = 0; i < node_count; ++i)
                local.emplace(nodes[i], i);

            std::vector<std::uint32_t> sources(edge_count);
            std::vector<std::uint32_t> targets(edge_count);
            for (std::uint32_t i = 0; i < edge_count; ++i)
            {
                const std::uint32_t edge = edges[i];
                sources[i] = local.at(component_sources[edge]);
                targets[i] = local.at(component_targets[edge]);
            }

            spqr_ffi::GraphPtr graph(
                spqr_graph_from_arrays(node_count, sources.data(), targets.data(), edge_count));
            if (!graph)
                throw std::runtime_error("cannot build local SPQR graph");
            auto result = spqr_ffi::build_spqr(graph.get());
            if (!result)
            {
                draft.loose_edges.assign(edges, edges + edge_count);
                return draft;
            }

            const SpqrTree *tree = spqr_result_tree(result.get());
            const std::uint32_t tree_count = spqr_tree_len(tree);
            draft.tree_nodes.resize(tree_count);
            std::vector<std::uint8_t> assigned(edge_count, 0);

            for (std::uint32_t tree_node = 0; tree_node < tree_count; ++tree_node)
            {
                auto &out = draft.tree_nodes[tree_node];
                out.type = tree_type(spqr_tree_node_type(tree, tree_node));

                const std::uint32_t skeleton_nodes = spqr_tree_skeleton_num_nodes(tree, tree_node);
                out.nodes.reserve(skeleton_nodes);
                for (std::uint32_t local_node = 0; local_node < skeleton_nodes; ++local_node)
                {
                    const std::uint32_t block_node =
                        spqr_tree_skeleton_original_node(tree, tree_node, local_node);
                    out.nodes.push_back(nodes[block_node]);
                }
                std::sort(out.nodes.begin(), out.nodes.end());
                out.nodes.erase(std::unique(out.nodes.begin(), out.nodes.end()), out.nodes.end());

                const std::uint32_t skeleton_edges = spqr_tree_skeleton_num_edges(tree, tree_node);
                for (std::uint32_t skeleton_edge = 0; skeleton_edge < skeleton_edges;
                     ++skeleton_edge)
                {
                    SkeletonEdgeInfo info{};
                    spqr_tree_skeleton_edge(tree, tree_node, skeleton_edge, &info);
                    if (!info.is_virtual)
                    {
                        if (info.real_edge >= edge_count)
                        {
                            throw std::runtime_error("SPQR real edge is outside its block");
                        }
                        assigned[info.real_edge] = 1;
                        out.edges.push_back(edges[info.real_edge]);
                        continue;
                    }
                    if (info.twin_tree_node == SPQR_INVALID || tree_node >= info.twin_tree_node)
                    {
                        continue;
                    }
                    const std::uint32_t u =
                        spqr_tree_skeleton_original_node(tree, tree_node, info.src);
                    const std::uint32_t v =
                        spqr_tree_skeleton_original_node(tree, tree_node, info.dst);
                    draft.virtual_edges.push_back(
                        {tree_node, info.twin_tree_node, nodes[u], nodes[v]});
                }
            }

            for (std::uint32_t edge = 0; edge < edge_count; ++edge)
            {
                if (!assigned[edge])
                    draft.loose_edges.push_back(edges[edge]);
            }
            return draft;
        }

        void append_real_edge(IndexedSpqrTree &index, std::uint32_t component_edge,
                              const std::uint32_t *sources, const std::uint32_t *targets,
                              const std::uint8_t *orientations)
        {
            index.real_edge_endpoints.push_back({sources[component_edge], targets[component_edge]});
            const std::uint8_t orientation = orientations[component_edge];
            const std::uint8_t source_type = (orientation & 1u) == 0 ? 1u : 2u;
            const std::uint8_t target_type = (orientation & 2u) == 0 ? 2u : 1u;
            index.real_edge_type_pairs.push_back(
                static_cast<std::uint8_t>((source_type << 4u) | target_type));
        }

        void append_block(IndexedSpqrTree &index, const BlockDraft &draft,
                          const std::uint32_t *sources, const std::uint32_t *targets,
                          const std::uint8_t *orientations)
        {
            const std::size_t tree_real_begin = index.tree_node_real_edges.size();
            const std::size_t tree_virtual_begin = index.tree_node_virtual_edges.size();
            BlockRecord block{};
            block.node_begin = checked_u32(index.block_nodes.size(), "too many block nodes");
            index.block_nodes.insert(index.block_nodes.end(), draft.nodes.begin(),
                                     draft.nodes.end());
            block.node_end = checked_u32(index.block_nodes.size(), "too many block nodes");
            block.spqr_begin =
                checked_u32(index.block_to_tree_nodes.size(), "too many block/tree links");

            const std::uint32_t tree_base =
                checked_u32(index.tree_nodes.size(), "too many SPQR tree nodes");
            for (const auto &node : draft.tree_nodes)
            {
                TreeNodeRecord record{};
                record.block_index = checked_u32(index.blocks.size(), "too many blocks");
                record.type = node.type;
                record.node_begin = checked_u32(index.tree_node_original_nodes.size(),
                                                "too many tree-node mappings");
                index.tree_node_original_nodes.insert(index.tree_node_original_nodes.end(),
                                                      node.nodes.begin(), node.nodes.end());
                record.node_end = checked_u32(index.tree_node_original_nodes.size(),
                                              "too many tree-node mappings");
                record.real_edge_begin =
                    checked_u32(index.tree_node_real_edges.size(), "too many tree-node real edges");
                for (std::uint32_t edge : node.edges)
                {
                    index.tree_node_real_edges.push_back(
                        checked_u32(index.real_edge_endpoints.size(), "too many real edges"));
                    append_real_edge(index, edge, sources, targets, orientations);
                }
                record.real_edge_end =
                    checked_u32(index.tree_node_real_edges.size(), "too many tree-node real edges");
                index.tree_nodes.push_back(record);
                index.block_to_tree_nodes.push_back(
                    checked_u32(index.tree_nodes.size() - 1, "too many tree nodes"));
            }
            block.spqr_end =
                checked_u32(index.block_to_tree_nodes.size(), "too many block/tree links");

            std::vector<std::vector<std::uint32_t>> virtual_by_node(draft.tree_nodes.size());
            for (const auto &edge : draft.virtual_edges)
            {
                const std::uint32_t virtual_id =
                    checked_u32(index.virtual_edges.size(), "too many virtual edges");
                VirtualEdgeRecord record{};
                record.node1_index = tree_base + edge.first;
                record.node2_index = tree_base + edge.second;
                record.pole1 = edge.pole1;
                record.pole2 = edge.pole2;
                index.virtual_edges.push_back(record);
                virtual_by_node[edge.first].push_back(virtual_id);
                virtual_by_node[edge.second].push_back(virtual_id);
            }
            for (std::size_t i = 0; i < virtual_by_node.size(); ++i)
            {
                auto &node = index.tree_nodes[tree_base + i];
                node.virtual_edge_begin = checked_u32(index.tree_node_virtual_edges.size(),
                                                      "too many tree-node virtual edges");
                index.tree_node_virtual_edges.insert(index.tree_node_virtual_edges.end(),
                                                     virtual_by_node[i].begin(),
                                                     virtual_by_node[i].end());
                node.virtual_edge_end = checked_u32(index.tree_node_virtual_edges.size(),
                                                    "too many tree-node virtual edges");
            }

            block.real_edge_begin =
                checked_u32(index.real_edge_endpoints.size(), "too many real edges");
            for (std::uint32_t edge : draft.loose_edges)
            {
                append_real_edge(index, edge, sources, targets, orientations);
            }
            block.real_edge_end =
                checked_u32(index.real_edge_endpoints.size(), "too many real edges");
            block.tree_real_edge_count = checked_u32(
                index.tree_node_real_edges.size() - tree_real_begin, "too many tree real edges");
            block.tree_virtual_edge_count =
                checked_u32(index.tree_node_virtual_edges.size() - tree_virtual_begin,
                            "too many tree virtual edges");
            index.blocks.push_back(block);
        }

    }

    void apply_wide_spqr_profile(gfa_wide::Graph &graph, std::string_view profile,
                                 std::uint32_t threads)
    {
        const std::string view = canonical_graph_profile(profile);
        if (!graph_profile_is_supported_spqr_tree_profile(view))
        {
            throw std::invalid_argument("unsupported wide SPQR graph profile");
        }
        if (graph_profile_is_raw(view))
            return;
        if (graph.edges.source.size() != graph.edges.target.size() ||
            graph.edges.source.size() != graph.edges.orientation.size())
        {
            throw std::runtime_error("wide SPQR graph edge columns have different lengths");
        }
        if (graph.named_node_count() != graph.node_count())
        {
            throw std::runtime_error("wide SPQR graph profile cannot transform generated nodes");
        }
        if (graph_profile_is_parallel_subdivided(view))
        {
            transform_parallel_profile(graph, threads);
        }
        else
        {
            transform_oriented_profile(graph, graph_profile_is_oriented_directed(view), threads);
        }
    }

    bool wide_block_needs_wide_payload(std::uint64_t nodes, std::uint64_t edges) noexcept
    {
        return gfa_wide::needs_wide_ids(nodes, edges);
    }

    static std::unique_ptr<IndexedSpqrTree>
    build_local_index(const gfa_wide::Graph &graph, const std::uint64_t *local_to_global,
                      std::uint32_t node_count, const std::uint32_t *sources,
                      const std::uint32_t *targets, const std::uint8_t *orientations,
                      std::uint32_t edge_count, std::uint32_t threads, std::string_view profile,
                      std::uint64_t *output_block_count)
    {
        if ((node_count != 0 && local_to_global == nullptr) ||
            (edge_count != 0 &&
             (sources == nullptr || targets == nullptr || orientations == nullptr)))
        {
            throw std::invalid_argument("invalid local SPQR graph");
        }

        spqr_ffi::GraphPtr component_graph(
            spqr_graph_from_arrays(node_count, sources, targets, edge_count));
        if (!component_graph)
            throw std::runtime_error("cannot build component graph");
        auto bc = spqr_ffi::build_bc_tree(component_graph.get());
        if (!bc)
            throw std::runtime_error("cannot build component BC-tree");

        const std::uint32_t block_count = spqr_bc_num_blocks(bc.get());
        if (output_block_count != nullptr)
            *output_block_count = block_count;
        std::vector<BlockDraft> drafts(block_count);
        const std::size_t workers =
            std::max<std::size_t>(1, std::min<std::size_t>(threads, block_count));
        std::atomic<std::uint32_t> next{0};
        std::exception_ptr error;
        std::mutex error_mutex;
        util::thread_group pool;
        pool.reserve(workers);
        for (std::size_t worker = 0; worker < workers; ++worker)
        {
            pool.emplace_back(
                [&]()
                {
                    try
                    {
                        while (true)
                        {
                            const std::uint32_t block = next.fetch_add(1);
                            if (block >= block_count)
                                break;
                            drafts[block] = build_block(bc.get(), block, sources, targets);
                        }
                    }
                    catch (...)
                    {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error)
                            error = std::current_exception();
                        next.store(block_count);
                    }
                });
        }
        for (auto &worker : pool)
            worker.join();
        if (error)
            std::rethrow_exception(error);

        auto index = std::make_unique<IndexedSpqrTree>();
        index->format_version = "v0.4";
        index->format_url = "https://github.com/sebschmi/SPQR-tree-file-format";
        index->graph_view = canonical_graph_profile(profile);
        index->compact_graph_node_count = node_count;
        if (graph.has_dense_numeric_names())
        {
            index->graph_node_numeric_names.reserve(node_count);
            const std::uint64_t base = graph.numeric_name_base();
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                index->graph_node_numeric_names.push_back(local_to_global[node] + base);
            }
        }
        else if (graph.has_numeric_node_names())
        {
            index->graph_node_numeric_names.resize(node_count);
            index->graph_node_numeric_name_valid.resize(node_count, 0);
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                const std::uint64_t global = local_to_global[node];
                if (graph.node_has_numeric_name(global))
                {
                    index->graph_node_numeric_names[node] = graph.numeric_node_name(global);
                    index->graph_node_numeric_name_valid[node] = 1;
                }
                else
                {
                    index->graph_node_string_names.emplace_back(node,
                                                                graph.node_name_string(global));
                }
            }
        }
        else
        {
            index->graph_node_string_names.reserve(node_count);
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                index->graph_node_string_names.emplace_back(
                    node, graph.node_name_string(local_to_global[node]));
            }
        }
        index->graph_edges.reserve(edge_count);
        for (std::uint32_t edge = 0; edge < edge_count; ++edge)
        {
            index->graph_edges.push_back({sources[edge], targets[edge]});
            const std::uint8_t orientation = orientations[edge];
            const std::uint8_t source_type = (orientation & 1u) == 0 ? 1u : 2u;
            const std::uint8_t target_type = (orientation & 2u) == 0 ? 2u : 1u;
            index->graph_edge_type_pairs.push_back(
                static_cast<std::uint8_t>((source_type << 4u) | target_type));
        }

        ComponentRecord component_record{};
        component_record.node_begin = 0;
        component_record.node_end = node_count;
        index->component_nodes.resize(node_count);
        std::iota(index->component_nodes.begin(), index->component_nodes.end(), 0u);
        index->components.push_back(component_record);

        for (const auto &draft : drafts)
        {
            append_block(*index, draft, sources, targets, orientations);
        }
        index->block_tree_edge_counts_ready = true;
        index->finalize_preindexed();
        return index;
    }

    static std::unique_ptr<IndexedSpqrTree>
    build_component_index(const gfa_wide::Graph &graph, const gfa_wide::Partition &partition,
                          std::size_t component_index, std::uint32_t threads,
                          std::string_view profile, std::uint64_t *output_block_count)
    {
        if (component_index >= partition.components.size())
        {
            throw std::out_of_range("GFA component index");
        }
        const auto &component = partition.components[component_index];
        if (!component.uses_u32_local_ids)
        {
            throw std::overflow_error("component does not fit local 32-bit SPQR ids");
        }
        const std::uint32_t node_count =
            checked_u32(component.node_count, "component has too many nodes");
        const std::uint32_t edge_count =
            checked_u32(component.edge_count, "component has too many edges");
        const std::size_t edge_begin =
            checked_size(component.edge_begin, "too many component edges");
        const std::size_t edge_size =
            checked_size(component.edge_count, "too many component edges");
        if (edge_begin > partition.local_sources.size() ||
            edge_size > partition.local_sources.size() - edge_begin ||
            partition.local_targets.size() != partition.local_sources.size() ||
            partition.local_orientations.size() != partition.local_sources.size())
        {
            throw std::runtime_error("invalid component edge mapping");
        }
        return build_local_index(graph, component_nodes(partition, component), node_count,
                                 partition.local_sources.data() + edge_begin,
                                 partition.local_targets.data() + edge_begin,
                                 partition.local_orientations.data() + edge_begin, edge_count,
                                 threads, profile, output_block_count);
    }

    static std::vector<std::uint8_t> serialize_index(std::unique_ptr<IndexedSpqrTree> index)
    {
        std::vector<std::uint8_t> bytes;
        VectorBuffer buffer(bytes);
        std::ostream out(&buffer);
        index->save_binary(out);
        return bytes;
    }

    struct CutOccurrence
    {
        std::size_t cut = 0;
        std::uint64_t local_node = 0;
    };

    struct Fragment
    {
        std::vector<std::uint8_t> payload;
        std::vector<std::uint64_t> local_to_global;
        std::vector<CutOccurrence> cuts;
        std::uint64_t blocks = 0;
    };

    struct WideFragment
    {
        using Graph = std::unique_ptr<SpqrGraphFFI64, decltype(&spqr_graph_free_u64)>;
        using Result =
            std::unique_ptr<SpqrPayloadResult64, decltype(&spqr_payload_result_free_u64)>;

        std::vector<std::uint64_t> local_to_global;
        std::vector<std::uint8_t> orientations;
        std::uint64_t source_node_count = 0;
        std::uint64_t source_edge_count = 0;
        Graph graph{nullptr, spqr_graph_free_u64};
    };

    struct WideComponentInput
    {
        gfa_wide::EdgeColumns *edges = nullptr;
        std::size_t begin = 0;
        std::size_t count = 0;

        std::size_t size() const noexcept { return count; }
        bool owns_all_edges() const noexcept { return begin == 0 && count == edges->size(); }
        bool uses_u64() const noexcept { return edges->source.uses_u64(); }
        std::uint64_t source(std::size_t edge) const { return edges->source[begin + edge]; }
        std::uint64_t target(std::size_t edge) const { return edges->target[begin + edge]; }
        std::uint8_t orientation(std::size_t edge) const
        {
            return edges->orientation[begin + edge];
        }

        const std::uint32_t *source_low() const noexcept
        {
            return count == 0 ? nullptr : edges->source.low_data() + begin;
        }
        const std::uint8_t *source_high() const noexcept
        {
            return count == 0 ? nullptr : edges->source.high_data() + begin;
        }
        const std::uint32_t *target_low() const noexcept
        {
            return count == 0 ? nullptr : edges->target.low_data() + begin;
        }
        const std::uint8_t *target_high() const noexcept
        {
            return count == 0 ? nullptr : edges->target.high_data() + begin;
        }
        const std::uint64_t *source_u64() const noexcept
        {
            return count == 0 ? nullptr : edges->source.u64_data() + begin;
        }
        const std::uint64_t *target_u64() const noexcept
        {
            return count == 0 ? nullptr : edges->target.u64_data() + begin;
        }

        void release_source() { edges->source.clear(); }
        void release_target() { edges->target.clear(); }
        void release_orientation() { std::vector<std::uint8_t>().swap(edges->orientation); }
    };

    WideBlocks build_component_blocks(std::uint64_t nodes, const WideComponentInput &input, bool)
    {
        if (input.uses_u64())
        {
            return build_wide_cyclic_blocks(nodes, input.source_u64(), input.target_u64(),
                                            input.size());
        }
        return build_wide_cyclic_blocks(nodes, input.source_low(), input.source_high(),
                                        input.target_low(), input.target_high(), input.size());
    }

    class LocalNodeMap
    {
      public:
        LocalNodeMap(std::size_t size, std::size_t block_nodes, std::uint32_t threads)
            : missing_(block_nodes <= std::numeric_limits<std::uint32_t>::max()
                           ? std::numeric_limits<std::uint32_t>::max()
                           : std::numeric_limits<std::uint64_t>::max())
        {
            const std::size_t value_bytes =
                block_nodes <= std::numeric_limits<std::uint32_t>::max() ? 4 : 8;
            const bool dense_fits = size <= std::numeric_limits<std::size_t>::max() / value_bytes;
            const std::size_t dense_bytes =
                dense_fits ? size * value_bytes : std::numeric_limits<std::size_t>::max();
            const bool sparse_fits = block_nodes <= std::numeric_limits<std::size_t>::max() / 40;
            const std::size_t sparse_bytes =
                sparse_fits ? block_nodes * 40 : std::numeric_limits<std::size_t>::max();
            if (sparse_fits && sparse_bytes < dense_bytes && sparse_bytes <= (std::size_t(4) << 30))
            {
                mode_ = Mode::sparse;
                sparse_.reserve(block_nodes);
            }
            else if (block_nodes <= std::numeric_limits<std::uint32_t>::max())
            {
                mode_ = Mode::compact;
                compact_ = std::make_unique<std::uint32_t[]>(size);
                parallel_ranges(size, threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    std::fill(compact_.get() + begin, compact_.get() + end,
                                              std::numeric_limits<std::uint32_t>::max());
                                });
            }
            else
            {
                mode_ = Mode::wide;
                wide_ = std::make_unique<std::uint64_t[]>(size);
                parallel_ranges(size, threads,
                                [&](std::size_t begin, std::size_t end) {
                                    std::fill(wide_.get() + begin, wide_.get() + end,
                                              std::numeric_limits<std::uint64_t>::max());
                                });
            }
        }

        void set(std::size_t component_node, std::size_t local_node)
        {
            if (mode_ == Mode::sparse)
            {
                sparse_[component_node] = local_node;
            }
            else if (mode_ == Mode::compact)
            {
                compact_[component_node] = static_cast<std::uint32_t>(local_node);
            }
            else
            {
                wide_[component_node] = local_node;
            }
        }

        std::uint64_t get(std::size_t component_node) const
        {
            if (mode_ == Mode::sparse)
            {
                const auto found = sparse_.find(component_node);
                return found == sparse_.end() ? missing_ : found->second;
            }
            return mode_ == Mode::compact ? compact_[component_node] : wide_[component_node];
        }

        std::uint64_t missing() const noexcept { return missing_; }
        bool is_sparse() const noexcept { return mode_ == Mode::sparse; }

        void release() noexcept
        {
            compact_.reset();
            wide_.reset();
            std::unordered_map<std::size_t, std::uint64_t>().swap(sparse_);
        }

      private:
        enum class Mode
        {
            sparse,
            compact,
            wide
        };

        Mode mode_ = Mode::compact;
        std::unique_ptr<std::uint32_t[]> compact_;
        std::unique_ptr<std::uint64_t[]> wide_;
        std::unordered_map<std::size_t, std::uint64_t> sparse_;
        std::uint64_t missing_;
    };

    class CutIndex
    {
      public:
        static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

        CutIndex(const WideArray &vertices, std::uint64_t component_node_count,
                 std::uint32_t threads)
            : vertices_(&vertices), count_(vertices.size()),
              node_count_(checked_size(component_node_count, "too many component nodes")),
              missing_(count_ <= std::numeric_limits<std::uint32_t>::max()
                           ? std::numeric_limits<std::uint32_t>::max()
                           : std::numeric_limits<std::uint64_t>::max())
        {
            if (count_ == 0)
                return;

            std::uint64_t previous = 0;
            for (std::size_t cut = 0; cut < count_; ++cut)
            {
                const std::uint64_t vertex = vertices[cut];
                if (vertex >= component_node_count || (cut != 0 && vertex <= previous))
                {
                    throw std::runtime_error("invalid wide BC-tree cut vertex");
                }
                previous = vertex;
            }

            const std::size_t value_bytes = count_ <= std::numeric_limits<std::uint32_t>::max()
                                                ? sizeof(std::uint32_t)
                                                : sizeof(std::uint64_t);
            const bool dense_fits =
                node_count_ <= std::numeric_limits<std::size_t>::max() / value_bytes;
            const std::size_t dense_bytes = dense_fits ? node_count_ * value_bytes : npos;
            const bool hash_fits = count_ <= std::numeric_limits<std::size_t>::max() / 40;
            const std::size_t hash_bytes = hash_fits ? count_ * 40 : npos;
            const std::size_t bitmap_words = node_count_ / 64 + (node_count_ % 64 != 0);
            const std::size_t rank_blocks =
                bitmap_words / rank_words + (bitmap_words % rank_words != 0);
            const bool bitmap_fits =
                bitmap_words <= std::numeric_limits<std::size_t>::max() / sizeof(std::uint64_t) &&
                rank_blocks <= (std::numeric_limits<std::size_t>::max() -
                                bitmap_words * sizeof(std::uint64_t)) /
                                   sizeof(std::uint64_t);
            const std::size_t bitmap_bytes =
                bitmap_fits ? (bitmap_words + rank_blocks) * sizeof(std::uint64_t) : npos;

            if (dense_fits && dense_bytes <= hash_bytes)
            {
                mode_ = Mode::dense;
            }
            else if (hash_fits && hash_bytes <= (std::size_t(4) << 30))
            {
                mode_ = Mode::hash;
            }
            else
            {
                mode_ = Mode::sorted;
            }

            const std::size_t selected_bytes =
                mode_ == Mode::dense ? dense_bytes : (mode_ == Mode::hash ? hash_bytes : 0);
            constexpr std::size_t min_bitmap_saving = std::size_t(4) << 30;
            if (bitmap_fits && selected_bytes > bitmap_bytes &&
                selected_bytes - bitmap_bytes >= min_bitmap_saving)
            {
                mode_ = Mode::bitmap;
            }

            if (mode_ == Mode::dense)
            {
                dense_ = std::make_unique<LocalNodeMap>(node_count_, count_, threads);
                for (std::size_t cut = 0; cut < count_; ++cut)
                {
                    dense_->set(checked_size(vertices[cut], "too many component nodes"), cut);
                }
            }
            else if (mode_ == Mode::hash)
            {
                hash_.reserve(count_);
                for (std::size_t cut = 0; cut < count_; ++cut)
                {
                    hash_.emplace(vertices[cut], cut);
                }
            }
            else if (mode_ == Mode::bitmap)
            {
                bitmap_.assign(bitmap_words, 0);
                for (std::size_t cut = 0; cut < count_; ++cut)
                {
                    const std::size_t node =
                        checked_size(vertices[cut], "too many component nodes");
                    bitmap_[node / 64] |= std::uint64_t(1) << (node % 64);
                }
                rank_.resize(rank_blocks);
                std::size_t total = 0;
                for (std::size_t block = 0; block < rank_blocks; ++block)
                {
                    rank_[block] = total;
                    const std::size_t end = std::min(bitmap_words, (block + 1) * rank_words);
                    for (std::size_t word = block * rank_words; word < end; ++word)
                    {
                        total += popcount(bitmap_[word]);
                    }
                }
                if (total != count_)
                {
                    throw std::runtime_error("invalid wide BC-tree cut bitmap");
                }
            }
        }

        std::size_t find(std::uint64_t node) const
        {
            if (mode_ == Mode::dense)
            {
                if (node >= node_count_)
                    return npos;
                const std::uint64_t cut = dense_->get(static_cast<std::size_t>(node));
                return cut == missing_ ? npos : static_cast<std::size_t>(cut);
            }
            if (mode_ == Mode::hash)
            {
                const auto found = hash_.find(node);
                return found == hash_.end() ? npos : found->second;
            }
            if (mode_ == Mode::bitmap)
            {
                if (node >= node_count_)
                    return npos;
                const std::size_t word = static_cast<std::size_t>(node) / 64;
                const std::size_t bit = static_cast<std::size_t>(node) % 64;
                const std::uint64_t value = bitmap_[word];
                const std::uint64_t mask = std::uint64_t(1) << bit;
                if ((value & mask) == 0)
                    return npos;

                const std::size_t block = word / rank_words;
                std::size_t cut = rank_[block];
                for (std::size_t current = block * rank_words; current < word; ++current)
                {
                    cut += popcount(bitmap_[current]);
                }
                cut += popcount(value & (mask - 1));
                return cut;
            }

            std::size_t begin = 0;
            std::size_t end = count_;
            while (begin < end)
            {
                const std::size_t middle = begin + (end - begin) / 2;
                if ((*vertices_)[middle] < node)
                {
                    begin = middle + 1;
                }
                else
                {
                    end = middle;
                }
            }
            return begin < count_ && (*vertices_)[begin] == node ? begin : npos;
        }

      private:
        static constexpr std::size_t rank_words = 8;

        static std::size_t popcount(std::uint64_t value) noexcept
        {
            return static_cast<std::size_t>(__builtin_popcountll(value));
        }

        enum class Mode
        {
            sorted,
            dense,
            hash,
            bitmap
        };

        const WideArray *vertices_ = nullptr;
        std::size_t count_ = 0;
        std::size_t node_count_ = 0;
        std::uint64_t missing_ = 0;
        Mode mode_ = Mode::sorted;
        std::unique_ptr<LocalNodeMap> dense_;
        std::unordered_map<std::uint64_t, std::size_t> hash_;
        std::vector<std::uint64_t> bitmap_;
        std::vector<std::uint64_t> rank_;
    };

    std::vector<std::uint8_t> cut_degree_masks(const WideComponentInput &input,
                                               const CutIndex &cuts, std::size_t cut_count,
                                               std::uint32_t threads)
    {
        std::vector<std::uint8_t> degrees(cut_count, 0);
        parallel_ranges(
            input.size(), threads,
            [&](std::size_t begin, std::size_t end)
            {
                for (std::size_t edge = begin; edge < end; ++edge)
                {
                    const std::uint8_t orientation = input.orientation(edge);
                    const std::size_t source = cuts.find(input.source(edge));
                    const std::size_t target = cuts.find(input.target(edge));
                    if (source != CutIndex::npos)
                    {
                        __atomic_fetch_or(&degrees[source],
                                          static_cast<std::uint8_t>(1u << (orientation & 1u)),
                                          __ATOMIC_RELAXED);
                    }
                    if (target != CutIndex::npos)
                    {
                        __atomic_fetch_or(
                            &degrees[target],
                            static_cast<std::uint8_t>(1u << ((orientation & 2u) == 0 ? 1u : 0u)),
                            __ATOMIC_RELAXED);
                    }
                }
            });
        return degrees;
    }

    class CutIncidenceCollector
    {
      public:
        CutIncidenceCollector(spqr_partition_index::BlockCutManifest &manifest,
                              std::vector<std::uint8_t> &manifest_degrees,
                              const WideArray &cut_vertices,
                              const std::vector<std::uint8_t> &cut_degrees,
                              const std::uint64_t *mapping, bool identity_mapping)
            : manifest_(manifest), manifest_degrees_(manifest_degrees), cut_vertices_(cut_vertices),
              cut_degrees_(cut_degrees), mapping_(mapping), identity_mapping_(identity_mapping)
        {
            if (cut_degrees_.size() != cut_vertices_.size() ||
                (!identity_mapping_ && mapping_ == nullptr))
            {
                throw std::runtime_error("invalid wide BC-tree cut metadata");
            }
        }

        void append(std::size_t cut, std::uint64_t block, std::uint64_t local_node)
        {
            if (cut >= cut_vertices_.size())
            {
                throw std::runtime_error("wide BC-tree has an invalid cut incidence");
            }
            pending_.push_back({cut, {block, local_node}});
        }

        void append(std::uint64_t block, const std::vector<CutOccurrence> &occurrences)
        {
            for (const auto &occurrence : occurrences)
            {
                append(occurrence.cut, block, occurrence.local_node);
            }
        }

        void finish()
        {
            std::sort(pending_.begin(), pending_.end(),
                      [](const auto &left, const auto &right)
                      {
                          if (left.cut != right.cut)
                              return left.cut < right.cut;
                          if (left.incidence.block != right.incidence.block)
                          {
                              return left.incidence.block < right.incidence.block;
                          }
                          return left.incidence.local_node < right.incidence.local_node;
                      });
            for (std::size_t begin = 0; begin < pending_.size();)
            {
                std::size_t end = begin + 1;
                while (end < pending_.size() && pending_[end].cut == pending_[begin].cut)
                    ++end;
                for (std::size_t i = begin + 1; i < end; ++i)
                {
                    if (pending_[i - 1].incidence.block == pending_[i].incidence.block &&
                        pending_[i - 1].incidence.local_node == pending_[i].incidence.local_node)
                    {
                        throw std::runtime_error("wide BC-tree repeats a cut incidence");
                    }
                }
                const std::size_t cut = pending_[begin].cut;
                const std::uint64_t node = cut_vertices_[cut];
                const std::uint64_t global =
                    identity_mapping_ ? node
                                      : mapping_[checked_size(node, "too many component nodes")];
                manifest_.cuts.push_back({global,
                                          static_cast<std::uint64_t>(manifest_.incidences.size()),
                                          static_cast<std::uint64_t>(end - begin)});
                const std::uint8_t degree = cut_degrees_[cut];
                if (degree == 0 || degree > 3)
                {
                    throw std::runtime_error("invalid wide BC-tree cut degree");
                }
                manifest_degrees_.push_back(degree);
                for (std::size_t i = begin; i < end; ++i)
                {
                    manifest_.incidences.push_back(pending_[i].incidence);
                }
                begin = end;
            }
            pending_.clear();
        }

      private:
        struct Pending
        {
            std::size_t cut;
            spqr_partition_index::BlockCutIncidence incidence;
        };

        spqr_partition_index::BlockCutManifest &manifest_;
        std::vector<std::uint8_t> &manifest_degrees_;
        WideArray cut_vertices_;
        const std::vector<std::uint8_t> &cut_degrees_;
        const std::uint64_t *mapping_ = nullptr;
        bool identity_mapping_ = false;
        std::vector<Pending> pending_;
    };

    WideComponentInput prepare_wide_component_input(gfa_wide::Partition &partition,
                                                    const gfa_wide::ComponentRange &component,
                                                    std::uint64_t, std::uint32_t)
    {
        const std::size_t edge_count =
            checked_size(component.edge_count, "too many component edges");
        auto &wide_edges = partition.wide_edge_indices;
        const std::size_t edge_begin =
            checked_size(component.edge_begin, "too many component edges");
        if (edge_begin > wide_edges.size() || edge_count > wide_edges.size() - edge_begin ||
            wide_edges.target.size() != wide_edges.size() ||
            wide_edges.orientation.size() != wide_edges.size())
        {
            throw std::runtime_error("invalid wide component edge mapping");
        }

        return {&wide_edges, edge_begin, edge_count};
    }

    void check_wide_block(const WideBlocks &forest, std::size_t block)
    {
        const std::uint64_t node_begin = forest.node_offsets[block];
        const std::uint64_t node_end = forest.node_offsets[block + 1];
        const std::uint64_t edge_begin = forest.edge_offsets[block];
        const std::uint64_t edge_end = forest.edge_offsets[block + 1];
        if (node_end < node_begin || edge_end < edge_begin)
        {
            throw std::runtime_error("invalid wide BC-tree block range");
        }
        if ((!forest.derived_nodes && node_end > forest.nodes.size()) ||
            edge_end > forest.edges.size())
        {
            throw std::runtime_error("invalid wide BC-tree block range");
        }
    }

    bool block_needs_wide_payload(const WideBlocks &forest, std::size_t block)
    {
        return wide_block_needs_wide_payload(
            forest.node_offsets[block + 1] - forest.node_offsets[block],
            forest.edge_offsets[block + 1] - forest.edge_offsets[block]);
    }

    WideFragment prepare_wide_block_payload(
        const std::uint64_t *component_node_mapping, std::uint64_t component_node_count,
        bool identity_mapping, WideComponentInput &input, WideBlocks &forest, std::size_t block,
        const CutIndex *cut_index, CutIncidenceCollector *cut_incidences,
        std::uint64_t manifest_block, std::uint32_t threads, bool release_input_columns)
    {
        check_wide_block(forest, block);
        const std::uint64_t node_begin = forest.node_offsets[block];
        const std::uint64_t edge_begin = forest.edge_offsets[block];
        const std::size_t node_count =
            checked_size(forest.node_offsets[block + 1] - node_begin, "too many block nodes");
        const std::size_t edge_count =
            checked_size(forest.edge_offsets[block + 1] - edge_begin, "too many block edges");
        if ((cut_index == nullptr) != (cut_incidences == nullptr))
        {
            throw std::runtime_error("incomplete wide BC-tree cut index");
        }

        WideFragment fragment;
        fragment.source_node_count = node_count;
        fragment.source_edge_count = edge_count;
        const std::size_t component_size =
            checked_size(component_node_count, "too many component nodes");
        const bool direct_component_nodes = node_count == component_size;
        if (!direct_component_nodes)
            fragment.local_to_global.resize(node_count);
        std::unique_ptr<LocalNodeMap> local_by_component;
        if (!direct_component_nodes)
        {
            local_by_component =
                std::make_unique<LocalNodeMap>(component_size, node_count, threads);
        }
        const auto add_block_nodes = [&](std::size_t begin, std::size_t end)
        {
            for (std::size_t local = begin; local < end; ++local)
            {
                const std::uint64_t component_node =
                    forest.nodes[checked_size(node_begin + local, "too many block nodes")];
                if (component_node >= component_node_count)
                {
                    throw std::runtime_error("wide BC-tree node is outside its component");
                }
                local_by_component->set(checked_size(component_node, "too many component nodes"),
                                        local);
                fragment.local_to_global[local] =
                    identity_mapping ? component_node
                                     : component_node_mapping[checked_size(
                                           component_node, "too many component nodes")];
            }
        };
        if (!direct_component_nodes)
        {
            if (forest.derived_nodes)
            {
                std::size_t next_local = 0;
                const auto add_node = [&](std::uint64_t component_node)
                {
                    if (component_node >= component_node_count)
                    {
                        throw std::runtime_error("wide BC-tree node is outside its component");
                    }
                    const std::size_t index =
                        checked_size(component_node, "too many component nodes");
                    if (local_by_component->get(index) != local_by_component->missing())
                    {
                        return;
                    }
                    if (next_local == node_count)
                    {
                        throw std::runtime_error("wide BC-tree block has too many nodes");
                    }
                    local_by_component->set(index, next_local);
                    fragment.local_to_global[next_local] =
                        identity_mapping ? component_node : component_node_mapping[index];
                    if (cut_index != nullptr)
                    {
                        const std::size_t cut = cut_index->find(component_node);
                        if (cut != CutIndex::npos)
                        {
                            cut_incidences->append(cut, manifest_block, next_local);
                        }
                    }
                    ++next_local;
                };
                for (std::size_t local_edge = 0; local_edge < edge_count; ++local_edge)
                {
                    const std::size_t edge = checked_size(
                        forest.edges[checked_size(edge_begin + local_edge, "too many block edges")],
                        "too many component edges");
                    if (edge >= input.size())
                    {
                        throw std::runtime_error("wide BC-tree edge is outside its component");
                    }
                    add_node(input.source(edge));
                    add_node(input.target(edge));
                }
                if (next_local != node_count)
                {
                    throw std::runtime_error("wide BC-tree block has too few nodes");
                }
            }
            else if (local_by_component->is_sparse())
            {
                add_block_nodes(0, node_count);
            }
            else
            {
                parallel_ranges(node_count, threads, add_block_nodes);
            }
        }
        if (cut_index != nullptr)
        {
            if (direct_component_nodes)
            {
                for (std::size_t cut = 0; cut < forest.cut_vertices.size(); ++cut)
                {
                    cut_incidences->append(cut, manifest_block, forest.cut_vertices[cut]);
                }
            }
            else if (!forest.derived_nodes)
            {
                for (std::size_t local = 0; local < node_count; ++local)
                {
                    const std::uint64_t component_node =
                        forest.nodes[checked_size(node_begin + local, "too many block nodes")];
                    const std::size_t cut = cut_index->find(component_node);
                    if (cut != CutIndex::npos)
                    {
                        cut_incidences->append(cut, manifest_block, local);
                    }
                }
            }
        }

        const auto local_node = [&](std::uint64_t component_node)
        {
            if (component_node >= component_node_count)
            {
                throw std::runtime_error("wide component edge has an invalid endpoint");
            }
            const std::uint64_t local = direct_component_nodes
                                            ? component_node
                                            : local_by_component->get(checked_size(
                                                  component_node, "too many component nodes"));
            if (!direct_component_nodes && local == local_by_component->missing())
            {
                throw std::runtime_error("wide BC-tree block misses an edge endpoint");
            }
            return local;
        };

        const auto block_edge = [&](std::size_t local_edge)
        {
            const std::size_t edge = checked_size(
                forest.edges[checked_size(edge_begin + local_edge, "too many block edges")],
                "too many component edges");
            if (edge >= input.size())
            {
                throw std::runtime_error("wide BC-tree edge is outside its component");
            }
            return edge;
        };

        const auto edge_pair = [&](std::uint64_t local_edge)
        {
            const std::size_t edge = block_edge(static_cast<std::size_t>(local_edge));
            std::uint64_t source = local_node(input.source(edge));
            std::uint64_t target = local_node(input.target(edge));
            if (target < source)
                std::swap(source, target);
            return NodePair{source, target};
        };
        constexpr std::uint64_t max_packed_node = (std::uint64_t(1) << 40) - 1;
        auto order = sort_by_node_pair(edge_count, threads, component_node_count > max_packed_node,
                                       edge_pair);
        std::vector<std::uint8_t> multi(edge_count, 0);
        for (std::size_t first = 0; first < order.size();)
        {
            std::size_t last = first + 1;
            while (last < order.size() && edge_pair(order[last]) == edge_pair(order[first]))
            {
                ++last;
            }
            if (last - first > 1)
            {
                for (std::size_t i = first; i < last; ++i)
                {
                    multi[static_cast<std::size_t>(order[i])] = 1;
                }
            }
            first = last;
        }
        std::vector<std::uint64_t>().swap(order);

        const std::size_t workers =
            std::max<std::size_t>(1, std::min<std::size_t>(threads, edge_count));
        std::vector<std::size_t> chunk_multi(workers, 0);
        parallel_ranges(workers, static_cast<std::uint32_t>(workers),
                        [&](std::size_t begin, std::size_t end)
                        {
                            for (std::size_t worker = begin; worker < end; ++worker)
                            {
                                const std::size_t first = edge_count * worker / workers;
                                const std::size_t last = edge_count * (worker + 1) / workers;
                                chunk_multi[worker] = static_cast<std::size_t>(std::count(
                                    multi.begin() + first, multi.begin() + last, std::uint8_t(1)));
                            }
                        });
        std::vector<std::size_t> chunk_bases(workers, 0);
        std::size_t middle_count = 0;
        for (std::size_t worker = 0; worker < workers; ++worker)
        {
            chunk_bases[worker] = middle_count;
            if (chunk_multi[worker] > std::numeric_limits<std::size_t>::max() - middle_count)
            {
                throw std::overflow_error("too many wide SPQR parallel edges");
            }
            middle_count += chunk_multi[worker];
        }

        const std::uint64_t expanded_nodes =
            checked_add(node_count, middle_count, "too many wide SPQR nodes");
        const std::uint64_t expanded_edges =
            checked_add(edge_count, middle_count, "too many wide SPQR edges");
        constexpr std::uint64_t packed_limit = (std::uint64_t(1) << 40) - 1;
        const bool use_u64 = expanded_nodes > packed_limit;
        fragment.graph.reset(
            use_u64 ? spqr_graph_new_edge_storage_u64(expanded_nodes, expanded_edges)
                    : spqr_graph_new_split_packed_edge_storage_u40(expanded_nodes, expanded_edges));
        std::uint64_t *edges_u64 = nullptr;
        std::uint32_t *source_low = nullptr;
        std::uint8_t *source_high = nullptr;
        std::uint32_t *target_low = nullptr;
        std::uint8_t *target_high = nullptr;
        if (use_u64)
        {
            edges_u64 = spqr_graph_edge_storage_mut_u64(fragment.graph.get());
        }
        else if (fragment.graph &&
                 spqr_graph_allocate_split_packed_edge_storage_target_u40(fragment.graph.get()))
        {
            source_low =
                spqr_graph_split_packed_edge_storage_source_low_mut_u40(fragment.graph.get());
            source_high =
                spqr_graph_split_packed_edge_storage_source_high_mut_u40(fragment.graph.get());
            target_low =
                spqr_graph_split_packed_edge_storage_target_low_mut_u40(fragment.graph.get());
            target_high =
                spqr_graph_split_packed_edge_storage_target_high_mut_u40(fragment.graph.get());
        }
        if (!fragment.graph || (expanded_edges != 0 &&
                                (use_u64 ? edges_u64 == nullptr
                                         : source_low == nullptr || source_high == nullptr ||
                                               target_low == nullptr || target_high == nullptr)))
        {
            throw std::runtime_error("cannot allocate wide SPQR graph");
        }
        fragment.orientations.resize(checked_size(expanded_edges, "too many wide SPQR edges"));
        const auto write_edge = [&](std::size_t edge, std::uint64_t source, std::uint64_t target,
                                    std::uint8_t orientation)
        {
            if (use_u64)
            {
                edges_u64[edge * 2] = target;
                edges_u64[edge * 2 + 1] = source;
                fragment.orientations[edge] = orientation;
                return;
            }
            source_low[edge] = static_cast<std::uint32_t>(source);
            source_high[edge] = static_cast<std::uint8_t>(source >> 32);
            target_low[edge] = static_cast<std::uint32_t>(target);
            target_high[edge] = static_cast<std::uint8_t>(target >> 32);
            fragment.orientations[edge] = orientation;
        };
        parallel_ranges(
            workers, static_cast<std::uint32_t>(workers),
            [&](std::size_t begin, std::size_t end)
            {
                for (std::size_t worker = begin; worker < end; ++worker)
                {
                    const std::size_t first = edge_count * worker / workers;
                    const std::size_t last = edge_count * (worker + 1) / workers;
                    std::size_t middle_offset = chunk_bases[worker];
                    std::size_t output_edge = first + middle_offset;
                    for (std::size_t local_edge = first; local_edge < last; ++local_edge)
                    {
                        const std::size_t edge = block_edge(local_edge);
                        std::uint64_t source = local_node(input.source(edge));
                        std::uint64_t target = local_node(input.target(edge));
                        const std::uint8_t orientation = input.orientation(edge);
                        if (!multi[local_edge])
                        {
                            write_edge(output_edge++, source, target, orientation);
                            continue;
                        }
                        std::uint8_t source_sign = static_cast<std::uint8_t>(orientation & 1u);
                        std::uint8_t target_sign =
                            static_cast<std::uint8_t>((orientation & 2u) == 0 ? 1u : 0u);
                        const bool reversed = target < source;
                        if (reversed)
                        {
                            std::swap(source, target);
                            std::swap(source_sign, target_sign);
                        }
                        const std::uint64_t middle = node_count + middle_offset++;
                        write_edge(output_edge++, reversed ? middle : source,
                                   reversed ? target : middle,
                                   static_cast<std::uint8_t>(reversed ? (target_sign == 0 ? 2u : 0u)
                                                                      : source_sign | 2u));
                        write_edge(output_edge++, reversed ? source : middle,
                                   reversed ? middle : target,
                                   static_cast<std::uint8_t>(
                                       reversed ? source_sign | 2u : (target_sign == 0 ? 2u : 0u)));
                    }
                }
            });
        std::vector<std::uint8_t>().swap(multi);
        if (release_input_columns)
        {
            input.release_source();
            input.release_target();
            input.release_orientation();
        }
        if (local_by_component)
            local_by_component->release();
        return fragment;
    }

    void write_wide_block_payload(std::ostream &out, WideFragment &fragment)
    {
        if (!spqr_graph_finalize_edge_storage_u64(fragment.graph.get()))
        {
            throw std::runtime_error("cannot finalize wide local SPQR graph");
        }
        const std::streampos root_position =
            spqr_partition_index::write_wide_spqr_payload_prefix_from_graph(
                out, fragment.graph.get(), fragment.source_node_count, fragment.source_edge_count,
                spqr_graph_num_nodes_u64(fragment.graph.get()), fragment.orientations);
        std::vector<std::uint8_t>().swap(fragment.orientations);
        WideFragment::Result result{spqr_build_u64_payload_releasing(fragment.graph.get()),
                                    spqr_payload_result_free_u64};
        if (!result)
            throw std::runtime_error("cannot build wide local SPQR tree");
        fragment.graph.reset();
        spqr_partition_index::finish_wide_spqr_payload_from_graph(
            out, spqr_payload_result_tree_u64(result.get()), root_position);
    }

    WideSnarlBlock keep_wide_snarl_block(WideFragment &&fragment)
    {
        if (!spqr_graph_finalize_edge_storage_u64(fragment.graph.get()))
        {
            throw std::runtime_error("cannot finalize wide local SPQR graph");
        }
        WideSnarlBlock block;
        block.local_to_global = std::move(fragment.local_to_global);
        block.graph.source_node_count = fragment.source_node_count;
        block.graph.source_edge_count = fragment.source_edge_count;
        block.graph.node_count = spqr_graph_num_nodes_u64(fragment.graph.get());
        const std::uint64_t edge_count = spqr_graph_num_edges_u64(fragment.graph.get());
        block.graph.sources.resize(checked_size(edge_count, "too many wide SPQR edges"));
        block.graph.targets.resize(checked_size(edge_count, "too many wide SPQR edges"));
        if (!spqr_graph_copy_edges_u64(fragment.graph.get(), 0, block.graph.sources.data(),
                                       block.graph.targets.data(), edge_count))
        {
            throw std::runtime_error("cannot read wide local SPQR graph");
        }
        block.graph.orientations = std::move(fragment.orientations);
        block.spqr_graph.reset(fragment.graph.release());
        return block;
    }

    WideComponentInput make_wide_snarl_input(gfa_wide::Partition &partition,
                                             const gfa_wide::ComponentRange &component,
                                             std::uint64_t graph_node_count, std::uint32_t threads,
                                             gfa_wide::EdgeColumns &local_edges)
    {
        if (!component.uses_u32_local_ids)
        {
            return prepare_wide_component_input(partition, component, graph_node_count, threads);
        }

        const std::size_t edge_count =
            checked_size(component.edge_count, "too many component edges");
        const std::size_t edge_begin =
            checked_size(component.edge_begin, "too many component edges");
        if (edge_begin > partition.local_sources.size() ||
            edge_count > partition.local_sources.size() - edge_begin ||
            partition.local_targets.size() != partition.local_sources.size() ||
            partition.local_orientations.size() != partition.local_sources.size())
        {
            throw std::runtime_error("invalid component edge mapping");
        }
        writer.set_global_counts(global);
    }

        local_edges.resize(edge_count);
        parallel_ranges(edge_count, threads,
                        [&](std::size_t begin, std::size_t end)
                        {
                            for (std::size_t edge = begin; edge < end; ++edge)
                            {
                                const std::size_t source_edge = edge_begin + edge;
                                local_edges.source[edge] = partition.local_sources[source_edge];
                                local_edges.target[edge] = partition.local_targets[source_edge];
                                local_edges.orientation[edge] =
                                    partition.local_orientations[source_edge];
                            }
                        });
        return {&local_edges, 0, edge_count};
    }

    Fragment build_wide_block_fragment(const gfa_wide::Graph &graph,
                                       const std::uint64_t *component_node_mapping,
                                       std::uint64_t component_node_count, bool identity_mapping,
                                       const WideComponentInput &input, const WideBlocks &forest,
                                       std::size_t block, const CutIndex *cut_index,
                                       std::uint32_t threads, std::string_view profile)
    {
        check_wide_block(forest, block);
        const std::uint64_t node_begin = forest.node_offsets[block];
        const std::uint64_t node_end = forest.node_offsets[block + 1];
        const std::uint64_t edge_begin = forest.edge_offsets[block];
        const std::uint64_t edge_end = forest.edge_offsets[block + 1];
        const std::size_t node_count = checked_size(node_end - node_begin, "too many block nodes");
        const std::size_t edge_count = checked_size(edge_end - edge_begin, "too many block edges");

        Fragment fragment;
        fragment.local_to_global.reserve(node_count);
        std::unordered_map<std::uint64_t, std::uint32_t> local_nodes;
        local_nodes.reserve(node_count);
        const auto add_node = [&](std::uint64_t component_node)
        {
            if (component_node >= component_node_count)
            {
                throw std::runtime_error("wide BC-tree node is outside its component");
            }
            const auto local = checked_u32(fragment.local_to_global.size(), "too many block nodes");
            const auto [position, inserted] = local_nodes.emplace(component_node, local);
            if (inserted)
            {
                if (fragment.local_to_global.size() == node_count)
                {
                    throw std::runtime_error("wide BC-tree block has too many nodes");
                }
                fragment.local_to_global.push_back(
                    identity_mapping ? component_node
                                     : component_node_mapping[checked_size(
                                           component_node, "too many component nodes")]);
                if (cut_index != nullptr)
                {
                    const std::size_t cut = cut_index->find(component_node);
                    if (cut != CutIndex::npos)
                    {
                        fragment.cuts.push_back({cut, local});
                    }
                }
            }
            return position->second;
        };
        if (!forest.derived_nodes)
        {
            for (std::size_t local = 0; local < node_count; ++local)
            {
                const std::uint64_t component_node =
                    forest.nodes[checked_size(node_begin + local, "too many block nodes")];
                if (add_node(component_node) != local)
                {
                    throw std::runtime_error("wide BC-tree block repeats a node");
                }
            }
        }

        std::vector<std::uint32_t> sources(edge_count);
        std::vector<std::uint32_t> targets(edge_count);
        std::vector<std::uint8_t> orientations(edge_count);
        for (std::size_t edge = 0; edge < edge_count; ++edge)
        {
            const std::uint64_t component_edge =
                forest.edges[checked_size(edge_begin + edge, "too many block edges")];
            const std::size_t component_edge_index =
                checked_size(component_edge, "too many component edges");
            if (component_edge_index >= input.size())
            {
                throw std::runtime_error("wide BC-tree edge is outside its component");
            }
            if (forest.derived_nodes)
            {
                sources[edge] = add_node(input.source(component_edge_index));
                targets[edge] = add_node(input.target(component_edge_index));
            }
            else
            {
                const auto source = local_nodes.find(input.source(component_edge_index));
                const auto target = local_nodes.find(input.target(component_edge_index));
                if (source == local_nodes.end() || target == local_nodes.end())
                {
                    throw std::runtime_error(
                        "wide BC-tree block does not contain an edge endpoint");
                }
                sources[edge] = source->second;
                targets[edge] = target->second;
            }
            orientations[edge] = input.orientation(component_edge_index);
        }
        if (fragment.local_to_global.size() != node_count)
        {
            throw std::runtime_error("wide BC-tree block has too few nodes");
        }

        auto index = build_local_index(
            graph, fragment.local_to_global.data(), checked_u32(node_count, "too many block nodes"),
            sources.data(), targets.data(), orientations.data(),
            checked_u32(edge_count, "too many block edges"), threads, profile, &fragment.blocks);
        fragment.payload = serialize_index(std::move(index));
        return fragment;
    }

    void append_wide_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                               std::size_t component_index, bool release_wide_input,
                               std::uint32_t threads, spqr_partition_index::Writer &writer,
                               spqr_partition_index::GlobalCounts &global,
                               spqr_partition_index::BlockCutManifest &manifest,
                               std::vector<std::uint8_t> &manifest_degrees,
                               std::vector<std::uint64_t> &shard_nodes,
                               std::vector<std::uint8_t> &oriented_shards, std::string_view profile)
    {
        const auto &component = partition.components[component_index];
        const std::uint64_t *mapping =
            component.identity_mapping ? nullptr : component_nodes(partition, component);
        WideComponentInput input =
            prepare_wide_component_input(partition, component, graph.node_count(), threads);
        WideBlocks forest = build_component_blocks(component.node_count, input, true);
        if (forest.component_count != 1)
        {
            throw std::runtime_error("wide BC-tree does not match its connected component");
        }
        if (forest.node_offsets.empty() || forest.node_offsets.size() != forest.edge_offsets.size())
        {
            throw std::runtime_error("invalid wide BC-tree layout");
        }
        writer.add_section(spqr_partition_index::wide_graph_component_section_type,
                           [&](std::ostream &out)
                           {
                               spqr_partition_index::write_wide_graph_component(
                                   out, partition, component, forest.cut_vertices.values,
                                   forest.cut_vertices.length);
                           });

        const std::size_t block_count = forest.node_offsets.size() - 1;
        if (block_count != 0)
        {
            manifest.components.push_back(
                {manifest.blocks.size(), static_cast<std::uint64_t>(block_count)});
        }

        std::size_t release_block = block_count;
        std::uint64_t release_edges = 0;
        for (std::size_t block = 0; block < block_count; ++block)
        {
            if (!block_needs_wide_payload(forest, block))
                continue;
            const std::uint64_t edge_count =
                forest.edge_offsets[block + 1] - forest.edge_offsets[block];
            if (release_block == block_count || edge_count > release_edges)
            {
                release_block = block;
                release_edges = edge_count;
            }
        }
        const auto output_block = [block_count, release_block](std::size_t position)
        {
            if (release_block == block_count || position < release_block)
                return position;
            return position + 1 == block_count ? release_block : position + 1;
        };
        std::unique_ptr<CutIndex> cut_index;
        std::unique_ptr<CutIncidenceCollector> cut_incidences;
        std::vector<std::uint8_t> cut_degrees;
        if (!forest.cut_vertices.empty())
        {
            cut_index =
                std::make_unique<CutIndex>(forest.cut_vertices, component.node_count, threads);
            cut_degrees = cut_degree_masks(input, *cut_index, forest.cut_vertices.size(), threads);
            if (block_count != 0)
            {
                cut_incidences = std::make_unique<CutIncidenceCollector>(
                    manifest, manifest_degrees, forest.cut_vertices, cut_degrees, mapping,
                    component.identity_mapping);
            }
        }
        const auto finish_cuts = [&]()
        {
            if (cut_incidences)
            {
                cut_incidences->finish();
                cut_incidences.reset();
            }
        };

        const std::size_t workers =
            std::max<std::size_t>(1, std::min<std::size_t>(threads, block_count));
        const std::uint32_t child_threads =
            std::max<std::uint32_t>(1, threads / static_cast<std::uint32_t>(workers));
        bool keep_component_nodes = false;
        for (std::size_t position = 0; position < block_count;)
        {
            const std::size_t block = output_block(position);
            if (block_needs_wide_payload(forest, block))
            {
                const std::uint64_t edge_count =
                    forest.edge_offsets[block + 1] - forest.edge_offsets[block];
                const std::uint64_t node_begin = forest.node_offsets[block];
                const std::size_t node_count = checked_size(
                    forest.node_offsets[block + 1] - node_begin, "too many block nodes");
                const bool release_input_columns =
                    release_wide_input && block == release_block && input.owns_all_edges();
                WideFragment fragment = prepare_wide_block_payload(
                    mapping, component.node_count, component.identity_mapping, input, forest, block,
                    cut_index.get(), cut_incidences.get(), manifest.blocks.size(), threads,
                    release_input_columns);
                if (block == release_block)
                {
                    finish_cuts();
                    forest = {};
                    if (release_wide_input)
                    {
                        partition.wide_edge_indices.clear();
                        release_wide_input = false;
                        keep_component_nodes = true;
                    }
                }
                const std::uint64_t shard = writer.shards().size();
                const spqr_partition_index::ShardCounts counts{node_count, edge_count, 1, 1};
                const auto write_payload = [&](std::ostream &out)
                {
                    std::vector<std::uint64_t>().swap(fragment.local_to_global);
                    write_wide_block_payload(out, fragment);
                };
                const bool full_component = node_count == component.node_count;
                if (component.identity_mapping && full_component)
                {
                    writer.add_identity_shard(counts, write_payload);
                }
                else if (full_component)
                {
                    writer.add_shard(counts, mapping, component.node_count, write_payload);
                }
                else
                {
                    writer.add_shard(counts, fragment.local_to_global.data(), node_count,
                                     write_payload);
                }
                oriented_shards.push_back(static_cast<std::uint8_t>((component.root & 1u) == 0));
                if (keep_component_nodes)
                {
                    keep_pending_component_nodes(partition);
                    keep_component_nodes = false;
                }
                shard_nodes.push_back(node_count);
                manifest.blocks.push_back({shard, spqr_partition_index::block_cut_wide_spqr_flag});
                add_count(global.blocks, 1, "too many SPQR blocks");
                ++position;
                continue;
            }

            std::size_t batch_end = std::min(block_count, position + workers);
            for (std::size_t current = position; current < batch_end; ++current)
            {
                if (block_needs_wide_payload(forest, output_block(current)))
                {
                    batch_end = current;
                    break;
                }
            }
            std::vector<std::future<Fragment>> fragments;
            fragments.reserve(batch_end - position);
            for (std::size_t current = position; current < batch_end; ++current)
            {
                const std::size_t current_block = output_block(current);
                fragments.push_back(std::async(std::launch::async,
                                               [&, current_block]()
                                               {
                                                   return build_wide_block_fragment(
                                                       graph, mapping, component.node_count,
                                                       component.identity_mapping, input, forest,
                                                       current_block, cut_index.get(),
                                                       child_threads, profile);
                                               }));
            }
            for (std::size_t current = position; current < batch_end; ++current)
            {
                const std::size_t current_block = output_block(current);
                Fragment fragment = fragments[current - position].get();
                const std::uint64_t shard = writer.shards().size();
                const std::uint64_t edge_count =
                    forest.edge_offsets[current_block + 1] - forest.edge_offsets[current_block];
                writer.add_shard({static_cast<std::uint64_t>(fragment.local_to_global.size()),
                                  edge_count, 1, fragment.blocks},
                                 fragment.local_to_global, fragment.payload);
                oriented_shards.push_back(static_cast<std::uint8_t>((component.root & 1u) == 0));
                shard_nodes.push_back(fragment.local_to_global.size());
                if (cut_incidences)
                {
                    cut_incidences->append(manifest.blocks.size(), fragment.cuts);
                }
                manifest.blocks.push_back({shard, 0});
                add_count(global.blocks, fragment.blocks, "too many SPQR blocks");
            }
            position = batch_end;
        }

        finish_cuts();
        if (release_wide_input)
        {
            partition.wide_edge_indices.clear();
            keep_pending_component_nodes(partition);
        }
    }

    std::vector<std::uint8_t>
    build_component_fragment(const gfa_wide::Graph &graph, const gfa_wide::Partition &partition,
                             std::size_t component_index, std::uint32_t threads,
                             std::uint64_t *output_block_count, std::string_view profile)
    {
        auto index = build_component_index(graph, partition, component_index, threads, profile,
                                           output_block_count);
        return serialize_index(std::move(index));
    }

    void WideGraphDeleter::operator()(SpqrGraphFFI64 *graph) const
    {
        spqr_graph_free_u64(graph);
    }

    WideSnarlBlocks build_wide_snarl_blocks(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                            std::size_t component_index, std::uint32_t threads)
    {
        if (component_index >= partition.components.size())
        {
            throw std::out_of_range("GFA component index");
        }
        const auto &component = partition.components[component_index];
        const std::uint64_t *mapping =
            component.identity_mapping ? nullptr : component_nodes(partition, component);
        gfa_wide::EdgeColumns local_edges;
        WideComponentInput input =
            make_wide_snarl_input(partition, component, graph.node_count(), threads, local_edges);
        WideBlocks forest = build_component_blocks(component.node_count, input, true);
        if (forest.component_count != 1 || forest.node_offsets.empty() ||
            forest.node_offsets.size() != forest.edge_offsets.size())
        {
            throw std::runtime_error("invalid wide BC-tree layout");
        }

        WideSnarlBlocks result;
        const std::size_t block_count = forest.node_offsets.size() - 1;
        result.blocks.reserve(block_count);
        if (block_count != 0)
        {
            result.manifest.components.push_back({0, static_cast<std::uint64_t>(block_count)});
        }
        result.cut_vertices.resize(forest.cut_vertices.size());
        for (std::size_t cut = 0; cut < result.cut_vertices.size(); ++cut)
        {
            result.cut_vertices[cut] = forest.cut_vertices[cut];
        }

        std::unique_ptr<CutIndex> cut_index;
        std::unique_ptr<CutIncidenceCollector> cut_incidences;
        if (!forest.cut_vertices.empty())
        {
            cut_index =
                std::make_unique<CutIndex>(forest.cut_vertices, component.node_count, threads);
            result.cut_degrees =
                cut_degree_masks(input, *cut_index, forest.cut_vertices.size(), threads);
            if (block_count != 0)
            {
                cut_incidences = std::make_unique<CutIncidenceCollector>(
                    result.manifest, result.manifest_degrees, forest.cut_vertices,
                    result.cut_degrees, mapping, component.identity_mapping);
            }
        }

        std::vector<std::uint64_t> shard_nodes;
        shard_nodes.reserve(block_count);
        for (std::size_t block = 0; block < block_count; ++block)
        {
            const std::uint64_t node_count =
                forest.node_offsets[block + 1] - forest.node_offsets[block];
            const std::uint64_t edge_count =
                forest.edge_offsets[block + 1] - forest.edge_offsets[block];
            WideFragment fragment = prepare_wide_block_payload(
                mapping, component.node_count, component.identity_mapping, input, forest, block,
                cut_index.get(), cut_incidences.get(), block, threads, false);
            WideSnarlBlock stored = keep_wide_snarl_block(std::move(fragment));
            if (stored.local_to_global.empty())
            {
                if (component.identity_mapping)
                {
                    stored.identity_mapping = true;
                }
                else
                {
                    stored.local_to_global.assign(
                        mapping,
                        mapping + checked_size(component.node_count, "too many component nodes"));
                }
            }
            if (stored.graph.source_node_count != node_count ||
                stored.graph.source_edge_count != edge_count)
            {
                throw std::runtime_error("wide BC-tree block count changed");
            }
            shard_nodes.push_back(node_count);
            result.blocks.push_back(std::move(stored));
            result.manifest.blocks.push_back({static_cast<std::uint64_t>(block),
                                              spqr_partition_index::block_cut_wide_spqr_flag});
        }
        if (cut_incidences)
            cut_incidences->finish();
        if (result.manifest_degrees.size() != result.manifest.cuts.size())
        {
            throw std::runtime_error("wide BC-tree cut degree count changed");
        }
        result.manifest.validate(graph.node_count(), shard_nodes);
        return result;
    }

    spqr_partition_index::WideSpqrPayload
    build_wide_snarl_payload(WideSnarlBlock &block, spqr_partition_index::WideSpqrGraph graph)
    {
        if (!block.spqr_graph || graph.sources.size() != graph.targets.size() ||
            graph.sources.size() != graph.orientations.size())
        {
            throw std::runtime_error("invalid wide SPQR block");
        }
        using Result =
            std::unique_ptr<SpqrPayloadResult64, decltype(&spqr_payload_result_free_u64)>;
        Result result{spqr_build_u64_payload_releasing(block.spqr_graph.release()),
                      spqr_payload_result_free_u64};
        if (!result)
            throw std::runtime_error("cannot build wide local SPQR tree");
        return spqr_partition_index::make_wide_spqr_payload_from_payload_tree(
            spqr_payload_result_tree_u64(result.get()), graph.source_node_count,
            graph.source_edge_count, graph.node_count, std::move(graph.sources),
            std::move(graph.targets), std::move(graph.orientations));
    }

    void build_partitioned_spqri(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                 const std::string &output_path, std::uint32_t threads,
                                 std::uint32_t max_component_workers, std::string_view profile)
    {
        const std::string view = canonical_graph_profile(profile);
        if (!graph_profile_is_supported_spqr_tree_profile(view))
        {
            throw std::invalid_argument("unsupported wide SPQR graph profile");
        }
        if (graph.haplotype_paths.empty() != graph.haplotype_steps.empty())
        {
            throw std::runtime_error(
                "partitioned SPQRI haplotype paths and steps must be present together");
        }
        graph.edges.source.clear();
        graph.edges.target.clear();
        std::vector<std::uint8_t>().swap(graph.edges.orientation);

        std::uint64_t graph_edges = 0;
        std::uint64_t largest_component_edges = 0;
        std::size_t last_wide_component = partition.components.size();
        for (std::size_t index = 0; index < partition.components.size(); ++index)
        {
            const auto &component = partition.components[index];
            add_count(graph_edges, component.edge_count, "too many GFA edges");
            largest_component_edges = std::max(largest_component_edges, component.edge_count);
            if (!component.uses_u32_local_ids && component.edge_count != 0)
            {
                last_wide_component = index;
            }
        }

        std::uint64_t component_count = partition.isolated_components;
        add_count(component_count, static_cast<std::uint64_t>(partition.components.size()),
                  "too many GFA components");
        spqr_partition_index::GlobalCounts global{graph.node_count(), graph_edges, component_count,
                                                  0};
        spqr_partition_index::Writer writer(output_path, global);
        if (!graph_profile_is_raw(view))
        {
            writer.add_section(
                spqr_partition_index::graph_profile_section_type, [&](std::ostream &out)
                { out.write(view.data(), static_cast<std::streamsize>(view.size())); });
        }
        spqr_partition_index::BlockCutManifest manifest;
        std::vector<std::uint8_t> manifest_degrees;
        std::vector<std::uint64_t> shard_nodes;
        std::vector<std::uint8_t> oriented_shards;
        bool has_wide_component = false;
        const bool one_component_dominates =
            largest_component_edges >= graph_edges / 2u + graph_edges % 2u;
        const std::size_t worker_limit =
            max_component_workers == 0 ? static_cast<std::size_t>(threads)
                                       : std::min<std::size_t>(threads, max_component_workers);
        const std::size_t workers =
            one_component_dominates
                ? 1
                : std::max<std::size_t>(
                      1, std::min<std::size_t>(worker_limit, partition.components.size()));
        const std::uint32_t child_threads = std::max<std::uint32_t>(1, threads / workers);

        for (std::size_t component = 0; component < partition.components.size(); ++component)
        {
            if (partition.components[component].uses_u32_local_ids ||
                partition.components[component].edge_count == 0)
            {
                continue;
            }
            append_wide_component(graph, partition, component, component == last_wide_component,
                                  threads, writer, global, manifest, manifest_degrees, shard_nodes,
                                  oriented_shards, view);
            has_wide_component = true;
        }

        for (std::size_t component = 0; component < partition.components.size();)
        {
            if (!partition.components[component].uses_u32_local_ids ||
                partition.components[component].edge_count == 0)
            {
                ++component;
                continue;
            }

            const std::size_t batch_begin = component;
            const std::size_t batch_limit =
                std::min(partition.components.size(), batch_begin + workers);
            while (component < batch_limit && partition.components[component].uses_u32_local_ids &&
                   partition.components[component].edge_count != 0)
            {
                ++component;
            }
            const std::size_t batch_end = component;
            std::vector<std::future<Fragment>> fragments;
            fragments.reserve(batch_end - batch_begin);
            for (std::size_t current = batch_begin; current < batch_end; ++current)
            {
                fragments.push_back(std::async(std::launch::async,
                                               [&, current]()
                                               {
                                                   Fragment fragment;
                                                   fragment.payload = build_component_fragment(
                                                       graph, partition, current, child_threads,
                                                       &fragment.blocks, view);
                                                   return fragment;
                                               }));
            }
            for (std::size_t current = batch_begin; current < batch_end; ++current)
            {
                Fragment fragment = fragments[current - batch_begin].get();
                const auto &range = partition.components[current];
                add_count(global.blocks, fragment.blocks, "too many SPQR blocks");
                const auto write_payload = [&](std::ostream &out)
                {
                    out.write(reinterpret_cast<const char *>(fragment.payload.data()),
                              static_cast<std::streamsize>(fragment.payload.size()));
                };
                const spqr_partition_index::ShardCounts counts{range.node_count, range.edge_count,
                                                               1, fragment.blocks};
                if (range.identity_mapping)
                {
                    writer.add_identity_shard(counts, write_payload);
                }
                else
                {
                    writer.add_shard(counts, component_nodes(partition, range), range.node_count,
                                     write_payload);
                }
                shard_nodes.push_back(range.node_count);
                oriented_shards.push_back(static_cast<std::uint8_t>((range.root & 1u) == 0));
            }
        }

        if (graph_profile_is_oriented_bidirected(view))
        {
            if (oriented_shards.size() != writer.shards().size())
            {
                throw std::runtime_error("oriented shard selection count mismatch");
            }
            writer.add_section(spqr_partition_index::oriented_shards_section_type, oriented_shards);
        }
        if (!manifest.blocks.empty())
        {
            if (manifest_degrees.size() != manifest.cuts.size())
            {
                throw std::runtime_error("block-cut degree count mismatch");
            }
            manifest.validate(graph.node_count(), shard_nodes);
            writer.add_section(spqr_partition_index::block_cut_section_type,
                               [&](std::ostream &out) { manifest.write(out); });
            writer.add_section(spqr_partition_index::block_cut_degrees_section_type,
                               manifest_degrees);
        }
        const bool has_haplotype_evidence =
            !graph.haplotype_paths.empty() && !graph.haplotype_steps.empty();
        if (has_wide_component || !graph_profile_is_raw(view) || has_haplotype_evidence)
        {
            writer.add_section(spqr_partition_index::global_node_names_section_type,
                               [&](std::ostream &out)
                               { spqr_partition_index::write_global_node_names(out, graph); });
        }
        if (has_haplotype_evidence)
        {
            writer.add_section(spqr_partition_index::global_haplotypes_section_type,
                               [&](std::ostream &out)
                               { spqr_partition_index::write_global_haplotypes(out, graph); });
        }
        writer.set_global_counts(global);
        writer.finish();
    }

    void build_partitioned_spqri(gfa_wide::Graph &graph, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers,
                                 std::string_view profile)
    {
        apply_wide_spqr_profile(graph, profile, threads);
        auto partition = gfa_wide::partition_connected_releasing_edges(graph, threads);
        build_partitioned_spqri(graph, partition, output_path, threads, max_component_workers,
                                profile);
    }

    void build_partitioned_spqri(const std::string &gfa_path, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers,
                                 std::string_view profile)
    {
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        auto seconds_since = [](Clock::time_point point)
        { return std::chrono::duration<double>(Clock::now() - point).count(); };

        std::cerr << "[spqri] reading GFA with " << threads << " threads\n";
        auto graph = gfa_wide::read_mmap(gfa_path, threads);
        apply_wide_spqr_profile(graph, profile, threads);
        auto phase = Clock::now();
        std::cerr << "[spqri] GFA read in " << seconds_since(started)
                  << " s; partitioning components\n";
        auto partition = gfa_wide::partition_connected_releasing_edges(graph, threads);
        std::cerr << "[spqri] components partitioned in " << seconds_since(phase)
                  << " s; building shards\n";
        phase = Clock::now();
        build_partitioned_spqri(graph, partition, output_path, threads, max_component_workers,
                                profile);
        std::cerr << "[spqri] shards written in " << seconds_since(phase) << " s; total "
                  << seconds_since(started) << " s\n";
    }

}
