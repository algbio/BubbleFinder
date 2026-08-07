// Finds snarls, superbubbles and ultrabubbles in very big blocks whose ids need 64 bits, with the cycle checks this
// needs. Same search as spqr_bubbles.cpp, kept apart so that normal blocks keep their smaller 32 bit ids.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "spqr64_bubbles.hpp"
#include "util/thread_group.hpp"

// Finds superbubbles in a directed graph with 64 bit node ids, using several threads.
namespace wide_clsd
{
    namespace
    {

        constexpr Vertex none = std::numeric_limits<Vertex>::max();

        enum State : std::uint8_t
        {
            clean,
            cycle_search_state,
            cycle_finished,
            cycle,
            path,
            path_finished,
            detect_state,
            finished,
        };

        std::size_t as_size(Vertex value, const char *what)
        {
            if (value > static_cast<Vertex>(std::numeric_limits<std::size_t>::max()))
            {
                throw std::runtime_error(what);
            }
            return static_cast<std::size_t>(value);
        }

        std::size_t checked_count(Vertex value, const char *what)
        {
            const std::size_t count = as_size(value, what);
            if (count > std::vector<Vertex>().max_size())
                throw std::runtime_error(what);
            return count;
        }

        Vertex checked_add(Vertex left, Vertex right, const char *what)
        {
            if (right > std::numeric_limits<Vertex>::max() - left)
            {
                throw std::runtime_error(what);
            }
            return left + right;
        }

        IdColumn::Width column_width(Vertex value)
        {
            constexpr Vertex max_u32 = std::numeric_limits<std::uint32_t>::max();
            constexpr Vertex max_u40 = (Vertex{1} << 40) - 1;
            return value <= max_u32   ? IdColumn::Width::u32
                   : value <= max_u40 ? IdColumn::Width::u40
                                      : IdColumn::Width::u64;
        }

    }

    IdColumn::IdColumn(std::vector<Vertex> values)
    {
        assign(std::move(values));
    }

    void IdColumn::assign(std::vector<Vertex> values)
    {
        Vertex maximum = 0;
        for (const Vertex value : values)
            maximum = std::max(maximum, value);

        const Width width = column_width(maximum);
        u32_ = {};
        u40_ = {};
        u64_ = {};
        width_ = width;
        size_ = 0;
        if (width == Width::u64)
        {
            u64_ = std::move(values);
            size_ = static_cast<Vertex>(u64_.size());
            return;
        }
        reserve(static_cast<Vertex>(values.size()));
        for (const Vertex value : values)
            append(value);
    }

    void IdColumn::reserve(Vertex count)
    {
        const std::size_t size = as_size(count, "wide CLSD column size overflows size_t");
        switch (width_)
        {
        case Width::u32:
            u32_.reserve(size);
            return;
        case Width::u40:
            if (size > std::numeric_limits<std::size_t>::max() / 5)
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u40_.reserve(size * 5);
            return;
        case Width::u64:
            u64_.reserve(size);
            return;
        }
    }

    void IdColumn::resize(Vertex count, Vertex max_value_hint)
    {
        const std::size_t size = as_size(count, "wide CLSD column size overflows size_t");
        const Width width = column_width(max_value_hint);
        u32_ = {};
        u40_ = {};
        u64_ = {};
        width_ = width;
        size_ = count;
        switch (width_)
        {
        case Width::u32:
            if (size > std::vector<std::uint32_t>().max_size())
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u32_.assign(size, 0);
            return;
        case Width::u40:
            if (size > std::numeric_limits<std::size_t>::max() / 5 ||
                size * 5 > std::vector<std::uint8_t>().max_size())
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u40_.assign(size * 5, 0);
            return;
        case Width::u64:
            if (size > std::vector<Vertex>().max_size())
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u64_.assign(size, 0);
            return;
        }
    }

    void IdColumn::push_back(Vertex value)
    {
        constexpr Vertex max_u32 = std::numeric_limits<std::uint32_t>::max();
        constexpr Vertex max_u40 = (Vertex{1} << 40) - 1;
        if (width_ == Width::u32 && value > max_u32)
        {
            promote(value <= max_u40 ? Width::u40 : Width::u64);
        }
        else if (width_ == Width::u40 && value > max_u40)
        {
            promote(Width::u64);
        }
        append(value);
    }

    void IdColumn::set(Vertex index, Vertex value)
    {
        if (index >= size_)
            throw std::runtime_error("wide CLSD column index is out of range");
        const std::size_t offset = as_size(index, "wide CLSD column index overflows size_t");
        constexpr Vertex max_u32 = std::numeric_limits<std::uint32_t>::max();
        constexpr Vertex max_u40 = (Vertex{1} << 40) - 1;
        switch (width_)
        {
        case Width::u32:
            if (value > max_u32)
                break;
            u32_[offset] = static_cast<std::uint32_t>(value);
            return;
        case Width::u40:
            if (value > max_u40)
                break;
            u40_[offset * 5] = static_cast<std::uint8_t>(value);
            u40_[offset * 5 + 1] = static_cast<std::uint8_t>(value >> 8);
            u40_[offset * 5 + 2] = static_cast<std::uint8_t>(value >> 16);
            u40_[offset * 5 + 3] = static_cast<std::uint8_t>(value >> 24);
            u40_[offset * 5 + 4] = static_cast<std::uint8_t>(value >> 32);
            return;
        case Width::u64:
            u64_[offset] = value;
            return;
        }
        throw std::runtime_error("wide CLSD column max_value_hint is too small");
    }

    Vertex IdColumn::operator[](Vertex index) const
    {
        const std::size_t offset = as_size(index, "wide CLSD column index overflows size_t");
        switch (width_)
        {
        case Width::u32:
            return u32_[offset];
        case Width::u40:
        {
            const std::size_t byte = offset * 5;
            return static_cast<Vertex>(u40_[byte]) | (static_cast<Vertex>(u40_[byte + 1]) << 8) |
                   (static_cast<Vertex>(u40_[byte + 2]) << 16) |
                   (static_cast<Vertex>(u40_[byte + 3]) << 24) |
                   (static_cast<Vertex>(u40_[byte + 4]) << 32);
        }
        case Width::u64:
            return u64_[offset];
        }
        return 0;
    }

    void IdColumn::promote(Width width)
    {
        if (width == width_)
            return;
        const std::size_t size = as_size(size_, "wide CLSD column size overflows size_t");
        if (width == Width::u40)
        {
            if (size > std::numeric_limits<std::size_t>::max() / 5)
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            std::vector<std::uint8_t> values(size * 5);
            for (std::size_t i = 0; i < size; ++i)
            {
                const Vertex value = u32_[i];
                const std::size_t byte = i * 5;
                values[byte] = static_cast<std::uint8_t>(value);
                values[byte + 1] = static_cast<std::uint8_t>(value >> 8);
                values[byte + 2] = static_cast<std::uint8_t>(value >> 16);
                values[byte + 3] = static_cast<std::uint8_t>(value >> 24);
                values[byte + 4] = static_cast<std::uint8_t>(value >> 32);
            }
            u32_ = {};
            u40_ = std::move(values);
            width_ = width;
            return;
        }

        std::vector<Vertex> values(size);
        for (std::size_t i = 0; i < size; ++i)
            values[i] = (*this)[static_cast<Vertex>(i)];
        u32_ = {};
        u40_ = {};
        u64_ = std::move(values);
        width_ = Width::u64;
    }

    void IdColumn::append(Vertex value)
    {
        if (size_ == std::numeric_limits<Vertex>::max())
        {
            throw std::runtime_error("wide CLSD column size overflows uint64_t");
        }
        switch (width_)
        {
        case Width::u32:
            u32_.push_back(static_cast<std::uint32_t>(value));
            break;
        case Width::u40:
            if (size_ > static_cast<Vertex>(std::numeric_limits<std::size_t>::max() / 5 - 1))
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u40_.resize((static_cast<std::size_t>(size_) + 1) * 5);
            u40_[static_cast<std::size_t>(size_) * 5] = static_cast<std::uint8_t>(value);
            u40_[static_cast<std::size_t>(size_) * 5 + 1] = static_cast<std::uint8_t>(value >> 8);
            u40_[static_cast<std::size_t>(size_) * 5 + 2] = static_cast<std::uint8_t>(value >> 16);
            u40_[static_cast<std::size_t>(size_) * 5 + 3] = static_cast<std::uint8_t>(value >> 24);
            u40_[static_cast<std::size_t>(size_) * 5 + 4] = static_cast<std::uint8_t>(value >> 32);
            break;
        case Width::u64:
            u64_.push_back(value);
            break;
        }
        ++size_;
    }

    namespace
    {

        std::size_t worker_count(Vertex count, std::size_t requested)
        {
            if (count < 2 || requested == 1)
                return 1;
            if (requested == 0)
                requested = std::thread::hardware_concurrency();
            if (requested == 0)
                requested = 1;
            const Vertex limit =
                std::min(count, static_cast<Vertex>(std::numeric_limits<std::size_t>::max()));
            return std::max<std::size_t>(1, std::min(requested, static_cast<std::size_t>(limit)));
        }

        template <class Function>
        void parallel_for_indexed(Vertex count, std::size_t requested, const Function &function)
        {
            const std::size_t workers = worker_count(count, requested);
            if (workers == 1)
            {
                function(0, count, 0);
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            std::vector<std::thread> threads;
            threads.reserve(workers);
            const Vertex block = count / workers;
            const Vertex remainder = count % workers;
            Vertex begin = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const Vertex length = block + (worker < remainder ? 1 : 0);
                const Vertex end = begin + length;
                threads.emplace_back(
                    [&, begin, end, worker]
                    {
                        try
                        {
                            function(begin, end, worker);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error)
                                error = std::current_exception();
                        }
                    });
                begin = end;
            }
            for (std::thread &thread : threads)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        template <class Function>
        void parallel_for(Vertex count, std::size_t requested, const Function &function)
        {
            parallel_for_indexed(count, requested, [&](Vertex begin, Vertex end, std::size_t)
                                 { function(begin, end); });
        }

        struct EdgeRange
        {
            Vertex begin;
            Vertex end;
        };

        template <class Function>
        void parallel_ranges(const std::vector<EdgeRange> &ranges, const Function &function)
        {
            if (ranges.size() < 2)
            {
                if (!ranges.empty())
                    function(ranges.front());
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            std::vector<std::thread> threads;
            threads.reserve(ranges.size());
            for (const EdgeRange range : ranges)
            {
                threads.emplace_back(
                    [&, range]
                    {
                        try
                        {
                            function(range);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error)
                                error = std::current_exception();
                        }
                    });
            }
            for (std::thread &thread : threads)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        std::vector<EdgeRange> sorted_ranges(const IdColumn &owners, std::size_t requested)
        {
            const Vertex count = owners.size();
            const std::size_t workers = worker_count(count, requested);
            if (workers == 1)
                return {{0, count}};

            std::vector<EdgeRange> ranges;
            ranges.reserve(workers);
            Vertex begin = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const std::size_t remaining_workers = workers - worker;
                Vertex end =
                    worker + 1 == workers ? count : begin + (count - begin) / remaining_workers;
                if (end == begin)
                    ++end;
                if (end != count)
                {
                    while (end < count && owners[end - 1] == owners[end])
                        ++end;
                }
                if (end != begin)
                    ranges.push_back({begin, end});
                begin = end;
                if (begin == count)
                    break;
            }
            if (ranges.empty())
                ranges.push_back({0, count});
            return ranges;
        }

        struct Csr
        {
            std::vector<Vertex> offsets;
            IdColumn neighbors;

            Vertex begin(Vertex vertex) const
            {
                return offsets[as_size(vertex, "wide CLSD vertex index overflows size_t")];
            }

            Vertex end(Vertex vertex) const
            {
                return offsets[as_size(vertex + 1, "wide CLSD vertex index overflows size_t")];
            }
        };

        struct Validation
        {
            bool source_sorted;
            bool target_sorted;
        };

        struct ValidationSlice
        {
            bool source_sorted = true;
            bool target_sorted = true;
            Vertex first_source = 0;
            Vertex last_source = 0;
            Vertex first_target = 0;
            Vertex last_target = 0;
        };

        Validation check_columns(const EdgeList &edges, std::size_t threads)
        {
            if (edges.source.size() != edges.target.size())
            {
                throw std::runtime_error("wide CLSD source and target columns differ in size");
            }
            if (edges.node_count == none)
            {
                throw std::runtime_error("wide CLSD vertex count is too large");
            }
            checked_count(edges.node_count, "wide CLSD vertex count overflows size_t");
            const std::size_t workers = worker_count(edges.source.size(), threads);
            if (workers == 1)
            {
                for (Vertex edge = 0; edge < edges.source.size(); ++edge)
                {
                    if (edges.source[edge] >= edges.node_count ||
                        edges.target[edge] >= edges.node_count)
                    {
                        throw std::runtime_error("wide CLSD edge endpoint is out of range");
                    }
                }
                return {false, false};
            }

            std::vector<ValidationSlice> slices(workers);
            parallel_for_indexed(
                edges.source.size(), threads,
                [&](Vertex begin, Vertex end, std::size_t worker)
                {
                    ValidationSlice &slice = slices[worker];
                    slice.first_source = edges.source[begin];
                    slice.first_target = edges.target[begin];
                    Vertex previous_source = slice.first_source;
                    Vertex previous_target = slice.first_target;
                    for (Vertex edge = begin; edge < end; ++edge)
                    {
                        const Vertex source = edges.source[edge];
                        const Vertex target = edges.target[edge];
                        if (source >= edges.node_count || target >= edges.node_count)
                        {
                            throw std::runtime_error("wide CLSD edge endpoint is out of range");
                        }
                        if (edge != begin)
                        {
                            slice.source_sorted = slice.source_sorted && previous_source <= source;
                            slice.target_sorted = slice.target_sorted && previous_target <= target;
                        }
                        previous_source = source;
                        previous_target = target;
                    }
                    slice.last_source = previous_source;
                    slice.last_target = previous_target;
                });

            Validation result{true, true};
            for (std::size_t worker = 0; worker < slices.size(); ++worker)
            {
                result.source_sorted = result.source_sorted && slices[worker].source_sorted;
                result.target_sorted = result.target_sorted && slices[worker].target_sorted;
                if (worker != 0)
                {
                    result.source_sorted = result.source_sorted && slices[worker - 1].last_source <=
                                                                       slices[worker].first_source;
                    result.target_sorted = result.target_sorted && slices[worker - 1].last_target <=
                                                                       slices[worker].first_target;
                }
            }
            return result;
        }

        Csr make_csr(const EdgeList &edges, bool outgoing, bool owner_sorted, std::size_t threads)
        {
            const std::size_t vertex_size =
                checked_count(edges.node_count, "wide CLSD vertex count overflows size_t");
            if (vertex_size == std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error("wide CLSD vertex count is too large");
            }
            const Vertex edge_count = edges.source.size();
            const IdColumn &owners = outgoing ? edges.source : edges.target;
            const IdColumn &values = outgoing ? edges.target : edges.source;
            const std::vector<EdgeRange> ranges = owner_sorted
                                                      ? sorted_ranges(owners, threads)
                                                      : std::vector<EdgeRange>{{0, edge_count}};
            Csr graph;
            graph.offsets.assign(vertex_size + 1, 0);

            parallel_ranges(
                ranges,
                [&](EdgeRange range)
                {
                    for (Vertex edge = range.begin; edge < range.end; ++edge)
                    {
                        Vertex &count = graph.offsets[as_size(
                            owners[edge] + 1, "wide CLSD vertex index overflows size_t")];
                        count = checked_add(count, 1, "wide CLSD degree overflows uint64_t");
                    }
                });
            for (std::size_t vertex = 1; vertex < graph.offsets.size(); ++vertex)
            {
                graph.offsets[vertex] =
                    checked_add(graph.offsets[vertex], graph.offsets[vertex - 1],
                                "wide CLSD edge count overflows uint64_t");
            }

            graph.neighbors.resize(edge_count, edges.node_count - 1);
            parallel_ranges(
                ranges,
                [&](EdgeRange range)
                {
                    for (Vertex edge = range.end; edge != range.begin; --edge)
                    {
                        const Vertex index = edge - 1;
                        Vertex &cursor = graph.offsets[as_size(
                            owners[index] + 1, "wide CLSD vertex index overflows size_t")];
                        graph.neighbors.set(--cursor, values[index]);
                    }
                });

            for (std::size_t vertex = 0; vertex < vertex_size; ++vertex)
            {
                graph.offsets[vertex] = graph.offsets[vertex + 1];
            }
            graph.offsets.back() = edge_count;

            std::unordered_set<Vertex> seen;
            Vertex raw_begin = 0;
            Vertex write = 0;
            for (Vertex vertex = 0; vertex < edges.node_count; ++vertex)
            {
                const std::size_t offset =
                    as_size(vertex, "wide CLSD vertex index overflows size_t");
                const Vertex raw_end = graph.offsets[offset + 1];
                const Vertex degree = raw_end - raw_begin;
                if (degree <= 1)
                {
                    if (degree == 1)
                        graph.neighbors.set(write++, graph.neighbors[raw_begin]);
                }
                else
                {
                    if (degree > static_cast<Vertex>(seen.bucket_count()))
                    {
                        seen.reserve(as_size(degree, "wide CLSD degree overflows size_t"));
                    }
                    seen.clear();
                    for (Vertex edge = raw_begin; edge < raw_end; ++edge)
                    {
                        const Vertex neighbor = graph.neighbors[edge];
                        if (seen.insert(neighbor).second)
                            graph.neighbors.set(write++, neighbor);
                    }
                }
                raw_begin = raw_end;
                graph.offsets[offset + 1] = write;
            }
            return graph;
        }

        struct Frame
        {
            Vertex vertex;
            Vertex child;
            Vertex end;
            Vertex position = 0;
        };

        class Detector
        {
          public:
            Detector(std::uint64_t vertex_count, Csr &&outgoing, Csr &&incoming, Options options,
                     std::vector<Tree> *trees)
                : vertex_count_(vertex_count), outgoing_(std::move(outgoing)),
                  incoming_(std::move(incoming)), include_weak_(options.include_weak),
                  include_trivial_(options.include_trivial),
                  state_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  value_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  next_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  other_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  trees_(trees)
            {
                if (trees_ != nullptr)
                {
                    trees_->clear();
                    entrance_.assign(
                        checked_count(vertex_count_, "wide CLSD vertex count overflows size_t"), 0);
                    exit_.assign(
                        checked_count(vertex_count_, "wide CLSD vertex count overflows size_t"), 0);
                }
                parallel_for(vertex_count_, options.threads,
                             [&](Vertex begin, Vertex end)
                             {
                                 for (Vertex vertex = begin; vertex < end; ++vertex)
                                 {
                                     const std::size_t offset = index(vertex);
                                     state_[offset] = clean;
                                     value_[offset] = none;
                                     next_[offset] = none;
                                     other_[offset] = none;
                                 }
                             });
            }

            std::vector<Bubble> run()
            {
                for (Vertex vertex = 0; vertex < vertex_count_; ++vertex)
                {
                    if (incoming_.begin(vertex) != incoming_.end(vertex))
                        continue;
                    Vertex start = none;
                    create_postorder(vertex, start);
                    add_order(start, vertex, false);
                    detect(start, vertex);
                    finish(start, vertex, false);
                }

                for (Vertex vertex = 0; vertex < vertex_count_; ++vertex)
                {
                    if (state(vertex) == clean)
                        cycle_search(vertex);
                }

                if (trees_ != nullptr)
                    build_trees();
                return std::move(bubbles_);
            }

          private:
            State state(Vertex vertex) const { return static_cast<State>(state_[index(vertex)]); }

            void set_state(Vertex vertex, State value) { state_[index(vertex)] = value; }

            std::size_t index(Vertex vertex) const
            {
                return as_size(vertex, "wide CLSD vertex index overflows size_t");
            }

            Vertex postorder(Vertex vertex) const { return value_[index(vertex)]; }
            void set_postorder(Vertex vertex, Vertex position) { value_[index(vertex)] = position; }
            Vertex cycle_position(Vertex vertex) const { return value_[index(vertex)]; }
            void set_cycle_position(Vertex vertex, Vertex position)
            {
                value_[index(vertex)] = position;
            }
            Vertex lowlink(Vertex vertex) const { return value_[index(vertex)]; }
            void set_lowlink(Vertex vertex, Vertex position) { value_[index(vertex)] = position; }
            void reset_counter(Vertex vertex)
            {
                value_[index(vertex)] = none;
                next_[index(vertex)] = none;
                other_[index(vertex)] = none;
            }

            Vertex next(Vertex vertex) const { return next_[index(vertex)]; }
            void set_next(Vertex vertex, Vertex value) { next_[index(vertex)] = value; }
            Vertex max_parent(Vertex vertex) const { return other_[index(vertex)]; }
            void set_max_parent(Vertex vertex, Vertex value) { other_[index(vertex)] = value; }
            Vertex cmin(Vertex vertex) const { return next_[index(vertex)]; }
            void set_cmin(Vertex vertex, Vertex value) { next_[index(vertex)] = value; }
            Vertex cmax(Vertex vertex) const { return other_[index(vertex)]; }
            void set_cmax(Vertex vertex, Vertex value) { other_[index(vertex)] = value; }

            bool is_source(Vertex vertex) const
            {
                return incoming_.begin(vertex) == incoming_.end(vertex);
            }

            bool is_sink(Vertex vertex) const
            {
                return outgoing_.begin(vertex) == outgoing_.end(vertex);
            }

            Vertex out_neighbor(Vertex, Vertex edge) const { return outgoing_.neighbors[edge]; }
            Vertex in_neighbor(Vertex, Vertex edge) const { return incoming_.neighbors[edge]; }

            void add_bubble(Vertex entrance, Vertex exit)
            {
                if (trees_ != nullptr)
                {
                    this->entrance_[index(entrance)] = 1;
                    this->exit_[index(exit)] = 1;
                }
                if (!include_trivial_)
                {
                    const Vertex begin = outgoing_.begin(entrance);
                    const Vertex end = outgoing_.end(entrance);
                    if (begin != end)
                    {
                        const Vertex only = outgoing_.neighbors[begin];
                        bool one_neighbor = only == exit;
                        for (Vertex edge = begin + 1; one_neighbor && edge < end; ++edge)
                        {
                            one_neighbor = outgoing_.neighbors[edge] == only;
                        }
                        if (one_neighbor)
                            return;
                    }
                }
                bubbles_.emplace_back(entrance, exit);
            }

            void add_order(Vertex start, Vertex end, bool cut)
            {
                if (trees_ != nullptr)
                    orders_.push_back({start, end, cut});
            }

            void build_trees()
            {
                struct Node
                {
                    Vertex entrance = none;
                    Vertex exit = none;
                    std::vector<std::size_t> children;
                };
                std::vector<Node> nodes;
                std::vector<std::size_t> stack;
                std::vector<std::size_t> roots;
                nodes.reserve(bubbles_.size());
                stack.reserve(bubbles_.size());

                for (const Order &order : orders_)
                {
                    Vertex vertex = order.start;
                    bool first = order.cut;
                    while (true)
                    {
                        if (entrance_[index(vertex)] != 0 && !(vertex == order.end && first))
                        {
                            if (stack.empty())
                            {
                                throw std::runtime_error(
                                    "wide CLSD tree has an unmatched entrance");
                            }
                            nodes[stack.back()].entrance = vertex;
                            if (stack.size() == 1)
                                roots.push_back(stack.back());
                            stack.pop_back();
                        }
                        if (exit_[index(vertex)] != 0 && !(vertex == order.end && !first))
                        {
                            const std::size_t child = nodes.size();
                            nodes.push_back({none, vertex, {}});
                            if (!stack.empty())
                                nodes[stack.back()].children.push_back(child);
                            stack.push_back(child);
                        }
                        if (vertex == order.end)
                        {
                            if (first)
                                first = false;
                            else
                                break;
                        }
                        vertex = next(vertex);
                    }
                }

                auto copy = [&](auto &&self, std::size_t node) -> Tree
                {
                    Tree tree{nodes[node].entrance, nodes[node].exit, {}};
                    tree.children.reserve(nodes[node].children.size());
                    for (const std::size_t child : nodes[node].children)
                    {
                        tree.children.push_back(self(self, child));
                    }
                    return tree;
                };
                trees_->reserve(roots.size());
                for (const std::size_t root : roots)
                    trees_->push_back(copy(copy, root));
            }

            void create_postorder(Vertex current, Vertex &start)
            {
                std::vector<Frame> stack;
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});
                set_state(current, detect_state);
                bool first = true;
                Vertex last = none;

                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (frame.child != frame.end)
                    {
                        const Vertex child = out_neighbor(frame.vertex, frame.child++);
                        if (state(child) < detect_state)
                        {
                            set_state(child, detect_state);
                            stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                        }
                        continue;
                    }

                    const Vertex vertex = frame.vertex;
                    if (first)
                    {
                        first = false;
                        set_postorder(vertex, 0);
                        start = vertex;
                    }
                    else
                    {
                        set_postorder(vertex,
                                      checked_add(postorder(last), 1,
                                                  "wide CLSD postorder overflows uint64_t"));
                        set_next(last, vertex);
                    }
                    last = vertex;
                    stack.pop_back();
                }
            }

            void create_postorder(Vertex current, Vertex &start, Vertex &alternate_position)
            {
                std::vector<Frame> stack;
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});
                set_state(current, detect_state);
                bool first = true;
                bool first_alternate = true;
                Vertex last = none;

                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (frame.child != frame.end)
                    {
                        const Vertex child = out_neighbor(frame.vertex, frame.child);
                        if (state(child) < detect_state)
                        {
                            ++frame.child;
                            set_state(child, detect_state);
                            stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                            continue;
                        }
                        if (child == current && first_alternate)
                        {
                            first_alternate = false;
                            if (first)
                            {
                                first = false;
                                set_postorder(current, 0);
                                alternate_position = 0;
                                start = current;
                            }
                            else
                            {
                                const Vertex position = checked_add(
                                    postorder(last), 1, "wide CLSD postorder overflows uint64_t");
                                set_postorder(current, position);
                                alternate_position = position;
                                set_next(last, current);
                            }
                            last = current;
                        }
                        ++frame.child;
                        continue;
                    }

                    const Vertex vertex = frame.vertex;
                    if (first)
                    {
                        first = false;
                        set_postorder(vertex, 0);
                        start = vertex;
                    }
                    else
                    {
                        set_postorder(vertex,
                                      checked_add(postorder(last), 1,
                                                  "wide CLSD postorder overflows uint64_t"));
                        set_next(last, vertex);
                    }
                    last = vertex;
                    stack.pop_back();
                }
            }

            Vertex out_child(Vertex current, bool &discard) const
            {
                if (discard || is_sink(current))
                {
                    discard = true;
                    return none;
                }
                Vertex minimum = none;
                for (Vertex edge = outgoing_.begin(current); edge < outgoing_.end(current); ++edge)
                {
                    const Vertex child = out_neighbor(current, edge);
                    if (state(child) != detect_state || postorder(child) >= postorder(current))
                    {
                        discard = true;
                        return none;
                    }
                    if (minimum == none || postorder(child) < postorder(minimum))
                        minimum = child;
                }
                return minimum;
            }

            Vertex out_parent(Vertex current, bool &discard) const
            {
                if (is_source(current))
                {
                    discard = true;
                    return none;
                }
                Vertex maximum = none;
                for (Vertex edge = incoming_.begin(current); edge < incoming_.end(current); ++edge)
                {
                    const Vertex parent = in_neighbor(current, edge);
                    if (state(parent) != detect_state || postorder(parent) <= postorder(current))
                    {
                        discard = true;
                        return none;
                    }
                    if (maximum == none || postorder(parent) > postorder(maximum))
                        maximum = parent;
                }
                return maximum;
            }

            void detect(Vertex start, Vertex end)
            {
                std::vector<Vertex> exits;
                Vertex last = none;
                bool discard = false;

                while (true)
                {
                    const Vertex child = out_child(start, discard);
                    if (discard)
                    {
                        exits.clear();
                        discard = false;
                    }
                    else
                    {
                        if (last != none && postorder(child) == postorder(last))
                        {
                            exits.push_back(last);
                        }
                        else
                        {
                            while (!exits.empty() && postorder(exits.back()) > postorder(child))
                            {
                                const Vertex maximum = max_parent(exits.back());
                                exits.pop_back();
                                if (!exits.empty() &&
                                    postorder(max_parent(exits.back())) < postorder(maximum))
                                {
                                    set_max_parent(exits.back(), maximum);
                                }
                            }
                        }
                        if (!exits.empty() && max_parent(exits.back()) == start)
                        {
                            bool weak = false;
                            for (Vertex edge = outgoing_.begin(exits.back());
                                 edge < outgoing_.end(exits.back()); ++edge)
                            {
                                if (out_neighbor(exits.back(), edge) == start)
                                {
                                    weak = true;
                                    break;
                                }
                            }
                            if (!weak || include_weak_)
                                add_bubble(start, exits.back());
                            exits.pop_back();
                        }
                    }

                    const Vertex parent = out_parent(start, discard);
                    if (!discard)
                    {
                        set_max_parent(start, parent);
                        if (!exits.empty() &&
                            postorder(max_parent(exits.back())) < postorder(parent))
                        {
                            set_max_parent(exits.back(), parent);
                        }
                    }
                    if (start == end)
                        break;
                    last = start;
                    start = next(start);
                }
            }

            Vertex first_position(Vertex current, Vertex end, Vertex alternate_position) const
            {
                return current == end ? alternate_position : postorder(current);
            }

            Vertex out_child(Vertex current, bool &discard, Vertex end, bool first,
                             Vertex alternate_position) const
            {
                if (discard || is_sink(current))
                {
                    discard = true;
                    return none;
                }
                const Vertex current_position =
                    first ? first_position(current, end, alternate_position) : postorder(current);
                Vertex minimum = none;
                for (Vertex edge = outgoing_.begin(current); edge < outgoing_.end(current); ++edge)
                {
                    const Vertex child = out_neighbor(current, edge);
                    const Vertex child_position = first_position(child, end, alternate_position);
                    if (state(child) != detect_state || child_position >= current_position)
                    {
                        discard = true;
                        return none;
                    }
                    if (minimum == none ||
                        child_position < first_position(minimum, end, alternate_position))
                    {
                        minimum = child;
                    }
                }
                return minimum;
            }

            Vertex out_parent(Vertex current, bool &discard, Vertex end, bool first,
                              Vertex alternate_position) const
            {
                const Vertex current_position =
                    first ? first_position(current, end, alternate_position) : postorder(current);
                Vertex maximum = none;
                for (Vertex edge = incoming_.begin(current); edge < incoming_.end(current); ++edge)
                {
                    const Vertex parent = in_neighbor(current, edge);
                    if (state(parent) != detect_state || postorder(parent) <= current_position)
                    {
                        discard = true;
                        return none;
                    }
                    if (maximum == none || postorder(parent) > postorder(maximum))
                        maximum = parent;
                }
                return maximum;
            }

            void detect(Vertex start, Vertex end, Vertex alternate_position)
            {
                std::vector<Vertex> exits;
                bool first = true;
                Vertex last = none;
                bool discard = false;

                while (true)
                {
                    const Vertex child = out_child(start, discard, end, first, alternate_position);
                    if (discard)
                    {
                        exits.clear();
                        discard = false;
                    }
                    else
                    {
                        if (last != none && first_position(child, end, alternate_position) ==
                                                first_position(last, end, alternate_position))
                        {
                            exits.push_back(last);
                        }
                        else
                        {
                            while (!exits.empty() &&
                                   first_position(exits.back(), end, alternate_position) >
                                       first_position(child, end, alternate_position))
                            {
                                const Vertex maximum = max_parent(exits.back());
                                exits.pop_back();
                                if (!exits.empty() &&
                                    first_position(max_parent(exits.back()), end,
                                                   alternate_position) <
                                        first_position(maximum, end, alternate_position))
                                {
                                    set_max_parent(exits.back(), maximum);
                                }
                            }
                        }
                        if (!exits.empty() && max_parent(exits.back()) == start)
                        {
                            if (start != exits.back())
                            {
                                bool weak = false;
                                for (Vertex edge = outgoing_.begin(exits.back());
                                     edge < outgoing_.end(exits.back()); ++edge)
                                {
                                    if (out_neighbor(exits.back(), edge) == start)
                                    {
                                        weak = true;
                                        break;
                                    }
                                }
                                if (!weak || include_weak_)
                                    add_bubble(start, exits.back());
                            }
                            exits.pop_back();
                        }
                    }

                    const Vertex parent =
                        out_parent(start, discard, end, first, alternate_position);
                    if (!discard)
                    {
                        set_max_parent(start, parent);
                        if (!exits.empty() &&
                            postorder(max_parent(exits.back())) < postorder(parent))
                        {
                            set_max_parent(exits.back(), parent);
                        }
                    }
                    if (start == end)
                    {
                        if (first)
                            first = false;
                        else
                            break;
                    }
                    last = start;
                    start = next(start);
                }
            }

            void finish(Vertex start, Vertex end, bool first)
            {
                while (true)
                {
                    set_state(start, finished);
                    if (start == end)
                    {
                        if (first)
                            first = false;
                        else
                            break;
                    }
                    start = next(start);
                }
            }

            Vertex cycle_distance(Vertex first, Vertex second, Vertex size) const
            {
                if (cycle_position(first) < cycle_position(second))
                {
                    return cycle_position(second) - cycle_position(first);
                }
                return (size - cycle_position(first)) + cycle_position(second);
            }

            std::vector<Vertex> get_cycle(Vertex start, Vertex end)
            {
                std::vector<Vertex> vertices;
                vertices.push_back(start);
                while (start != end)
                {
                    start = next(start);
                    vertices.push_back(start);
                }
                Vertex position = 0;
                for (auto it = vertices.rbegin(); it != vertices.rend(); ++it)
                {
                    set_state(*it, cycle);
                    set_cycle_position(*it, position++);
                }
                return vertices;
            }

            bool calc_cover_cut(const std::vector<Vertex> &vertices, Vertex &cover_vertex) const
            {
                Vertex maximum = 0;
                std::size_t best = 0;
                for (std::size_t i = 0; i < vertices.size(); ++i)
                {
                    const Vertex distance = cycle_distance(vertices[i], cmax(vertices[i]),
                                                           static_cast<Vertex>(vertices.size()));
                    if (distance > maximum)
                    {
                        maximum = distance;
                        best = i;
                    }
                }
                const Vertex start = vertices[best];
                std::size_t i = best == 0 ? vertices.size() - 1 : best - 1;
                while (true)
                {
                    const Vertex vertex = vertices[i];
                    if (cycle_distance(start, vertex, static_cast<Vertex>(vertices.size())) ==
                        maximum)
                    {
                        cover_vertex = vertex;
                        return false;
                    }
                    if (cycle_distance(start, vertex, static_cast<Vertex>(vertices.size())) >
                        cycle_distance(start, cmax(vertex), static_cast<Vertex>(vertices.size())))
                    {
                        cover_vertex = cmax(start);
                        return true;
                    }
                    const Vertex distance =
                        cycle_distance(start, cmax(vertex), static_cast<Vertex>(vertices.size()));
                    if (distance > maximum)
                        maximum = distance;
                    i = i == 0 ? vertices.size() - 1 : i - 1;
                }
            }

            void finish_subtree(Vertex current)
            {
                std::vector<Frame> stack;
                const Vertex root = current;
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});
                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (frame.child == frame.end)
                    {
                        stack.pop_back();
                        continue;
                    }
                    const Vertex child = out_neighbor(frame.vertex, frame.child++);
                    if (state(child) == path)
                    {
                        set_state(child, path_finished);
                        set_cmax(child, cmax(root));
                        set_cmin(child, cmin(root));
                        stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                    }
                }
            }

            bool path_search(const std::vector<Vertex> &vertices, Vertex &cover_vertex)
            {
                std::vector<Frame> stack;
                const Vertex size = static_cast<Vertex>(vertices.size());
                for (const Vertex cycle_vertex : vertices)
                {
                    Vertex input_position = 0;
                    stack.push_back({cycle_vertex, outgoing_.begin(cycle_vertex),
                                     outgoing_.end(cycle_vertex), input_position++});
                    set_cmax(cycle_vertex, none);

                    while (!stack.empty())
                    {
                        Frame &frame = stack.back();
                        const Vertex vertex = frame.vertex;
                        if (frame.child != frame.end)
                        {
                            const Vertex successor = out_neighbor(vertex, frame.child);
                            if (state(successor) == cycle)
                            {
                                if (cmax(vertex) == none ||
                                    cycle_distance(cycle_vertex, successor, size) >
                                        cycle_distance(cycle_vertex, cmax(vertex), size))
                                {
                                    set_cmax(vertex, successor);
                                }
                                if (state(vertex) != cycle &&
                                    (cmin(vertex) == none ||
                                     cycle_distance(cycle_vertex, successor, size) <
                                         cycle_distance(cycle_vertex, cmin(vertex), size)))
                                {
                                    set_cmin(vertex, successor);
                                }
                                ++frame.child;
                            }
                            else if (state(successor) == path)
                            {
                                if (lowlink(successor) < lowlink(vertex))
                                    set_lowlink(vertex, lowlink(successor));
                                if (cmax(successor) != none)
                                {
                                    if (cmin(vertex) == none ||
                                        cycle_distance(cycle_vertex, cmax(successor), size) >
                                            cycle_distance(cycle_vertex, cmax(vertex), size))
                                    {
                                        set_cmax(vertex, cmax(successor));
                                    }
                                    if (state(vertex) != cycle &&
                                        (cmin(vertex) == none ||
                                         cycle_distance(cycle_vertex, cmin(successor), size) <
                                             cycle_distance(cycle_vertex, cmin(vertex), size)))
                                    {
                                        set_cmin(vertex, cmin(successor));
                                    }
                                }
                                ++frame.child;
                            }
                            else if (state(successor) == path_finished && cmax(successor) != none)
                            {
                                if (cycle_distance(cycle_vertex, cmax(successor), size) <
                                    cycle_distance(cycle_vertex, cmin(successor), size))
                                {
                                    cover_vertex = cmax(successor);
                                    return true;
                                }
                                if (cmin(vertex) == none ||
                                    cycle_distance(cycle_vertex, cmax(successor), size) >
                                        cycle_distance(cycle_vertex, cmax(vertex), size))
                                {
                                    set_cmax(vertex, cmax(successor));
                                }
                                if (state(vertex) != cycle &&
                                    (cmin(vertex) == none ||
                                     cycle_distance(cycle_vertex, cmin(successor), size) <
                                         cycle_distance(cycle_vertex, cmin(vertex), size)))
                                {
                                    set_cmin(vertex, cmin(successor));
                                }
                                ++frame.child;
                            }
                            else if (state(successor) < path)
                            {
                                reset_counter(successor);
                                set_state(successor, path);
                                set_lowlink(successor, input_position);
                                stack.push_back({successor, outgoing_.begin(successor),
                                                 outgoing_.end(successor), input_position++});
                            }
                            else
                            {
                                ++frame.child;
                            }
                            continue;
                        }

                        if (state(vertex) != cycle && lowlink(vertex) == frame.position)
                        {
                            set_state(vertex, path_finished);
                            finish_subtree(vertex);
                        }
                        stack.pop_back();
                    }
                    finish_subtree(cycle_vertex);
                }
                return false;
            }

            void cycle_search(Vertex current)
            {
                std::vector<Frame> stack;
                set_state(current, cycle_search_state);
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});

                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (state(frame.vertex) != cycle_search_state)
                    {
                        stack.pop_back();
                        continue;
                    }
                    if (frame.child == frame.end)
                    {
                        set_state(frame.vertex, cycle_finished);
                        stack.pop_back();
                        continue;
                    }

                    const Vertex child = out_neighbor(frame.vertex, frame.child);
                    if (state(child) == clean)
                    {
                        set_next(child, frame.vertex);
                        set_state(child, cycle_search_state);
                        ++frame.child;
                        stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                    }
                    else if (state(child) == cycle_search_state)
                    {
                        const std::vector<Vertex> vertices = get_cycle(frame.vertex, child);
                        Vertex cover_vertex = none;
                        bool cover = path_search(vertices, cover_vertex);
                        if (!cover)
                            cover = calc_cover_cut(vertices, cover_vertex);

                        Vertex start = none;
                        if (cover)
                        {
                            create_postorder(cover_vertex, start);
                            add_order(start, cover_vertex, false);
                            detect(start, cover_vertex);
                            finish(start, cover_vertex, false);
                        }
                        else
                        {
                            Vertex alternate_position = none;
                            create_postorder(cover_vertex, start, alternate_position);
                            add_order(start, cover_vertex, true);
                            detect(start, cover_vertex, alternate_position);
                            finish(start, cover_vertex, true);
                        }
                        stack.pop_back();
                    }
                    else
                    {
                        ++frame.child;
                    }
                }
            }

            Vertex vertex_count_;
            Csr outgoing_;
            Csr incoming_;
            bool include_weak_;
            bool include_trivial_;
            std::vector<std::uint8_t> state_;
            std::vector<Vertex> value_;
            std::vector<Vertex> next_;
            std::vector<Vertex> other_;
            std::vector<Bubble> bubbles_;
            struct Order
            {
                Vertex start;
                Vertex end;
                bool cut;
            };
            std::vector<Tree> *trees_;
            std::vector<std::uint8_t> entrance_;
            std::vector<std::uint8_t> exit_;
            std::vector<Order> orders_;
        };

    }

    std::vector<Bubble> detect_edges(const EdgeList &edges, EdgeList *owned, Options options,
                                     std::vector<Tree> *trees)
    {
        const Validation validation = check_columns(edges, options.threads);
        if (edges.node_count == 0 || edges.source.empty())
        {
            if (trees != nullptr)
                trees->clear();
            return {};
        }
        Csr outgoing = make_csr(edges, true, validation.source_sorted, options.threads);
        Csr incoming = make_csr(edges, false, validation.target_sorted, options.threads);
        const Vertex node_count = edges.node_count;
        if (owned != nullptr)
            *owned = {};
        return Detector(node_count, std::move(outgoing), std::move(incoming), options, trees).run();
    }

    std::vector<Bubble> detect(const EdgeList &edges, Options options, std::vector<Tree> *trees)
    {
        return detect_edges(edges, nullptr, options, trees);
    }

    std::vector<Bubble> detect(EdgeList &&edges, Options options, std::vector<Tree> *trees)
    {
        return detect_edges(edges, &edges, options, trees);
    }

}

// Finds ultrabubbles in big graphs and puts them in one standard order.
namespace wide_bubbles
{
    namespace
    {

        using Vertex = std::uint64_t;

        std::size_t as_size(Vertex value, const char *message)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(message);
            }
            return static_cast<std::size_t>(value);
        }

        Vertex checked_add(Vertex left, Vertex right, const char *message)
        {
            if (right > std::numeric_limits<Vertex>::max() - left)
            {
                throw std::overflow_error(message);
            }
            return left + right;
        }

        Vertex checked_multiply(Vertex value, Vertex factor, const char *message)
        {
            if (factor != 0 && value > std::numeric_limits<Vertex>::max() / factor)
            {
                throw std::overflow_error(message);
            }
            return value * factor;
        }

        template <class Function>
        void parallel_ranges(Vertex count, std::size_t requested, const Function &function)
        {
            if (count == 0)
                return;
            if (requested == 0)
                requested = std::thread::hardware_concurrency();
            const std::size_t workers = std::max<std::size_t>(
                1, std::min<std::size_t>(requested == 0 ? 1 : requested,
                                         as_size(count, "wide bubble range is too large")));
            if (workers == 1)
            {
                function(0, count);
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            util::thread_group pool;
            pool.reserve(workers);
            const Vertex base = count / workers;
            const Vertex extra = count % workers;
            Vertex begin = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const Vertex end = begin + base + (worker < extra ? 1 : 0);
                pool.emplace_back(
                    [&, begin, end]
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
                begin = end;
            }
            for (auto &thread : pool)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        class ComponentEdges
        {
          public:
            ComponentEdges(gfa_wide::Partition &partition, std::size_t component)
                : partition_(partition), range_(partition.components.at(component))
            {
                const std::size_t begin = as_size(range_.edge_begin, "too many component edges");
                const std::size_t count = as_size(range_.edge_count, "too many component edges");
                if (range_.uses_u32_local_ids)
                {
                    if (begin > partition_.local_sources.size() ||
                        count > partition_.local_sources.size() - begin ||
                        partition_.local_targets.size() != partition_.local_sources.size() ||
                        partition_.local_orientations.size() != partition_.local_sources.size())
                    {
                        throw std::runtime_error("invalid local component edge range");
                    }
                }
                else if (begin > partition_.wide_edge_indices.size() ||
                         count > partition_.wide_edge_indices.size() - begin ||
                         partition_.wide_edge_indices.target.size() !=
                             partition_.wide_edge_indices.size() ||
                         partition_.wide_edge_indices.orientation.size() !=
                             partition_.wide_edge_indices.size())
                {
                    throw std::runtime_error("invalid wide component edge range");
                }
            }

            Vertex size() const { return range_.edge_count; }
            Vertex nodes() const { return range_.node_count; }
            bool is_u32() const { return range_.uses_u32_local_ids; }
            bool uses_u64() const
            {
                return !is_u32() && partition_.wide_edge_indices.source.uses_u64();
            }

            Vertex source(Vertex edge) const
            {
                const std::size_t index = absolute(edge);
                return is_u32() ? partition_.local_sources[index]
                                : partition_.wide_edge_indices.source[index];
            }

            Vertex target(Vertex edge) const
            {
                const std::size_t index = absolute(edge);
                return is_u32() ? partition_.local_targets[index]
                                : partition_.wide_edge_indices.target[index];
            }

            std::uint8_t orientation(Vertex edge) const
            {
                const std::size_t index = absolute(edge);
                return is_u32() ? partition_.local_orientations[index]
                                : partition_.wide_edge_indices.orientation[index];
            }

            const std::uint32_t *u32_sources() const
            {
                return partition_.local_sources.data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint32_t *u32_targets() const
            {
                return partition_.local_targets.data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint32_t *source_low() const
            {
                return partition_.wide_edge_indices.source.low_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint8_t *source_high() const
            {
                return partition_.wide_edge_indices.source.high_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint32_t *target_low() const
            {
                return partition_.wide_edge_indices.target.low_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint8_t *target_high() const
            {
                return partition_.wide_edge_indices.target.high_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint64_t *u64_sources() const
            {
                return partition_.wide_edge_indices.source.u64_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint64_t *u64_targets() const
            {
                return partition_.wide_edge_indices.target.u64_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            void release_if_owned()
            {
                if (range_.edge_begin != 0)
                    return;
                if (is_u32() && range_.edge_count == partition_.local_sources.size())
                {
                    std::vector<std::uint32_t>().swap(partition_.local_sources);
                    std::vector<std::uint32_t>().swap(partition_.local_targets);
                    std::vector<std::uint8_t>().swap(partition_.local_orientations);
                }
                else if (!is_u32() && range_.edge_count == partition_.wide_edge_indices.size())
                {
                    partition_.wide_edge_indices.clear();
                }
            }

          private:
            std::size_t absolute(Vertex edge) const
            {
                if (edge >= range_.edge_count)
                    throw std::runtime_error("component edge is out of range");
                return as_size(range_.edge_begin + edge, "too many component edges");
            }

            gfa_wide::Partition &partition_;
            const gfa_wide::ComponentRange &range_;
        };

        std::uint8_t source_sign(std::uint8_t orientation)
        {
            return static_cast<std::uint8_t>(orientation & 1u);
        }

        std::uint8_t target_sign(std::uint8_t orientation)
        {
            return static_cast<std::uint8_t>((orientation & 2u) == 0 ? 1u : 0u);
        }

        wide_clsd::Options clsd_options(bool weak, bool trivial, std::size_t threads)
        {
            return {weak, trivial, threads};
        }

        template <class Mapper>
        void map_clsd_trees(const std::vector<wide_clsd::Tree> &source, std::vector<Tree> &target,
                            Mapper mapper)
        {
            struct Frame
            {
                const wide_clsd::Tree *source;
                Tree *parent;
            };
            target.clear();
            target.reserve(source.size());
            std::vector<Frame> stack;
            stack.reserve(source.size());
            for (auto root = source.rbegin(); root != source.rend(); ++root)
            {
                stack.push_back({&*root, nullptr});
            }
            while (!stack.empty())
            {
                const Frame frame = stack.back();
                stack.pop_back();
                Tree *parent = frame.parent;
                auto endpoints = mapper(*frame.source);
                if (endpoints)
                {
                    if (parent == nullptr)
                    {
                        target.emplace_back(endpoints->first, endpoints->second);
                        parent = &target.back();
                    }
                    else
                    {
                        parent->children.emplace_back(endpoints->first, endpoints->second);
                        parent = &parent->children.back();
                    }
                    parent->children.reserve(frame.source->children.size());
                }
                for (auto child = frame.source->children.rbegin();
                     child != frame.source->children.rend(); ++child)
                {
                    stack.push_back({&*child, parent});
                }
            }
        }

        std::vector<Bubble> oriented_double(ComponentEdges &input, bool directed, bool weak,
                                            bool include_trivial, std::size_t threads,
                                            std::vector<Tree> *trees)
        {
            const Vertex raw_nodes = input.nodes();
            const Vertex node_count = checked_multiply(raw_nodes, 2, "too many oriented nodes");
            const Vertex copies = directed ? 1 : 2;
            const Vertex edge_count =
                checked_multiply(input.size(), copies, "too many oriented edges");

            wide_clsd::EdgeList edges;
            edges.node_count = node_count;
            edges.source.resize(edge_count, node_count == 0 ? 0 : node_count - 1);
            edges.target.resize(edge_count, node_count == 0 ? 0 : node_count - 1);
            parallel_ranges(input.size(), threads,
                            [&](Vertex begin, Vertex end)
                            {
                                for (Vertex edge = begin; edge < end; ++edge)
                                {
                                    const Vertex source = input.source(edge);
                                    const Vertex target = input.target(edge);
                                    if (source >= raw_nodes || target >= raw_nodes)
                                    {
                                        throw std::runtime_error(
                                            "component edge endpoint is out of range");
                                    }
                                    const std::uint8_t orientation = input.orientation(edge);
                                    const Vertex from = source * 2 + ((orientation & 1u) != 0);
                                    const Vertex to = target * 2 + ((orientation & 2u) != 0);
                                    const Vertex output = edge * copies;
                                    edges.source.set(output, from);
                                    edges.target.set(output, to);
                                    if (!directed)
                                    {
                                        edges.source.set(output + 1, to ^ 1u);
                                        edges.target.set(output + 1, from ^ 1u);
                                    }
                                }
                            });
            input.release_if_owned();

            std::vector<wide_clsd::Tree> clsd_trees;
            auto result = wide_clsd::detect(std::move(edges),
                                            clsd_options(weak, !weak || include_trivial, threads),
                                            trees == nullptr ? nullptr : &clsd_trees);
            std::vector<Bubble> bubbles;
            bubbles.reserve(result.size());
            for (const auto &pair : result)
            {
                if (pair.first >= node_count || pair.second >= node_count)
                    continue;
                bubbles.push_back({{pair.first >> 1u, (pair.first & 1u) == 0},
                                   {pair.second >> 1u, (pair.second & 1u) == 0}});
            }
            if (trees != nullptr)
            {
                map_clsd_trees(clsd_trees, *trees,
                               [](const wide_clsd::Tree &source)
                               {
                                   return std::make_optional(std::make_pair(
                                       Endpoint{source.entrance >> 1u, (source.entrance & 1u) == 0},
                                       Endpoint{source.exit >> 1u, (source.exit & 1u) == 0}));
                               });
            }
            return bubbles;
        }

        std::vector<Bubble> oriented_graph(ComponentEdges &input, std::size_t threads,
                                           std::vector<Tree> *trees)
        {
            const Vertex node_count = input.nodes();
            wide_clsd::EdgeList edges;
            edges.node_count = node_count;
            edges.source.resize(input.size(), node_count == 0 ? 0 : node_count - 1);
            edges.target.resize(input.size(), node_count == 0 ? 0 : node_count - 1);
            parallel_ranges(
                input.size(), threads,
                [&](Vertex begin, Vertex end)
                {
                    for (Vertex edge = begin; edge < end; ++edge)
                    {
                        const Vertex source = input.source(edge);
                        const Vertex target = input.target(edge);
                        if (source >= node_count || target >= node_count)
                        {
                            throw std::runtime_error("component edge endpoint is out of range");
                        }
                        if (input.orientation(edge) != 0)
                        {
                            throw std::runtime_error("oriented graph edge has an orientation");
                        }
                        edges.source.set(edge, source);
                        edges.target.set(edge, target);
                    }
                });
            input.release_if_owned();
            std::vector<wide_clsd::Tree> clsd_trees;
            auto result = wide_clsd::detect(std::move(edges), clsd_options(false, true, threads),
                                            trees == nullptr ? nullptr : &clsd_trees);
            std::vector<Bubble> bubbles;
            bubbles.reserve(result.size());
            for (const auto &pair : result)
            {
                if (pair.first < node_count && pair.second < node_count)
                {
                    bubbles.push_back({{pair.first, true}, {pair.second, true}});
                }
            }
            if (trees != nullptr)
            {
                map_clsd_trees(clsd_trees, *trees,
                               [](const wide_clsd::Tree &source)
                               {
                                   return std::make_optional(
                                       std::make_pair(Endpoint{source.entrance, true},
                                                      Endpoint{source.exit, true}));
                               });
            }
            return bubbles;
        }

        struct RawCsr
        {
            std::vector<Vertex> offsets;
            wide_clsd::IdColumn neighbors;
            std::vector<std::uint8_t> signs;
            std::vector<std::uint8_t> endpoint_masks;

            Vertex begin(Vertex node) const
            {
                return offsets[as_size(node, "node is out of range")];
            }
            Vertex end(Vertex node) const
            {
                return offsets[as_size(node + 1, "node is out of range")];
            }

            void clear()
            {
                std::vector<Vertex>().swap(offsets);
                neighbors = {};
                std::vector<std::uint8_t>().swap(signs);
                std::vector<std::uint8_t>().swap(endpoint_masks);
            }
        };

        void parallel_prefix(std::vector<Vertex> &offsets, std::size_t requested)
        {
            const Vertex nodes = offsets.empty() ? 0 : offsets.size() - 1;
            if (nodes == 0)
                return;
            if (requested == 0)
                requested = std::thread::hardware_concurrency();
            const std::size_t workers = std::max<std::size_t>(
                1, std::min<std::size_t>(requested == 0 ? 1 : requested,
                                         as_size(nodes, "too many CSR nodes")));
            std::vector<Vertex> totals(workers, 0);
            parallel_ranges(workers, workers,
                            [&](Vertex first, Vertex last)
                            {
                                for (Vertex worker = first; worker < last; ++worker)
                                {
                                    const Vertex begin = nodes * worker / workers;
                                    const Vertex end = nodes * (worker + 1) / workers;
                                    Vertex sum = 0;
                                    for (Vertex node = begin; node < end; ++node)
                                    {
                                        sum = checked_add(
                                            sum, offsets[as_size(node + 1, "too many CSR nodes")],
                                            "CSR degree sum overflow");
                                        offsets[as_size(node + 1, "too many CSR nodes")] = sum;
                                    }
                                    totals[as_size(worker, "too many CSR workers")] = sum;
                                }
                            });
            Vertex base = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const Vertex total = totals[worker];
                totals[worker] = base;
                base = checked_add(base, total, "CSR degree sum overflow");
            }
            parallel_ranges(workers, workers,
                            [&](Vertex first, Vertex last)
                            {
                                for (Vertex worker = first; worker < last; ++worker)
                                {
                                    const Vertex begin = nodes * worker / workers;
                                    const Vertex end = nodes * (worker + 1) / workers;
                                    const Vertex add =
                                        totals[as_size(worker, "too many CSR workers")];
                                    for (Vertex node = begin; node < end; ++node)
                                    {
                                        offsets[as_size(node + 1, "too many CSR nodes")] += add;
                                    }
                                }
                            });
        }

        RawCsr build_raw_csr(const ComponentEdges &input, std::size_t threads)
        {
            const Vertex nodes = input.nodes();
            const Vertex entries = checked_multiply(input.size(), 2, "too many adjacency entries");
            RawCsr graph;
            graph.offsets.assign(
                as_size(checked_add(nodes, 1, "too many CSR nodes"), "too many CSR nodes"), 0);
            graph.endpoint_masks.assign(as_size(nodes, "too many CSR nodes"), 0);

            parallel_ranges(
                input.size(), threads,
                [&](Vertex begin, Vertex end)
                {
                    for (Vertex edge = begin; edge < end; ++edge)
                    {
                        const Vertex source = input.source(edge);
                        const Vertex target = input.target(edge);
                        if (source >= nodes || target >= nodes)
                        {
                            throw std::runtime_error("component edge endpoint is out of range");
                        }
                        const std::uint8_t orientation = input.orientation(edge);
                        __atomic_fetch_add(
                            &graph.offsets[as_size(source + 1, "node is out of range")], Vertex{1},
                            __ATOMIC_RELAXED);
                        __atomic_fetch_add(
                            &graph.offsets[as_size(target + 1, "node is out of range")], Vertex{1},
                            __ATOMIC_RELAXED);
                        __atomic_fetch_or(
                            &graph.endpoint_masks[as_size(source, "node is out of range")],
                            static_cast<std::uint8_t>(1u << source_sign(orientation)),
                            __ATOMIC_RELAXED);
                        __atomic_fetch_or(
                            &graph.endpoint_masks[as_size(target, "node is out of range")],
                            static_cast<std::uint8_t>(1u << target_sign(orientation)),
                            __ATOMIC_RELAXED);
                    }
                });
            parallel_prefix(graph.offsets, threads);
            graph.neighbors.resize(entries, nodes == 0 ? 0 : nodes - 1);
            graph.signs.resize(as_size(entries, "too many adjacency entries"));
            parallel_ranges(input.size(), threads,
                            [&](Vertex begin, Vertex end)
                            {
                                for (Vertex edge = begin; edge < end; ++edge)
                                {
                                    const Vertex source = input.source(edge);
                                    const Vertex target = input.target(edge);
                                    const std::uint8_t orientation = input.orientation(edge);
                                    const std::uint8_t at_source = source_sign(orientation);
                                    const std::uint8_t at_target = target_sign(orientation);
                                    const Vertex source_pos = __atomic_sub_fetch(
                                        &graph.offsets[as_size(source + 1, "node is out of range")],
                                        Vertex{1}, __ATOMIC_RELAXED);
                                    const Vertex target_pos = __atomic_sub_fetch(
                                        &graph.offsets[as_size(target + 1, "node is out of range")],
                                        Vertex{1}, __ATOMIC_RELAXED);
                                    graph.neighbors.set(source_pos, target);
                                    graph.neighbors.set(target_pos, source);
                                    graph.signs[as_size(source_pos, "too many adjacency entries")] =
                                        static_cast<std::uint8_t>(at_source | (at_target << 1u));
                                    graph.signs[as_size(target_pos, "too many adjacency entries")] =
                                        static_cast<std::uint8_t>(at_target | (at_source << 1u));
                                }
                            });
            for (Vertex node = 0; node < nodes; ++node)
            {
                graph.offsets[as_size(node, "too many CSR nodes")] =
                    graph.offsets[as_size(node + 1, "too many CSR nodes")];
            }
            graph.offsets.back() = entries;
            return graph;
        }

        void sort_raw_csr(RawCsr &graph, std::size_t threads)
        {
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            struct Adjacency
            {
                Vertex neighbor;
                std::uint8_t signs;
            };
            parallel_ranges(
                nodes, threads,
                [&](Vertex first, Vertex last)
                {
                    std::vector<Adjacency> values;
                    for (Vertex node = first; node < last; ++node)
                    {
                        const Vertex begin = graph.begin(node);
                        const Vertex end = graph.end(node);
                        values.clear();
                        values.reserve(as_size(end - begin, "too many adjacency entries"));
                        for (Vertex edge = begin; edge < end; ++edge)
                        {
                            values.push_back(
                                {graph.neighbors[edge],
                                 graph.signs[as_size(edge, "adjacency is out of range")]});
                        }
                        std::sort(values.begin(), values.end(),
                                  [node](const Adjacency &left, const Adjacency &right)
                                  {
                                      if (left.neighbor != right.neighbor)
                                          return left.neighbor < right.neighbor;
                                      const auto signs = [node](const Adjacency &value)
                                      {
                                          const std::uint8_t here = value.signs & 1u;
                                          const std::uint8_t there = (value.signs >> 1u) & 1u;
                                          return value.neighbor < node ? std::pair{there, here}
                                                                       : std::pair{here, there};
                                      };
                                      return signs(left) < signs(right);
                                  });
                        for (Vertex edge = begin; edge < end; ++edge)
                        {
                            const auto &value =
                                values[as_size(edge - begin, "adjacency is out of range")];
                            graph.neighbors.set(edge, value.neighbor);
                            graph.signs[as_size(edge, "adjacency is out of range")] = value.signs;
                        }
                    }
                });
        }

        template <class Function>
        void for_each_canonical_edge(const RawCsr &graph, const Function &function)
        {
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            for (Vertex node = 0; node < nodes; ++node)
            {
                bool has_previous = false;
                Vertex previous_neighbor = 0;
                std::uint8_t previous_signs = 0;
                for (Vertex edge = graph.begin(node); edge < graph.end(node); ++edge)
                {
                    const Vertex neighbor = graph.neighbors[edge];
                    if (node >= neighbor)
                        continue;
                    const std::uint8_t signs =
                        graph.signs[as_size(edge, "adjacency is out of range")];
                    if (has_previous && neighbor == previous_neighbor && signs == previous_signs)
                        continue;
                    has_previous = true;
                    previous_neighbor = neighbor;
                    previous_signs = signs;
                    function(node, neighbor, signs);
                }
            }
        }

        struct CanonicalTopology
        {
            gfa_wide::PackedEdgeIndices source;
            gfa_wide::PackedEdgeIndices target;
            std::vector<std::uint8_t> signs;

            Vertex size() const { return source.size(); }
        };

        CanonicalTopology canonical_topology(const RawCsr &graph)
        {
            Vertex count = 0;
            for_each_canonical_edge(graph, [&](Vertex, Vertex, std::uint8_t)
                                    { count = checked_add(count, 1, "too many canonical edges"); });
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            const Vertex max_node = nodes == 0 ? 0 : nodes - 1;
            CanonicalTopology topology;
            topology.source.resize(as_size(count, "too many canonical edges"), max_node);
            topology.target.resize(as_size(count, "too many canonical edges"), max_node);
            topology.signs.resize(as_size(count, "too many canonical edges"));
            Vertex output = 0;
            for_each_canonical_edge(graph,
                                    [&](Vertex source, Vertex target, std::uint8_t signs)
                                    {
                                        const std::size_t index =
                                            as_size(output++, "too many canonical edges");
                                        topology.source[index] = source;
                                        topology.target[index] = target;
                                        topology.signs[index] = signs;
                                    });
            return topology;
        }

        bool cut_start_from_topology(const CanonicalTopology &input, Vertex cut,
                                     const spqr_index::WideBlocks &blocks)
        {
            std::size_t plus = 0;
            std::size_t minus = 0;
            for (std::size_t block = 0; block + 1 < blocks.edge_offsets.size(); ++block)
            {
                bool saw_plus = false;
                bool saw_minus = false;
                for (Vertex position = blocks.edge_offsets[block];
                     position < blocks.edge_offsets[block + 1] && !(saw_plus && saw_minus);
                     ++position)
                {
                    const Vertex edge = blocks.edges[as_size(position, "too many block edges")];
                    const std::size_t index = as_size(edge, "canonical edge is out of range");
                    if (input.source[index] == cut)
                    {
                        ((input.signs[index] & 1u) == 0 ? saw_plus : saw_minus) = true;
                    }
                    if (input.target[index] == cut)
                    {
                        (((input.signs[index] >> 1u) & 1u) == 0 ? saw_plus : saw_minus) = true;
                    }
                }
                plus += saw_plus;
                minus += saw_minus;
            }
            return !(plus == 1 && minus > 1);
        }

        bool cut_start_from_blocks(const ComponentEdges &input, Vertex cut,
                                   const spqr_index::WideBlocks &blocks)
        {
            std::size_t plus = 0;
            std::size_t minus = 0;
            for (std::size_t block = 0; block + 1 < blocks.edge_offsets.size(); ++block)
            {
                bool saw_plus = false;
                bool saw_minus = false;
                for (Vertex position = blocks.edge_offsets[block];
                     position < blocks.edge_offsets[block + 1] && !(saw_plus && saw_minus);
                     ++position)
                {
                    const Vertex edge = blocks.edges[as_size(position, "too many block edges")];
                    const std::uint8_t orientation = input.orientation(edge);
                    if (input.source(edge) == cut)
                    {
                        (source_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                    if (input.target(edge) == cut)
                    {
                        (target_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                }
                plus += saw_plus;
                minus += saw_minus;
            }
            return !(plus == 1 && minus > 1);
        }

        bool cut_start_u32(const ComponentEdges &input, Vertex cut, const SpqrBCTreeFFI *blocks)
        {
            std::size_t plus = 0;
            std::size_t minus = 0;
            const std::uint32_t block_count = spqr_bc_num_blocks(blocks);
            for (std::uint32_t block = 0; block < block_count; ++block)
            {
                std::uint32_t count = 0;
                const std::uint32_t *edges = spqr_bc_block_edges(blocks, block, &count);
                bool saw_plus = false;
                bool saw_minus = false;
                for (std::uint32_t i = 0; i < count && !(saw_plus && saw_minus); ++i)
                {
                    const Vertex edge = edges[i];
                    const std::uint8_t orientation = input.orientation(edge);
                    if (input.source(edge) == cut)
                    {
                        (source_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                    if (input.target(edge) == cut)
                    {
                        (target_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                }
                plus += saw_plus;
                minus += saw_minus;
            }
            return !(plus == 1 && minus > 1);
        }

        std::vector<Vertex> component_order(const RawCsr &graph)
        {
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            std::vector<Vertex> order;
            order.reserve(as_size(nodes, "too many ultrabubble nodes"));
            std::vector<std::uint8_t> seen(as_size(nodes, "too many ultrabubble nodes"), 0);
            std::vector<Vertex> stack;
            stack.reserve(1024);
            for (Vertex start = 0; start < nodes; ++start)
            {
                if (seen[as_size(start, "node is out of range")])
                    continue;
                seen[as_size(start, "node is out of range")] = 1;
                stack.push_back(start);
                while (!stack.empty())
                {
                    const Vertex node = stack.back();
                    stack.pop_back();
                    order.push_back(node);
                    for (Vertex edge = graph.begin(node); edge < graph.end(node); ++edge)
                    {
                        const Vertex neighbor = graph.neighbors[edge];
                        auto &visited = seen[as_size(neighbor, "node is out of range")];
                        if (!visited)
                        {
                            visited = 1;
                            stack.push_back(neighbor);
                        }
                    }
                }
            }
            return order;
        }

        std::pair<Vertex, bool> canonical_orientation_start(const RawCsr &graph,
                                                            const std::vector<Vertex> &order,
                                                            const std::vector<Vertex> &rank)
        {
            Vertex first_tip = std::numeric_limits<Vertex>::max();
            for (const Vertex node : order)
            {
                if (graph.endpoint_masks[as_size(node, "node is out of range")] != 3u)
                {
                    first_tip = node;
                    break;
                }
            }
            if (!order.empty() && first_tip == order.front())
                return {first_tip, true};

            CanonicalTopology topology = canonical_topology(graph);
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            spqr_index::WideBlocks blocks =
                topology.source.uses_u64()
                    ? spqr_index::build_wide_blocks(nodes, topology.source.u64_data(),
                                                    topology.target.u64_data(), topology.size())
                    : spqr_index::build_wide_blocks(
                          nodes, topology.source.low_data(), topology.source.high_data(),
                          topology.target.low_data(), topology.target.high_data(), topology.size());

            Vertex cut = std::numeric_limits<Vertex>::max();
            Vertex cut_rank = std::numeric_limits<Vertex>::max();
            for (std::size_t i = 0; i < blocks.cut_vertices.size(); ++i)
            {
                const Vertex candidate = blocks.cut_vertices[i];
                const Vertex candidate_rank =
                    rank[as_size(candidate, "cut vertex is out of range")];
                if (candidate_rank < cut_rank)
                {
                    cut = candidate;
                    cut_rank = candidate_rank;
                }
            }
            if (first_tip != std::numeric_limits<Vertex>::max() &&
                rank[as_size(first_tip, "tip is out of range")] < cut_rank)
            {
                return {first_tip, true};
            }
            if (cut == std::numeric_limits<Vertex>::max())
            {
                throw std::runtime_error("ultrabubble component has no tip or cut vertex");
            }
            return {cut, cut_start_from_topology(topology, cut, blocks)};
        }

        std::pair<Vertex, bool> orientation_start(const ComponentEdges &input, const RawCsr &graph,
                                                  const std::vector<Vertex> *order = nullptr,
                                                  const std::vector<Vertex> *rank = nullptr)
        {
            Vertex first_tip = std::numeric_limits<Vertex>::max();
            if (order == nullptr)
            {
                for (Vertex node = 0; node < input.nodes(); ++node)
                {
                    if (graph.endpoint_masks[as_size(node, "node is out of range")] != 3u)
                    {
                        return {node, true};
                    }
                }
            }
            else
            {
                for (const Vertex node : *order)
                {
                    if (graph.endpoint_masks[as_size(node, "node is out of range")] != 3u)
                    {
                        first_tip = node;
                        break;
                    }
                }
                if (!order->empty() && first_tip == order->front())
                    return {first_tip, true};
            }

            if (input.is_u32())
            {
                if (input.nodes() > std::numeric_limits<std::uint32_t>::max() ||
                    input.size() > std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::overflow_error("component does not fit the u32 BC-tree builder");
                }
                spqr_ffi::GraphPtr raw(spqr_graph_from_arrays(
                    static_cast<std::uint32_t>(input.nodes()), input.u32_sources(),
                    input.u32_targets(), static_cast<std::uint32_t>(input.size())));
                if (!raw)
                    throw std::runtime_error("cannot build ultrabubble graph");
                auto blocks = spqr_ffi::build_bc_tree(raw.get());
                if (!blocks)
                    throw std::runtime_error("cannot build ultrabubble BC tree");
                std::uint32_t count = 0;
                const std::uint32_t *cuts = spqr_bc_cut_vertices(blocks.get(), &count);
                Vertex cut;
                if (order == nullptr)
                {
                    if (count == 0)
                    {
                        throw std::runtime_error("ultrabubble component has no tip or cut vertex");
                    }
                    cut = *std::min_element(cuts, cuts + count);
                }
                else
                {
                    cut = std::numeric_limits<Vertex>::max();
                    Vertex cut_rank = std::numeric_limits<Vertex>::max();
                    for (std::uint32_t i = 0; i < count; ++i)
                    {
                        const Vertex candidate = cuts[i];
                        const Vertex candidate_rank =
                            (*rank)[as_size(candidate, "cut vertex is out of range")];
                        if (candidate_rank < cut_rank)
                        {
                            cut = candidate;
                            cut_rank = candidate_rank;
                        }
                    }
                    if (first_tip != std::numeric_limits<Vertex>::max() &&
                        (*rank)[as_size(first_tip, "tip is out of range")] < cut_rank)
                    {
                        return {first_tip, true};
                    }
                }
                if (cut == std::numeric_limits<Vertex>::max())
                {
                    throw std::runtime_error("ultrabubble component has no tip or cut vertex");
                }
                return {cut, cut_start_u32(input, cut, blocks.get())};
            }

            auto blocks = input.uses_u64()
                              ? spqr_index::build_wide_blocks(input.nodes(), input.u64_sources(),
                                                              input.u64_targets(), input.size())
                              : spqr_index::build_wide_blocks(
                                    input.nodes(), input.source_low(), input.source_high(),
                                    input.target_low(), input.target_high(), input.size(), true);
            Vertex cut;
            if (order == nullptr)
            {
                if (blocks.cut_vertices.empty())
                {
                    throw std::runtime_error("ultrabubble component has no tip or cut vertex");
                }
                cut = blocks.cut_vertices[0];
                for (std::size_t i = 1; i < blocks.cut_vertices.size(); ++i)
                {
                    cut = std::min(cut, blocks.cut_vertices[i]);
                }
            }
            else
            {
                cut = std::numeric_limits<Vertex>::max();
                Vertex cut_rank = std::numeric_limits<Vertex>::max();
                for (std::size_t i = 0; i < blocks.cut_vertices.size(); ++i)
                {
                    const Vertex candidate = blocks.cut_vertices[i];
                    const Vertex candidate_rank =
                        (*rank)[as_size(candidate, "cut vertex is out of range")];
                    if (candidate_rank < cut_rank)
                    {
                        cut = candidate;
                        cut_rank = candidate_rank;
                    }
                }
                if (first_tip != std::numeric_limits<Vertex>::max() &&
                    (*rank)[as_size(first_tip, "tip is out of range")] < cut_rank)
                {
                    return {first_tip, true};
                }
            }
            if (cut == std::numeric_limits<Vertex>::max())
            {
                throw std::runtime_error("ultrabubble component has no tip or cut vertex");
            }
            return {cut, cut_start_from_blocks(input, cut, blocks)};
        }

        struct DirectedBuilder
        {
            Vertex next_node;
            wide_clsd::EdgeList edges;

            DirectedBuilder(Vertex nodes, Vertex raw_edges) : next_node(nodes)
            {
                const Vertex max_node =
                    checked_add(nodes, checked_multiply(raw_edges, 2, "too many conflict nodes"),
                                "too many conflict nodes");
                const Vertex reserve = checked_multiply(raw_edges, 4, "too many directed edges");
                edges.source.resize(0, max_node);
                edges.target.resize(0, max_node);
                edges.source.reserve(reserve);
                edges.target.reserve(reserve);
            }

            Vertex intermediate()
            {
                if (next_node == std::numeric_limits<Vertex>::max())
                {
                    throw std::overflow_error("too many conflict nodes");
                }
                return next_node++;
            }

            void add(Vertex source, Vertex target)
            {
                edges.source.push_back(source);
                edges.target.push_back(target);
            }
        };

        template <class Builder>
        void emit_oriented(Vertex node, Vertex neighbor, std::uint8_t at_node,
                           std::uint8_t at_neighbor,
                           const std::vector<std::uint8_t> &plus_direction, Builder &output)
        {
            if (node > neighbor)
                return;
            const bool inconsistent = ((at_neighbor == at_node) ==
                                       (plus_direction[as_size(node, "node is out of range")] ==
                                        plus_direction[as_size(neighbor, "node is out of range")]));
            const bool forward =
                (plus_direction[as_size(node, "node is out of range")] == 1) == (at_node == 0);
            if (inconsistent)
            {
                const Vertex middle = output.intermediate();
                if (forward)
                {
                    output.add(node, middle);
                    output.add(neighbor, middle);
                }
                else
                {
                    output.add(middle, node);
                    output.add(middle, neighbor);
                }
            }
            else if (forward)
            {
                output.add(node, neighbor);
            }
            else
            {
                output.add(neighbor, node);
            }
        }

        template <class Builder>
        void orient(const RawCsr &graph, Vertex start, bool plus_enter,
                    std::vector<std::uint8_t> &plus_direction, Builder &output)
        {
            struct Frame
            {
                Vertex node;
                std::uint8_t order[2];
                unsigned order_index = 0;
                Vertex edge = 0;
                bool pending = false;
                Vertex pending_neighbor = 0;
                std::uint8_t pending_self = 0;
                std::uint8_t pending_other = 0;
                bool has_previous = false;
                Vertex previous_neighbor = 0;
                std::uint8_t previous_signs = 0;
                unsigned duplicate_count = 0;
            };
            auto frame = [&](Vertex node, bool enter_plus)
            {
                Frame value;
                value.node = node;
                value.order[0] = 0;
                value.order[1] = 1;
                if (enter_plus)
                    std::swap(value.order[0], value.order[1]);
                value.edge = graph.begin(node);
                return value;
            };

            std::vector<Frame> stack;
            stack.reserve(1024);
            stack.push_back(frame(start, plus_enter));
            while (!stack.empty())
            {
                Frame &current = stack.back();
                const Vertex node = current.node;
                if (current.pending)
                {
                    emit_oriented(node, current.pending_neighbor, current.pending_self,
                                  current.pending_other, plus_direction, output);
                    current.pending = false;
                    continue;
                }
                if (current.order_index == 2)
                {
                    stack.pop_back();
                    continue;
                }

                const std::uint8_t wanted = current.order[current.order_index];
                const Vertex end = graph.end(node);
                while (current.edge < end)
                {
                    const Vertex edge = current.edge++;
                    const std::uint8_t signs =
                        graph.signs[as_size(edge, "adjacency is out of range")];
                    const Vertex neighbor = graph.neighbors[edge];
                    if (current.has_previous && current.previous_neighbor == neighbor &&
                        current.previous_signs == signs)
                    {
                        ++current.duplicate_count;
                        const bool symmetric_loop =
                            neighbor == node && (signs & 1u) == ((signs >> 1u) & 1u);
                        if (current.duplicate_count > (symmetric_loop ? 2u : 1u))
                            continue;
                    }
                    else
                    {
                        current.has_previous = true;
                        current.previous_neighbor = neighbor;
                        current.previous_signs = signs;
                        current.duplicate_count = 1;
                    }
                    const std::uint8_t at_node = static_cast<std::uint8_t>(signs & 1u);
                    if (at_node != wanted)
                        continue;
                    const std::uint8_t at_neighbor = static_cast<std::uint8_t>((signs >> 1u) & 1u);
                    std::uint8_t &direction =
                        plus_direction[as_size(neighbor, "node is out of range")];
                    if (direction == 0)
                    {
                        const std::uint8_t here =
                            plus_direction[as_size(node, "node is out of range")];
                        direction = here == 1
                                        ? static_cast<std::uint8_t>(1u + (at_node == at_neighbor))
                                        : static_cast<std::uint8_t>(1u + (at_node != at_neighbor));
                        current.pending = true;
                        current.pending_neighbor = neighbor;
                        current.pending_self = at_node;
                        current.pending_other = at_neighbor;
                        stack.push_back(frame(neighbor, at_neighbor == 0));
                        break;
                    }
                    emit_oriented(node, neighbor, at_node, at_neighbor, plus_direction, output);
                }
                if (current.pending)
                    continue;
                ++current.order_index;
                current.edge = graph.begin(node);
                current.has_previous = false;
                current.duplicate_count = 0;
            }
        }

        struct PackedDirectedBuilder
        {
            Vertex next_node;
            const std::vector<Vertex> &raw_to_local;
            gfa_wide::PackedEdgeIndices source;
            gfa_wide::PackedEdgeIndices target;

            PackedDirectedBuilder(Vertex nodes, Vertex raw_edges,
                                  const std::vector<Vertex> &mapping)
                : next_node(nodes), raw_to_local(mapping)
            {
                const Vertex max_node =
                    checked_add(nodes, checked_multiply(raw_edges, 2, "too many conflict nodes"),
                                "too many conflict nodes");
                const std::size_t reserve =
                    as_size(checked_multiply(raw_edges, 4, "too many directed edges"),
                            "too many directed edges");
                source.resize(0, max_node);
                target.resize(0, max_node);
                source.reserve(reserve);
                target.reserve(reserve);
            }

            Vertex intermediate()
            {
                if (next_node == std::numeric_limits<Vertex>::max())
                {
                    throw std::overflow_error("too many conflict nodes");
                }
                return next_node++;
            }

            void add(Vertex from, Vertex to)
            {
                if (from < raw_to_local.size())
                    from = raw_to_local[as_size(from, "node is out of range")];
                if (to < raw_to_local.size())
                    to = raw_to_local[as_size(to, "node is out of range")];
                source.push_back(from);
                target.push_back(to);
            }
        };

        bool endpoint_less(const Endpoint &left, const Endpoint &right)
        {
            return left.node < right.node || (left.node == right.node && left.plus < right.plus);
        }

        bool bubble_less(const Bubble &left, const Bubble &right)
        {
            return endpoint_less(left.first, right.first) ||
                   (!endpoint_less(right.first, left.first) &&
                    endpoint_less(left.second, right.second));
        }

        bool bubble_equal(const Bubble &left, const Bubble &right)
        {
            return left.first.node == right.first.node && left.first.plus == right.first.plus &&
                   left.second.node == right.second.node && left.second.plus == right.second.plus;
        }

        Bubble canonical_ultrabubble(Bubble bubble)
        {
            if (bubble.second.node < bubble.first.node)
                std::swap(bubble.first, bubble.second);
            Bubble mirror = bubble;
            mirror.first.plus = !mirror.first.plus;
            mirror.second.plus = !mirror.second.plus;
            return bubble_less(mirror, bubble) ? mirror : bubble;
        }

        std::vector<Bubble> light_ultrabubbles(ComponentEdges &input, bool include_trivial,
                                               std::size_t threads, std::vector<Tree> *trees)
        {
            RawCsr graph = build_raw_csr(input, threads);
            const auto [start, plus_enter] = orientation_start(input, graph);
            input.release_if_owned();

            std::vector<std::uint8_t> plus_direction(
                as_size(input.nodes(), "too many ultrabubble nodes"), 0);
            plus_direction[as_size(start, "ultrabubble start is out of range")] =
                plus_enter ? 1 : 2;
            DirectedBuilder directed(input.nodes(), input.size());
            orient(graph, start, plus_enter, plus_direction, directed);
            graph.clear();
            if (std::find(plus_direction.begin(), plus_direction.end(), 0) != plus_direction.end())
            {
                throw std::runtime_error("ultrabubble orientation left an unvisited node");
            }

            directed.edges.node_count = directed.next_node;
            std::vector<wide_clsd::Tree> clsd_trees;
            auto result = wide_clsd::detect(std::move(directed.edges),
                                            clsd_options(true, include_trivial, threads),
                                            trees == nullptr ? nullptr : &clsd_trees);
            std::vector<Bubble> bubbles;
            bubbles.reserve(result.size());
            for (const auto &pair : result)
            {
                if (pair.first >= input.nodes() || pair.second >= input.nodes())
                    continue;
                Bubble bubble{
                    {pair.first, plus_direction[as_size(pair.first, "node is out of range")] == 1},
                    {pair.second,
                     plus_direction[as_size(pair.second, "node is out of range")] != 1}};
                bubbles.push_back(bubble);
            }
            if (trees != nullptr)
            {
                map_clsd_trees(
                    clsd_trees, *trees,
                    [&](const wide_clsd::Tree &source)
                        -> std::optional<std::pair<Endpoint, Endpoint>>
                    {
                        if (source.entrance >= input.nodes() || source.exit >= input.nodes())
                        {
                            return {};
                        }
                        return std::make_pair(
                            Endpoint{
                                source.entrance,
                                plus_direction[as_size(source.entrance, "node is out of range")] ==
                                    1},
                            Endpoint{source.exit,
                                     plus_direction[as_size(source.exit, "node is out of range")] !=
                                         1});
                    });
            }
            return bubbles;
        }

    }

    Tree::Tree(const Tree &other) : entrance(other.entrance), exit(other.exit)
    {
        struct Frame
        {
            const Tree *source;
            Tree *target;
        };
        std::vector<Frame> stack{{&other, this}};
        while (!stack.empty())
        {
            const Frame frame = stack.back();
            stack.pop_back();
            frame.target->children.reserve(frame.source->children.size());
            for (const Tree &child : frame.source->children)
            {
                frame.target->children.emplace_back(child.entrance, child.exit);
            }
            for (std::size_t index = 0; index != frame.source->children.size(); ++index)
            {
                stack.push_back({&frame.source->children[index], &frame.target->children[index]});
            }
        }
    }

    Tree &Tree::operator=(Tree other)
    {
        swap(other);
        return *this;
    }

    Tree::~Tree()
    {
        std::vector<Tree> pending;
        pending.swap(children);
        while (!pending.empty())
        {
            Tree node = std::move(pending.back());
            pending.pop_back();
            for (Tree &child : node.children)
                pending.push_back(std::move(child));
            node.children.clear();
        }
    }

    void Tree::swap(Tree &other) noexcept
    {
        using std::swap;
        swap(entrance, other.entrance);
        swap(exit, other.exit);
        children.swap(other.children);
    }

    Bubble canonicalize_ultrabubble(Bubble bubble)
    {
        return canonical_ultrabubble(std::move(bubble));
    }

    std::vector<Snarl> find_cut_snarls(gfa_wide::Partition &partition, std::size_t component,
                                       const std::vector<std::uint64_t> &cut_vertices,
                                       const std::vector<std::uint64_t> &bad_cut_vertices,
                                       std::size_t threads)
    {
        ComponentEdges input(partition, component);
        RawCsr graph = build_raw_csr(input, threads);
        const Vertex nodes = input.nodes();
        std::uint64_t previous = 0;
        std::size_t bad = 0;
        for (std::size_t cut = 0; cut < cut_vertices.size(); ++cut)
        {
            const Vertex node = cut_vertices[cut];
            if (node >= nodes || (cut != 0 && node <= previous))
            {
                throw std::runtime_error("invalid cut vertex list");
            }
            while (bad < bad_cut_vertices.size() && bad_cut_vertices[bad] < node)
                ++bad;
            if (bad == bad_cut_vertices.size() || bad_cut_vertices[bad] != node)
            {
                graph.endpoint_masks[as_size(node, "cut vertex is out of range")] |= 4u;
            }
            previous = node;
        }
        previous = 0;
        for (std::size_t i = 0; i < bad_cut_vertices.size(); ++i)
        {
            if (bad_cut_vertices[i] >= nodes || (i != 0 && bad_cut_vertices[i] <= previous) ||
                !std::binary_search(cut_vertices.begin(), cut_vertices.end(), bad_cut_vertices[i]))
            {
                throw std::runtime_error("invalid bad cut vertex list");
            }
            previous = bad_cut_vertices[i];
        }
        for (Vertex node = 0; node < nodes; ++node)
        {
            auto &mask = graph.endpoint_masks[as_size(node, "node is out of range")];
            if ((mask & 3u) != 3u)
                mask |= 4u;
        }
        const Vertex state_count = checked_multiply(nodes, 2, "too many endpoint states");
        std::vector<std::uint64_t> seen(
            as_size(state_count / 64 + (state_count % 64 != 0), "too many endpoint states"), 0);
        const auto visited = [&](Vertex state)
        {
            return (seen[as_size(state / 64, "endpoint state is out of range")] &
                    (std::uint64_t(1) << (state % 64))) != 0;
        };
        const auto mark = [&](Vertex state)
        {
            seen[as_size(state / 64, "endpoint state is out of range")] |= std::uint64_t(1)
                                                                           << (state % 64);
        };
        std::vector<Vertex> stack;
        stack.reserve(1024);
        std::vector<Snarl> snarls;
        for (Vertex start = 0; start < state_count; ++start)
        {
            if (visited(start))
                continue;
            Snarl snarl;
            Vertex traversed = 0;
            stack.clear();
            stack.push_back(start);
            while (!stack.empty())
            {
                const Vertex state = stack.back();
                stack.pop_back();
                if (visited(state))
                    continue;
                const Vertex node = state >> 1u;
                const std::uint8_t sign = static_cast<std::uint8_t>(state & 1u);
                const bool stop =
                    (graph.endpoint_masks[as_size(node, "node is out of range")] & 4u) != 0;
                mark(state);
                if (!stop)
                    mark(state ^ 1u);
                else
                    snarl.endpoints.push_back({node, sign == 0});
                for (Vertex at = graph.begin(node); at < graph.end(node); ++at)
                {
                    const std::uint8_t signs = graph.signs[as_size(at, "edge is out of range")];
                    const std::uint8_t from = signs & 1u;
                    if (stop && from != sign)
                        continue;
                    ++traversed;
                    const Vertex next = graph.neighbors[at] * 2u + (signs >> 1u);
                    if (!visited(next))
                        stack.push_back(next);
                }
            }
            if (snarl.endpoints.size() >= 2)
            {
                snarl.trivial = traversed == 2;
                snarls.push_back(std::move(snarl));
            }
        }
        return snarls;
    }

    OrientedGraph orient_ultrabubble_graph(gfa_wide::Partition &partition, std::size_t component,
                                           std::size_t threads)
    {
        ComponentEdges input(partition, component);
        RawCsr graph = build_raw_csr(input, threads);
        sort_raw_csr(graph, threads);
        std::vector<Vertex> local_to_raw = component_order(graph);
        std::vector<Vertex> raw_to_local(local_to_raw.size());
        for (Vertex local = 0; local < local_to_raw.size(); ++local)
        {
            raw_to_local[as_size(local_to_raw[as_size(local, "node is out of range")],
                                 "node is out of range")] = local;
        }
        input.release_if_owned();
        const auto [start, plus_enter] =
            canonical_orientation_start(graph, local_to_raw, raw_to_local);

        OrientedGraph result;
        result.original_node_count = input.nodes();
        std::vector<std::uint8_t> raw_plus_direction(
            as_size(input.nodes(), "too many ultrabubble nodes"), 0);
        raw_plus_direction[as_size(start, "ultrabubble start is out of range")] =
            plus_enter ? 1 : 2;
        PackedDirectedBuilder directed(input.nodes(), input.size(), raw_to_local);
        orient(graph, start, plus_enter, raw_plus_direction, directed);
        if (std::find(raw_plus_direction.begin(), raw_plus_direction.end(), 0) !=
            raw_plus_direction.end())
        {
            throw std::runtime_error("ultrabubble orientation left an unvisited node");
        }
        result.node_count = directed.next_node;
        result.source = std::move(directed.source);
        result.target = std::move(directed.target);
        result.original_nodes = std::move(local_to_raw);
        result.plus_direction.resize(raw_plus_direction.size());
        for (Vertex local = 0; local < result.original_nodes.size(); ++local)
        {
            result.plus_direction[as_size(local, "node is out of range")] =
                raw_plus_direction[as_size(
                    result.original_nodes[as_size(local, "node is out of range")],
                    "node is out of range")];
        }
        return result;
    }

    void sort_oriented_edges(OrientedGraph &graph)
    {
        if (graph.source.size() != graph.target.size())
        {
            throw std::runtime_error("oriented ultrabubble edge columns differ in size");
        }
        const std::size_t count = graph.source.size();
        if (count > (std::numeric_limits<std::uint64_t>::max() >> 1u))
        {
            throw std::overflow_error("too many oriented ultrabubble edges");
        }

        std::vector<std::uint64_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](std::uint64_t left, std::uint64_t right)
                  {
                      const auto leftEnds = std::pair{graph.source[static_cast<std::size_t>(left)],
                                                      graph.target[static_cast<std::size_t>(left)]};
                      const auto rightEnds =
                          std::pair{graph.source[static_cast<std::size_t>(right)],
                                    graph.target[static_cast<std::size_t>(right)]};
                      return leftEnds == rightEnds ? left < right : leftEnds < rightEnds;
                  });

        constexpr std::uint64_t visited = std::uint64_t(1) << 63u;
        constexpr std::uint64_t indexMask = ~visited;
        for (std::size_t first = 0; first < count; ++first)
        {
            if (order[first] & visited)
                continue;
            const std::uint64_t firstSource = graph.source[first];
            const std::uint64_t firstTarget = graph.target[first];
            std::size_t current = first;
            while (true)
            {
                const std::uint64_t encoded = order[current];
                const std::size_t next = static_cast<std::size_t>(encoded & indexMask);
                order[current] = encoded | visited;
                if (next == first)
                {
                    graph.source[current] = firstSource;
                    graph.target[current] = firstTarget;
                    break;
                }
                graph.source[current] = graph.source[next];
                graph.target[current] = graph.target[next];
                current = next;
            }
        }

        std::size_t kept = 0;
        for (std::size_t edge = 0; edge < count; ++edge)
        {
            const std::uint64_t source = graph.source[edge];
            const std::uint64_t target = graph.target[edge];
            if (kept != 0 && graph.source[kept - 1] == source && graph.target[kept - 1] == target)
            {
                continue;
            }
            graph.source[kept] = source;
            graph.target[kept] = target;
            ++kept;
        }
        graph.source.truncate(kept);
        graph.target.truncate(kept);
        graph.source.reverse();
        graph.target.reverse();
    }

    std::vector<std::pair<std::uint64_t, std::uint64_t>>
    reject_closed_cyclic_candidates(const OrientedGraph &graph,
                                    std::vector<std::pair<std::uint64_t, std::uint64_t>> candidates)
    {
        if (graph.source.size() != graph.target.size())
        {
            throw std::runtime_error("oriented ultrabubble edge columns differ in size");
        }
        const std::size_t nodes = as_size(graph.node_count, "too many oriented ultrabubble nodes");
        const std::size_t edges = graph.source.size();
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [&](const auto &pair) {
                                            return pair.first >= nodes || pair.second >= nodes ||
                                                   pair.first == pair.second;
                                        }),
                         candidates.end());
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        if (candidates.empty() || edges == 0)
            return {};

        std::vector<std::uint64_t> by_target(edges);
        std::iota(by_target.begin(), by_target.end(), 0);
        std::sort(by_target.begin(), by_target.end(),
                  [&](std::uint64_t left, std::uint64_t right)
                  {
                      const std::size_t left_index = static_cast<std::size_t>(left);
                      const std::size_t right_index = static_cast<std::size_t>(right);
                      const auto left_target = graph.target[left_index];
                      const auto right_target = graph.target[right_index];
                      if (left_target != right_target)
                          return left_target < right_target;
                      const auto left_source = graph.source[left_index];
                      const auto right_source = graph.source[right_index];
                      return left_source == right_source ? left < right
                                                         : left_source < right_source;
                  });

        const auto source_range = [&](std::uint64_t node)
        {
            std::size_t first = 0;
            std::size_t last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.source[middle] > node)
                    first = middle + 1;
                else
                    last = middle;
            }
            const std::size_t begin = first;
            last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.source[middle] >= node)
                    first = middle + 1;
                else
                    last = middle;
            }
            return std::pair{begin, first};
        };
        const auto target_range = [&](std::uint64_t node)
        {
            std::size_t first = 0;
            std::size_t last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.target[static_cast<std::size_t>(by_target[middle])] < node)
                    first = middle + 1;
                else
                    last = middle;
            }
            const std::size_t begin = first;
            last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.target[static_cast<std::size_t>(by_target[middle])] <= node)
                    first = middle + 1;
                else
                    last = middle;
            }
            return std::pair{begin, first};
        };

        struct Scratch
        {
            explicit Scratch(std::size_t size) : forward(size, 0), backward(size, 0) {}

            std::vector<std::uint8_t> forward;
            std::vector<std::uint8_t> backward;
            std::vector<std::uint64_t> queue;
            std::vector<std::uint64_t> backward_seen;
            std::vector<std::uint64_t> region;
            std::vector<std::uint64_t> dense_indegree;
        } scratch(nodes);

        const auto rejects = [&](std::uint64_t source, std::uint64_t target)
        {
            scratch.queue.clear();
            scratch.backward_seen.clear();
            scratch.region.clear();
            scratch.forward[source] = 1;
            scratch.queue.push_back(source);
            for (std::size_t index = 0; index < scratch.queue.size(); ++index)
            {
                const auto node = scratch.queue[index];
                if (node == target)
                    continue;
                const auto [begin, end] = source_range(node);
                for (std::size_t edge = begin; edge < end; ++edge)
                {
                    const auto next = graph.target[edge];
                    if (!scratch.forward[next])
                    {
                        scratch.forward[next] = 1;
                        scratch.queue.push_back(next);
                    }
                }
            }

            scratch.backward[target] = 1;
            scratch.backward_seen.push_back(target);
            for (std::size_t index = 0; index < scratch.backward_seen.size(); ++index)
            {
                const auto node = scratch.backward_seen[index];
                if (node == source)
                    continue;
                const auto [begin, end] = target_range(node);
                for (std::size_t position = begin; position < end; ++position)
                {
                    const auto edge = static_cast<std::size_t>(by_target[position]);
                    const auto previous = graph.source[edge];
                    if (!scratch.backward[previous])
                    {
                        scratch.backward[previous] = 1;
                        scratch.backward_seen.push_back(previous);
                    }
                }
            }

            for (const auto node : scratch.queue)
            {
                if (scratch.backward[node])
                {
                    scratch.forward[node] = 2;
                    scratch.region.push_back(node);
                }
                else
                {
                    scratch.forward[node] = 0;
                }
            }
            for (const auto node : scratch.backward_seen)
                scratch.backward[node] = 0;
            scratch.backward_seen.clear();

            const auto clear_region = [&]
            {
                for (const auto node : scratch.region)
                    scratch.forward[node] = 0;
                scratch.region.clear();
            };
            if (scratch.region.empty())
                return false;

            for (const auto node : scratch.region)
            {
                const auto [out_begin, out_end] = source_range(node);
                for (std::size_t edge = out_begin; edge < out_end; ++edge)
                {
                    if (scratch.forward[graph.target[edge]] != 2 && node != target)
                    {
                        clear_region();
                        return false;
                    }
                }
                const auto [in_begin, in_end] = target_range(node);
                for (std::size_t position = in_begin; position < in_end; ++position)
                {
                    const auto edge = static_cast<std::size_t>(by_target[position]);
                    if (scratch.forward[graph.source[edge]] != 2 && node != source)
                    {
                        clear_region();
                        return false;
                    }
                }
            }

            const bool dense = scratch.region.size() >= nodes / 3u;
            scratch.queue.clear();
            if (dense)
            {
                if (scratch.dense_indegree.size() != nodes)
                {
                    scratch.dense_indegree.assign(nodes, 0);
                }
                for (const auto node : scratch.region)
                    scratch.dense_indegree[node] = 0;
                for (const auto node : scratch.region)
                {
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source))
                        {
                            ++scratch.dense_indegree[next];
                        }
                    }
                }
                for (const auto node : scratch.region)
                {
                    if (scratch.dense_indegree[node] == 0)
                        scratch.queue.push_back(node);
                }
                for (std::size_t index = 0; index < scratch.queue.size(); ++index)
                {
                    const auto node = scratch.queue[index];
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source) &&
                            --scratch.dense_indegree[next] == 0)
                        {
                            scratch.queue.push_back(next);
                        }
                    }
                }
            }
            else
            {
                std::unordered_map<std::uint64_t, std::uint64_t> indegree;
                indegree.reserve(scratch.region.size());
                for (const auto node : scratch.region)
                    indegree.emplace(node, 0);
                for (const auto node : scratch.region)
                {
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source))
                        {
                            ++indegree.find(next)->second;
                        }
                    }
                }
                for (const auto node : scratch.region)
                {
                    if (indegree.find(node)->second == 0)
                        scratch.queue.push_back(node);
                }
                for (std::size_t index = 0; index < scratch.queue.size(); ++index)
                {
                    const auto node = scratch.queue[index];
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source) &&
                            --indegree.find(next)->second == 0)
                        {
                            scratch.queue.push_back(next);
                        }
                    }
                }
            }

            const bool rejected = scratch.queue.size() != scratch.region.size();
            clear_region();
            return rejected;
        };

        std::vector<std::pair<std::uint64_t, std::uint64_t>> rejected;
        rejected.reserve(candidates.size());
        for (const auto &candidate : candidates)
        {
            if (rejects(candidate.first, candidate.second))
                rejected.push_back(candidate);
        }
        return rejected;
    }

    void canonicalize_ultrabubbles(std::vector<Bubble> &bubbles)
    {
        for (auto &bubble : bubbles)
            bubble = canonical_ultrabubble(bubble);
        std::sort(bubbles.begin(), bubbles.end(), bubble_less);
        bubbles.erase(std::unique(bubbles.begin(), bubbles.end(), bubble_equal), bubbles.end());
    }

    std::vector<Bubble> find(gfa_wide::Partition &partition, std::size_t component, Mode mode,
                             bool include_trivial, std::size_t threads, std::vector<Tree> *trees)
    {
        ComponentEdges input(partition, component);
        switch (mode)
        {
        case Mode::oriented_superbubbles:
            return oriented_graph(input, threads, trees);
        case Mode::directed_superbubbles:
            return oriented_double(input, true, false, include_trivial, threads, trees);
        case Mode::bidirected_superbubbles:
            return oriented_double(input, false, false, include_trivial, threads, trees);
        case Mode::doubled_ultrabubbles:
            return oriented_double(input, false, true, include_trivial, threads, trees);
        case Mode::ultrabubbles:
            return light_ultrabubbles(input, include_trivial, threads, trees);
        }
        throw std::runtime_error("unknown wide bubble mode");
    }

}
