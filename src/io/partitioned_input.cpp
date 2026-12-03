// Reads big GFA files with several threads and cuts the graph into parts, so a .spqri index can be built part
// by part.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>

#include "io/partitioned_input.hpp"
#include "util/index_haplotypes.hpp"
#include "util/safe_files.hpp"

// Reads a big GFA file in parallel and splits the graph into parts.
// It also reads paths and names, and handles gzip files.
namespace gfa_wide
{
    namespace
    {

        constexpr std::uint64_t no_component = std::numeric_limits<std::uint64_t>::max();

        std::size_t as_size(std::uint64_t value, const char *what)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *what)
        {
            if (right > std::numeric_limits<std::uint64_t>::max() - left)
            {
                throw std::overflow_error(what);
            }
            return left + right;
        }

        void require_positive_threads(std::uint32_t requested)
        {
            if (requested == 0)
            {
                throw std::invalid_argument("GFA parser thread count must be positive");
            }
        }

        std::size_t worker_count(std::size_t work, std::uint32_t requested)
        {
            require_positive_threads(requested);
            if (work == 0)
                return 1;
            return std::min<std::size_t>(requested, work);
        }

        template <class Function>
        void parallel_ranges(std::size_t count, std::uint32_t requested, Function &&function)
        {
            const std::size_t workers = worker_count(count, requested);
            if (workers == 1)
            {
                if (count != 0)
                    function(0, count);
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            util::thread_group threads;
            threads.reserve(workers);
            const std::size_t base = count / workers;
            const std::size_t extra = count % workers;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const std::size_t begin = base * worker + std::min(worker, extra);
                const std::size_t end = begin + base + (worker < extra);
                threads.emplace_back(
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
            for (auto &thread : threads)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        struct ByteRange
        {
            std::size_t begin = 0;
            std::size_t end = 0;
        };

        struct RangeFailure
        {
            std::size_t offset = std::numeric_limits<std::size_t>::max();
            std::exception_ptr error;

            void capture(std::size_t candidate) noexcept
            {
                if (!error || candidate < offset)
                {
                    offset = candidate;
                    error = std::current_exception();
                }
            }
        };

        void rethrow_earliest(const std::vector<RangeFailure> &failures)
        {
            const RangeFailure *first = nullptr;
            for (const auto &failure : failures)
            {
                if (failure.error && (first == nullptr || failure.offset < first->offset))
                {
                    first = &failure;
                }
            }
            if (first != nullptr)
                std::rethrow_exception(first->error);
        }

        std::vector<ByteRange> split_lines(const char *data, std::size_t size)
        {
            if (size == 0)
                return {};

#ifdef BUBBLEFINDER_GFA_TEST_CHUNK_BYTES
            constexpr std::size_t range_bytes = BUBBLEFINDER_GFA_TEST_CHUNK_BYTES;
#else
            constexpr std::size_t range_bytes = 64u << 20;
#endif
            const std::size_t chunks = 1 + (size - 1) / range_bytes;

            std::vector<std::size_t> bounds;
            bounds.reserve(chunks + 1);
            bounds.push_back(0);
            // Keep the scan moving forward. One line can cross many chunk bounds
            std::size_t scan_position = 0;
            for (std::size_t chunk = 1; chunk < chunks; ++chunk)
            {
                std::size_t position = chunk * range_bytes;
                if (scan_position < position)
                    scan_position = position;
                while (scan_position < size && data[scan_position - 1] != '\n')
                {
                    ++scan_position;
                }
                if (scan_position != bounds.back() && scan_position != size)
                {
                    bounds.push_back(scan_position);
                }
            }
            bounds.push_back(size);

            std::vector<ByteRange> ranges;
            ranges.reserve(bounds.size() - 1);
            for (std::size_t i = 1; i < bounds.size(); ++i)
            {
                if (bounds[i - 1] != bounds[i])
                {
                    ranges.push_back({bounds[i - 1], bounds[i]});
                }
            }
            return ranges;
        }

        void discard_mapped_range(const char *data, ByteRange range)
        {
#ifdef MADV_DONTNEED
            const long page_size = sysconf(_SC_PAGESIZE);
            if (page_size <= 0)
                return;
            const std::uintptr_t page = static_cast<std::uintptr_t>(page_size);
            const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(data + range.begin);
            const std::uintptr_t end = reinterpret_cast<std::uintptr_t>(data + range.end);
            const std::uintptr_t first = (begin + page - 1) & ~(page - 1);
            const std::uintptr_t last = end & ~(page - 1);
            if (first < last)
            {
                madvise(reinterpret_cast<void *>(first), last - first, MADV_DONTNEED);
            }
#else
            (void)data;
            (void)range;
#endif
        }

        template <class Function>
        void for_each_line(const char *data, ByteRange range, Function &&function)
        {
            const char *current = data + range.begin;
            const char *end = data + range.end;
            while (current < end)
            {
                const char *line = current;
                while (current < end && *current != '\n')
                    ++current;
                const char *line_end = current;
                if (line_end > line && line_end[-1] == '\r')
                    --line_end;
                function(line, line_end);
                if (current < end)
                    ++current;
            }
        }

        struct Token
        {
            const char *begin = nullptr;
            const char *end = nullptr;

            std::size_t size() const noexcept { return static_cast<std::size_t>(end - begin); }
            std::string_view view() const noexcept { return {begin, size()}; }
        };

        bool is_ascii_horizontal_space(char value) noexcept
        {
            return value == ' ' || value == '\t';
        }

        bool is_ascii_control(char value) noexcept
        {
            const unsigned char byte = static_cast<unsigned char>(value);
            return byte < 0x20u || byte == 0x7fu;
        }

        bool valid_segment_name(Token name) noexcept
        {
            if (name.size() == 0)
                return false;
            for (const char *current = name.begin; current != name.end; ++current)
            {
                if (is_ascii_horizontal_space(*current) || is_ascii_control(*current))
                {
                    return false;
                }
            }
            return true;
        }

        bool looks_like_relaxed_endpoint_field(Token token) noexcept
        {
            if (token.size() < 3 || (token.end[-1] != '+' && token.end[-1] != '-'))
            {
                return false;
            }
            const char *name_end = token.end - 1;
            while (name_end != token.begin && is_ascii_horizontal_space(name_end[-1]))
            {
                --name_end;
            }
            return name_end != token.end - 1 && valid_segment_name({token.begin, name_end});
        }

        Token next_field(const char *&current, const char *end)
        {
            const char *begin = current;
            while (current < end && *current != '\t')
                ++current;
            Token token{begin, current};
            if (current < end)
                ++current;
            return token;
        }

        void require_supported_record_delimiter(const char *line, const char *end)
        {
            if (line < end &&
                (line[0] == 'S' || line[0] == 'L' || line[0] == 'P' || line[0] == 'W') &&
                (end - line < 2 || line[1] != '\t'))
            {
                throw std::runtime_error("invalid GFA record delimiter");
            }
        }

        Token segment_name(const char *line, const char *end)
        {
            if (end - line < 3 || line[0] != 'S' || line[1] != '\t')
            {
                throw std::runtime_error("invalid GFA segment record");
            }
            const char *current = line + 2;
            Token name = next_field(current, end);
            if (!valid_segment_name(name))
            {
                throw std::runtime_error("GFA segment record has an empty name");
            }
            return name;
        }

        std::pair<std::uint64_t, bool> segment_length(const char *line, const char *end)
        {
            if (end - line < 3 || line[0] != 'S' || line[1] != '\t')
            {
                throw std::runtime_error("invalid GFA segment record");
            }
            const char *current = line + 2;
            (void)next_field(current, end);
            const Token sequence = next_field(current, end);
            if (sequence.size() == 0 || (sequence.size() == 1 && sequence.begin[0] == '*'))
                return {0, false};
            return {static_cast<std::uint64_t>(sequence.size()), true};
        }

        struct LinkFields
        {
            Token source;
            Token source_orientation;
            Token target;
            Token target_orientation;
            Token overlap;
        };

        LinkFields link_fields(const char *line, const char *end)
        {
            if (end - line < 3 || line[0] != 'L' || line[1] != '\t')
            {
                throw std::runtime_error("invalid GFA link record");
            }
            const auto relaxed_fields = [&]()
            {
                const char *current = line + 2;
                Token tokens[5];
                std::uint32_t tab_count = 1;
                for (std::uint32_t token_index = 0; token_index < 5; ++token_index)
                {
                    std::uint32_t separators = 0;
                    while (current < end && is_ascii_horizontal_space(*current))
                    {
                        separators += *current == '\t';
                        ++current;
                    }
                    if ((token_index == 0 && separators != 0) || separators > 1)
                    {
                        throw std::runtime_error("invalid GFA link record");
                    }
                    tab_count += separators;
                    const char *begin = current;
                    while (current < end && !is_ascii_horizontal_space(*current))
                    {
                        if (is_ascii_control(*current))
                        {
                            throw std::runtime_error("invalid GFA link record");
                        }
                        ++current;
                    }
                    tokens[token_index] = {begin, current};
                    if (tokens[token_index].size() == 0)
                    {
                        throw std::runtime_error("incomplete GFA link record");
                    }
                }
                if (tab_count < 4 || (current < end && *current != '\t'))
                {
                    throw std::runtime_error("invalid GFA link record");
                }
                if (!valid_segment_name(tokens[0]) || !valid_segment_name(tokens[2]))
                {
                    throw std::runtime_error("invalid GFA segment name");
                }
                if (tokens[1].size() != 1 ||
                    (tokens[1].begin[0] != '+' && tokens[1].begin[0] != '-') ||
                    tokens[3].size() != 1 ||
                    (tokens[3].begin[0] != '+' && tokens[3].begin[0] != '-'))
                {
                    throw std::runtime_error("invalid GFA link orientation");
                }
                return LinkFields{tokens[0], tokens[1], tokens[2], tokens[3], tokens[4]};
            };

            const char *current = line + 2;
            LinkFields fields{
                next_field(current, end), next_field(current, end), next_field(current, end),
                next_field(current, end), next_field(current, end),
            };
            const auto invalid_orientation = [](const Token &orientation)
            {
                return orientation.size() != 0 &&
                       (orientation.size() != 1 ||
                        (orientation.begin[0] != '+' && orientation.begin[0] != '-'));
            };
            if (fields.source.size() == 0 || fields.source_orientation.size() == 0 ||
                fields.target.size() == 0 || fields.target_orientation.size() == 0 ||
                fields.overlap.size() == 0)
            {
                if ((looks_like_relaxed_endpoint_field(fields.source) ||
                     looks_like_relaxed_endpoint_field(fields.target)) &&
                    (fields.overlap.size() == 0 || invalid_orientation(fields.source_orientation) ||
                     invalid_orientation(fields.target_orientation)))
                {
                    return relaxed_fields();
                }
                throw std::runtime_error("incomplete GFA link record");
            }
            if (!valid_segment_name(fields.source) || !valid_segment_name(fields.target))
            {
                if (looks_like_relaxed_endpoint_field(fields.source) ||
                    looks_like_relaxed_endpoint_field(fields.target))
                {
                    return relaxed_fields();
                }
                throw std::runtime_error("invalid GFA segment name");
            }
            if (invalid_orientation(fields.source_orientation) ||
                invalid_orientation(fields.target_orientation))
            {
                if (looks_like_relaxed_endpoint_field(fields.source) ||
                    looks_like_relaxed_endpoint_field(fields.target))
                {
                    return relaxed_fields();
                }
                throw std::runtime_error("invalid GFA link orientation");
            }
            return fields;
        }

        struct ChunkCounts
        {
            std::uint64_t nodes = 0;
            std::uint64_t edges = 0;
            std::uint64_t name_bytes = 0;
            std::uint64_t first_numeric_name = 0;
            std::uint64_t numeric_names = 0;
            std::size_t first_link_offset = std::numeric_limits<std::size_t>::max();
            std::size_t last_segment_offset = 0;
            bool all_names_numeric = true;
            bool numeric_names_are_consecutive = true;
            bool saw_segment = false;
            bool saw_link = false;
            bool segment_after_link = false;
        };

        struct BufferScan
        {
            std::vector<ByteRange> ranges;
            std::vector<ChunkCounts> counts;
            std::uint64_t nodes = 0;
            std::uint64_t edges = 0;
        };

        bool parse_u64(std::string_view token, std::uint64_t &value);

        ChunkCounts count_records(const char *data, ByteRange range)
        {
            ChunkCounts counts;
            for_each_line(
                data, range,
                [&](const char *line, const char *end)
                {
                    require_supported_record_delimiter(line, end);
                    if (end - line >= 2 && line[1] == '\t' && line[0] == 'S')
                    {
                        const Token name = segment_name(line, end);
                        counts.saw_segment = true;
                        counts.last_segment_offset = static_cast<std::size_t>(line - data);
                        if (counts.saw_link)
                            counts.segment_after_link = true;
                        counts.nodes = checked_add(counts.nodes, 1, "too many GFA segments");
                        counts.name_bytes =
                            checked_add(counts.name_bytes, static_cast<std::uint64_t>(name.size()),
                                        "GFA names are too large");
                        std::uint64_t numeric_name = 0;
                        if (!parse_u64(name.view(), numeric_name))
                        {
                            counts.all_names_numeric = false;
                        }
                        else
                        {
                            if (counts.numeric_names == 0)
                            {
                                counts.first_numeric_name = numeric_name;
                            }
                            else if (counts.first_numeric_name >
                                         std::numeric_limits<std::uint64_t>::max() -
                                             counts.numeric_names ||
                                     numeric_name !=
                                         counts.first_numeric_name + counts.numeric_names)
                            {
                                counts.numeric_names_are_consecutive = false;
                            }
                            counts.numeric_names = checked_add(
                                counts.numeric_names, 1, "too many numeric GFA segment names");
                        }
                    }
                    else if (end - line >= 2 && line[1] == '\t' && line[0] == 'L')
                    {
                        if (!counts.saw_link)
                        {
                            counts.first_link_offset = static_cast<std::size_t>(line - data);
                        }
                        counts.saw_link = true;
                        counts.edges = checked_add(counts.edges, 1, "too many GFA links");
                    }
                });
            return counts;
        }

        BufferScan scan_buffer(const char *data, std::size_t size, std::uint32_t threads,
                               bool release_mapped_pages, ReadProgress progress = {})
        {
            BufferScan scan;
            scan.ranges = split_lines(data, size);
            scan.counts.resize(scan.ranges.size());
            if (progress.begin)
                progress.begin(progress.context, "gfa_record_scan", size);
            parallel_ranges(scan.ranges.size(), threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t range = begin; range < end; ++range)
                                {
                                    scan.counts[range] = count_records(data, scan.ranges[range]);
                                    if (release_mapped_pages)
                                        discard_mapped_range(data, scan.ranges[range]);
                                    if (progress.advance)
                                        progress.advance(progress.context,
                                                         scan.ranges[range].end -
                                                             scan.ranges[range].begin);
                                }
                            });
            if (progress.pause)
                progress.pause(progress.context);
            for (const auto &count : scan.counts)
            {
                scan.nodes = checked_add(scan.nodes, count.nodes, "too many GFA segments");
                scan.edges = checked_add(scan.edges, count.edges, "too many GFA links");
            }
            return scan;
        }

        bool segments_precede_links(const std::vector<ChunkCounts> &counts)
        {
            std::size_t first_link = std::numeric_limits<std::size_t>::max();
            std::size_t last_segment = 0;
            bool saw_segment = false;
            bool saw_link = false;
            for (const ChunkCounts &count : counts)
            {
                if (count.segment_after_link)
                    return false;
                if (count.saw_segment)
                {
                    saw_segment = true;
                    last_segment = std::max(last_segment, count.last_segment_offset);
                }
                if (count.saw_link)
                {
                    saw_link = true;
                    first_link = std::min(first_link, count.first_link_offset);
                }
            }
            return !saw_segment || !saw_link || last_segment < first_link;
        }

        bool parse_u64(std::string_view token, std::uint64_t &value)
        {
            if (token.empty() || (token.size() > 1 && token.front() == '0'))
                return false;
            std::uint64_t result = 0;
            for (char current : token)
            {
                if (current < '0' || current > '9')
                    return false;
                const std::uint64_t digit = static_cast<std::uint64_t>(current - '0');
                if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                {
                    return false;
                }
                result = result * 10 + digit;
            }
            value = result;
            return true;
        }

        bool parse_u64(Token token, std::uint64_t &value)
        {
            return parse_u64(token.view(), value);
        }

        std::uint64_t hash_name(std::string_view value) noexcept
        {
            std::uint64_t hash = 14695981039346656037ull;
            for (char c : value)
            {
                hash ^= static_cast<unsigned char>(c);
                hash *= 1099511628211ull;
            }
            return hash;
        }

        std::size_t hash_slot(std::uint64_t hash, std::size_t mask) noexcept
        {
            hash ^= hash >> 33;
            hash *= 0xff51afd7ed558ccdull;
            hash ^= hash >> 33;
            hash *= 0xc4ceb9fe1a85ec53ull;
            hash ^= hash >> 33;
            return static_cast<std::size_t>(hash) & mask;
        }

        class ParallelNameIndex
        {
          public:
            ParallelNameIndex(const Graph &graph, std::uint32_t threads)
                : graph_(graph),
                  capacity_(capacity_for(as_size(graph.node_count(), "too many GFA segments"))),
                  mask_(capacity_ - 1), slots_(new Slot[capacity_])
            {
                parallel_ranges(capacity_, threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t slot = begin; slot < end; ++slot)
                                    {
                                        slots_[slot].state.store(empty, std::memory_order_relaxed);
                                    }
                                });
                parallel_ranges(as_size(graph_.node_count(), "too many GFA segments"), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t node = begin; node < end; ++node)
                                    {
                                        insert(static_cast<std::uint64_t>(node));
                                    }
                                });
            }

            std::uint64_t find(std::string_view name) const
            {
                const std::uint64_t hash = hash_name(name);
                std::size_t slot = hash_slot(hash, mask_);
                while (true)
                {
                    const std::uint64_t state = slots_[slot].state.load(std::memory_order_acquire);
                    if (state == empty)
                        return no_component;
                    if (state == pending)
                    {
                        std::this_thread::yield();
                        continue;
                    }
                    const std::uint64_t node = state - node_offset;
                    if (slots_[slot].hash == hash && graph_.node_name(node) == name)
                    {
                        return node;
                    }
                    slot = (slot + 1) & mask_;
                }
            }

          private:
            struct Slot
            {
                std::atomic<std::uint64_t> state;
                std::uint64_t hash;
            };

            static constexpr std::uint64_t empty = 0;
            static constexpr std::uint64_t pending = 1;
            static constexpr std::uint64_t node_offset = 2;

            static std::size_t capacity_for(std::size_t names)
            {
                const std::size_t extra = 3 * (names / 4) + names % 4;
                if (names > std::numeric_limits<std::size_t>::max() - extra)
                {
                    throw std::overflow_error("too many GFA segments for name index");
                }
                const std::size_t required = std::max<std::size_t>(2, names + extra);
                std::size_t capacity = 1;
                while (capacity < required)
                {
                    if (capacity > std::numeric_limits<std::size_t>::max() / 2)
                    {
                        throw std::overflow_error("too many GFA segments for name index");
                    }
                    capacity *= 2;
                }
                return capacity;
            }

            void insert(std::uint64_t node)
            {
                const std::string_view name = graph_.node_name(node);
                const std::uint64_t hash = hash_name(name);
                std::size_t slot = hash_slot(hash, mask_);
                while (true)
                {
                    std::uint64_t state = slots_[slot].state.load(std::memory_order_acquire);
                    if (state == empty)
                    {
                        if (slots_[slot].state.compare_exchange_weak(state, pending,
                                                                     std::memory_order_acq_rel,
                                                                     std::memory_order_acquire))
                        {
                            slots_[slot].hash = hash;
                            slots_[slot].state.store(node + node_offset, std::memory_order_release);
                            return;
                        }
                        continue;
                    }
                    if (state == pending)
                    {
                        std::this_thread::yield();
                        continue;
                    }
                    const std::uint64_t other = state - node_offset;
                    if (slots_[slot].hash == hash && graph_.node_name(other) == name)
                    {
                        throw std::runtime_error("duplicate GFA segment name");
                    }
                    slot = (slot + 1) & mask_;
                }
            }

            const Graph &graph_;
            std::size_t capacity_;
            std::size_t mask_;
            std::unique_ptr<Slot[]> slots_;
        };

        class NameResolver
        {
          public:
            NameResolver(const Graph &graph, NodeNameMode mode, std::uint64_t numeric_base,
                         std::uint32_t threads)
                : graph_(graph), mode_(mode), numeric_base_(numeric_base)
            {
                if (mode_ == NodeNameMode::stored)
                {
                    names_ = std::make_unique<ParallelNameIndex>(graph_, threads);
                }
            }

            bool has_dense_numeric_names() const noexcept { return mode_ != NodeNameMode::stored; }

            std::uint64_t numeric_name_base() const { return numeric_base_; }

            std::uint64_t resolve(Token name) const
            {
                const auto unknown = [&]()
                {
                    const std::size_t length = std::min<std::size_t>(name.size(), 80);
                    throw std::runtime_error("GFA link refers to unknown segment: " +
                                             std::string(name.begin, length));
                };
                if (mode_ != NodeNameMode::stored)
                {
                    std::uint64_t value = 0;
                    if (!parse_u64(name, value))
                    {
                        unknown();
                    }
                    if (mode_ == NodeNameMode::dense_one_based)
                    {
                        if (value == 0)
                            unknown();
                        --value;
                    }
                    else if (mode_ == NodeNameMode::dense_numeric)
                    {
                        if (value < numeric_base_)
                            unknown();
                        value -= numeric_base_;
                    }
                    if (value >= graph_.node_count())
                    {
                        unknown();
                    }
                    return value;
                }

                const std::uint64_t node = names_->find(name.view());
                if (node == no_component)
                    unknown();
                return node;
            }

          private:
            const Graph &graph_;
            NodeNameMode mode_ = NodeNameMode::stored;
            std::uint64_t numeric_base_ = 0;
            std::unique_ptr<ParallelNameIndex> names_;
        };

        class MappedFile
        {
          public:
            explicit MappedFile(const std::string &path)
            {
                fd_ = open(path.c_str(), O_RDONLY);
                if (fd_ < 0)
                    throw std::runtime_error("cannot open GFA file");

                struct stat status
                {
                };
                if (fstat(fd_, &status) != 0)
                {
                    close(fd_);
                    fd_ = -1;
                    throw std::runtime_error("cannot stat GFA file");
                }
                if (status.st_size < 0)
                {
                    close(fd_);
                    fd_ = -1;
                    throw std::runtime_error("invalid GFA file size");
                }

                size_ = as_size(static_cast<std::uint64_t>(status.st_size),
                                "GFA file is too large to map");
                if (size_ == 0)
                    return;

                data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
                if (data_ == MAP_FAILED)
                {
                    data_ = nullptr;
                    close(fd_);
                    fd_ = -1;
                    throw std::runtime_error("cannot map GFA file");
                }
#ifdef MADV_SEQUENTIAL
                madvise(data_, size_, MADV_SEQUENTIAL);
#endif
            }

            MappedFile(const MappedFile &) = delete;
            MappedFile &operator=(const MappedFile &) = delete;

            ~MappedFile()
            {
                if (data_ != nullptr)
                    munmap(data_, size_);
                if (fd_ >= 0)
                    close(fd_);
            }

            const char *data() const noexcept { return static_cast<const char *>(data_); }
            std::size_t size() const noexcept { return size_; }

          private:
            int fd_ = -1;
            void *data_ = nullptr;
            std::size_t size_ = 0;
        };

        std::string shell_quote(const std::string &value)
        {
            std::string quoted;
            quoted.reserve(value.size() + 2);
            quoted.push_back('\'');
            for (char c : value)
            {
                if (c == '\'')
                    quoted += "'\\''";
                else
                    quoted.push_back(c);
            }
            quoted.push_back('\'');
            return quoted;
        }

        bool has_pigz()
        {
            static const bool available = std::system("pigz --version >/dev/null 2>&1") == 0;
            return available;
        }

        class GzipLineReader
        {
          public:
            GzipLineReader(const std::string &path, std::uint32_t threads)
            {
                std::string command;
                if (threads > 2 && has_pigz())
                {
                    command = "pigz -dc -p " + std::to_string(threads - 1) + " -- ";
                }
                else
                {
                    command = "gzip -dc -- ";
                }
                command += shell_quote(path);
                pipe_ = ::popen(command.c_str(), "r");
                if (pipe_ == nullptr)
                    throw std::runtime_error("cannot decompress GFA input");
            }

            ~GzipLineReader()
            {
                if (pipe_ != nullptr)
                    ::pclose(pipe_);
                std::free(line_);
            }

            GzipLineReader(const GzipLineReader &) = delete;
            GzipLineReader &operator=(const GzipLineReader &) = delete;

            bool next(std::string_view &line)
            {
                const ssize_t length = ::getline(&line_, &capacity_, pipe_);
                if (length < 0)
                {
                    if (std::ferror(pipe_))
                        throw std::runtime_error("cannot read compressed GFA input");
                    return false;
                }
                std::size_t end = static_cast<std::size_t>(length);
                if (end != 0 && line_[end - 1] == '\n')
                    --end;
                if (end != 0 && line_[end - 1] == '\r')
                    --end;
                line = {line_, end};
                return true;
            }

            void finish()
            {
                if (pipe_ == nullptr)
                    return;
                const int status = ::pclose(pipe_);
                pipe_ = nullptr;
                if (status != 0)
                    throw std::runtime_error("cannot decompress GFA input");
            }

          private:
            FILE *pipe_ = nullptr;
            char *line_ = nullptr;
            std::size_t capacity_ = 0;
        };

        template <class Function>
        void for_each_gzip_line(const std::string &path, std::uint32_t threads, Function &&function)
        {
            GzipLineReader input(path, threads);
            std::string_view line;
            while (input.next(line))
                function(line.data(), line.data() + line.size());
            input.finish();
        }

        ChunkCounts scan_gzip(const std::string &path, std::uint32_t threads)
        {
            ChunkCounts counts;
            for_each_gzip_line(
                path, threads,
                [&](const char *line, const char *end)
                {
                    require_supported_record_delimiter(line, end);
                    if (end - line >= 2 && line[0] == 'S' && line[1] == '\t')
                    {
                        const Token name = segment_name(line, end);
                        counts.saw_segment = true;
                        if (counts.saw_link)
                            counts.segment_after_link = true;
                        counts.nodes = checked_add(counts.nodes, 1, "too many GFA segments");
                        counts.name_bytes =
                            checked_add(counts.name_bytes, static_cast<std::uint64_t>(name.size()),
                                        "GFA names are too large");
                        std::uint64_t numeric_name = 0;
                        if (!parse_u64(name, numeric_name))
                        {
                            counts.all_names_numeric = false;
                        }
                        else
                        {
                            if (counts.numeric_names == 0)
                            {
                                counts.first_numeric_name = numeric_name;
                            }
                            else if (counts.first_numeric_name >
                                         std::numeric_limits<std::uint64_t>::max() -
                                             counts.numeric_names ||
                                     numeric_name !=
                                         counts.first_numeric_name + counts.numeric_names)
                            {
                                counts.numeric_names_are_consecutive = false;
                            }
                            counts.numeric_names = checked_add(
                                counts.numeric_names, 1, "too many numeric GFA segment names");
                        }
                    }
                    else if (end - line >= 2 && line[0] == 'L' && line[1] == '\t')
                    {
                        counts.saw_link = true;
                        counts.edges = checked_add(counts.edges, 1, "too many GFA links");
                    }
                });
            return counts;
        }

        NodeNameMode gzip_name_mode(const ChunkCounts &counts)
        {
            if (counts.nodes == 0 || !counts.all_names_numeric ||
                !counts.numeric_names_are_consecutive || counts.numeric_names != counts.nodes)
            {
                return NodeNameMode::stored;
            }
            if (counts.first_numeric_name == 0)
                return NodeNameMode::dense_zero_based;
            if (counts.first_numeric_name == 1)
                return NodeNameMode::dense_one_based;
            return NodeNameMode::dense_numeric;
        }

        bool ascii_equal_ci(const char *begin, const char *end, const char *literal)
        {
            for (const char *p = begin; p != end; ++p, ++literal)
            {
                if (*literal == '\0')
                    return false;
                if (std::tolower(static_cast<unsigned char>(*p)) !=
                    std::tolower(static_cast<unsigned char>(*literal)))
                {
                    return false;
                }
            }
            return *literal == '\0';
        }

        bool haplotype_tags_eligible(const char *p, const char *end)
        {
            while (p < end && (*p == '\t' || *p == '\r' || *p == '\n'))
            {
                if (*p == '\r' || *p == '\n')
                    return true;
                ++p;
            }
            while (p < end && *p != '\r' && *p != '\n')
            {
                const char *field = p;
                while (p < end && *p != '\t' && *p != '\r' && *p != '\n')
                    ++p;
                const char *field_end = p;
                if (field_end - field >= 5 && field[0] == 'H' && field[2] == ':' && field[4] == ':')
                {
                    const char *value = field + 5;
                    if (field[1] == 'Q')
                    {
                        if (value != field_end && !ascii_equal_ci(value, field_end, "pass"))
                        {
                            return false;
                        }
                    }
                    else if (field[1] == 'C')
                    {
                        if (ascii_equal_ci(value, field_end, "incomplete") ||
                            ascii_equal_ci(value, field_end, "partial") ||
                            ascii_equal_ci(value, field_end, "failed") ||
                            ascii_equal_ci(value, field_end, "fail"))
                        {
                            return false;
                        }
                    }
                }
                if (p < end && *p == '\t')
                    ++p;
            }
            return true;
        }

        std::uint64_t path_optional_u64(Token token, const char *what)
        {
            if (token.size() == 1 && token.begin[0] == '*')
            {
                return std::numeric_limits<std::uint64_t>::max();
            }
            std::uint64_t value = 0;
            if (!parse_u64(token.view(), value))
            {
                throw std::runtime_error(std::string("invalid GFA ") + what);
            }
            return value;
        }

        struct ParsedWidePath
        {
            char kind = 'G';
            Token name;
            Token sample;
            Token locus;
            Token metadata;
            std::uint64_t haplotype = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t range_begin = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t range_end = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t steps = 0;
            bool eligible = true;
        };

        struct PathChunkCounts
        {
            std::uint64_t paths = 0;
            std::uint64_t steps = 0;
            std::uint64_t max_node = 0;
            bool has_steps = false;
        };

        template <class StepSink>
        ParsedWidePath parse_wide_path(const char *line, const char *end, StepSink &&step_sink)
        {
            if (end - line < 3 || line[1] != '\t' || (line[0] != 'P' && line[0] != 'W'))
            {
                throw std::runtime_error("invalid GFA path record");
            }

            const char *current = line + 2;
            ParsedWidePath parsed;
            parsed.kind = line[0];
            const auto emit_step = [&](Token name, bool reverse)
            {
                if (!valid_segment_name(name))
                {
                    throw std::runtime_error("invalid GFA path segment name");
                }
                const std::uint64_t next = checked_add(parsed.steps, 1, "too many GFA path steps");
                step_sink(name, static_cast<std::uint8_t>(reverse));
                parsed.steps = next;
            };
            const auto parse_oriented_list = [&](Token list)
            {
                const char *item = list.begin;
                while (item < list.end)
                {
                    const char *item_end = item;
                    while (item_end < list.end && *item_end != ',')
                        ++item_end;
                    if (item_end - item < 2 || (item_end[-1] != '+' && item_end[-1] != '-'))
                    {
                        throw std::runtime_error("invalid GFA P oriented step");
                    }
                    emit_step({item, item_end - 1}, item_end[-1] == '-');
                    item = item_end == list.end ? item_end : item_end + 1;
                }
            };

            if (line[0] == 'P')
            {
                parsed.name = next_field(current, end);
                const Token steps = next_field(current, end);
                parsed.metadata = next_field(current, end);
                if (!valid_segment_name(parsed.name) || steps.size() == 0)
                {
                    throw std::runtime_error("invalid GFA P path record");
                }
                parse_oriented_list(steps);
            }
            else
            {
                parsed.sample = next_field(current, end);
                const Token haplotype = next_field(current, end);
                parsed.locus = next_field(current, end);
                const Token begin = next_field(current, end);
                const Token finish = next_field(current, end);
                parsed.metadata = next_field(current, end);
                if (!valid_segment_name(parsed.sample) || !valid_segment_name(parsed.locus) ||
                    parsed.metadata.size() == 0)
                {
                    throw std::runtime_error("invalid GFA W path record");
                }
                parsed.haplotype = path_optional_u64(haplotype, "W haplotype");
                parsed.range_begin = path_optional_u64(begin, "W start");
                parsed.range_end = path_optional_u64(finish, "W end");
                if (parsed.metadata.begin[0] == '>' || parsed.metadata.begin[0] == '<')
                {
                    const char *item = parsed.metadata.begin;
                    while (item < parsed.metadata.end)
                    {
                        const bool reverse = *item++ == '<';
                        const char *item_end = item;
                        while (item_end < parsed.metadata.end && *item_end != '>' &&
                               *item_end != '<')
                        {
                            ++item_end;
                        }
                        if (item == item_end)
                        {
                            throw std::runtime_error("invalid GFA W walk step");
                        }
                        emit_step({item, item_end}, reverse);
                        item = item_end;
                    }
                }
                else
                {
                    parse_oriented_list(parsed.metadata);
                }
            }
            parsed.eligible = haplotype_tags_eligible(current, end);
            if (parsed.steps == 0)
                throw std::runtime_error("GFA path has no steps");
            return parsed;
        }

        HaplotypePath materialize_wide_path(const ParsedWidePath &parsed, std::uint64_t ordinal,
                                            std::uint64_t step_begin,
                                            bool retain_w_walk_text = true)
        {
            HaplotypePath path;
            path.kind = parsed.kind;
            path.input_ordinal = ordinal;
            if (parsed.kind == 'P')
            {
                path.name.assign(parsed.name.begin, parsed.name.end);
            }
            else
            {
                path.sample.assign(parsed.sample.begin, parsed.sample.end);
                path.locus.assign(parsed.locus.begin, parsed.locus.end);
                path.name = path.sample + ":" + path.locus;
                path.haplotype = parsed.haplotype;
                path.range_begin = parsed.range_begin;
                path.range_end = parsed.range_end;
            }
            if (parsed.kind != 'W' || retain_w_walk_text)
                path.metadata.assign(parsed.metadata.begin, parsed.metadata.end);
            path.step_begin = step_begin;
            path.step_end = checked_add(step_begin, parsed.steps, "too many GFA path steps");
            path.eligible = parsed.eligible;
            return path;
        }

        void append_wide_path(Graph &graph, const NameResolver &resolver, const char *line,
                              const char *end, std::uint64_t ordinal)
        {
            if (end - line < 3 || line[1] != '\t' || (line[0] != 'P' && line[0] != 'W'))
                return;
            const std::uint64_t step_begin = graph.haplotype_steps.size();
            const ParsedWidePath parsed = parse_wide_path(
                line, end, [&](Token name, std::uint8_t reverse)
                { graph.haplotype_steps.push_back(resolver.resolve(name), reverse); });
            HaplotypePath path = materialize_wide_path(parsed, ordinal, step_begin);
            if (path.step_end != graph.haplotype_steps.size())
            {
                throw std::runtime_error("inconsistent GFA path step scan");
            }
            graph.haplotype_paths.push_back(std::move(path));
        }

        Graph read_gzip_from_scan(const std::string &path, std::uint32_t threads,
                                  const ChunkCounts &counts, bool retain_source_metadata)
        {
            Graph graph;
            graph.nodes = counts.nodes;
            graph.legacy_node_order_identity =
                gzip_name_mode(counts) != NodeNameMode::stored && !counts.segment_after_link;
            if (retain_source_metadata)
            {
                graph.node_bp_lengths.resize(as_size(counts.nodes, "too many GFA segments"), 0);
                graph.node_bp_length_known.resize(as_size(counts.nodes, "too many GFA segments"),
                                                  0);
            }
            const NodeNameMode name_mode = gzip_name_mode(counts);
            if (name_mode == NodeNameMode::stored)
            {
                graph.node_name_offsets.resize(
                    as_size(checked_add(counts.nodes, 1, "too many GFA segments"),
                            "too many GFA segments"));
                graph.node_name_bytes.resize(as_size(counts.name_bytes, "GFA names are too large"));
                std::uint64_t node = 0;
                std::uint64_t name_offset = 0;
                for_each_gzip_line(
                    path, threads,
                    [&](const char *line, const char *end)
                    {
                        if (end - line < 2 || line[0] != 'S' || line[1] != '\t')
                            return;
                        const Token name = segment_name(line, end);
                        graph.node_name_offsets[as_size(node, "too many GFA segments")] =
                            name_offset;
                        std::memcpy(graph.node_name_bytes.data() +
                                        as_size(name_offset, "GFA names are too large"),
                                    name.begin, name.size());
                        ++node;
                        name_offset =
                            checked_add(name_offset, static_cast<std::uint64_t>(name.size()),
                                        "GFA names are too large");
                    });
                if (node != counts.nodes || name_offset != counts.name_bytes)
                {
                    throw std::runtime_error("inconsistent compressed GFA segment scan");
                }
                graph.node_name_offsets.back() = name_offset;
            }
            else
            {
                graph.node_name_mode = name_mode;
            }
            if (retain_source_metadata)
            {
                std::uint64_t length_node = 0;
                for_each_gzip_line(path, threads,
                                   [&](const char *line, const char *end)
                                   {
                                       if (end - line < 2 || line[0] != 'S' || line[1] != '\t')
                                           return;
                                       const auto [length, known] = segment_length(line, end);
                                       const std::size_t index =
                                           as_size(length_node++, "too many GFA segments");
                                       graph.node_bp_lengths[index] = length;
                                       graph.node_bp_length_known[index] = known ? 1u : 0u;
                                   });
                if (length_node != counts.nodes)
                {
                    throw std::runtime_error("inconsistent compressed GFA length scan");
                }
            }
            graph.edges.resize(as_size(counts.edges, "too many GFA links"),
                               counts.nodes == 0 ? 0 : counts.nodes - 1);

            const NameResolver resolver(graph, name_mode, counts.first_numeric_name, threads);
            if (resolver.has_dense_numeric_names())
            {
                graph.set_dense_numeric_names(resolver.numeric_name_base());
            }
            std::uint64_t edge = 0;
            for_each_gzip_line(path, threads,
                               [&](const char *line, const char *end)
                               {
                                   if (end - line < 2 || line[0] != 'L' || line[1] != '\t')
                                       return;
                                   const LinkFields fields = link_fields(line, end);
                                   const std::size_t index = as_size(edge, "too many GFA links");
                                   graph.edges.source[index] = resolver.resolve(fields.source);
                                   graph.edges.target[index] = resolver.resolve(fields.target);
                                   graph.edges.orientation[index] = static_cast<std::uint8_t>(
                                       (fields.source_orientation.begin[0] == '-' ? 1 : 0) |
                                       (fields.target_orientation.begin[0] == '-' ? 2 : 0));
                                   ++edge;
                               });
            if (edge != counts.edges)
            {
                throw std::runtime_error("inconsistent compressed GFA link scan");
            }
            if (retain_source_metadata)
            {
                std::uint64_t path_ordinal = 0;
                for_each_gzip_line(path, threads,
                                   [&](const char *line, const char *end)
                                   {
                                       if (end - line >= 2 && line[1] == '\t' &&
                                           (line[0] == 'P' || line[0] == 'W'))
                                       {
                                           append_wide_path(graph, resolver, line, end,
                                                            path_ordinal++);
                                       }
                                   });
            }
            return graph;
        }

        template <class NodeIndex> class ConcurrentDisjointSet
        {
          public:
            ConcurrentDisjointSet(std::uint64_t count, std::uint32_t threads)
                : count_(count),
                  parent_(new std::atomic<NodeIndex>[as_size(count, "too many GFA segments")])
            {
                parallel_ranges(as_size(count_, "too many GFA segments"), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t node = begin; node < end; ++node)
                                    {
                                        parent_[node].store(static_cast<NodeIndex>(node),
                                                            std::memory_order_relaxed);
                                    }
                                });
            }

            void unite(NodeIndex left, NodeIndex right)
            {
                while (true)
                {
                    left = find(left);
                    right = find(right);
                    if (left == right)
                        return;

                    const NodeIndex low = std::min(left, right);
                    const NodeIndex high = std::max(left, right);
                    NodeIndex expected = high;
                    if (parent_[as_size(high, "invalid GFA segment id")].compare_exchange_weak(
                            expected, low, std::memory_order_relaxed, std::memory_order_relaxed))
                    {
                        return;
                    }
                }
            }

            void compress(std::uint32_t threads)
            {
                parallel_ranges(as_size(count_, "too many GFA segments"), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t node = begin; node < end; ++node)
                                    {
                                        parent_[node].store(find(static_cast<NodeIndex>(node)),
                                                            std::memory_order_relaxed);
                                    }
                                });
            }

            NodeIndex root(std::uint64_t node) const
            {
                return parent_[as_size(node, "invalid GFA segment id")].load(
                    std::memory_order_relaxed);
            }

            void clear()
            {
                parent_.reset();
                count_ = 0;
            }

          private:
            NodeIndex find(NodeIndex node)
            {
                while (true)
                {
                    const std::size_t current = as_size(node, "invalid GFA segment id");
                    const NodeIndex parent = parent_[current].load(std::memory_order_relaxed);
                    if (parent == node)
                        return node;

                    const NodeIndex grandparent =
                        parent_[as_size(parent, "invalid GFA segment id")].load(
                            std::memory_order_relaxed);
                    if (parent != grandparent)
                    {
                        NodeIndex expected = parent;
                        parent_[current].compare_exchange_weak(expected, grandparent,
                                                               std::memory_order_relaxed,
                                                               std::memory_order_relaxed);
                    }
                    node = parent;
                }
            }

            std::uint64_t count_;
            std::unique_ptr<std::atomic<NodeIndex>[]> parent_;
        };

        class AtomicCounters
        {
          public:
            AtomicCounters(std::size_t count, std::uint32_t threads)
                : count_(count), values_(new std::atomic<std::uint64_t>[count])
            {
                parallel_ranges(count_, threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t index = begin; index < end; ++index)
                                    {
                                        values_[index].store(0, std::memory_order_relaxed);
                                    }
                                });
            }

            std::uint64_t add(std::size_t index, std::uint64_t value)
            {
                return values_[index].fetch_add(value, std::memory_order_relaxed);
            }

            std::uint64_t load(std::size_t index) const
            {
                return values_[index].load(std::memory_order_relaxed);
            }

            void store(std::size_t index, std::uint64_t value)
            {
                values_[index].store(value, std::memory_order_relaxed);
            }

          private:
            std::size_t count_;
            std::unique_ptr<std::atomic<std::uint64_t>[]> values_;
        };

        template <class Value>
        std::uint64_t parallel_exclusive_prefix(std::vector<Value> &values, std::uint32_t threads)
        {
            // u32 is enough below 2^32 nodes, because every stored prefix sum is smaller than the total
            constexpr std::size_t block_size = 1u << 20;
            if (values.empty())
                return 0;

            const std::size_t blocks = 1 + (values.size() - 1) / block_size;
            std::vector<std::uint64_t> block_bases(blocks);
            parallel_ranges(blocks, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t block = begin; block < end; ++block)
                                {
                                    const std::size_t first = block * block_size;
                                    const std::size_t last = values.size() - first < block_size
                                                                 ? values.size()
                                                                 : first + block_size;
                                    std::uint64_t total = 0;
                                    for (std::size_t index = first; index < last; ++index)
                                    {
                                        const std::uint64_t value = values[index];
                                        values[index] = static_cast<Value>(total);
                                        total =
                                            checked_add(total, value, "GFA prefix sum overflow");
                                    }
                                    block_bases[block] = total;
                                }
                            });

            std::uint64_t total = 0;
            for (std::uint64_t &base : block_bases)
            {
                const std::uint64_t block_total = base;
                base = total;
                total = checked_add(total, block_total, "GFA prefix sum overflow");
            }

            parallel_ranges(blocks, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t block = begin; block < end; ++block)
                                {
                                    const std::uint64_t base = block_bases[block];
                                    if (base == 0)
                                        continue;
                                    const std::size_t first = block * block_size;
                                    const std::size_t last = values.size() - first < block_size
                                                                 ? values.size()
                                                                 : first + block_size;
                                    for (std::size_t index = first; index < last; ++index)
                                    {
                                        values[index] = static_cast<Value>(checked_add(
                                            values[index], base, "GFA prefix sum overflow"));
                                    }
                                }
                            });
            return total;
        }

        class ChunkHistogram
        {
          public:
            static constexpr std::size_t max_items = 1u << 14;

            struct Bucket
            {
                std::uint64_t component = 0;
                std::uint64_t count = 0;
                std::uint64_t next = 0;
            };

            ChunkHistogram()
                : slots_(max_items * 2), buckets_(max_items), bucket_for_item_(max_items)
            {
            }

            void reset()
            {
                ++generation_;
                if (generation_ == 0)
                {
                    for (auto &slot : slots_)
                        slot.generation = 0;
                    generation_ = 1;
                }
                bucket_count_ = 0;
            }

            std::size_t add(std::uint64_t component)
            {
                std::size_t slot_index = hash_slot(component, slots_.size() - 1);
                while (true)
                {
                    Slot &slot = slots_[slot_index];
                    if (slot.generation != generation_)
                    {
                        const std::size_t bucket = bucket_count_++;
                        slot = {component, static_cast<std::uint32_t>(bucket), generation_};
                        buckets_[bucket] = {component, 1, 0};
                        return bucket;
                    }
                    if (slot.component == component)
                    {
                        ++buckets_[slot.bucket].count;
                        return slot.bucket;
                    }
                    slot_index = (slot_index + 1) & (slots_.size() - 1);
                }
            }

            std::size_t size() const noexcept { return bucket_count_; }
            Bucket &bucket(std::size_t index) noexcept { return buckets_[index]; }
            std::uint32_t &bucket_for_item(std::size_t index) noexcept
            {
                return bucket_for_item_[index];
            }

          private:
            struct Slot
            {
                std::uint64_t component = 0;
                std::uint32_t bucket = 0;
                std::uint32_t generation = 0;
            };

            std::vector<Slot> slots_;
            std::vector<Bucket> buckets_;
            std::vector<std::uint32_t> bucket_for_item_;
            std::uint32_t generation_ = 0;
            std::size_t bucket_count_ = 0;
        };

        template <class ComponentAt>
        void count_by_component(std::size_t item_count, std::uint32_t threads,
                                AtomicCounters &counts, ComponentAt &&component_at)
        {
            parallel_ranges(
                item_count, threads,
                [&](std::size_t begin, std::size_t end)
                {
                    ChunkHistogram histogram;
                    for (std::size_t chunk = begin; chunk < end;)
                    {
                        const std::size_t last = end - chunk < ChunkHistogram::max_items
                                                     ? end
                                                     : chunk + ChunkHistogram::max_items;
                        histogram.reset();
                        for (std::size_t item = chunk; item < last; ++item)
                        {
                            histogram.add(component_at(item));
                        }
                        for (std::size_t bucket = 0; bucket < histogram.size(); ++bucket)
                        {
                            const auto &entry = histogram.bucket(bucket);
                            counts.add(as_size(entry.component, "too many GFA components"),
                                       entry.count);
                        }
                        chunk = last;
                    }
                });
        }

        template <class ComponentAt, class Writer>
        void scatter_by_component(std::size_t item_count, std::uint32_t threads,
                                  AtomicCounters &cursors, ComponentAt &&component_at,
                                  Writer &&writer)
        {
            parallel_ranges(
                item_count, threads,
                [&](std::size_t begin, std::size_t end)
                {
                    ChunkHistogram histogram;
                    for (std::size_t chunk = begin; chunk < end;)
                    {
                        const std::size_t last = end - chunk < ChunkHistogram::max_items
                                                     ? end
                                                     : chunk + ChunkHistogram::max_items;
                        histogram.reset();
                        for (std::size_t item = chunk; item < last; ++item)
                        {
                            histogram.bucket_for_item(item - chunk) =
                                static_cast<std::uint32_t>(histogram.add(component_at(item)));
                        }
                        for (std::size_t bucket = 0; bucket < histogram.size(); ++bucket)
                        {
                            auto &entry = histogram.bucket(bucket);
                            entry.next = cursors.add(
                                as_size(entry.component, "too many GFA components"), entry.count);
                        }
                        for (std::size_t item = chunk; item < last; ++item)
                        {
                            auto &entry = histogram.bucket(histogram.bucket_for_item(item - chunk));
                            writer(item, entry.component, entry.next++);
                        }
                        chunk = last;
                    }
                });
        }

        void validate_edge_columns(const Graph &graph)
        {
            if (graph.edges.source.size() != graph.edges.target.size() ||
                graph.edges.source.size() != graph.edges.orientation.size())
            {
                throw std::invalid_argument("GFA edge columns have different lengths");
            }
        }

    }

    std::uint64_t EdgeColumns::size() const noexcept
    {
        return static_cast<std::uint64_t>(source.size());
    }

    std::uint64_t Graph::node_count() const noexcept
    {
        return nodes;
    }

    std::uint64_t Graph::edge_count() const noexcept
    {
        return edges.size();
    }

    bool Graph::has_stored_node_names() const noexcept
    {
        return node_name_mode == NodeNameMode::stored;
    }

    bool Graph::has_dense_numeric_names() const noexcept
    {
        return has_numeric_node_names() && named_node_count() == nodes;
    }

    bool Graph::has_numeric_node_names() const noexcept
    {
        return node_name_mode != NodeNameMode::stored;
    }

    bool Graph::node_has_numeric_name(std::uint64_t node) const noexcept
    {
        return has_numeric_node_names() && node < named_node_count();
    }

    std::uint64_t Graph::named_node_count() const noexcept
    {
        return std::min(nodes, trash_node_begin);
    }

    std::uint64_t Graph::numeric_name_base() const
    {
        if (node_name_mode == NodeNameMode::dense_zero_based)
            return 0;
        if (node_name_mode == NodeNameMode::dense_one_based)
            return 1;
        if (node_name_mode == NodeNameMode::dense_numeric)
            return dense_name_base;
        throw std::logic_error("GFA names are not dense numeric ids");
    }

    std::uint64_t Graph::numeric_node_name(std::uint64_t node) const
    {
        if (!node_has_numeric_name(node))
        {
            throw std::logic_error("GFA node does not have a numeric name");
        }
        const std::uint64_t base = numeric_name_base();
        if (node > std::numeric_limits<std::uint64_t>::max() - base)
        {
            throw std::overflow_error("GFA numeric name overflow");
        }
        return base + node;
    }

    std::string_view Graph::node_name(std::uint64_t node) const
    {
        const std::size_t index = as_size(node, "invalid GFA segment id");
        if (node >= nodes)
            throw std::out_of_range("invalid GFA segment id");
        if (node >= named_node_count())
            return "_trash";
        if (!has_stored_node_names())
        {
            throw std::logic_error("GFA names are not stored");
        }
        if (index >= as_size(named_node_count(), "invalid GFA segment id") ||
            node_name_offsets.size() !=
                as_size(checked_add(named_node_count(), 1, "invalid GFA segment id"),
                        "invalid GFA segment id"))
        {
            throw std::out_of_range("invalid GFA segment id");
        }
        const std::size_t begin = as_size(node_name_offsets[index], "invalid GFA name offset");
        const std::size_t end = as_size(node_name_offsets[index + 1], "invalid GFA name offset");
        if (end < begin || end > node_name_bytes.size())
        {
            throw std::runtime_error("invalid GFA name storage");
        }
        return {node_name_bytes.data() + begin, end - begin};
    }

    std::string Graph::node_name_string(std::uint64_t node) const
    {
        if (node_has_numeric_name(node))
            return std::to_string(numeric_node_name(node));
        return std::string(node_name(node));
    }

    std::string Graph::oriented_node_name_string(std::uint64_t node) const
    {
        if (!node_has_numeric_name(node))
            return node_name_string(node);
        const std::uint64_t encoded = numeric_node_name(node);
        std::string name = std::to_string(encoded >> 1u);
        name.push_back((encoded & 1u) == 0 ? '+' : '-');
        return name;
    }

    void Graph::set_dense_numeric_names(std::uint64_t base)
    {
        if (base == 0)
        {
            node_name_mode = NodeNameMode::dense_zero_based;
        }
        else if (base == 1)
        {
            node_name_mode = NodeNameMode::dense_one_based;
        }
        else
        {
            node_name_mode = NodeNameMode::dense_numeric;
        }
        dense_name_base = base;
        trash_node_begin = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t>().swap(node_name_offsets);
        std::vector<char>().swap(node_name_bytes);
    }

    class LegacyOrderCollector
    {
      public:
        explicit LegacyOrderCollector(std::uint64_t node_count)
            : seen_(as_size(node_count, "too many GFA segments"), 0)
        {
            legacy_to_wide_.reserve(as_size(node_count, "too many GFA segments"));
        }

        void assign(std::uint64_t wide)
        {
            const std::size_t index = as_size(wide, "invalid GFA segment id");
            if (index >= seen_.size())
            {
                throw std::runtime_error("GFA link refers to an invalid segment id");
            }
            if (seen_[index] != 0)
                return;

            const std::uint64_t legacy = static_cast<std::uint64_t>(legacy_to_wide_.size());
            seen_[index] = 1;
            legacy_to_wide_.push_back(wide);
            identity_ = identity_ && legacy == wide;
        }

        bool identity() const noexcept { return identity_; }

        std::vector<std::uint64_t> finish(std::uint64_t node_count)
        {
            if (legacy_to_wide_.size() != as_size(node_count, "too many GFA segments"))
            {
                throw std::runtime_error(
                    "GFA legacy first-occurrence scan missed segment declarations");
            }
            return std::move(legacy_to_wide_);
        }

      private:
        std::vector<std::uint8_t> seen_;
        std::vector<std::uint64_t> legacy_to_wide_;
        bool identity_ = true;
    };

    Graph parse_buffer_impl(const char *data, std::size_t size, std::uint32_t threads,
                            bool release_mapped_pages, BufferScan *previous_scan = nullptr,
                            bool retain_source_metadata = false,
                            std::vector<std::uint64_t> *legacy_order_out = nullptr,
                            ReadProgress progress = {}, bool retain_w_walk_text = true,
                            private_detail::PresenceOnlyReceiver *presence_receiver = nullptr,
                            bool *presence_streamed_out = nullptr,
                            bool defer_presence_names = false,
                            private_detail::PresenceStepBatchWriter presence_batch_writer = nullptr)
    {
        require_positive_threads(threads);
        if (legacy_order_out != nullptr && threads != 1)
        {
            throw std::invalid_argument(
                "collecting GFA legacy node order requires exactly one thread");
        }
        if (size != 0 && data == nullptr)
        {
            throw std::invalid_argument("cannot parse a null GFA buffer");
        }
        if (size == 0)
        {
            if (legacy_order_out != nullptr)
                legacy_order_out->clear();
            return {};
        }

        BufferScan scan;
        if (previous_scan == nullptr)
        {
            scan = scan_buffer(data, size, threads, release_mapped_pages, progress);
            previous_scan = &scan;
        }
        const auto &ranges = previous_scan->ranges;
        const auto &counts = previous_scan->counts;

        std::vector<std::uint64_t> node_starts(ranges.size());
        std::vector<std::uint64_t> edge_starts(ranges.size());
        std::vector<std::uint64_t> name_starts(ranges.size());
        std::uint64_t node_count = 0;
        std::uint64_t edge_count = 0;
        std::uint64_t name_bytes = 0;
        for (std::size_t range = 0; range < ranges.size(); ++range)
        {
            node_starts[range] = node_count;
            edge_starts[range] = edge_count;
            name_starts[range] = name_bytes;
            node_count = checked_add(node_count, counts[range].nodes, "too many GFA segments");
            edge_count = checked_add(edge_count, counts[range].edges, "too many GFA links");
            name_bytes =
                checked_add(name_bytes, counts[range].name_bytes, "GFA names are too large");
        }

        std::unique_ptr<LegacyOrderCollector> legacy_order;
        if (legacy_order_out != nullptr)
        {
            legacy_order = std::make_unique<LegacyOrderCollector>(node_count);
        }

        bool dense_numeric = node_count != 0;
        std::uint64_t dense_name_base = 0;
        bool have_dense_name_base = false;
        for (std::size_t range = 0; range < ranges.size(); ++range)
        {
            if (counts[range].nodes == 0)
                continue;
            const auto &count = counts[range];
            if (!count.all_names_numeric || !count.numeric_names_are_consecutive ||
                count.numeric_names != count.nodes)
            {
                dense_numeric = false;
                break;
            }
            const std::uint64_t node_begin = node_starts[range];
            if (!have_dense_name_base)
            {
                if (count.first_numeric_name < node_begin)
                {
                    dense_numeric = false;
                    break;
                }
                dense_name_base = count.first_numeric_name - node_begin;
                have_dense_name_base = true;
            }
            else if (dense_name_base > std::numeric_limits<std::uint64_t>::max() - node_begin ||
                     count.first_numeric_name != dense_name_base + node_begin)
            {
                dense_numeric = false;
                break;
            }
        }

        Graph graph;
        graph.nodes = node_count;
        graph.legacy_node_order_identity = dense_numeric && segments_precede_links(counts);
        if (retain_source_metadata)
        {
            graph.node_bp_lengths.resize(as_size(node_count, "too many GFA segments"), 0);
            graph.node_bp_length_known.resize(as_size(node_count, "too many GFA segments"), 0);
        }
        const NodeNameMode detected_name_mode =
            !dense_numeric         ? NodeNameMode::stored
            : dense_name_base == 0 ? NodeNameMode::dense_zero_based
            : dense_name_base == 1 ? NodeNameMode::dense_one_based
                                   : NodeNameMode::dense_numeric;
        if (detected_name_mode == NodeNameMode::stored)
        {
            graph.node_name_offsets.resize(as_size(
                checked_add(node_count, 1, "too many GFA segments"), "too many GFA segments"));
            graph.node_name_bytes.resize(as_size(name_bytes, "GFA names are too large"));
        }
        else
        {
            graph.node_name_mode = detected_name_mode;
        }
        graph.edges.resize(as_size(edge_count, "too many GFA links"),
                           node_count == 0 ? 0 : node_count - 1);

        if (detected_name_mode == NodeNameMode::stored)
        {
            if (progress.begin)
                progress.begin(progress.context, "gfa_segment_names", size);
            parallel_ranges(
                ranges.size(), threads,
                [&](std::size_t begin, std::size_t end)
                {
                    for (std::size_t range = begin; range < end; ++range)
                    {
                        std::uint64_t node = node_starts[range];
                        std::uint64_t name_offset = name_starts[range];
                        for_each_line(
                            data, ranges[range],
                            [&](const char *line, const char *line_end)
                            {
                                if (line_end - line >= 2 && line[0] == 'S' && line[1] == '\t')
                                {
                                    const Token name = segment_name(line, line_end);
                                    graph
                                        .node_name_offsets[as_size(node, "too many GFA segments")] =
                                        name_offset;
                                    std::memcpy(graph.node_name_bytes.data() +
                                                    as_size(name_offset, "GFA names are too large"),
                                                name.begin, name.size());
                                    ++node;
                                    name_offset = checked_add(
                                        name_offset, static_cast<std::uint64_t>(name.size()),
                                        "GFA names are too large");
                                }
                            });
                        if (node != node_starts[range] + counts[range].nodes ||
                            name_offset != name_starts[range] + counts[range].name_bytes)
                        {
                            throw std::runtime_error("inconsistent GFA segment scan");
                        }
                        if (release_mapped_pages)
                            discard_mapped_range(data, ranges[range]);
                        if (progress.advance)
                            progress.advance(progress.context,
                                             ranges[range].end - ranges[range].begin);
                    }
                });
            if (progress.pause)
                progress.pause(progress.context);
            graph.node_name_offsets.back() = name_bytes;
        }

        const NameResolver resolver(graph, detected_name_mode, dense_name_base, threads);
        if (resolver.has_dense_numeric_names())
        {
            graph.set_dense_numeric_names(resolver.numeric_name_base());
        }
        std::vector<PathChunkCounts> path_counts;
        std::vector<RangeFailure> path_scan_failures;
        // Only the single thread query that records which haplotypes visit each node asks for this.
        // GFA walk lines are not kept as text
        const bool collect_presence_layout =
            presence_receiver && threads == 1 && graph.named_node_count() == graph.node_count();
        const bool defer_names =
            defer_presence_names && retain_source_metadata && collect_presence_layout &&
            private_detail::can_defer_presence_names(graph.node_count(), threads);
        bool presence_layout_complete = collect_presence_layout;
        std::vector<std::vector<HaplotypePath>> presence_chunk_paths;
        if (collect_presence_layout)
            presence_chunk_paths.resize(ranges.size());
        if (retain_source_metadata)
        {
            path_counts.resize(ranges.size());
            path_scan_failures.resize(ranges.size());
        }
        if (progress.begin)
            progress.begin(progress.context, "gfa_links_and_path_counts", size);
        parallel_ranges(
            ranges.size(), threads,
            [&](std::size_t begin, std::size_t end)
            {
                for (std::size_t range = begin; range < end; ++range)
                {
                    std::uint64_t edge = edge_starts[range];
                    std::uint64_t node = node_starts[range];
                    for_each_line(
                        data, ranges[range],
                        [&](const char *line, const char *line_end)
                        {
                            if (line_end - line >= 2 && line[0] == 'S' && line[1] == '\t')
                            {
                                if (legacy_order)
                                    legacy_order->assign(node);
                                if (retain_source_metadata)
                                {
                                    const auto [length, known] = segment_length(line, line_end);
                                    const std::size_t index =
                                        as_size(node, "too many GFA segments");
                                    graph.node_bp_lengths[index] = length;
                                    graph.node_bp_length_known[index] = known ? 1u : 0u;
                                }
                                if (retain_source_metadata || legacy_order)
                                    ++node;
                            }
                            else if (line_end - line >= 2 && line[0] == 'L' && line[1] == '\t')
                            {
                                const LinkFields fields = link_fields(line, line_end);
                                const std::size_t index = as_size(edge, "too many GFA links");
                                const std::uint64_t source = resolver.resolve(fields.source);
                                const std::uint64_t target = resolver.resolve(fields.target);
                                if (legacy_order)
                                {
                                    legacy_order->assign(source);
                                    legacy_order->assign(target);
                                }
                                graph.edges.source[index] = source;
                                graph.edges.target[index] = target;
                                graph.edges.orientation[index] = static_cast<std::uint8_t>(
                                    (fields.source_orientation.begin[0] == '-' ? 1 : 0) |
                                    (fields.target_orientation.begin[0] == '-' ? 2 : 0));
                                ++edge;
                            }
                            else if (retain_source_metadata && line_end - line >= 2 &&
                                     line[1] == '\t' && (line[0] == 'P' || line[0] == 'W') &&
                                     !path_scan_failures[range].error)
                            {
                                try
                                {
                                    auto &path_count = path_counts[range];
                                    const ParsedWidePath parsed =
                                        defer_names ? parse_wide_path(line, line_end,
                                                                      [](Token, std::uint8_t) {})
                                                    : parse_wide_path(
                                                          line, line_end,
                                                          [&](Token name, std::uint8_t)
                                                          {
                                                              const std::uint64_t resolved =
                                                                  resolver.resolve(name);
                                                              if (!path_count.has_steps ||
                                                                  resolved > path_count.max_node)
                                                              {
                                                                  path_count.max_node = resolved;
                                                              }
                                                              path_count.has_steps = true;
                                                          });
                                    if (defer_names && parsed.steps != 0)
                                    {
                                        // Only used to pick a column width. It is not a real node limit
                                        path_count.max_node = graph.node_count() - 1;
                                        path_count.has_steps = true;
                                    }
                                    if (collect_presence_layout)
                                    {
                                        presence_chunk_paths[range].push_back(materialize_wide_path(
                                            parsed, path_count.paths, path_count.steps, false));
                                    }
                                    path_count.paths =
                                        checked_add(path_count.paths, 1, "too many GFA paths");
                                    path_count.steps = checked_add(path_count.steps, parsed.steps,
                                                                   "too many GFA path steps");
                                }
                                catch (...)
                                {
                                    path_scan_failures[range].capture(
                                        static_cast<std::size_t>(line - data));
                                }
                            }
                        });
                    if (edge != edge_starts[range] + counts[range].edges)
                    {
                        throw std::runtime_error("inconsistent GFA link scan");
                    }
                    if (retain_source_metadata && node != node_starts[range] + counts[range].nodes)
                    {
                        throw std::runtime_error("inconsistent GFA length scan");
                    }
                    if (!retain_source_metadata && legacy_order &&
                        node != node_starts[range] + counts[range].nodes)
                    {
                        throw std::runtime_error("inconsistent GFA segment scan");
                    }
                    // The counts do not point into the file, so drop its mapped pages to save memory
                    if (release_mapped_pages)
                    {
                        discard_mapped_range(data, ranges[range]);
                    }
                    if (progress.advance)
                        progress.advance(progress.context, ranges[range].end - ranges[range].begin);
                }
            });
        if (progress.pause)
            progress.pause(progress.context);

        if (retain_source_metadata)
        {
            if (defer_names &&
                std::any_of(path_scan_failures.begin(), path_scan_failures.end(),
                            [](const RangeFailure &failure) { return bool(failure.error); }))
            {
                // Only on bad input. Scan again so an unknown name is reported before later path errors
                for (const auto &range : ranges)
                {
                    PathChunkCounts strict_count;
                    for_each_line(data, range,
                                  [&](const char *line, const char *line_end)
                                  {
                                      if (line_end - line < 2 || line[1] != '\t' ||
                                          (line[0] != 'P' && line[0] != 'W'))
                                          return;
                                      const auto parsed = parse_wide_path(
                                          line, line_end, [&](Token name, std::uint8_t)
                                          { (void)resolver.resolve(name); });
                                      strict_count.paths =
                                          checked_add(strict_count.paths, 1, "too many GFA paths");
                                      strict_count.steps =
                                          checked_add(strict_count.steps, parsed.steps,
                                                      "too many GFA path steps");
                                  });
                    if (release_mapped_pages)
                        discard_mapped_range(data, range);
                }
            }
            rethrow_earliest(path_scan_failures);

            std::vector<std::uint64_t> path_starts(ranges.size());
            std::vector<std::uint64_t> step_starts(ranges.size());
            std::uint64_t path_count = 0;
            std::uint64_t step_count = 0;
            std::uint64_t max_path_node = 0;
            bool has_path_step = false;
            for (std::size_t range = 0; range < ranges.size(); ++range)
            {
                path_starts[range] = path_count;
                step_starts[range] = step_count;
                path_count =
                    checked_add(path_count, path_counts[range].paths, "too many GFA paths");
                step_count =
                    checked_add(step_count, path_counts[range].steps, "too many GFA path steps");
                if (path_counts[range].has_steps &&
                    (!has_path_step || path_counts[range].max_node > max_path_node))
                {
                    max_path_node = path_counts[range].max_node;
                }
                has_path_step = has_path_step || path_counts[range].has_steps;
            }

            bool stream_presence = false;
            std::vector<HaplotypePath> presence_layout;
            if (presence_layout_complete)
            {
                presence_layout.reserve(as_size(path_count, "too many GFA paths"));
                for (std::size_t range = 0; range < ranges.size(); ++range)
                {
                    for (auto &path : presence_chunk_paths[range])
                    {
                        path.input_ordinal = checked_add(path.input_ordinal, path_starts[range],
                                                         "path ordinal overflow");
                        path.step_begin =
                            checked_add(path.step_begin, step_starts[range], "path step overflow");
                        path.step_end =
                            checked_add(path.step_end, step_starts[range], "path step overflow");
                        presence_layout.push_back(std::move(path));
                    }
                }
                if (presence_layout.size() != path_count)
                    throw std::runtime_error("inconsistent presence metadata path count");
                stream_presence = presence_receiver->begin(graph, presence_layout, step_count);
            }
            std::vector<std::vector<HaplotypePath>>().swap(presence_chunk_paths);
            if (!stream_presence)
            {
                std::vector<HaplotypePath>().swap(presence_layout);
                graph.haplotype_paths.resize(as_size(path_count, "too many GFA paths"));
                graph.haplotype_steps.nodes.resize(as_size(step_count, "too many GFA path steps"),
                                                   has_path_step ? max_path_node : 0);
                graph.haplotype_steps.reverse.resize(
                    as_size(step_count, "too many GFA path steps"));
            }

            std::vector<RangeFailure> path_fill_failures(ranges.size());
            if (progress.begin)
                progress.begin(progress.context, "gfa_haplotype_steps", size);
            parallel_ranges(
                ranges.size(), threads,
                [&](std::size_t begin, std::size_t end)
                {
                    struct StepBatch
                    {
                        std::array<std::uint64_t, 4096> nodes;
                        std::array<std::uint8_t, 4096> reverse;
                        std::size_t size = 0;
                    };
                    std::unique_ptr<StepBatch> batch;
                    if (stream_presence && presence_batch_writer != nullptr)
                        batch = std::make_unique<StepBatch>();
                    for (std::size_t range = begin; range < end; ++range)
                    {
                        if (batch)
                            batch->size = 0;
                        std::uint64_t path = path_starts[range];
                        std::uint64_t step = step_starts[range];
                        const std::uint64_t path_end =
                            checked_add(path, path_counts[range].paths, "too many GFA paths");
                        const std::uint64_t step_end =
                            checked_add(step, path_counts[range].steps, "too many GFA path steps");
                        for_each_line(
                            data, ranges[range],
                            [&](const char *line, const char *line_end)
                            {
                                if (path_fill_failures[range].error || line_end - line < 2 ||
                                    line[1] != '\t' || (line[0] != 'P' && line[0] != 'W'))
                                {
                                    return;
                                }
                                try
                                {
                                    if (path >= path_end)
                                    {
                                        throw std::runtime_error("inconsistent GFA path scan");
                                    }
                                    const std::uint64_t path_step_begin = step;
                                    const ParsedWidePath parsed = parse_wide_path(
                                        line, line_end,
                                        [&](Token name, std::uint8_t reverse)
                                        {
                                            if (step >= step_end)
                                            {
                                                throw std::runtime_error(
                                                    "inconsistent GFA path step scan");
                                            }
                                            const std::size_t index =
                                                as_size(step, "too many GFA path steps");
                                            // The layout is fixed above, so each worker writes only its own part of the steps
                                            const auto node = resolver.resolve(name);
                                            if (stream_presence)
                                            {
                                                if (batch)
                                                {
                                                    batch->nodes[batch->size] = node;
                                                    batch->reverse[batch->size] = reverse;
                                                    if (++batch->size == batch->nodes.size())
                                                    {
                                                        presence_batch_writer(
                                                            *presence_receiver, path,
                                                            batch->nodes.data(),
                                                            batch->reverse.data(), batch->size);
                                                        batch->size = 0;
                                                    }
                                                }
                                                else
                                                    presence_receiver->step(path, node, reverse);
                                            }
                                            else
                                            {
                                                graph.haplotype_steps.nodes[index] = node;
                                                graph.haplotype_steps.reverse[index] = reverse;
                                            }
                                            step = checked_add(step, 1, "too many GFA path steps");
                                        });
                                    if (batch && batch->size != 0)
                                    {
                                        presence_batch_writer(*presence_receiver, path,
                                                              batch->nodes.data(),
                                                              batch->reverse.data(), batch->size);
                                        batch->size = 0;
                                    }
                                    HaplotypePath materialized = materialize_wide_path(
                                        parsed, path, path_step_begin, retain_w_walk_text);
                                    if (materialized.step_end != step)
                                    {
                                        throw std::runtime_error("inconsistent GFA path step scan");
                                    }
                                    if (stream_presence)
                                    {
                                        const auto &expected =
                                            presence_layout.at(as_size(path, "path ordinal"));
                                        if (materialized.kind != expected.kind ||
                                            materialized.name != expected.name ||
                                            materialized.sample != expected.sample ||
                                            materialized.locus != expected.locus ||
                                            materialized.haplotype != expected.haplotype ||
                                            materialized.eligible != expected.eligible ||
                                            materialized.range_begin != expected.range_begin ||
                                            materialized.range_end != expected.range_end ||
                                            materialized.step_begin != expected.step_begin ||
                                            materialized.step_end != expected.step_end)
                                            throw std::runtime_error(
                                                "GFA presence metadata changed between parser passes");
                                    }
                                    else
                                    {
                                        graph.haplotype_paths[as_size(path, "too many GFA paths")] =
                                            std::move(materialized);
                                    }
                                    path = checked_add(path, 1, "too many GFA paths");
                                }
                                catch (...)
                                {
                                    path_fill_failures[range].capture(
                                        static_cast<std::size_t>(line - data));
                                }
                            });
                        if (!path_fill_failures[range].error &&
                            (path != path_end || step != step_end))
                        {
                            try
                            {
                                throw std::runtime_error("inconsistent GFA path slice scan");
                            }
                            catch (...)
                            {
                                path_fill_failures[range].capture(ranges[range].end);
                            }
                        }
                        if (release_mapped_pages)
                        {
                            discard_mapped_range(data, ranges[range]);
                        }
                        if (progress.advance)
                            progress.advance(progress.context,
                                             ranges[range].end - ranges[range].begin);
                    }
                });
            if (progress.pause)
                progress.pause(progress.context);
            rethrow_earliest(path_fill_failures);
            if (stream_presence)
            {
                presence_receiver->complete(path_count, step_count);
                if (presence_streamed_out)
                    *presence_streamed_out = true;
            }
        }

        if (legacy_order)
        {
            graph.legacy_node_order_identity = node_count != 0 && legacy_order->identity();
            auto exact_order = legacy_order->finish(node_count);
            *legacy_order_out = std::move(exact_order);
        }

        return graph;
    }

    template <class ForEachLine>
    std::vector<std::uint64_t>
    legacy_first_occurrence_order_from_lines(const Graph &graph, std::uint32_t threads,
                                             ForEachLine &&for_each_line_in_order)
    {
        const std::uint64_t node_count = graph.node_count();
        const std::uint64_t invalid = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> wide_to_legacy(as_size(node_count, "too many GFA segments"),
                                                  invalid);
        std::vector<std::uint64_t> legacy_to_wide;
        legacy_to_wide.reserve(as_size(node_count, "too many GFA segments"));

        const std::uint64_t numeric_base =
            graph.has_numeric_node_names() ? graph.numeric_name_base() : 0;
        const NameResolver resolver(graph, graph.node_name_mode, numeric_base, threads);

        const auto assign = [&](Token name)
        {
            const std::uint64_t wide = resolver.resolve(name);
            const std::size_t index = as_size(wide, "invalid GFA segment id");
            if (wide_to_legacy[index] == invalid)
            {
                wide_to_legacy[index] = legacy_to_wide.size();
                legacy_to_wide.push_back(wide);
            }
        };

        for_each_line_in_order(
            [&](const char *line, const char *line_end)
            {
                if (line_end - line < 2 || line[1] != '\t')
                    return;
                if (line[0] == 'S')
                {
                    assign(segment_name(line, line_end));
                }
                else if (line[0] == 'L')
                {
                    const LinkFields fields = link_fields(line, line_end);
                    assign(fields.source);
                    assign(fields.target);
                }
            });

        if (legacy_to_wide.size() != as_size(node_count, "too many GFA segments"))
        {
            throw std::runtime_error(
                "GFA legacy first-occurrence scan missed segment declarations");
        }
        return legacy_to_wide;
    }

    std::vector<std::uint64_t> legacy_first_occurrence_order_mmap(const std::string &path,
                                                                  const Graph &graph,
                                                                  std::uint32_t threads)
    {
        require_positive_threads(threads);
        MappedFile file(path);
        const std::vector<ByteRange> ranges = split_lines(file.data(), file.size());
        return legacy_first_occurrence_order_from_lines(graph, threads,
                                                        [&](auto &&observe)
                                                        {
                                                            for (const ByteRange range : ranges)
                                                            {
                                                                for_each_line(file.data(), range,
                                                                              observe);
                                                            }
                                                        });
    }

    std::vector<std::uint64_t> legacy_first_occurrence_order_gzip(const std::string &path,
                                                                  const Graph &graph,
                                                                  std::uint32_t threads)
    {
        require_positive_threads(threads);
        return legacy_first_occurrence_order_from_lines(
            graph, threads, [&](auto &&observe) { for_each_gzip_line(path, threads, observe); });
    }

    Graph read_mmap(const std::string &path, std::uint32_t threads, bool retain_source_metadata)
    {
        require_positive_threads(threads);
        MappedFile file(path);
        return parse_buffer_impl(file.data(), file.size(), threads, true, nullptr,
                                 retain_source_metadata);
    }

    Graph read_mmap_for_haplotype_presence(const std::string &path, std::uint32_t threads,
                                           ReadProgress progress)
    {
        require_positive_threads(threads);
        if ((progress.begin || progress.advance || progress.pause) &&
            (!progress.begin || !progress.advance || !progress.pause))
            throw std::invalid_argument("incomplete GFA progress callbacks");
        MappedFile file(path);
        return parse_buffer_impl(file.data(), file.size(), threads, true, nullptr, true, nullptr,
                                 progress, false);
    }

    private_detail::GfaPresenceOnly private_detail::read_mmap_presence_only_deferred_names(
        const std::string &path, std::uint32_t threads, PresenceOnlyReceiver &receiver,
        ReadProgress progress)
    {
        return read_mmap_presence_only_deferred_names(path, threads, receiver, progress, nullptr);
    }

    private_detail::GfaPresenceOnly private_detail::read_mmap_presence_only_deferred_names(
        const std::string &path, std::uint32_t threads, PresenceOnlyReceiver &receiver,
        ReadProgress progress, PresenceStepBatchWriter batch_writer)
    {
        require_positive_threads(threads);
        if ((progress.begin || progress.advance || progress.pause) &&
            (!progress.begin || !progress.advance || !progress.pause))
            throw std::invalid_argument("incomplete GFA progress callbacks");
        MappedFile file(path);
        GfaPresenceOnly result;
        result.topology = parse_buffer_impl(
            file.data(), file.size(), threads, true, nullptr, true, nullptr, progress, false,
            threads == 1 ? &receiver : nullptr, &result.streamed, true, batch_writer);
        return result;
    }

    Graph read_mmap_with_progress(const std::string &path, std::uint32_t threads,
                                  bool retain_source_metadata, ReadProgress progress)
    {
        require_positive_threads(threads);
        if (!progress.begin || !progress.advance || !progress.pause)
            throw std::invalid_argument("incomplete GFA progress callbacks");
        MappedFile file(path);
        return parse_buffer_impl(file.data(), file.size(), threads, true, nullptr,
                                 retain_source_metadata, nullptr, progress);
    }

    Graph read_mmap_with_legacy_order(const std::string &path,
                                      std::vector<std::uint64_t> &legacy_to_wide,
                                      std::uint32_t threads, bool retain_source_metadata)
    {
        require_positive_threads(threads);
        if (threads != 1)
        {
            throw std::invalid_argument(
                "collecting GFA legacy node order requires exactly one thread");
        }
        MappedFile file(path);
        return parse_buffer_impl(file.data(), file.size(), threads, true, nullptr,
                                 retain_source_metadata, &legacy_to_wide);
    }

    Graph read_gzip(const std::string &path, std::uint32_t threads, bool retain_source_metadata)
    {
        require_positive_threads(threads);
        const ChunkCounts counts = scan_gzip(path, threads);
        return read_gzip_from_scan(path, threads, counts, retain_source_metadata);
    }

    std::optional<Graph> read_gzip_if_wide(const std::string &path, std::uint32_t threads,
                                           bool direct_u32_only, bool retain_source_metadata)
    {
        require_positive_threads(threads);
        const ChunkCounts counts = scan_gzip(path, threads);
        if (!needs_wide_ids(counts.nodes, counts.edges))
            return std::nullopt;
        if (direct_u32_only)
        {
            throw std::runtime_error(
                "isobubbles, allobubbles and all require a direct u32 GFA input; the wide GFA "
                "backend is disabled for their worst-case linear route");
        }
        return read_gzip_from_scan(path, threads, counts, retain_source_metadata);
    }

    std::optional<Graph> read_mmap_if_wide(const std::string &path, std::uint32_t threads,
                                           bool direct_u32_only, bool retain_source_metadata)
    {
        require_positive_threads(threads);
        constexpr std::uint64_t smallest_wide_gfa = ((std::uint64_t(1) << 31) * 4) - 1;

        struct stat status
        {
        };
        if (stat(path.c_str(), &status) != 0)
        {
            throw std::runtime_error("cannot stat GFA file");
        }
        if (status.st_size < 0)
            throw std::runtime_error("invalid GFA file size");
        if (static_cast<std::uint64_t>(status.st_size) < smallest_wide_gfa)
        {
            return std::nullopt;
        }

        MappedFile file(path);
        BufferScan scan = scan_buffer(file.data(), file.size(), threads, true);
        if (!needs_wide_ids(scan.nodes, scan.edges))
            return std::nullopt;
        if (direct_u32_only)
        {
            throw std::runtime_error(
                "isobubbles, allobubbles and all require a direct u32 GFA input; the wide GFA "
                "backend is disabled for their worst-case linear route");
        }
        return parse_buffer_impl(file.data(), file.size(), threads, true, &scan,
                                 retain_source_metadata);
    }

    namespace
    {

        Partition partition_connected_impl(const Graph &graph, Graph *releasing_graph,
                                           std::uint32_t threads);

        template <class NodeIndex>
        Partition partition_connected_impl_typed(const Graph &graph, Graph *releasing_graph,
                                                 std::uint32_t threads)
        {
            validate_edge_columns(graph);
            const std::uint64_t nodes = graph.node_count();
            if (nodes == 0)
                return {};

            parallel_ranges(
                graph.edges.source.size(), threads,
                [&](std::size_t begin, std::size_t end)
                {
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        if (graph.edges.source[edge] >= nodes || graph.edges.target[edge] >= nodes)
                        {
                            throw std::invalid_argument("GFA link refers to an invalid segment id");
                        }
                    }
                });

            const std::size_t edge_size = graph.edges.source.size();
            if (needs_wide_ids(nodes, graph.edge_count()) && graph.edge_count() <= nodes / 2u &&
                edge_size <= std::numeric_limits<std::size_t>::max() / 2u)
            {
                std::vector<std::uint64_t> touched;
                touched.reserve(edge_size * 2u);
                for (std::size_t edge = 0; edge < edge_size; ++edge)
                {
                    touched.push_back(graph.edges.source[edge]);
                    touched.push_back(graph.edges.target[edge]);
                }
                std::sort(touched.begin(), touched.end());
                touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
                if (static_cast<std::uint64_t>(touched.size()) < nodes)
                {
                    Graph compact;
                    compact.nodes = static_cast<std::uint64_t>(touched.size());
                    compact.edges.resize(edge_size, touched.empty() ? 0 : compact.nodes - 1);
                    parallel_ranges(
                        edge_size, threads,
                        [&](std::size_t begin, std::size_t end)
                        {
                            for (std::size_t edge = begin; edge < end; ++edge)
                            {
                                const auto source = std::lower_bound(touched.begin(), touched.end(),
                                                                     graph.edges.source[edge]);
                                const auto target = std::lower_bound(touched.begin(), touched.end(),
                                                                     graph.edges.target[edge]);
                                if (source == touched.end() || target == touched.end() ||
                                    *source != graph.edges.source[edge] ||
                                    *target != graph.edges.target[edge])
                                {
                                    throw std::runtime_error("inconsistent sparse GFA mapping");
                                }
                                compact.edges.source[edge] =
                                    static_cast<std::uint64_t>(source - touched.begin());
                                compact.edges.target[edge] =
                                    static_cast<std::uint64_t>(target - touched.begin());
                                compact.edges.orientation[edge] = graph.edges.orientation[edge];
                            }
                        });
                    if (releasing_graph != nullptr)
                        releasing_graph->edges.clear();
                    Partition partition = partition_connected_impl(compact, &compact, threads);
                    partition.isolated_components =
                        nodes - static_cast<std::uint64_t>(touched.size());
                    for (auto &component : partition.components)
                    {
                        component.root =
                            touched[as_size(component.root, "invalid sparse GFA root")];
                        component.identity_mapping = false;
                    }
                    if (partition.local_to_global_nodes.empty() && !touched.empty())
                    {
                        partition.local_to_global_nodes = std::move(touched);
                    }
                    else
                    {
                        parallel_ranges(
                            partition.local_to_global_nodes.size(), threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t node = begin; node < end; ++node)
                                {
                                    partition.local_to_global_nodes[node] =
                                        touched[as_size(partition.local_to_global_nodes[node],
                                                        "invalid sparse GFA node")];
                                }
                            });
                    }
                    return partition;
                }
            }

            const std::size_t node_size = as_size(nodes, "too many GFA segments");
            ConcurrentDisjointSet<NodeIndex> sets(nodes, threads);
            parallel_ranges(graph.edges.source.size(), threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t edge = begin; edge < end; ++edge)
                                {
                                    sets.unite(static_cast<NodeIndex>(graph.edges.source[edge]),
                                               static_cast<NodeIndex>(graph.edges.target[edge]));
                                }
                            });
            sets.compress(threads);

            std::vector<NodeIndex> component_by_root(node_size);
            parallel_ranges(node_size, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t node = begin; node < end; ++node)
                                {
                                    component_by_root[node] =
                                        sets.root(static_cast<std::uint64_t>(node)) == node ? 1 : 0;
                                }
                            });
            const std::uint64_t component_count =
                parallel_exclusive_prefix(component_by_root, threads);

            Partition partition;
            partition.components.resize(as_size(component_count, "too many GFA components"));
            parallel_ranges(node_size, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t node = begin; node < end; ++node)
                                {
                                    if (sets.root(static_cast<std::uint64_t>(node)) == node)
                                    {
                                        const std::size_t component = as_size(
                                            component_by_root[node], "too many GFA components");
                                        partition.components[component].root = node;
                                    }
                                }
                            });

            if (component_count == 1)
            {
                auto &component = partition.components.front();
                component.node_begin = 0;
                component.node_count = nodes;
                component.edge_begin = 0;
                component.edge_count = graph.edge_count();
                component.uses_u32_local_ids = !needs_wide_ids(nodes, graph.edge_count());
                component.identity_mapping = true;
                sets.clear();
                std::vector<NodeIndex>().swap(component_by_root);

                const std::size_t edges = graph.edges.source.size();
                if (component.uses_u32_local_ids)
                {
                    partition.local_to_global_nodes.resize(node_size);
                    partition.local_sources.resize(edges);
                    partition.local_targets.resize(edges);
                    partition.local_orientations.resize(edges);
                    parallel_ranges(
                        std::max(node_size, edges), threads,
                        [&](std::size_t begin, std::size_t end)
                        {
                            for (std::size_t node = begin; node < std::min(end, node_size); ++node)
                            {
                                partition.local_to_global_nodes[node] = node;
                            }
                            for (std::size_t edge = begin; edge < std::min(end, edges); ++edge)
                            {
                                partition.local_sources[edge] =
                                    static_cast<std::uint32_t>(graph.edges.source[edge]);
                                partition.local_targets[edge] =
                                    static_cast<std::uint32_t>(graph.edges.target[edge]);
                                partition.local_orientations[edge] = graph.edges.orientation[edge];
                            }
                        });
                }
                else if (releasing_graph != nullptr)
                {
                    partition.wide_edge_indices.source = std::move(releasing_graph->edges.source);
                    partition.wide_edge_indices.target = std::move(releasing_graph->edges.target);
                    partition.wide_edge_indices.orientation =
                        std::move(releasing_graph->edges.orientation);
                }
                else
                {
                    partition.wide_edge_indices.resize(edges, nodes == 0 ? 0 : nodes - 1);
                    parallel_ranges(edges, threads,
                                    [&](std::size_t begin, std::size_t end)
                                    {
                                        for (std::size_t edge = begin; edge < end; ++edge)
                                        {
                                            partition.wide_edge_indices.source[edge] =
                                                graph.edges.source[edge];
                                            partition.wide_edge_indices.target[edge] =
                                                graph.edges.target[edge];
                                            partition.wide_edge_indices.orientation[edge] =
                                                graph.edges.orientation[edge];
                                        }
                                    });
                }
                return partition;
            }

            const auto component_for_node = [&](std::size_t node)
            {
                const std::uint64_t root = sets.root(static_cast<std::uint64_t>(node));
                return component_by_root[as_size(root, "invalid GFA segment id")];
            };

            std::vector<std::uint32_t> local_id_by_global;
            std::vector<std::uint8_t> wide_local_high;
            std::vector<std::uint64_t> wide_local_ids;
            bool local_ids_use_u64 = false;
            {
                AtomicCounters node_counts(partition.components.size(), threads);
                count_by_component(node_size, threads, node_counts, component_for_node);

                std::vector<std::uint64_t> node_offsets(partition.components.size());
                parallel_ranges(partition.components.size(), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t component = begin; component < end;
                                         ++component)
                                    {
                                        const std::uint64_t count = node_counts.load(component);
                                        partition.components[component].node_count = count;
                                        partition.components[component].uses_u32_local_ids =
                                            count <= std::numeric_limits<std::uint32_t>::max();
                                        node_offsets[component] = count;
                                    }
                                });
                const std::uint64_t local_nodes = parallel_exclusive_prefix(node_offsets, threads);
                if (local_nodes != nodes)
                    throw std::runtime_error("inconsistent GFA component sizes");
                partition.local_to_global_nodes.resize(
                    as_size(local_nodes, "too many GFA segments"));
                constexpr std::uint64_t packed_max = (std::uint64_t(1) << 40) - 1;
                local_ids_use_u64 = std::any_of(
                    partition.components.begin(), partition.components.end(),
                    [](const ComponentRange &range) { return range.node_count > packed_max; });
                if (local_ids_use_u64)
                {
                    wide_local_ids.resize(node_size, std::numeric_limits<std::uint64_t>::max());
                }
                else
                {
                    local_id_by_global.resize(node_size, std::numeric_limits<std::uint32_t>::max());
                }
                if (!local_ids_use_u64 &&
                    std::any_of(partition.components.begin(), partition.components.end(),
                                [](const ComponentRange &range)
                                { return !range.uses_u32_local_ids; }))
                {
                    wide_local_high.resize(node_size, 0);
                }

                AtomicCounters node_cursors(partition.components.size(), threads);
                parallel_ranges(
                    partition.components.size(), threads,
                    [&](std::size_t begin, std::size_t end)
                    {
                        for (std::size_t component = begin; component < end; ++component)
                        {
                            partition.components[component].node_begin = node_offsets[component];
                            node_cursors.store(component, node_offsets[component]);
                        }
                    });
                scatter_by_component(
                    node_size, threads, node_cursors, component_for_node,
                    [&](std::size_t node, std::uint64_t component, std::uint64_t position)
                    {
                        const auto &range =
                            partition.components[as_size(component, "too many GFA components")];
                        partition
                            .local_to_global_nodes[as_size(position, "too many GFA segments")] =
                            node;
                        const std::uint64_t local = position - range.node_begin;
                        if (local_ids_use_u64)
                        {
                            wide_local_ids[node] = local;
                        }
                        else
                        {
                            local_id_by_global[node] = static_cast<std::uint32_t>(local);
                        }
                        if (!local_ids_use_u64 && !range.uses_u32_local_ids)
                        {
                            wide_local_high[node] = static_cast<std::uint8_t>(local >> 32u);
                        }
                    });
            }

            const auto local_id = [&](std::size_t node)
            {
                if (local_ids_use_u64)
                    return wide_local_ids[node];
                return static_cast<std::uint64_t>(local_id_by_global[node]) |
                       (wide_local_high.empty()
                            ? 0
                            : static_cast<std::uint64_t>(wide_local_high[node]) << 32u);
            };

            const auto component_for_edge = [&](std::size_t edge) {
                return component_for_node(
                    as_size(graph.edges.source[edge], "invalid GFA segment id"));
            };
            {
                AtomicCounters edge_counts(partition.components.size(), threads);
                count_by_component(graph.edges.source.size(), threads, edge_counts,
                                   component_for_edge);

                std::vector<std::uint64_t> edge_offsets(partition.components.size());
                parallel_ranges(partition.components.size(), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t component = begin; component < end;
                                         ++component)
                                    {
                                        auto &range = partition.components[component];
                                        range.edge_count = edge_counts.load(component);
                                        range.uses_u32_local_ids =
                                            !needs_wide_ids(range.node_count, range.edge_count);
                                        edge_offsets[component] =
                                            range.uses_u32_local_ids ? range.edge_count : 0;
                                    }
                                });
                const std::uint64_t local_edges = parallel_exclusive_prefix(edge_offsets, threads);
                parallel_ranges(partition.components.size(), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t component = begin; component < end;
                                         ++component)
                                    {
                                        if (partition.components[component].uses_u32_local_ids)
                                        {
                                            partition.components[component].edge_begin =
                                                edge_offsets[component];
                                        }
                                        edge_offsets[component] =
                                            partition.components[component].uses_u32_local_ids
                                                ? 0
                                                : partition.components[component].edge_count;
                                    }
                                });
                const std::uint64_t wide_edges = parallel_exclusive_prefix(edge_offsets, threads);
                std::uint64_t max_wide_node = 0;
                parallel_ranges(partition.components.size(), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t component = begin; component < end;
                                         ++component)
                                    {
                                        if (!partition.components[component].uses_u32_local_ids)
                                        {
                                            partition.components[component].edge_begin =
                                                edge_offsets[component];
                                        }
                                    }
                                });
                for (const auto &range : partition.components)
                {
                    if (!range.uses_u32_local_ids && range.node_count != 0)
                    {
                        max_wide_node = std::max(max_wide_node, range.node_count - 1);
                    }
                }

                partition.local_sources.resize(as_size(local_edges, "too many GFA links"));
                partition.local_targets.resize(as_size(local_edges, "too many GFA links"));
                partition.local_orientations.resize(as_size(local_edges, "too many GFA links"));
                partition.wide_edge_indices.resize(as_size(wide_edges, "too many GFA links"),
                                                   max_wide_node);

                AtomicCounters edge_cursors(partition.components.size(), threads);
                parallel_ranges(partition.components.size(), threads,
                                [&](std::size_t begin, std::size_t end)
                                {
                                    for (std::size_t component = begin; component < end;
                                         ++component)
                                    {
                                        edge_cursors.store(
                                            component, partition.components[component].edge_begin);
                                    }
                                });
                scatter_by_component(
                    graph.edges.source.size(), threads, edge_cursors, component_for_edge,
                    [&](std::size_t edge, std::uint64_t component, std::uint64_t position)
                    {
                        const auto &range =
                            partition.components[as_size(component, "too many GFA components")];
                        const std::size_t source_global =
                            as_size(graph.edges.source[edge], "invalid GFA segment id");
                        const std::size_t target_global =
                            as_size(graph.edges.target[edge], "invalid GFA segment id");
                        const std::uint64_t source = local_id(source_global);
                        const std::uint64_t target = local_id(target_global);
                        if (range.uses_u32_local_ids)
                        {
                            if (source >= std::numeric_limits<std::uint32_t>::max() ||
                                target >= std::numeric_limits<std::uint32_t>::max())
                            {
                                throw std::runtime_error("inconsistent local GFA ids");
                            }
                            const std::size_t local_edge = as_size(position, "too many GFA links");
                            partition.local_sources[local_edge] =
                                static_cast<std::uint32_t>(source);
                            partition.local_targets[local_edge] =
                                static_cast<std::uint32_t>(target);
                            partition.local_orientations[local_edge] =
                                graph.edges.orientation[edge];
                        }
                        else
                        {
                            const std::size_t wide_edge = as_size(position, "too many GFA links");
                            if (source == std::numeric_limits<std::uint64_t>::max() ||
                                target == std::numeric_limits<std::uint64_t>::max())
                            {
                                throw std::runtime_error("inconsistent local GFA ids");
                            }
                            partition.wide_edge_indices.source[wide_edge] = source;
                            partition.wide_edge_indices.target[wide_edge] = target;
                            partition.wide_edge_indices.orientation[wide_edge] =
                                graph.edges.orientation[edge];
                        }
                    });
            }

            if (releasing_graph != nullptr)
            {
                releasing_graph->edges.source.clear();
                releasing_graph->edges.target.clear();
                std::vector<std::uint8_t>().swap(releasing_graph->edges.orientation);
            }
            return partition;
        }

        Partition partition_connected_impl(const Graph &graph, Graph *releasing_graph,
                                           std::uint32_t threads)
        {
            // IDs and prefixes are below the node count, so u32 fits a 2^32 node graph
            if (graph.node_count() <= (std::uint64_t{1} << 32))
            {
                return partition_connected_impl_typed<std::uint32_t>(graph, releasing_graph,
                                                                     threads);
            }
            return partition_connected_impl_typed<std::uint64_t>(graph, releasing_graph, threads);
        }

    }

    Partition partition_connected_releasing_edges(Graph &graph, std::uint32_t threads)
    {
        require_positive_threads(threads);
        return partition_connected_impl(graph, &graph, threads);
    }

}
