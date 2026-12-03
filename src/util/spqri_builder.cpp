// Builds a partitioned .spqri index from a graph, one block at a time so memory stays low, and stores the haplotype
// paths when the input has them.

#include <exception>
#include <stdexcept>

#include "util/spqri_builder.hpp"
#include "util/all_topology.hpp"
#include "util/minimality.hpp"
#include "util/run_reports.hpp"

// Builds the .spqri index from a GFA or GBZ graph.
// Each part of the graph gets its blocks and SPQR trees, and big parts use 64 bit ids.
extern "C" void sp_compress_set_reduction_observer(void (*)(std::uint8_t));
namespace
{
    bfcore::spqr_live::Writer *reduction_timeline_writer = nullptr;
    extern "C" void creation_reduction_event(std::uint8_t entering) noexcept
    {
        // exceptions must not cross into Rust
        try
        {
            reduction_timeline_writer->reduction_activity(entering != 0);
        }
        catch (...)
        {
            std::terminate();
        }
    }
    struct CreationReductionTimeline
    {
        bool enabled;
        explicit CreationReductionTimeline(bfcore::spqr_live::Writer *writer)
            : enabled(writer && writer->records_work_intervals())
        {
            if (!enabled)
                return;
            if (reduction_timeline_writer)
                throw std::logic_error("concurrent creation timeline");
            reduction_timeline_writer = writer;
            sp_compress_set_reduction_observer(creation_reduction_event);
        }
        ~CreationReductionTimeline()
        {
            if (!enabled)
                return;
            sp_compress_set_reduction_observer(nullptr);
            reduction_timeline_writer = nullptr;
        }
    };
}

#include "io/gbz_partitioned_source.hpp"
#include "io/gbz_parser.hpp"
#include "util/index_haplotypes.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/spqr_partition_embedded_gbwt.hpp"
#include "util/top_view.hpp"
#include "stats/requests.hpp"

#include "spqr_tree.h"
#include "sp_compress.h"
#include "util/spqr64_index_reader.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/mark_scope.hpp"
#include "util/spqr_index.hpp"
#include "util/spqr64_bubbles.hpp"
#include "util/query_memory_profile.hpp"
#include "util/query64_owned_raw_orchestrator.hpp"

#include "util/safe_files.hpp"
#include <gbwtgraph/gbz.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <streambuf>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>
#include <sys/stat.h>

namespace spqr_index
{
    namespace
    {
        std::atomic<bool> construction_sp_reduction{true};
        std::atomic<bool> wide_retain_all_compact{false};
        // A 3 or 4 node cycle is cheaper as a plain SPQR tree, so skip the S/P reduction
        bool skip_edge64_tiny_cycle_reduction(std::uint64_t nodes, std::uint64_t edges)
        {
            return nodes >= 3u && nodes <= 4u && edges == nodes &&
                   !wide_retain_all_compact.load(std::memory_order_relaxed);
        }
        std::atomic<haplobubble::spqr_topology::MacroSnarlRunner> command_macro_snarl{nullptr};
        std::atomic<bool> command_macro_snarl_requires_core_owner_index{true};
    }
    ScopedSpReductionPolicy::ScopedSpReductionPolicy(bool enabled)
        : previous_(construction_sp_reduction.exchange(enabled))
    {
    }
    ScopedSpReductionPolicy::~ScopedSpReductionPolicy()
    {
        construction_sp_reduction.store(previous_);
    }

    ScopedMacroSnarlRunner::ScopedMacroSnarlRunner(
        haplobubble::spqr_topology::MacroSnarlRunner runner, bool requires_core_owner_index)
        : previous_(command_macro_snarl.exchange(runner)),
          previous_requires_core_owner_index_(
              command_macro_snarl_requires_core_owner_index.exchange(requires_core_owner_index))
    {
    }
    ScopedMacroSnarlRunner::~ScopedMacroSnarlRunner()
    {
        command_macro_snarl.store(previous_);
        command_macro_snarl_requires_core_owner_index.store(previous_requires_core_owner_index_);
    }
    namespace
    {

        namespace spqrv = spqr_partition_index::spqr_view;
        namespace splitv = spqr_partition_index::split_view;
        namespace topov = spqr_partition_index::topology_view;
        namespace embedded = spqr_partition_index::embedded_gbwt;
        namespace happosts = spqr_partition_index::haplotype_postings;
        namespace hapv3 = spqr_partition_index::haplotypes_v3;
        namespace topvw = spqr_partition_index::top_view::writer;
        namespace planes = gbz_presence_profiles;

        std::string output_parent_directory(const std::string &output_path)
        {
            if (output_path.empty())
            {
                throw std::invalid_argument("partitioned SPQRI output path is empty");
            }
            const std::size_t slash = output_path.find_last_of('/');
            if (slash == std::string::npos)
                return ".";
            if (slash == 0)
                return "/";
            return output_path.substr(0, slash);
        }

        class OutputSiblingScratch final
        {
          public:
            explicit OutputSiblingScratch(const std::string &output_path)
            {
                const std::string parent = output_parent_directory(output_path);
                std::string pattern = parent;
                if (pattern != "/")
                    pattern.push_back('/');
                pattern += ".bubblefinder-spqri-XXXXXX";
                std::vector<char> writable(pattern.begin(), pattern.end());
                writable.push_back('\0');
                char *created = ::mkdtemp(writable.data());
                if (created == nullptr)
                {
                    throw std::runtime_error("cannot create private SPQRI scratch beside output: " +
                                             std::string(std::strerror(errno)));
                }
                path_ = created;
            }

            ~OutputSiblingScratch()
            {
                if (!path_.empty())
                    (void)::rmdir(path_.c_str());
            }

            OutputSiblingScratch(const OutputSiblingScratch &) = delete;
            OutputSiblingScratch &operator=(const OutputSiblingScratch &) = delete;

            const std::string &path() const noexcept { return path_; }

          private:
            std::string path_;
        };

        std::vector<hapv3::Record>
        make_gbz_haplotype_records(const gfa_wide::Graph &graph,
                                   const planes::ForwardScanTopologyReceipt &topology)
        {
            const auto &lengths = topology.forward_path_lengths();
            if (graph.haplotype_paths.size() != lengths.size() ||
                topology.physical_records() != lengths.size())
            {
                throw std::runtime_error("GBZ metadata and fused forward-path counts differ");
            }

            std::vector<hapv3::Record> records;
            records.reserve(lengths.size());
            std::uint64_t offset = 0;
            for (std::size_t ordinal = 0; ordinal != lengths.size(); ++ordinal)
            {
                const std::uint64_t length = lengths[ordinal];
                if (length == 0 || offset > std::numeric_limits<std::uint64_t>::max() - length)
                {
                    throw std::runtime_error("invalid fused GBZ forward-path length");
                }
                const auto &source = graph.haplotype_paths[ordinal];
                hapv3::Record record;
                record.record_ordinal = static_cast<std::uint64_t>(ordinal);
                record.name = source.name;
                record.sample = source.sample;
                record.locus = source.locus;
                record.haplotype = source.haplotype;
                record.phase_block = source.phase_block;
                record.sense = source.sense;
                record.range_begin = offset;
                offset += length;
                record.range_end = offset;
                record.eligible = source.eligible;
                records.push_back(std::move(record));
            }
            if (offset != topology.forward_steps())
            {
                throw std::runtime_error("fused GBZ forward-path ranges do not cover all steps");
            }
            return records;
        }

        bool spqri_create_phase_marks_enabled()
        {
            return false;
        }

        bool env_flag_enabled(const char *name)
        {
            const char *value = std::getenv(name);
            return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
        }

        bool spqri_snapshot_only_large_on_enabled()
        {
            static const bool enabled = []()
            { return !env_flag_enabled("BF_SPQRI_DISABLE_SNAPSHOT_ONLY_LARGE_ON"); }();
            return enabled;
        }

        bool spqri_keep_legacy_shard_payload()
        {
            static const bool keep = []()
            { return env_flag_enabled("BF_SPQRI_KEEP_LEGACY_SHARD_PAYLOAD"); }();
            return keep;
        }

        double elapsed_seconds_since(std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }

        class OptionalPhaseMemScope
        {
          public:
            explicit OptionalPhaseMemScope(const char *label)
            {
                if (spqri_create_phase_marks_enabled())
                {
                    scope_ = std::make_unique<mark::Scope>(mark::register_label(label), true);
                }
            }

          private:
            std::unique_ptr<mark::Scope> scope_;
        };

        using SpqrViewStreamBegin = std::function<void(std::uint64_t)>;
        using SpqrViewStreamAppend = std::function<void(spqrv::SpqrTreeBlockData &&)>;
        // gets the topology data before any SPQR block is built
        using TopologyBeforeSpqr = std::function<void(topov::TopologyViewData &)>;
        // called once per block, and do not keep the views after the call returns
        using LiveSpqrBlockObserver =
            std::function<void(std::uint32_t, // worker index, each worker has its own buffer
                               std::uint32_t, // block
                               const spqrv::BorrowedSpqrTree *, // null only for a trivial block
                               const topov::MappedTopologyView &)>;
        // runs once, after the topology view is ready and before SPQR workers start
        using LiveTopologyPreparedObserver = std::function<void(const topov::MappedTopologyView &)>;

        struct TransientDirSpqrStreamContext
        {
            const haplobubble::spqr_topology::SuperbubbleRawProjection *raw_projection = nullptr;
            const DirSpqrSuperbubbleHook *hook = nullptr;
            std::uint64_t shard_index = 0u;
            bool completed = false;
        };

        constexpr bool valid_live_topology_observer_configuration(bool block_observer,
                                                                  bool prepared_observer,
                                                                  bool logical_binding) noexcept
        {
            return prepared_observer == logical_binding && (!block_observer || prepared_observer);
        }
        static_assert(valid_live_topology_observer_configuration(false, false, false));
        static_assert(valid_live_topology_observer_configuration(false, true, true));
        static_assert(valid_live_topology_observer_configuration(true, true, true));
        static_assert(!valid_live_topology_observer_configuration(true, false, false));
        static_assert(!valid_live_topology_observer_configuration(false, true, false));
        static_assert(!valid_live_topology_observer_configuration(false, false, true));
        static_assert(!valid_live_topology_observer_configuration(true, true, false));
        static_assert(!valid_live_topology_observer_configuration(true, false, true));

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
            std::vector<std::uint32_t> input_edges;
            std::vector<std::uint8_t> input_orientations;
            std::vector<GraphEdgeRecord> input_local_endpoints;
            spqrv::SpqrTreeBlockData spqr_view_block;
            spqrv::CompactSpqrTree transient_compact_spqr_tree;
        };

        // only the columns the topology build reads, much smaller than a full BlockDraft
        struct BlockInputDraft
        {
            std::vector<std::uint32_t> nodes;
            std::vector<std::uint32_t> input_edges;
            std::vector<GraphEdgeRecord> input_local_endpoints;
        };

        void release_prepared_block_inputs(BlockDraft &draft)
        {
            // these columns are already used, so free them to lower peak memory
            std::vector<std::uint32_t>().swap(draft.nodes);
            std::vector<std::uint32_t>().swap(draft.input_edges);
            std::vector<std::uint8_t>().swap(draft.input_orientations);
            std::vector<GraphEdgeRecord>().swap(draft.input_local_endpoints);
        }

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

        class RelativeOutputBuffer final : public std::streambuf
        {
          public:
            explicit RelativeOutputBuffer(std::ostream &outer, const char *what)
                : outer_(outer), what_(what)
            {
                const std::streampos position = outer_.tellp();
                if (position == std::streampos(-1) || position < 0)
                {
                    throw std::runtime_error(
                        std::string("cannot determine payload base while writing ") + what_);
                }
                base_ = static_cast<std::uint64_t>(position);
            }

            void finish() { seek_outer(end_); }

          protected:
            std::streamsize xsputn(const char *data, std::streamsize size) override
            {
                if (size <= 0)
                    return 0;
                const std::uint64_t count = static_cast<std::uint64_t>(size);
                if (position_ > std::numeric_limits<std::uint64_t>::max() - count)
                {
                    throw std::overflow_error(
                        std::string("embedded SPQR payload is too large while writing ") + what_);
                }
                seek_outer(position_);
                outer_.write(data, size);
                if (!outer_)
                {
                    throw std::runtime_error(std::string("cannot write embedded SPQR payload ") +
                                             what_);
                }
                position_ += count;
                end_ = std::max(end_, position_);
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

            int sync() override
            {
                outer_.flush();
                return outer_ ? 0 : -1;
            }

            pos_type seekoff(off_type offset, std::ios_base::seekdir direction,
                             std::ios_base::openmode mode) override
            {
                if ((mode & std::ios_base::out) == 0)
                    return pos_type(off_type(-1));
                std::uint64_t base = 0;
                if (direction == std::ios_base::cur)
                {
                    base = position_;
                }
                else if (direction == std::ios_base::end)
                {
                    base = end_;
                }
                else if (direction != std::ios_base::beg)
                {
                    return pos_type(off_type(-1));
                }
                std::uint64_t next = 0;
                if (offset < 0)
                {
                    const std::uint64_t magnitude = static_cast<std::uint64_t>(-(offset + 1)) + 1u;
                    if (magnitude > base)
                        return pos_type(off_type(-1));
                    next = base - magnitude;
                }
                else
                {
                    const std::uint64_t magnitude = static_cast<std::uint64_t>(offset);
                    if (magnitude > std::numeric_limits<std::uint64_t>::max() - base)
                    {
                        return pos_type(off_type(-1));
                    }
                    next = base + magnitude;
                }
                if (next > end_)
                    return pos_type(off_type(-1));
                position_ = next;
                return pos_type(static_cast<off_type>(position_));
            }

            pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
            {
                if ((mode & std::ios_base::out) == 0 || position < 0)
                {
                    return pos_type(off_type(-1));
                }
                const std::uint64_t next = static_cast<std::uint64_t>(position);
                if (next > end_)
                    return pos_type(off_type(-1));
                position_ = next;
                return position;
            }

          private:
            void seek_outer(std::uint64_t logical_position)
            {
                if (logical_position > std::numeric_limits<std::uint64_t>::max() - base_ ||
                    base_ + logical_position >
                        static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
                {
                    throw std::overflow_error(
                        std::string("embedded SPQR payload offset is too large while writing ") +
                        what_);
                }
                outer_.seekp(static_cast<std::streamoff>(base_ + logical_position), std::ios::beg);
                if (!outer_)
                {
                    throw std::runtime_error(std::string("cannot seek embedded SPQR payload ") +
                                             what_);
                }
            }

            std::ostream &outer_;
            const char *what_;
            std::uint64_t base_ = 0;
            std::uint64_t position_ = 0;
            std::uint64_t end_ = 0;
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

        spqrv::SpqrTreeBlockData make_empty_spqr_view_block(std::uint32_t block)
        {
            spqrv::SpqrTreeBlockData data;
            data.block = block;
            data.root = spqrv::invalid_id;
            return data;
        }

        template <class T>
        void assign_raw_column(std::vector<T> &out, const T *data, std::uint32_t count,
                               const char *what)
        {
            out.clear();
            if (count == 0)
                return;
            if (data == nullptr)
                throw std::runtime_error(what);
            out.assign(data, data + count);
        }

        void optimize_generic_spqr_layout(spqrv::SpqrTreeBlockData &data)
        {
            const char *dfs = std::getenv("BF_SPQR_DFS_LAYOUT");
            if (dfs != nullptr && std::strcmp(dfs, "0") != 0)
                spqrv::reorder_spqr_dfs_layout(data);
        }

        void build_skeleton_csr(spqrv::SpqrTreeBlockData &data)
        {
            const char *compact_sp = std::getenv("BF_SPQR_CANONICAL_SP");
            if (compact_sp == nullptr || std::strcmp(compact_sp, "0") != 0)
            {
                spqrv::canonicalize_spqr_s_cycles(data);
                data.implicit_sp_csr = true;
            }
            const std::uint32_t tree_nodes =
                checked_u32(data.node_types.size(), "too many SPQRVIEW tree nodes");
            data.skeleton_csr_ranges.clear();
            data.skeleton_csr_offsets.clear();
            data.skeleton_csr_incidences.clear();
            data.skeleton_csr_ranges.reserve(static_cast<std::size_t>(tree_nodes) + 1u);
            data.skeleton_csr_ranges.push_back(0u);

            for (std::uint32_t tree_node = 0; tree_node < tree_nodes; ++tree_node)
            {
                if (data.implicit_sp_csr && data.node_types.at(tree_node) <= 1u)
                {
                    data.skeleton_csr_ranges.push_back(data.skeleton_csr_ranges.back());
                    continue;
                }
                const std::uint32_t skeleton_node_count = data.skeleton_node_counts[tree_node];
                const std::uint32_t edge_begin = data.skeleton_offsets[tree_node];
                const std::uint32_t edge_end = data.skeleton_offsets[tree_node + 1u];
                if (edge_end < edge_begin || edge_end > data.skeleton_edges.size())
                {
                    throw std::runtime_error("invalid SPQRVIEW skeleton edge range");
                }

                std::vector<std::uint32_t> degree(skeleton_node_count, 0u);
                const auto add_degree = [&](std::uint32_t skeleton_node)
                {
                    if (degree[skeleton_node] == std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::overflow_error("too many SPQRVIEW skeleton CSR incidences");
                    }
                    ++degree[skeleton_node];
                };
                for (std::uint32_t edge = edge_begin; edge < edge_end; ++edge)
                {
                    const auto &skeleton_edge = data.skeleton_edges[edge];
                    if (skeleton_edge.source >= skeleton_node_count ||
                        skeleton_edge.target >= skeleton_node_count)
                    {
                        throw std::runtime_error("invalid SPQRVIEW skeleton endpoint");
                    }
                    add_degree(skeleton_edge.source);
                    add_degree(skeleton_edge.target);
                }

                const std::uint32_t range_begin = checked_u32(
                    data.skeleton_csr_offsets.size(), "too many SPQRVIEW skeleton CSR offsets");
                if (range_begin != data.skeleton_csr_ranges.back())
                {
                    throw std::runtime_error("invalid SPQRVIEW skeleton CSR range state");
                }
                std::uint64_t incidence_cursor = data.skeleton_csr_incidences.size();
                for (std::uint32_t skeleton_node = 0; skeleton_node < skeleton_node_count;
                     ++skeleton_node)
                {
                    data.skeleton_csr_offsets.push_back(
                        checked_u32(incidence_cursor, "too many SPQRVIEW skeleton CSR incidences"));
                    incidence_cursor = checked_add(incidence_cursor, degree[skeleton_node],
                                                   "too many SPQRVIEW skeleton CSR incidences");
                }
                data.skeleton_csr_offsets.push_back(
                    checked_u32(incidence_cursor, "too many SPQRVIEW skeleton CSR incidences"));

                data.skeleton_csr_incidences.resize(
                    checked_size(incidence_cursor, "too many SPQRVIEW skeleton CSR incidences"));
                std::vector<std::uint32_t> write_offsets(skeleton_node_count, 0u);
                for (std::uint32_t skeleton_node = 0; skeleton_node < skeleton_node_count;
                     ++skeleton_node)
                {
                    write_offsets[skeleton_node] =
                        data.skeleton_csr_offsets[static_cast<std::size_t>(range_begin) +
                                                  skeleton_node];
                }

                for (std::uint32_t edge = edge_begin; edge < edge_end; ++edge)
                {
                    const auto &skeleton_edge = data.skeleton_edges[edge];
                    const std::uint32_t local_edge = edge - edge_begin;
                    data.skeleton_csr_incidences[write_offsets[skeleton_edge.source]++] =
                        local_edge;
                    data.skeleton_csr_incidences[write_offsets[skeleton_edge.target]++] =
                        local_edge;
                }
                data.skeleton_csr_ranges.push_back(checked_u32(
                    data.skeleton_csr_offsets.size(), "too many SPQRVIEW skeleton CSR offsets"));
            }
        }

        spqrv::SpqrTreeBlockData make_spqr_view_block_from_tree(std::uint32_t block,
                                                                std::uint32_t input_edge_count,
                                                                const SpqrTree *tree,
                                                                spqrv::SpqrTreeBlockData data = {},
                                                                bool index_s_memberships = true)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/spqrview_generic_tree_copy");
            if (tree == nullptr)
                return make_empty_spqr_view_block(block);

            std::uint32_t tree_nodes = 0;
            std::uint32_t root = spqrv::invalid_id;
            spqr_tree_info(tree, &tree_nodes, &root);
            if (tree_nodes == 0)
                return make_empty_spqr_view_block(block);
            if (tree_nodes == spqrv::invalid_id)
            {
                throw std::overflow_error("SPQRVIEW tree has too many nodes");
            }

            data.skeleton_edges.clear();
            data.block = block;
            data.root = root;
            data.input_edge_count = input_edge_count;

            const std::uint8_t *node_types = spqr_tree_node_types_raw(tree);
            const std::uint32_t *node_parents = spqr_tree_node_parents_raw(tree);
            const std::uint32_t *child_offsets = spqr_tree_children_offsets_raw(tree);
            std::uint32_t children_len = 0;
            const std::uint32_t *children = spqr_tree_children_raw(tree, &children_len);
            const std::uint32_t *skeleton_offsets = spqr_tree_skeleton_offsets_raw(tree);
            std::uint32_t skeleton_edges_len = 0;
            const SkeletonEdge *skeleton_edges =
                spqr_tree_skeleton_edges_raw(tree, &skeleton_edges_len);
            const std::uint32_t *mapping_offsets = nullptr;
            const std::uint32_t *mappings = nullptr;
            std::uint32_t mappings_len = 0;
            spqr_tree_node_mapping_raw(tree, &mapping_offsets, &mappings, &mappings_len);
            const std::uint32_t *skeleton_node_counts = spqr_tree_skeleton_num_nodes_raw(tree);
            std::uint32_t edge_owner_len = 0;
            const std::uint32_t *edge_to_tree_node =
                spqr_tree_edge_mapping_raw(tree, &edge_owner_len);

            assign_raw_column(data.node_types, node_types, tree_nodes,
                              "SPQRVIEW node types are missing");
            assign_raw_column(data.node_parents, node_parents, tree_nodes,
                              "SPQRVIEW node parents are missing");
            assign_raw_column(data.skeleton_node_counts, skeleton_node_counts, tree_nodes,
                              "SPQRVIEW skeleton node counts are missing");
            assign_raw_column(data.child_offsets, child_offsets, tree_nodes + 1u,
                              "SPQRVIEW child offsets are missing");
            assign_raw_column(data.children, children, children_len,
                              "SPQRVIEW children are missing");
            assign_raw_column(data.skeleton_offsets, skeleton_offsets, tree_nodes + 1u,
                              "SPQRVIEW skeleton offsets are missing");
            assign_raw_column(data.mapping_offsets, mapping_offsets, tree_nodes + 1u,
                              "SPQRVIEW mapping offsets are missing");
            assign_raw_column(data.mappings, mappings, mappings_len,
                              "SPQRVIEW mappings are missing");
            if (edge_owner_len != input_edge_count)
            {
                throw std::runtime_error("SPQRVIEW edge owner map has wrong width");
            }
            assign_raw_column(data.edge_to_tree_node, edge_to_tree_node, edge_owner_len,
                              "SPQRVIEW edge owner map is missing");

            data.skeleton_edges.reserve(skeleton_edges_len);
            if (skeleton_edges_len != 0 && skeleton_edges == nullptr)
            {
                throw std::runtime_error("SPQRVIEW skeleton edges are missing");
            }
            for (std::uint32_t edge = 0; edge < skeleton_edges_len; ++edge)
            {
                const SkeletonEdge &raw = skeleton_edges[edge];
                data.skeleton_edges.push_back({raw.src, raw.dst, raw.real_edge, raw.virtual_id,
                                               raw.twin_tree_node, raw.twin_edge_idx});
            }

            build_skeleton_csr(data);
            optimize_generic_spqr_layout(data);
            data.prefer_wide_static_edges = index_s_memberships;
            // Only plain (not directed) queries use these extra walk orders,
            // so directed trees skip them
            spqrv::prepare_spqr_navigation(data, index_s_memberships, index_s_memberships);
            return data;
        }

        [[maybe_unused]] spqrv::SpqrTreeBlockData
        make_spqr_view_block_from_compact_tree(std::uint32_t block, std::uint32_t input_edge_count,
                                               const spqrv::CompactSpqrTree &compact,
                                               spqrv::SpqrTreeBlockData data = {},
                                               bool index_s_memberships = true)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/spqrview_compact_tree_copy");
            if (!compact.valid() || compact.block() != block ||
                compact.input_edge_count() != input_edge_count)
            {
                throw std::runtime_error("compact SPQR tree binding disagrees with SPQRVIEW block");
            }

            const auto columns = compact.traversal_columns();
            const std::uint32_t tree_nodes = columns.node_count;
            if (tree_nodes == 0u || columns.root == spqrv::invalid_id ||
                columns.root >= tree_nodes || columns.parents == nullptr ||
                columns.child_offsets == nullptr || columns.child_offsets_len != tree_nodes + 1u ||
                (columns.children_len != 0u && columns.children == nullptr))
            {
                throw std::runtime_error("compact SPQR traversal columns are incomplete");
            }

            data.block = block;
            data.root = columns.root;
            data.input_edge_count = input_edge_count;
            data.node_types.clear();
            data.node_parents.clear();
            data.skeleton_node_counts.clear();
            data.child_offsets.clear();
            data.children.clear();
            data.skeleton_offsets.clear();
            data.skeleton_edges.clear();
            data.mapping_offsets.clear();
            data.mappings.clear();
            data.skeleton_csr_ranges.clear();
            data.skeleton_csr_offsets.clear();
            data.skeleton_csr_incidences.clear();
            data.edge_to_tree_node.assign(static_cast<std::size_t>(input_edge_count),
                                          spqrv::invalid_id);
            data.transient_parent_edge.assign(tree_nodes, spqrv::invalid_id);
            data.transient_parent_twin_edge.assign(tree_nodes, spqrv::invalid_id);

            data.node_types.resize(tree_nodes);
            for (std::uint32_t node = 0u; node != tree_nodes; ++node)
            {
                data.node_types[node] = compact.node_type(node);
            }
            data.node_parents.assign(columns.parents, columns.parents + tree_nodes);
            data.child_offsets.assign(columns.child_offsets,
                                      columns.child_offsets + static_cast<std::size_t>(tree_nodes) +
                                          1u);
            data.children.assign(columns.children, columns.children + columns.children_len);

            data.skeleton_node_counts.resize(tree_nodes, 0u);
            data.skeleton_offsets.assign(static_cast<std::size_t>(tree_nodes) + 1u, 0u);
            data.mapping_offsets.assign(static_cast<std::size_t>(tree_nodes) + 1u, 0u);

            const std::uint64_t virtual_edge_capacity =
                tree_nodes == 0u ? 0u : 2u * (static_cast<std::uint64_t>(tree_nodes) - 1u);
            if (static_cast<std::uint64_t>(input_edge_count) >
                std::numeric_limits<std::uint64_t>::max() - virtual_edge_capacity)
            {
                throw std::overflow_error("too many compact SPQR skeleton edges");
            }
            const std::uint64_t edge_capacity =
                static_cast<std::uint64_t>(input_edge_count) + virtual_edge_capacity;
            if (edge_capacity <=
                static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                data.skeleton_edges.reserve(static_cast<std::size_t>(edge_capacity));
                data.mappings.reserve(static_cast<std::size_t>(edge_capacity));
            }

            for (std::uint32_t tree_node = 0u; tree_node != tree_nodes; ++tree_node)
            {
                const auto skeleton = compact.skeleton(tree_node);
                if (!skeleton.valid() || skeleton.tree_node() != tree_node ||
                    skeleton.mapping().size() != skeleton.node_count())
                {
                    throw std::runtime_error("compact SPQR skeleton binding is invalid");
                }
                data.skeleton_node_counts[tree_node] = skeleton.node_count();

                for (std::uint32_t local = 0u; local != skeleton.node_count(); ++local)
                {
                    data.mappings.push_back(skeleton.original(local));
                }
                data.mapping_offsets[static_cast<std::size_t>(tree_node) + 1u] =
                    checked_u32(data.mappings.size(), "too many compact SPQR mappings");

                for (std::uint32_t local_edge = 0u; local_edge != skeleton.edge_count();
                     ++local_edge)
                {
                    const auto &raw = skeleton.edge(local_edge);
                    if (raw.source >= skeleton.node_count() || raw.target >= skeleton.node_count())
                    {
                        throw std::runtime_error("compact SPQR skeleton endpoint is invalid");
                    }
                    const bool is_virtual = raw.neighbor_tree_node != spqrv::invalid_id;
                    const bool is_real = raw.real_edge != spqrv::invalid_id;
                    if (is_virtual == is_real)
                    {
                        throw std::runtime_error("compact SPQR skeleton edge kind is invalid");
                    }

                    std::uint32_t virtual_id = spqrv::invalid_id;
                    if (is_virtual)
                    {
                        const std::uint32_t neighbor = raw.neighbor_tree_node;
                        if (neighbor >= tree_nodes || raw.neighbor_edge_index == spqrv::invalid_id)
                        {
                            throw std::runtime_error("compact SPQR virtual twin is invalid");
                        }
                        if (columns.parents[tree_node] == neighbor)
                        {
                            virtual_id = tree_node;
                            if (tree_node == columns.root ||
                                data.transient_parent_edge[tree_node] != spqrv::invalid_id ||
                                data.transient_parent_twin_edge[tree_node] != spqrv::invalid_id)
                            {
                                throw std::runtime_error(
                                    "compact SPQR repeats transient parent virtual edge");
                            }
                            data.transient_parent_edge[tree_node] = local_edge;
                            data.transient_parent_twin_edge[tree_node] = raw.neighbor_edge_index;
                        }
                        else if (columns.parents[neighbor] == tree_node)
                        {
                            virtual_id = neighbor;
                        }
                        else
                        {
                            throw std::runtime_error("compact SPQR virtual edge is not a tree arc");
                        }
                    }
                    else
                    {
                        if (raw.real_edge >= input_edge_count)
                        {
                            throw std::runtime_error(
                                "compact SPQR real edge is outside input range");
                        }
                        std::uint32_t &owner = data.edge_to_tree_node[raw.real_edge];
                        if (owner != spqrv::invalid_id)
                        {
                            throw std::runtime_error("compact SPQR duplicate real-edge owner");
                        }
                        owner = tree_node;
                    }

                    data.skeleton_edges.push_back({raw.source, raw.target, raw.real_edge,
                                                   virtual_id, raw.neighbor_tree_node,
                                                   raw.neighbor_edge_index});
                }
                data.skeleton_offsets[static_cast<std::size_t>(tree_node) + 1u] =
                    checked_u32(data.skeleton_edges.size(), "too many compact SPQR skeleton edges");
            }

            for (std::uint32_t node = 0u; node != tree_nodes; ++node)
            {
                const bool is_root = node == columns.root;
                const bool has_parent_edge =
                    data.transient_parent_edge[node] != spqrv::invalid_id &&
                    data.transient_parent_twin_edge[node] != spqrv::invalid_id;
                if (has_parent_edge == is_root)
                {
                    throw std::runtime_error(
                        "compact SPQR transient parent-edge catalogue is incomplete");
                }
            }

            build_skeleton_csr(data);
            optimize_generic_spqr_layout(data);
            data.prefer_wide_static_edges = index_s_memberships;
            spqrv::prepare_spqr_navigation(data, index_s_memberships, index_s_memberships);
            return data;
        }

        struct LocalSpCompressHandleDeleter
        {
            void operator()(SpCompressHandle *handle) const noexcept
            {
                if (handle != nullptr)
                    sp_compress_free(handle);
            }
        };
        using LocalSpReductionHandle =
            std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter>;

        struct Edge64SourceReduction
        {
            LocalSpReductionHandle handle;
            std::vector<std::uint32_t> sources;
            std::vector<std::uint32_t> targets;
        };

        struct LocalSpReductionInput
        {
            std::vector<SpCompressInputEdge> edges;
            std::vector<std::uint8_t> contractible;
        };

        LocalSpReductionInput
        prepare_local_sp_reduction_input(std::uint32_t node_count,
                                         const std::vector<GraphEdgeRecord> &input_local_endpoints)
        {
            const std::uint32_t edge_count = checked_u32(
                input_local_endpoints.size(), "too many SPQRVIEW compression input edges");
            LocalSpReductionInput input;
            std::vector<std::uint8_t> degree(node_count, 0u);
            input.edges.reserve(edge_count);
            for (std::uint32_t edge = 0; edge < edge_count; ++edge)
            {
                const GraphEdgeRecord &endpoint = input_local_endpoints[edge];
                if (endpoint.src >= node_count || endpoint.dst >= node_count)
                {
                    throw std::runtime_error("SPQRVIEW compression endpoint is outside its block");
                }
                if (degree[endpoint.src] < 255u)
                    ++degree[endpoint.src];
                if (degree[endpoint.dst] < 255u)
                    ++degree[endpoint.dst];
                input.edges.push_back(SpCompressInputEdge{endpoint.src, endpoint.dst, edge});
            }
            input.contractible.resize(node_count, 0u);
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                input.contractible[node] = static_cast<std::uint8_t>(degree[node] == 2u);
            }
            return input;
        }

        std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter>
        build_local_sp_reduction_handle(std::uint32_t node_count,
                                        const LocalSpReductionInput &input)
        {
            const std::uint32_t edge_count =
                checked_u32(input.edges.size(), "too many SPQRVIEW compression input edges");
            SpCompressHandle *raw = sp_compress_direct_input_edges_ffi(
                node_count, input.edges.empty() ? nullptr : input.edges.data(), edge_count,
                edge_count - 1u, input.contractible.empty() ? nullptr : input.contractible.data(),
                node_count, 1);

            return std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter>(raw);
        }

        std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter>
        make_local_sp_reduction_handle(std::uint32_t node_count,
                                       const std::vector<GraphEdgeRecord> &input_local_endpoints)
        {
            const std::uint32_t edge_count = checked_u32(
                input_local_endpoints.size(), "too many SPQRVIEW compression input edges");
            if (!construction_sp_reduction.load(std::memory_order_relaxed) || node_count < 3 ||
                edge_count < 2)
                return {};
            LocalSpReductionInput input =
                prepare_local_sp_reduction_input(node_count, input_local_endpoints);
            return build_local_sp_reduction_handle(node_count, input);
        }

        spqrv::CompactSpqrTree
        make_local_compact_spqr_plan(std::uint32_t block, std::uint32_t node_count,
                                     const std::vector<GraphEdgeRecord> &input_local_endpoints)
        {
            const std::uint32_t edge_count = checked_u32(
                input_local_endpoints.size(), "too many transient compact SPQR input edges");
            if (node_count < 3u || edge_count < 2u)
            {
                throw std::invalid_argument(
                    "transient compact SPQR plan requires a nontrivial block");
            }
            LocalSpReductionInput input =
                prepare_local_sp_reduction_input(node_count, input_local_endpoints);
            if (!construction_sp_reduction.load(std::memory_order_relaxed))
                throw std::logic_error("compressed plan requested with SP reduction disabled");
            SpCompressLogicalPlan *plan = sp_compress_compact_logical_plan_ffi(
                node_count, input.edges.empty() ? nullptr : input.edges.data(), edge_count,
                edge_count - 1u, input.contractible.empty() ? nullptr : input.contractible.data(),
                node_count);
            return spqrv::CompactSpqrTree::bind_plan(block, edge_count, plan);
        }

        std::uint32_t narrow_spqrview_u64(std::uint64_t value, const char *what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::uint32_t>(value);
        }

        std::uint32_t narrow_spqrview_invalid_u64(std::uint64_t value, const char *what)
        {
            if (value == std::numeric_limits<std::uint64_t>::max() || value == SPQR_INVALID_U64)
            {
                return spqrv::invalid_id;
            }
            return narrow_spqrview_u64(value, what);
        }

        void assign_u64_column(std::vector<std::uint32_t> &out, const std::uint64_t *data,
                               std::uint64_t count, const char *what)
        {
            out.clear();
            if (count == 0)
                return;
            if (data == nullptr)
                throw std::runtime_error(what);
            out.reserve(checked_size(count, what));
            for (std::uint64_t i = 0; i < count; ++i)
            {
                out.push_back(narrow_spqrview_u64(data[i], what));
            }
        }

        void assign_u64_column_with_invalid(std::vector<std::uint32_t> &out,
                                            const std::uint64_t *data, std::uint64_t count,
                                            const char *what)
        {
            out.clear();
            if (count == 0)
                return;
            if (data == nullptr)
                throw std::runtime_error(what);
            out.reserve(checked_size(count, what));
            for (std::uint64_t i = 0; i < count; ++i)
            {
                out.push_back(narrow_spqrview_invalid_u64(data[i], what));
            }
        }

        spqrv::SpqrSkeletonEdgeRecord make_spqrview_skeleton_edge64(const SkeletonEdge64 &raw)
        {
            spqrv::SpqrSkeletonEdgeRecord out{};
            out.source = narrow_spqrview_u64(raw.src, "SPQRVIEW core skeleton source");
            out.target = narrow_spqrview_u64(raw.dst, "SPQRVIEW core skeleton target");
            out.real_edge =
                narrow_spqrview_invalid_u64(raw.real_edge, "SPQRVIEW core skeleton real edge");
            out.virtual_id =
                narrow_spqrview_invalid_u64(raw.virtual_id, "SPQRVIEW core skeleton virtual id");
            out.twin_tree_node =
                narrow_spqrview_invalid_u64(raw.twin_tree_node, "SPQRVIEW core skeleton twin node");
            out.twin_edge_index =
                narrow_spqrview_invalid_u64(raw.twin_edge_idx, "SPQRVIEW core skeleton twin edge");
            return out;
        }

        template <class EdgeAt>
        void assign_core_spqr_skeleton_edges(spqrv::SpqrTreeBlockData &data,
                                             std::uint32_t node_count, std::uint32_t edge_count,
                                             EdgeAt edge_at)
        {
            constexpr std::uint32_t tag = 0x80000000u;
            data.packed_core_spqr_edges_u31 = false;
            data.packed_core_spqr_edges_u22_26 = false;
            data.sp_reduction_core_tree_skeleton_edges.clear();
            data.packed_sp_reduction_core_tree_skeleton_edges.clear();
            data.packed16_sp_reduction_core_tree_skeleton_edges.clear();

            bool pack = node_count < tag;
            bool pack16 = pack;
            for (std::uint32_t owner = 0; pack && owner != node_count; ++owner)
            {
                const std::uint32_t begin = data.sp_reduction_core_tree_skeleton_offsets[owner];
                const std::uint32_t end = data.sp_reduction_core_tree_skeleton_offsets[owner + 1u];
                for (std::uint32_t i = begin; pack && i != end; ++i)
                {
                    const auto edge = edge_at(i);
                    pack16 = pack16 &&
                             edge.source < spqrv::PackedSpqrSkeletonEdge16Record::mask22 &&
                             edge.target < spqrv::PackedSpqrSkeletonEdge16Record::mask22;
                    if (edge.real_edge != spqrv::invalid_id)
                    {
                        pack = edge.real_edge < tag && edge.virtual_id == spqrv::invalid_id &&
                               edge.twin_tree_node == spqrv::invalid_id &&
                               edge.twin_edge_index == spqrv::invalid_id;
                        continue;
                    }
                    pack16 = pack16 &&
                             edge.virtual_id < spqrv::PackedSpqrSkeletonEdge16Record::mask26 &&
                             edge.twin_edge_index < spqrv::PackedSpqrSkeletonEdge16Record::mask22;
                    if (edge.twin_tree_node == spqrv::invalid_id ||
                        edge.twin_tree_node >= node_count || edge.twin_tree_node >= tag ||
                        edge.virtual_id == spqrv::invalid_id ||
                        edge.twin_edge_index == spqrv::invalid_id)
                    {
                        pack = false;
                        continue;
                    }
                    const auto &parents = data.sp_reduction_core_tree_node_parents;
                    pack = parents[owner] == edge.twin_tree_node ||
                           parents[edge.twin_tree_node] == owner;
                }
            }

            if (pack)
            {
                if (pack16)
                {
                    data.packed16_sp_reduction_core_tree_skeleton_edges.reserve(edge_count);
                }
                else
                {
                    data.packed_sp_reduction_core_tree_skeleton_edges.reserve(edge_count);
                }
                for (std::uint32_t i = 0; i != edge_count; ++i)
                {
                    const auto edge = edge_at(i);
                    if (edge.real_edge != spqrv::invalid_id)
                    {
                        if (pack16)
                        {
                            data.packed16_sp_reduction_core_tree_skeleton_edges.push_back(
                                spqrv::PackedSpqrSkeletonEdge16Record::encode(
                                    edge.source, edge.target, edge.real_edge, spqrv::invalid_id,
                                    spqrv::invalid_id));
                        }
                        else
                        {
                            data.packed_sp_reduction_core_tree_skeleton_edges.push_back(
                                {edge.source, edge.target, edge.real_edge, spqrv::invalid_id,
                                 spqrv::invalid_id});
                        }
                    }
                    else
                    {
                        if (pack16)
                        {
                            data.packed16_sp_reduction_core_tree_skeleton_edges.push_back(
                                spqrv::PackedSpqrSkeletonEdge16Record::encode(
                                    edge.source, edge.target, tag | edge.twin_tree_node,
                                    edge.virtual_id, edge.twin_edge_index));
                        }
                        else
                        {
                            data.packed_sp_reduction_core_tree_skeleton_edges.push_back(
                                {edge.source, edge.target, tag | edge.twin_tree_node,
                                 edge.virtual_id, edge.twin_edge_index});
                        }
                    }
                }
                data.packed_core_spqr_edges_u31 = true;
                data.packed_core_spqr_edges_u22_26 = pack16;
                return;
            }

            data.sp_reduction_core_tree_skeleton_edges.reserve(edge_count);
            for (std::uint32_t i = 0; i != edge_count; ++i)
            {
                data.sp_reduction_core_tree_skeleton_edges.push_back(edge_at(i));
            }
        }

        spqrv::SpReductionStatsRecord make_sp_reduction_stats(const SpCompressStats64 &stats)
        {
            spqrv::SpReductionStatsRecord out{};
            out.input_nodes =
                narrow_spqrview_u64(stats.input_nodes, "SPQRVIEW compression input nodes");
            out.input_edges =
                narrow_spqrview_u64(stats.input_edges, "SPQRVIEW compression input edges");
            out.core_nodes =
                narrow_spqrview_u64(stats.core_nodes, "SPQRVIEW compression core nodes");
            out.core_edges_count =
                narrow_spqrview_u64(stats.core_edges_count, "SPQRVIEW compression core edges");
            out.macro_count =
                narrow_spqrview_u64(stats.macro_count, "SPQRVIEW compression macro count");
            out.macro_series =
                narrow_spqrview_u64(stats.macro_series, "SPQRVIEW compression macro series");
            out.macro_parallel =
                narrow_spqrview_u64(stats.macro_parallel, "SPQRVIEW compression macro parallel");
            out.series_reductions = narrow_spqrview_u64(stats.series_reductions,
                                                        "SPQRVIEW compression series reductions");
            out.parallel_reductions = narrow_spqrview_u64(
                stats.parallel_reductions, "SPQRVIEW compression parallel reductions");
            out.iterations =
                narrow_spqrview_u64(stats.iterations, "SPQRVIEW compression iterations");
            out.fully_sp_reducible = stats.fully_sp_reducible;
            return out;
        }

        spqrv::SpReductionStatsRecord make_sp_reduction_stats(const SpCompressStats &stats)
        {
            spqrv::SpReductionStatsRecord out{};
            out.input_nodes = stats.input_nodes;
            out.input_edges = stats.input_edges;
            out.core_nodes = stats.core_nodes;
            out.core_edges_count = stats.core_edges_count;
            out.macro_count = stats.macro_count;
            out.macro_series = stats.macro_series;
            out.macro_parallel = stats.macro_parallel;
            out.series_reductions = stats.series_reductions;
            out.parallel_reductions = stats.parallel_reductions;
            out.iterations = stats.iterations;
            out.fully_sp_reducible = stats.fully_sp_reducible;
            return out;
        }

        void copy_sp_reduction_core_tree(spqrv::SpqrTreeBlockData &data,
                                         const SpqrTree64 *core_tree)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/sp_reduction_core_tree_copy64");
            data.sp_reduction_core_tree_header.clear();
            data.sp_reduction_core_tree_node_types.clear();
            data.sp_reduction_core_tree_node_parents.clear();
            data.sp_reduction_core_tree_child_offsets.clear();
            data.sp_reduction_core_tree_children.clear();
            data.sp_reduction_core_tree_skeleton_offsets.clear();
            data.sp_reduction_core_tree_skeleton_edges.clear();
            data.packed_sp_reduction_core_tree_skeleton_edges.clear();
            data.packed16_sp_reduction_core_tree_skeleton_edges.clear();
            data.packed_core_spqr_edges_u31 = false;
            data.packed_core_spqr_edges_u22_26 = false;
            data.sp_reduction_core_tree_mapping_offsets.clear();
            data.sp_reduction_core_tree_mappings.clear();
            data.sp_reduction_core_tree_skeleton_node_counts.clear();

            if (core_tree == nullptr)
                return;

            std::uint64_t node_count64 = 0;
            std::uint64_t root64 = SPQR_INVALID_U64;
            spqr_tree_info_u64(core_tree, &node_count64, &root64);
            if (node_count64 == 0)
                return;
            const std::uint32_t node_count =
                narrow_spqrview_u64(node_count64, "SPQRVIEW compression core tree node count");

            const std::uint8_t *types = spqr_tree_node_types_raw_u64(core_tree);
            const std::uint64_t *parents = spqr_tree_node_parents_raw_u64(core_tree);
            const std::uint64_t *child_offsets = spqr_tree_children_offsets_raw_u64(core_tree);
            std::uint64_t children_len = 0;
            const std::uint64_t *children = spqr_tree_children_raw_u64(core_tree, &children_len);
            const std::uint64_t *skeleton_offsets = spqr_tree_skeleton_offsets_raw_u64(core_tree);
            std::uint64_t skeleton_edges_len = 0;
            const SkeletonEdge64 *skeleton_edges =
                spqr_tree_skeleton_edges_raw_u64(core_tree, &skeleton_edges_len);
            const std::uint64_t *mapping_offsets = nullptr;
            const std::uint64_t *mappings = nullptr;
            std::uint64_t mappings_len = 0;
            spqr_tree_node_mapping_raw_u64(core_tree, &mapping_offsets, &mappings, &mappings_len);
            const std::uint64_t *skeleton_node_counts =
                spqr_tree_skeleton_num_nodes_raw_u64(core_tree);

            if (types == nullptr || parents == nullptr || child_offsets == nullptr ||
                skeleton_offsets == nullptr || mapping_offsets == nullptr ||
                skeleton_node_counts == nullptr || (children_len != 0 && children == nullptr) ||
                (skeleton_edges_len != 0 && skeleton_edges == nullptr) ||
                (mappings_len != 0 && mappings == nullptr))
            {
                throw std::runtime_error("SPQRVIEW compression core tree columns are missing");
            }

            spqrv::SpReductionCoreTreeHeaderRecord header{};
            header.root = narrow_spqrview_invalid_u64(root64, "SPQRVIEW compression core root");
            header.node_count = node_count;
            data.sp_reduction_core_tree_header.push_back(header);
            data.sp_reduction_core_tree_node_types.assign(types, types + node_count);
            assign_u64_column_with_invalid(data.sp_reduction_core_tree_node_parents, parents,
                                           node_count64, "SPQRVIEW compression core parents");
            assign_u64_column(data.sp_reduction_core_tree_child_offsets, child_offsets,
                              node_count64 + 1u, "SPQRVIEW compression core child offsets");
            assign_u64_column(data.sp_reduction_core_tree_children, children, children_len,
                              "SPQRVIEW compression core children");
            assign_u64_column(data.sp_reduction_core_tree_skeleton_offsets, skeleton_offsets,
                              node_count64 + 1u, "SPQRVIEW compression core skeleton offsets");
            const std::uint32_t skeleton_edge_count = narrow_spqrview_u64(
                skeleton_edges_len, "SPQRVIEW compression core skeleton edge count");
            assign_core_spqr_skeleton_edges(
                data, node_count, skeleton_edge_count,
                [&](std::uint32_t i) { return make_spqrview_skeleton_edge64(skeleton_edges[i]); });
            assign_u64_column(data.sp_reduction_core_tree_mapping_offsets, mapping_offsets,
                              node_count64 + 1u, "SPQRVIEW compression core mapping offsets");
            assign_u64_column(data.sp_reduction_core_tree_mappings, mappings, mappings_len,
                              "SPQRVIEW compression core mappings");
            assign_u64_column(data.sp_reduction_core_tree_skeleton_node_counts,
                              skeleton_node_counts, node_count64,
                              "SPQRVIEW compression core skeleton node counts");
        }

        void copy_sp_reduction_core_tree32(spqrv::SpqrTreeBlockData &data,
                                           const SpqrTree *core_tree)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/sp_reduction_core_tree_copy32");
            data.sp_reduction_core_tree_header.clear();
            data.sp_reduction_core_tree_node_types.clear();
            data.sp_reduction_core_tree_node_parents.clear();
            data.sp_reduction_core_tree_child_offsets.clear();
            data.sp_reduction_core_tree_children.clear();
            data.sp_reduction_core_tree_skeleton_offsets.clear();
            data.sp_reduction_core_tree_skeleton_edges.clear();
            data.packed_sp_reduction_core_tree_skeleton_edges.clear();
            data.packed16_sp_reduction_core_tree_skeleton_edges.clear();
            data.packed_core_spqr_edges_u31 = false;
            data.packed_core_spqr_edges_u22_26 = false;
            data.sp_reduction_core_tree_mapping_offsets.clear();
            data.sp_reduction_core_tree_mappings.clear();
            data.sp_reduction_core_tree_skeleton_node_counts.clear();

            if (core_tree == nullptr)
                return;

            std::uint32_t node_count = 0;
            std::uint32_t root = spqrv::invalid_id;
            spqr_tree_info(core_tree, &node_count, &root);
            if (node_count == 0)
                return;

            const std::uint8_t *types = spqr_tree_node_types_raw(core_tree);
            const std::uint32_t *parents = spqr_tree_node_parents_raw(core_tree);
            const std::uint32_t *child_offsets = spqr_tree_children_offsets_raw(core_tree);
            std::uint32_t children_len = 0;
            const std::uint32_t *children = spqr_tree_children_raw(core_tree, &children_len);
            const std::uint32_t *skeleton_offsets = spqr_tree_skeleton_offsets_raw(core_tree);
            std::uint32_t skeleton_edges_len = 0;
            const SkeletonEdge *skeleton_edges =
                spqr_tree_skeleton_edges_raw(core_tree, &skeleton_edges_len);
            const std::uint32_t *mapping_offsets = nullptr;
            const std::uint32_t *mappings = nullptr;
            std::uint32_t mappings_len = 0;
            spqr_tree_node_mapping_raw(core_tree, &mapping_offsets, &mappings, &mappings_len);
            const std::uint32_t *skeleton_node_counts = spqr_tree_skeleton_num_nodes_raw(core_tree);

            if (types == nullptr || parents == nullptr || child_offsets == nullptr ||
                skeleton_offsets == nullptr || mapping_offsets == nullptr ||
                skeleton_node_counts == nullptr || (children_len != 0 && children == nullptr) ||
                (skeleton_edges_len != 0 && skeleton_edges == nullptr) ||
                (mappings_len != 0 && mappings == nullptr))
            {
                throw std::runtime_error("SPQRVIEW compression core tree columns are missing");
            }

            spqrv::SpReductionCoreTreeHeaderRecord header{};
            header.root = root;
            header.node_count = node_count;
            data.sp_reduction_core_tree_header.push_back(header);
            data.sp_reduction_core_tree_node_types.assign(types, types + node_count);
            data.sp_reduction_core_tree_node_parents.assign(parents, parents + node_count);
            data.sp_reduction_core_tree_child_offsets.assign(
                child_offsets, child_offsets + static_cast<std::size_t>(node_count) + 1u);
            data.sp_reduction_core_tree_children.assign(children, children + children_len);
            data.sp_reduction_core_tree_skeleton_offsets.assign(
                skeleton_offsets, skeleton_offsets + static_cast<std::size_t>(node_count) + 1u);
            assign_core_spqr_skeleton_edges(data, node_count, skeleton_edges_len,
                                            [&](std::uint32_t i)
                                            {
                                                const SkeletonEdge &edge = skeleton_edges[i];
                                                return spqrv::SpqrSkeletonEdgeRecord{
                                                    edge.src,
                                                    edge.dst,
                                                    edge.real_edge,
                                                    edge.virtual_id,
                                                    edge.twin_tree_node,
                                                    edge.twin_edge_idx};
                                            });
            data.sp_reduction_core_tree_mapping_offsets.assign(
                mapping_offsets, mapping_offsets + static_cast<std::size_t>(node_count) + 1u);
            data.sp_reduction_core_tree_mappings.assign(mappings, mappings + mappings_len);
            data.sp_reduction_core_tree_skeleton_node_counts.assign(
                skeleton_node_counts, skeleton_node_counts + node_count);
        }

        void clear_static_spqr_tree_columns(spqrv::SpqrTreeBlockData &data)
        {
            data.root = spqrv::invalid_id;
            data.node_types.clear();
            data.node_parents.clear();
            data.skeleton_node_counts.clear();
            data.child_offsets.clear();
            data.children.clear();
            data.skeleton_offsets.clear();
            data.skeleton_edges.clear();
            data.mapping_offsets.clear();
            data.mappings.clear();
            data.skeleton_csr_ranges.clear();
            data.skeleton_csr_offsets.clear();
            data.skeleton_csr_incidences.clear();
            data.edge_to_tree_node.clear();
            data.transient_parent_edge.clear();
            data.transient_parent_twin_edge.clear();
            data.s_membership_offsets.clear();
            data.s_membership_nodes.clear();
        }

        bool has_local_sp_reduction_snapshot(const spqrv::SpqrTreeBlockData &data) noexcept
        {
            return !data.sp_reduction_stats.empty();
        }

        void clear_sp_reduction_snapshot(spqrv::SpqrTreeBlockData &data)
        {
            data.external_input_endpoints = false;
            data.external_input_edge_ids = false;
            data.packed_sp_reduction_u31 = false;
            data.packed_core_spqr_edges_u31 = false;
            data.packed_core_spqr_edges_u22_26 = false;
            data.packed_sp_reduction_node_kind_bit = false;
            data.sp_reduction_nodes.clear();
            data.sp_reduction_children.clear();
            data.sp_reduction_core_edges.clear();
            data.packed_sp_reduction_nodes.clear();
            data.packed_sp_reduction_nodes16.clear();
            data.packed_sp_reduction_children.clear();
            data.packed_sp_reduction_core_edges.clear();
            data.sp_reduction_core_nodes.clear();
            data.sp_reduction_input_endpoints.clear();
            data.sp_reduction_input_edge_ids.clear();
            data.sp_reduction_core_node_inv.clear();
            data.sp_reduction_stats.clear();
            data.sp_reduction_core_tree_header.clear();
            data.sp_reduction_core_tree_node_types.clear();
            data.sp_reduction_core_tree_node_parents.clear();
            data.sp_reduction_core_tree_child_offsets.clear();
            data.sp_reduction_core_tree_children.clear();
            data.sp_reduction_core_tree_skeleton_offsets.clear();
            data.sp_reduction_core_tree_skeleton_edges.clear();
            data.packed_sp_reduction_core_tree_skeleton_edges.clear();
            data.packed16_sp_reduction_core_tree_skeleton_edges.clear();
            data.sp_reduction_core_tree_mapping_offsets.clear();
            data.sp_reduction_core_tree_mappings.clear();
            data.sp_reduction_core_tree_skeleton_node_counts.clear();
        }

        // checks the temporary S/P reduction result in place, so it is not copied just to be thrown away
        bool can_persist_compact_without_sp_reduction_snapshot(
            const spqrv::SpqrTreeBlockData &data, std::uint32_t node_count,
            const std::vector<std::uint32_t> &input_edge_ids,
            const std::vector<GraphEdgeRecord> &input_local_endpoints,
            const SpCompressHandle *handle)
        {
            const std::uint32_t edge_count =
                checked_u32(input_edge_ids.size(), "too many SPQRVIEW compression input edges");
            if (node_count < 3 || edge_count < 2)
                return false;
            if (input_local_endpoints.size() != input_edge_ids.size() ||
                data.input_edge_count != edge_count)
            {
                throw std::runtime_error("SPQRVIEW compression input order is inconsistent");
            }
            if (handle == nullptr || sp_compress_success(handle) == 0)
                return false;
            const SpCompressTreeView view = sp_compress_get_tree(handle);
            if (view.macros_len == 0)
                return false;
            if (view.macros_ptr == nullptr ||
                (view.children_len != 0 && view.children_ptr == nullptr) ||
                (view.core_edges_len != 0 && view.core_edges_ptr == nullptr) ||
                (view.core_nodes_len != 0 && view.core_nodes_ptr == nullptr))
            {
                throw std::runtime_error("SPQRVIEW compression FFI view is incomplete");
            }
            checked_size(view.children_len, "SPQRVIEW compression child count");
            checked_u32(view.macros_len, "SPQRVIEW compression persisted macro count");
            checked_u32(view.core_nodes_len, "SPQRVIEW compression persisted core node count");
            checked_u32(view.core_edges_len, "SPQRVIEW compression persisted core edge count");

            const SpqrTree *core_tree = sp_compress_get_core_spqr(handle);
            std::uint32_t core_tree_nodes = 0;
            std::uint32_t core_tree_root = spqrv::invalid_id;
            if (core_tree != nullptr)
            {
                spqr_tree_info(core_tree, &core_tree_nodes, &core_tree_root);
            }
            if (view.core_edges_len != 0 && view.stats.fully_sp_reducible == 0 &&
                core_tree_nodes == 0)
                return false;

            if (core_tree_nodes != 0)
            {
                std::uint32_t children_len = 0;
                const auto *children = spqr_tree_children_raw(core_tree, &children_len);
                std::uint32_t skeleton_edges_len = 0;
                const auto *skeleton_edges =
                    spqr_tree_skeleton_edges_raw(core_tree, &skeleton_edges_len);
                const std::uint32_t *mapping_offsets = nullptr;
                const std::uint32_t *mappings = nullptr;
                std::uint32_t mappings_len = 0;
                spqr_tree_node_mapping_raw(core_tree, &mapping_offsets, &mappings, &mappings_len);
                if (spqr_tree_node_types_raw(core_tree) == nullptr ||
                    spqr_tree_node_parents_raw(core_tree) == nullptr ||
                    spqr_tree_children_offsets_raw(core_tree) == nullptr ||
                    spqr_tree_skeleton_offsets_raw(core_tree) == nullptr ||
                    mapping_offsets == nullptr ||
                    spqr_tree_skeleton_num_nodes_raw(core_tree) == nullptr ||
                    (children_len != 0 && children == nullptr) ||
                    (skeleton_edges_len != 0 && skeleton_edges == nullptr) ||
                    (mappings_len != 0 && mappings == nullptr))
                {
                    throw std::runtime_error("SPQRVIEW compression core tree columns are missing");
                }
            }
            // no need to check the inverse, because it is only copied when its size matches
            return view.stats.fully_sp_reducible != 0 ||
                   (core_tree_root != spqrv::invalid_id && core_tree_nodes != 0 &&
                    view.core_edges_len != 0 && view.core_nodes_len != 0);
        }

        bool add_sp_reduction_snapshot_to_spqr_view(
            spqrv::SpqrTreeBlockData &data, std::uint32_t node_count,
            const std::vector<std::uint32_t> &input_edge_ids,
            const std::vector<GraphEdgeRecord> &input_local_endpoints, bool external_input_edge_ids,
            const SpCompressHandle *handle)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/sp_reduction_snapshot_total");
            const std::uint32_t edge_count =
                checked_u32(input_edge_ids.size(), "too many SPQRVIEW compression input edges");
            if (node_count < 3 || edge_count < 2)
                return false;
            if (input_local_endpoints.size() != input_edge_ids.size() ||
                data.input_edge_count != edge_count)
            {
                throw std::runtime_error("SPQRVIEW compression input order is inconsistent");
            }

            if (handle == nullptr || sp_compress_success(handle) == 0)
                return false;

            const SpCompressTreeView view32 = sp_compress_get_tree(handle);
            if (view32.macros_len != 0)
            {
                if ((view32.macros_len != 0 && view32.macros_ptr == nullptr) ||
                    (view32.children_len != 0 && view32.children_ptr == nullptr) ||
                    (view32.core_edges_len != 0 && view32.core_edges_ptr == nullptr) ||
                    (view32.core_nodes_len != 0 && view32.core_nodes_ptr == nullptr))
                {
                    throw std::runtime_error("SPQRVIEW compression FFI view is incomplete");
                }

                data.sp_reduction_nodes.clear();
                data.sp_reduction_children.clear();
                data.sp_reduction_core_edges.clear();
                data.packed_sp_reduction_nodes.clear();
                data.packed_sp_reduction_nodes16.clear();
                data.packed_sp_reduction_children.clear();
                data.packed_sp_reduction_core_edges.clear();
                data.sp_reduction_core_nodes.clear();
                data.sp_reduction_input_endpoints.clear();
                data.sp_reduction_input_edge_ids.clear();
                data.sp_reduction_core_node_inv.clear();
                data.sp_reduction_stats.clear();

                constexpr std::uint64_t packed_payload_mask = 0x7fffffffull;
                bool pack_u31 = edge_count <= packed_payload_mask &&
                                view32.macros_len <= packed_payload_mask &&
                                view32.children_len <= std::numeric_limits<std::uint32_t>::max();
                for (std::uint64_t i = 0; pack_u31 && i < view32.macros_len; ++i)
                {
                    const SpCompressNode &node = view32.macros_ptr[i];
                    pack_u31 = node.children_offset <= std::numeric_limits<std::uint32_t>::max() &&
                               node.children_count <= std::numeric_limits<std::uint32_t>::max();
                }
                bool pack_nodes16 = pack_u31;
                for (std::uint64_t i = 0; pack_nodes16 && i < view32.macros_len; ++i)
                {
                    const SpCompressNode &node = view32.macros_ptr[i];
                    pack_nodes16 = (node.kind == SP_COMPRESS_KIND_SERIES ||
                                    node.kind == SP_COMPRESS_KIND_PARALLEL) &&
                                   node.left <= packed_payload_mask &&
                                   node.right <= packed_payload_mask;
                }
                const auto child_fits_u31 = [](std::uint64_t child) noexcept
                { return (child & SP_COMPRESS_PAYLOAD_MASK) <= 0x7fffffffull; };
                for (std::uint64_t i = 0; pack_u31 && i < view32.children_len; ++i)
                {
                    pack_u31 = child_fits_u31(view32.children_ptr[i]);
                }
                for (std::uint64_t i = 0; pack_u31 && i < view32.core_edges_len; ++i)
                {
                    pack_u31 = child_fits_u31(view32.core_edges_ptr[i].child);
                }
                const auto pack_child_u31 = [](std::uint64_t child)
                {
                    const std::uint32_t payload =
                        static_cast<std::uint32_t>(child & SP_COMPRESS_PAYLOAD_MASK);
                    return (child & SP_COMPRESS_TAG_BIT) != 0u ? payload | 0x80000000u : payload;
                };
                data.packed_sp_reduction_u31 = pack_u31;
                data.packed_sp_reduction_node_kind_bit = pack_nodes16;
                if (pack_u31)
                {
                    if (pack_nodes16)
                    {
                        data.packed_sp_reduction_nodes16.reserve(checked_size(
                            view32.macros_len, "SPQRVIEW packed16 compression macro count"));
                    }
                    else
                    {
                        data.packed_sp_reduction_nodes.reserve(checked_size(
                            view32.macros_len, "SPQRVIEW packed compression macro count"));
                    }
                }
                else
                {
                    data.sp_reduction_nodes.reserve(
                        checked_size(view32.macros_len, "SPQRVIEW compression macro count"));
                }
                for (std::uint64_t i = 0; i < view32.macros_len; ++i)
                {
                    const SpCompressNode &node = view32.macros_ptr[i];
                    if (pack_u31)
                    {
                        if (pack_nodes16)
                        {
                            const std::uint32_t kind_bit =
                                node.kind == SP_COMPRESS_KIND_PARALLEL ? 0x80000000u : 0u;
                            data.packed_sp_reduction_nodes16.push_back(
                                {kind_bit | node.left, node.right,
                                 static_cast<std::uint32_t>(node.children_offset),
                                 static_cast<std::uint32_t>(node.children_count)});
                        }
                        else
                        {
                            spqrv::PackedSpReductionNodeRecord out{};
                            out.kind = node.kind;
                            out.left = node.left;
                            out.right = node.right;
                            out.children_offset = static_cast<std::uint32_t>(node.children_offset);
                            out.children_count = static_cast<std::uint32_t>(node.children_count);
                            data.packed_sp_reduction_nodes.push_back(out);
                        }
                    }
                    else
                    {
                        spqrv::SpReductionNodeRecord out{};
                        out.kind = node.kind;
                        out.left = node.left;
                        out.right = node.right;
                        out.children_offset = node.children_offset;
                        out.children_count = node.children_count;
                        data.sp_reduction_nodes.push_back(out);
                    }
                }

                if (view32.children_len != 0)
                {
                    if (pack_u31)
                    {
                        data.packed_sp_reduction_children.reserve(checked_size(
                            view32.children_len, "SPQRVIEW packed compression child count"));
                        for (std::uint64_t i = 0; i < view32.children_len; ++i)
                        {
                            data.packed_sp_reduction_children.push_back(
                                pack_child_u31(view32.children_ptr[i]));
                        }
                    }
                    else
                    {
                        data.sp_reduction_children.assign(
                            view32.children_ptr, view32.children_ptr + view32.children_len);
                    }
                }

                if (pack_u31)
                {
                    data.packed_sp_reduction_core_edges.reserve(checked_size(
                        view32.core_edges_len, "SPQRVIEW packed compression core edge count"));
                }
                else
                {
                    data.sp_reduction_core_edges.reserve(checked_size(
                        view32.core_edges_len, "SPQRVIEW compression core edge count"));
                }
                for (std::uint64_t i = 0; i < view32.core_edges_len; ++i)
                {
                    const SpCompressCoreEdge &edge = view32.core_edges_ptr[i];
                    if (pack_u31)
                    {
                        data.packed_sp_reduction_core_edges.push_back(
                            {edge.u, edge.v, pack_child_u31(edge.child)});
                    }
                    else
                    {
                        spqrv::SpReductionCoreEdgeRecord out{};
                        out.source = edge.u;
                        out.target = edge.v;
                        out.child = edge.child;
                        data.sp_reduction_core_edges.push_back(out);
                    }
                }

                if (view32.core_nodes_len != 0)
                {
                    data.sp_reduction_core_nodes.assign(
                        view32.core_nodes_ptr, view32.core_nodes_ptr + view32.core_nodes_len);
                }

                // endpoints come from the block inputs, and only directed blocks copy the edge ids
                data.external_input_endpoints = true;
                data.external_input_edge_ids = external_input_edge_ids;
                if (!external_input_edge_ids)
                {
                    data.sp_reduction_input_edge_ids.assign(input_edge_ids.begin(),
                                                            input_edge_ids.end());
                }

                std::uint32_t core_inv_len = 0;
                const std::uint32_t *core_inv = sp_compress_core_node_inv(handle, &core_inv_len);
                data.sp_reduction_core_node_inv.clear();
                if (core_inv != nullptr && core_inv_len == node_count)
                {
                    data.sp_reduction_core_node_inv.assign(core_inv, core_inv + core_inv_len);
                }

                auto persisted_stats = make_sp_reduction_stats(view32.stats);
                persisted_stats.input_nodes = node_count;
                persisted_stats.input_edges = edge_count;
                persisted_stats.macro_count =
                    checked_u32(pack_u31 ? (pack_nodes16 ? data.packed_sp_reduction_nodes16.size()
                                                         : data.packed_sp_reduction_nodes.size())
                                         : data.sp_reduction_nodes.size(),
                                "SPQRVIEW compression persisted macro count");
                persisted_stats.core_nodes =
                    checked_u32(data.sp_reduction_core_nodes.size(),
                                "SPQRVIEW compression persisted core node count");
                persisted_stats.core_edges_count =
                    checked_u32(pack_u31 ? data.packed_sp_reduction_core_edges.size()
                                         : data.sp_reduction_core_edges.size(),
                                "SPQRVIEW compression persisted core edge count");
                data.sp_reduction_stats.push_back(persisted_stats);

                const SpqrTree *core_tree = sp_compress_get_core_spqr(handle);
                std::uint32_t core_tree_nodes = 0;
                std::uint32_t core_tree_root = spqrv::invalid_id;
                if (core_tree != nullptr)
                {
                    spqr_tree_info(core_tree, &core_tree_nodes, &core_tree_root);
                }
                if (view32.core_edges_len != 0 && view32.stats.fully_sp_reducible == 0 &&
                    core_tree_nodes == 0)
                {
                    // Nothing is left after the S/P reduction, so keep the normal SPQR tree and do not save the reduction
                    clear_sp_reduction_snapshot(data);
                    return false;
                }
                if (core_tree == nullptr && view32.core_edges_len != 0 &&
                    view32.stats.fully_sp_reducible == 0)
                {
                    throw std::runtime_error("SPQRVIEW compression core tree is missing");
                }
                copy_sp_reduction_core_tree32(data, core_tree);

                return true;
            }

            const SpCompressTreeView64 view = sp_compress_get_tree_u64(handle);
            if ((view.macros_len != 0 && view.macros_ptr == nullptr) ||
                (view.children_len != 0 && view.children_ptr == nullptr) ||
                (view.core_edges_len != 0 && view.core_edges_ptr == nullptr) ||
                (view.core_nodes_len != 0 && view.core_nodes_ptr == nullptr))
            {
                throw std::runtime_error("SPQRVIEW compression FFI view is incomplete");
            }

            data.sp_reduction_nodes.clear();
            data.sp_reduction_children.clear();
            data.sp_reduction_core_edges.clear();
            data.packed_sp_reduction_u31 = false;
            data.packed_sp_reduction_node_kind_bit = false;
            data.packed_sp_reduction_nodes.clear();
            data.packed_sp_reduction_nodes16.clear();
            data.packed_sp_reduction_children.clear();
            data.packed_sp_reduction_core_edges.clear();
            data.sp_reduction_core_nodes.clear();
            data.sp_reduction_input_endpoints.clear();
            data.sp_reduction_input_edge_ids.clear();
            data.sp_reduction_core_node_inv.clear();
            data.sp_reduction_stats.clear();

            data.sp_reduction_nodes.reserve(
                checked_size(view.macros_len, "SPQRVIEW compression macro count"));
            for (std::uint64_t i = 0; i < view.macros_len; ++i)
            {
                const SpCompressNode64 &node = view.macros_ptr[i];
                spqrv::SpReductionNodeRecord out{};
                out.kind = node.kind;
                out.left = narrow_spqrview_u64(node.left, "SPQRVIEW compression macro left");
                out.right = narrow_spqrview_u64(node.right, "SPQRVIEW compression macro right");
                out.children_offset = node.children_offset;
                out.children_count = node.children_count;
                data.sp_reduction_nodes.push_back(out);
            }

            if (view.children_len != 0)
            {
                data.sp_reduction_children.assign(view.children_ptr,
                                                  view.children_ptr + view.children_len);
            }

            data.sp_reduction_core_edges.reserve(
                checked_size(view.core_edges_len, "SPQRVIEW compression core edge count"));
            for (std::uint64_t i = 0; i < view.core_edges_len; ++i)
            {
                const SpCompressCoreEdge64 &edge = view.core_edges_ptr[i];
                spqrv::SpReductionCoreEdgeRecord out{};
                out.source = narrow_spqrview_u64(edge.u, "SPQRVIEW compression core edge source");
                out.target = narrow_spqrview_u64(edge.v, "SPQRVIEW compression core edge target");
                out.child = edge.child;
                data.sp_reduction_core_edges.push_back(out);
            }

            assign_u64_column(data.sp_reduction_core_nodes, view.core_nodes_ptr,
                              view.core_nodes_len, "SPQRVIEW compression core nodes");

            data.external_input_endpoints = true;
            data.external_input_edge_ids = external_input_edge_ids;
            if (!external_input_edge_ids)
            {
                data.sp_reduction_input_edge_ids.assign(input_edge_ids.begin(),
                                                        input_edge_ids.end());
            }

            std::uint64_t core_inv_len = 0;
            const std::uint64_t *core_inv = sp_compress_core_node_inv_u64(handle, &core_inv_len);
            data.sp_reduction_core_node_inv.clear();
            if (core_inv != nullptr && core_inv_len == node_count)
            {
                for (std::uint64_t i = 0; i < core_inv_len; ++i)
                {
                    data.sp_reduction_core_node_inv.push_back(narrow_spqrview_invalid_u64(
                        core_inv[i], "SPQRVIEW compression core node inverse"));
                }
            }

            auto persisted_stats = make_sp_reduction_stats(view.stats);
            persisted_stats.input_nodes = node_count;
            persisted_stats.input_edges = edge_count;
            persisted_stats.macro_count = checked_u32(data.sp_reduction_nodes.size(),
                                                      "SPQRVIEW compression persisted macro count");
            persisted_stats.core_nodes =
                checked_u32(data.sp_reduction_core_nodes.size(),
                            "SPQRVIEW compression persisted core node count");
            persisted_stats.core_edges_count =
                checked_u32(data.sp_reduction_core_edges.size(),
                            "SPQRVIEW compression persisted core edge count");
            data.sp_reduction_stats.push_back(persisted_stats);

            const SpqrTree64 *core_tree = sp_compress_get_core_spqr_u64(handle);
            std::uint64_t core_tree_nodes = 0;
            std::uint64_t core_tree_root = spqrv::invalid_u64;
            if (core_tree != nullptr)
            {
                spqr_tree_info_u64(core_tree, &core_tree_nodes, &core_tree_root);
            }
            if (view.core_edges_len != 0 && view.stats.fully_sp_reducible == 0 &&
                core_tree_nodes == 0)
            {
                clear_sp_reduction_snapshot(data);
                return false;
            }
            if (core_tree == nullptr && view.core_edges_len != 0 &&
                view.stats.fully_sp_reducible == 0)
            {
                throw std::runtime_error("SPQRVIEW compression core tree is missing");
            }
            copy_sp_reduction_core_tree(data, core_tree);

            return true;
        }

        std::unique_ptr<spqrv::SpqrViewStreamWriter>
        add_unbound_spqr_view_section(spqr_partition_index::Writer &writer,
                                      std::uint64_t shard_index, spqrv::SpqrViewData &data)
        {
            if (shard_index != writer.shards().size())
            {
                throw std::runtime_error("SPQRVIEW next shard binding is out of order");
            }
            if (data.shard_index != std::numeric_limits<std::uint64_t>::max() ||
                data.shard_offset != 0 || data.shard_size != 0)
            {
                throw std::runtime_error("SPQRVIEW buffer is already shard-bound");
            }

            std::unique_ptr<spqrv::SpqrViewStreamWriter> stream;
            writer.add_section(spqrv::spqr_view_section_type,
                               [&](std::ostream &out)
                               {
                                   stream = std::make_unique<spqrv::SpqrViewStreamWriter>(
                                       out, shard_index, 0, 0,
                                       static_cast<std::uint64_t>(data.tree_blocks.size()));
                                   for (const auto &tree : data.tree_blocks)
                                       stream->append(tree);
                                   stream->finish();
                               });
            data = spqrv::SpqrViewData{};
            return stream;
        }

        void bind_spqr_view_section_for_last_shard(spqr_partition_index::Writer &writer,
                                                   std::uint64_t shard_index,
                                                   const spqrv::SpqrViewStreamWriter &stream)
        {
            const auto &shards = writer.shards();
            if (shards.empty() || shard_index != shards.size() - 1u)
            {
                throw std::runtime_error("SPQRVIEW shard binding is out of order");
            }
            const auto &shard = shards.back();
            const spqrv::SpqrViewHeaderDisk header = stream.bound_header(shard.offset, shard.size);
            writer.patch(stream.header_file_offset(), &header, sizeof(header));
        }

        void add_topology_view_section_for_last_shard(spqr_partition_index::Writer &writer,
                                                      std::uint64_t shard_index,
                                                      topov::TopologyViewData &data)
        {
            const auto &shards = writer.shards();
            if (shards.empty() || shard_index != shards.size() - 1u)
            {
                throw std::runtime_error("TOPOLOGY shard binding is out of order");
            }
            const auto &shard = shards.back();
            data.shard_index = shard_index;
            data.shard_offset = shard.offset;
            data.shard_size = shard.size;
            writer.add_section(topov::topology_section_type,
                               [&](std::ostream &out) { topov::write_topology_view(out, data); });
        }

        void add_owned_validated_topology_view_section_for_last_shard(
            spqr_partition_index::Writer &writer, std::uint64_t shard_index,
            const topov::TopologyViewData &data, const topov::MappedTopologyView &raw_projection)
        {
            const auto &shards = writer.shards();
            if (shards.empty() || shard_index != shards.size() - 1u)
            {
                throw std::runtime_error("owned TOPOLOGY shard binding is out of order");
            }
            const auto &shard = shards.back();
            writer.add_section(topov::topology_section_type,
                               [&](std::ostream &out)
                               {
                                   topov::write_topology_view_owned_validated(
                                       out, data, raw_projection, shard_index, shard.offset,
                                       shard.size);
                               });
        }

        void collect_topology_view_for_spool(topov::TopologyViewData &data,
                                             topov::SpooledTopologyViewCollector &collector)
        {
            // The real index part number is only known at write time, so use 0 for the check until then
            if (data.shard_index != std::numeric_limits<std::uint64_t>::max())
            {
                throw std::runtime_error("TOPOLOGY spool input is already shard-bound");
            }
            data.shard_index = 0;
            topov::validate_topology_view_data(data);

            collector.reset();
            collector.set_flags(data.flags);
            for (const auto &value : data.components)
                collector.append_component(value);
            for (const auto &value : data.nodes)
                collector.append_node(value);
            for (const auto &value : data.edges)
                collector.append_edge(value);
            for (const auto value : data.csr_offsets)
                collector.append_csr_offset(value);
            for (const auto &value : data.csr_arcs)
                collector.append_csr_arc(value);
            for (const auto &value : data.blocks)
                collector.append_block(value);
            for (const auto value : data.block_nodes)
                collector.append_block_node(value);
            for (const auto value : data.block_node_degree_codes)
            {
                collector.append_block_node_degree_code(value);
            }
            for (std::size_t index = 0; index < data.block_input_edge_ids.size(); ++index)
            {
                collector.append_block_input_edge(data.block_input_edge_ids[index],
                                                  data.block_input_orientations[index],
                                                  data.block_input_endpoints[index]);
            }
            for (const auto &value : data.cuts)
                collector.append_cut(value);
            for (const auto &value : data.cut_incidences)
            {
                collector.append_cut_incidence(value);
            }
        }

        void add_spooled_topology_view_section_for_last_shard(
            spqr_partition_index::Writer &writer, std::uint64_t shard_index,
            topov::SpooledTopologyViewCollector &collector)
        {
            const auto &shards = writer.shards();
            if (shards.empty() || shard_index != shards.size() - 1u)
            {
                throw std::runtime_error("TOPOLOGY shard binding is out of order");
            }
            const auto &shard = shards.back();
            collector.set_shard_binding(shard_index, shard.offset, shard.size);
            writer.add_section(topov::topology_section_type,
                               [&](std::ostream &out) { collector.write(out); });
        }

        void append_topology_arc(std::vector<topov::TopologyArcRecord> &arcs,
                                 std::vector<std::uint64_t> &cursors, std::uint32_t source,
                                 std::uint32_t neighbor, std::uint32_t edge, std::uint8_t flags)
        {
            topov::TopologyArcRecord arc{};
            arc.neighbor = neighbor;
            arc.edge = edge;
            arc.flags = flags;
            arcs[checked_size(cursors[source]++, "too many TOPOLOGY CSR arcs")] = arc;
        }

        std::uint8_t topology_source_sign(std::uint8_t orientation) noexcept
        {
            return static_cast<std::uint8_t>(orientation & 1u);
        }

        std::uint8_t topology_target_sign(std::uint8_t orientation) noexcept
        {
            return static_cast<std::uint8_t>((orientation & 2u) == 0 ? 1u : 0u);
        }

        std::uint8_t component_edge_orientation(const std::uint8_t *orientations,
                                                std::uint32_t edge) noexcept
        {
            return orientations == nullptr ? 0u : orientations[edge];
        }

        void
        build_topology_graph_columns(topov::TopologyViewData &data, const gfa_wide::Graph &graph,
                                     const std::uint64_t *local_to_global, std::uint32_t node_count,
                                     const std::uint32_t *sources, const std::uint32_t *targets,
                                     const std::uint8_t *orientations, std::uint32_t edge_count)
        {
            data.nodes.assign(node_count, topov::TopologyNodeRecord{});
            data.edges.clear();
            data.edges.reserve(edge_count);
            data.csr_offsets.assign(static_cast<std::size_t>(node_count) + 1u, 0u);

            const std::uint64_t trash_begin = graph.trash_node_begin;
            if (trash_begin != std::numeric_limits<std::uint64_t>::max())
            {
                for (std::uint32_t node = 0; node < node_count; ++node)
                {
                    if (local_to_global[node] >= trash_begin)
                    {
                        data.nodes[node].flags |= topov::node_trash_flag;
                    }
                }
            }

            std::vector<std::uint8_t> degree_mask(node_count, 0u);
            for (std::uint32_t edge = 0; edge < edge_count; ++edge)
            {
                const std::uint32_t source = sources[edge];
                const std::uint32_t target = targets[edge];
                const std::uint8_t orientation = component_edge_orientation(orientations, edge);
                if (source >= node_count || target >= node_count || orientation > 3u)
                {
                    throw std::runtime_error("invalid TOPOLOGY edge column");
                }
                degree_mask[source] |=
                    static_cast<std::uint8_t>(1u << topology_source_sign(orientation));
                degree_mask[target] |=
                    static_cast<std::uint8_t>(1u << topology_target_sign(orientation));
                topov::TopologyEdgeRecord record{};
                record.source = source;
                record.target = target;
                record.source_edge_id = edge;
                record.orientation = orientation;
                data.edges.push_back(record);
                ++data.csr_offsets[static_cast<std::size_t>(source) + 1u];
                ++data.csr_offsets[static_cast<std::size_t>(target) + 1u];
            }

            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                const bool trash = (data.nodes[node].flags & topov::node_trash_flag) != 0;
                if (!trash && degree_mask[node] != 3u)
                {
                    data.nodes[node].flags |= topov::node_tip_flag;
                }
            }

            std::partial_sum(data.csr_offsets.begin(), data.csr_offsets.end(),
                             data.csr_offsets.begin());
            data.csr_arcs.resize(
                checked_size(checked_multiply(edge_count, 2, "too many TOPOLOGY CSR arcs"),
                             "too many TOPOLOGY CSR arcs"));
            std::vector<std::uint64_t> cursors = data.csr_offsets;
            for (std::uint32_t edge = 0; edge < edge_count; ++edge)
            {
                const auto &record = data.edges[edge];
                if (record.source == record.target)
                {
                    data.flags |= topov::has_self_loop_incidences_flag;
                    append_topology_arc(data.csr_arcs, cursors, record.source, record.target, edge,
                                        topov::arc_self_loop_first_flag);
                    append_topology_arc(data.csr_arcs, cursors, record.source, record.target, edge,
                                        topov::arc_self_loop_second_flag);
                }
                else
                {
                    append_topology_arc(data.csr_arcs, cursors, record.source, record.target, edge,
                                        0u);
                    append_topology_arc(data.csr_arcs, cursors, record.target, record.source, edge,
                                        0u);
                }
            }
        }

        template <class Draft>
        void build_topology_view_from_local_graph(
            const gfa_wide::Graph &graph, const std::uint64_t *local_to_global,
            std::uint32_t node_count, const std::uint32_t *sources, const std::uint32_t *targets,
            const std::uint8_t *orientations, std::uint32_t edge_count, const SpqrBCTreeFFI *bc,
            const std::vector<Draft> &drafts, topov::TopologyViewData &data)
        {
            data = topov::TopologyViewData{};
            build_topology_graph_columns(data, graph, local_to_global, node_count, sources, targets,
                                         orientations, edge_count);

            std::uint32_t raw_cut_count = 0;
            const std::uint32_t *cut_vertices = spqr_bc_cut_vertices(bc, &raw_cut_count);
            if (raw_cut_count != 0 && cut_vertices == nullptr)
            {
                throw std::runtime_error("TOPOLOGY cut vertices are missing");
            }

            topov::TopologyComponentRecord component{};
            component.node_begin = 0;
            component.node_end = node_count;
            component.edge_begin = 0;
            component.edge_end = edge_count;
            component.block_begin = 0;
            component.block_end = drafts.size();
            component.cut_begin = 0;
            component.cut_end = raw_cut_count;
            data.components.push_back(component);

            std::unordered_map<std::uint32_t, std::uint32_t> cut_index;
            cut_index.reserve(static_cast<std::size_t>(raw_cut_count) * 2u);
            std::vector<std::vector<topov::TopologyCutIncidenceRecord>> cut_incidences(
                raw_cut_count);
            for (std::uint32_t cut = 0; cut < raw_cut_count; ++cut)
            {
                const std::uint32_t node = cut_vertices[cut];
                if (node >= node_count)
                {
                    throw std::runtime_error("TOPOLOGY cut vertex is outside its component");
                }
                const auto inserted = cut_index.emplace(node, cut);
                if (!inserted.second)
                {
                    throw std::runtime_error("TOPOLOGY cut vertex is repeated");
                }
                data.nodes[node].flags |= topov::node_cut_flag;
            }

            data.flags |= topov::has_snarl_ready_node_metadata_flag;
            if (!drafts.empty())
                data.flags |= topov::has_block_node_degree_codes_flag;
            for (auto &node_record : data.nodes)
            {
                node_record.reserved = topov::node_snarl_ready_valid_mask;
            }

            std::vector<std::vector<std::uint8_t>> block_node_sign_flags(drafts.size());
            data.blocks.reserve(drafts.size());
            for (std::uint32_t block_index = 0; block_index < drafts.size(); ++block_index)
            {
                const Draft &draft = drafts[block_index];
                topov::TopologyBlockRecord block{};
                block.block = block_index;
                block.component = 0;
                block.node_begin = data.block_nodes.size();
                for (std::size_t local = 0; local < draft.nodes.size(); ++local)
                {
                    const std::uint32_t node = draft.nodes[local];
                    if (node >= node_count)
                    {
                        throw std::runtime_error("TOPOLOGY block node is outside its component");
                    }
                    data.block_nodes.push_back(node);
                    data.block_node_degree_codes.push_back(0u);
                    const auto cut = cut_index.find(node);
                    if (cut != cut_index.end())
                    {
                        topov::TopologyCutIncidenceRecord incidence{};
                        incidence.block = block_index;
                        incidence.block_local =
                            checked_u32(local, "too many TOPOLOGY block-local nodes");
                        cut_incidences[cut->second].push_back(incidence);
                    }
                }
                block.node_end = data.block_nodes.size();

                if (draft.input_edges.size() != draft.input_local_endpoints.size())
                {
                    throw std::runtime_error("TOPOLOGY block input order is inconsistent");
                }
                block.input_edge_begin = data.block_input_edge_ids.size();
                const std::uint32_t block_nodes =
                    checked_u32(draft.nodes.size(), "too many TOPOLOGY block nodes");
                auto &node_sign_flags = block_node_sign_flags[block_index];
                node_sign_flags.assign(draft.nodes.size(), 0u);
                auto increment_block_degree = [&](std::uint32_t local, std::uint8_t sign)
                {
                    const std::size_t pos =
                        checked_size(block.node_begin + local, "TOPOLOGY block degree offset");
                    std::uint8_t &code = data.block_node_degree_codes[pos];
                    if (sign == 0u)
                    {
                        std::uint8_t plus = topov::decode_block_node_degree_plus(code);
                        if (plus < topov::block_node_degree_saturated_max)
                        {
                            ++plus;
                        }
                        code = static_cast<std::uint8_t>(
                            (code &
                             static_cast<std::uint8_t>(~topov::block_node_degree_plus_mask)) |
                            plus);
                    }
                    else
                    {
                        std::uint8_t minus = topov::decode_block_node_degree_minus(code);
                        if (minus < topov::block_node_degree_saturated_max)
                        {
                            ++minus;
                        }
                        code = static_cast<std::uint8_t>(
                            (code &
                             static_cast<std::uint8_t>(~topov::block_node_degree_minus_mask)) |
                            static_cast<std::uint8_t>(minus
                                                      << topov::block_node_degree_minus_shift));
                    }
                };
                for (std::size_t i = 0; i < draft.input_edges.size(); ++i)
                {
                    const std::uint32_t edge = draft.input_edges[i];
                    if (edge >= edge_count)
                    {
                        throw std::runtime_error(
                            "TOPOLOGY block input edge is outside its component");
                    }
                    const GraphEdgeRecord &endpoint = draft.input_local_endpoints[i];
                    if (endpoint.src >= block_nodes || endpoint.dst >= block_nodes)
                    {
                        throw std::runtime_error(
                            "TOPOLOGY block input endpoint is outside its block");
                    }
                    data.block_input_edge_ids.push_back(edge);
                    const std::uint8_t orientation = component_edge_orientation(orientations, edge);
                    data.block_input_orientations.push_back(orientation);
                    const std::uint8_t source_sign = topology_source_sign(orientation);
                    const std::uint8_t target_sign = topology_target_sign(orientation);
                    node_sign_flags[endpoint.src] |= static_cast<std::uint8_t>(1u << source_sign);
                    node_sign_flags[endpoint.dst] |= static_cast<std::uint8_t>(1u << target_sign);
                    increment_block_degree(endpoint.src, source_sign);
                    increment_block_degree(endpoint.dst, target_sign);
                    topov::TopologyEndpointRecord out{};
                    out.source = endpoint.src;
                    out.target = endpoint.dst;
                    data.block_input_endpoints.push_back(out);
                }
                block.input_edge_end = data.block_input_edge_ids.size();
                data.blocks.push_back(block);
            }

            data.cuts.reserve(raw_cut_count);
            for (std::uint32_t cut = 0; cut < raw_cut_count; ++cut)
            {
                topov::TopologyCutRecord record{};
                record.node = cut_vertices[cut];
                record.component = 0;
                record.incidence_begin = data.cut_incidences.size();
                data.cut_incidences.insert(data.cut_incidences.end(), cut_incidences[cut].begin(),
                                           cut_incidences[cut].end());
                record.incidence_end = data.cut_incidences.size();
                data.cuts.push_back(record);

                std::uint32_t bad_count = 0;
                std::uint32_t last_bad_block = topov::invalid_id;
                for (const auto &incidence : cut_incidences[cut])
                {
                    if (incidence.block >= block_node_sign_flags.size())
                    {
                        throw std::runtime_error("TOPOLOGY cut incidence block is invalid");
                    }
                    const auto &flags = block_node_sign_flags[incidence.block];
                    if (incidence.block_local >= flags.size())
                    {
                        throw std::runtime_error("TOPOLOGY cut incidence local node is invalid");
                    }
                    if ((flags[incidence.block_local] & 3u) == 3u)
                    {
                        if (bad_count != std::numeric_limits<std::uint32_t>::max())
                        {
                            ++bad_count;
                        }
                        last_bad_block = incidence.block;
                    }
                }
                std::uint32_t bad_class = 0;
                std::uint32_t encoded_last_bad = 0;
                if (bad_count == 1u)
                {
                    bad_class = 1u;
                    if (last_bad_block > topov::node_snarl_ready_last_bad_mask)
                    {
                        throw std::runtime_error(
                            "TOPOLOGY last bad block exceeds packed metadata range");
                    }
                    encoded_last_bad = last_bad_block;
                }
                else if (bad_count > 1u)
                {
                    bad_class = 2u;
                }
                data.nodes[record.node].reserved =
                    topov::node_snarl_ready_valid_mask |
                    (bad_class << topov::node_snarl_ready_bad_class_shift) | encoded_last_bad;
            }
        }

        template <class Function>
        void parallel_ranges(std::size_t count, std::uint32_t threads, Function &&function)
        {
            const std::size_t workers =
                std::max<std::size_t>(1, std::min<std::size_t>(threads, count));
            if (workers == 1)
            {
                function(0, count);
                return;
            }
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

            // stable order is (first, second, edge index)
            // small blocks use a plain sort instead of 65536 radix bins per pass
            if (count <= 4096)
            {
                std::vector<std::uint64_t> order(count);
                std::iota(order.begin(), order.end(), std::uint64_t{0});
                std::sort(order.begin(), order.end(),
                          [&](auto left, auto right)
                          {
                              const auto a = pair_at(left);
                              const auto b = pair_at(right);
                              if (a.first != b.first)
                                  return a.first < b.first;
                              if (a.second != b.second)
                                  return a.second < b.second;
                              return left < right;
                          });
                return order;
            }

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

        template <class PairAt, class Consume, class Observe>
        void with_sorted_node_pairs(std::size_t edges, std::size_t nodes,
                                    std::uint64_t fallback_node_domain, std::uint32_t threads,
                                    const PairAt &pair_at, const Consume &consume,
                                    const Observe &observe)
        {
            if (detail::use_compact_edge_order(edges, nodes, threads))
            {
                if (edges - 1 <= std::numeric_limits<std::uint32_t>::max())
                {
                    const auto order = detail::sort_compact_edge_order<detail::CompactEdgeIndex>(
                        edges, pair_at, observe);
                    consume([&](std::size_t i) { return order[i].get(); });
                }
                else
                {
                    const auto order = detail::sort_compact_edge_order<detail::PackedWideEdgeIndex>(
                        edges, pair_at, observe);
                    consume([&](std::size_t i) { return order[i].get(); });
                }
            }
            else
            {
                constexpr std::uint64_t max_packed_node = (std::uint64_t{1} << 40) - 1;
                const auto order = sort_by_node_pair(
                    edges, threads, fallback_node_domain > max_packed_node, pair_at);
                consume([&](std::size_t i) { return order[i]; });
            }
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
            std::vector<std::uint8_t> multi;
            const auto mark_parallel = [&](const auto &index_at)
            {
                multi.resize(edge_count);
                for (std::size_t first = 0; first < edge_count;)
                {
                    const auto pair = pair_at(index_at(first));
                    std::size_t last = first + 1;
                    while (last < edge_count && pair_at(index_at(last)) == pair)
                        ++last;
                    if (last - first > 1)
                        for (std::size_t i = first; i < last; ++i)
                            multi[index_at(i)] = 1;
                    first = last;
                }
            };
            with_sorted_node_pairs(edge_count,
                                   checked_size(graph.node_count(), "too many graph nodes"),
                                   graph.node_count(), threads, pair_at, mark_parallel, [] {});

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
            gfa_wide::EdgeColumns edges;
            const auto emit_unique = [&](const auto &index_at)
            {
                std::size_t unique_count = 0;
                for (std::size_t i = 0; i < candidate_count; ++i)
                    if (i == 0 || !(pair_at(index_at(i)) == pair_at(index_at(i - 1))))
                        ++unique_count;
                edges.resize(unique_count, output_nodes == 0 ? 0 : output_nodes - 1);
                std::size_t output = 0;
                for (std::size_t i = 0; i < candidate_count; ++i)
                {
                    if (i != 0 && pair_at(index_at(i)) == pair_at(index_at(i - 1)))
                        continue;
                    const auto pair = pair_at(index_at(i));
                    edges.source[output] = pair.first;
                    edges.target[output] = pair.second;
                    edges.orientation[output++] = 0;
                }
            };
            with_sorted_node_pairs(candidate_count,
                                   checked_size(output_nodes, "too many oriented nodes"),
                                   output_nodes, threads, pair_at, emit_unique, [] {});
            candidates.clear();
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

        void build_block_tail(const SpqrBCTreeFFI *bc, std::uint32_t block, BlockDraft &draft,
                              const std::vector<std::uint32_t> &sources,
                              const std::vector<std::uint32_t> &targets,
                              std::string_view profile, bool capture_spqr_view,
                              bool skip_legacy_tree_payload);

        BlockDraft build_block(const SpqrBCTreeFFI *bc, std::uint32_t block,
                               const std::uint32_t *component_sources,
                               const std::uint32_t *component_targets, std::string_view profile,
                               bool capture_spqr_view, bool skip_legacy_tree_payload)
        {
            (void)skip_legacy_tree_payload;
            OptionalPhaseMemScope phase_mark("spqri/create/build_block_total");
            std::uint32_t node_count = 0;
            std::uint32_t edge_count = 0;
            const std::uint32_t *nodes = spqr_bc_block_nodes(bc, block, &node_count);
            const std::uint32_t *edges = spqr_bc_block_edges(bc, block, &edge_count);

            BlockDraft draft;
            if (capture_spqr_view)
            {
                draft.spqr_view_block = make_empty_spqr_view_block(block);
            }
            draft.nodes.assign(nodes, nodes + node_count);

            std::vector<std::uint32_t> sources(edge_count);
            std::vector<std::uint32_t> targets(edge_count);
            draft.input_edges.reserve(edge_count);
            draft.input_orientations.reserve(edge_count);
            draft.input_local_endpoints.reserve(edge_count);

            std::uint32_t max_block_node = 0;
            for (std::uint32_t i = 0; i < node_count; ++i)
            {
                max_block_node = std::max(max_block_node, nodes[i]);
            }
            constexpr std::uint32_t invalid_local_node = std::numeric_limits<std::uint32_t>::max();
            const bool dense_lookup = node_count >= (1u << 20) &&
                                      max_block_node < std::numeric_limits<std::uint32_t>::max() &&
                                      static_cast<std::uint64_t>(max_block_node) + 1u <=
                                          static_cast<std::uint64_t>(node_count) * 2u;
            if (dense_lookup)
            {
                std::vector<std::uint32_t> local(static_cast<std::size_t>(max_block_node) + 1u,
                                                 invalid_local_node);
                for (std::uint32_t i = 0; i < node_count; ++i)
                    local[nodes[i]] = i;
                for (std::uint32_t i = 0; i < edge_count; ++i)
                {
                    const std::uint32_t edge = edges[i];
                    const std::uint32_t source = component_sources[edge];
                    const std::uint32_t target = component_targets[edge];
                    if (source > max_block_node || target > max_block_node ||
                        local[source] == invalid_local_node || local[target] == invalid_local_node)
                    {
                        throw std::runtime_error(
                            "BC-tree block edge endpoint is outside its block");
                    }
                    sources[i] = local[source];
                    targets[i] = local[target];
                    draft.input_edges.push_back(edge);
                    draft.input_orientations.push_back(1u);
                    draft.input_local_endpoints.push_back(GraphEdgeRecord{sources[i], targets[i]});
                }
            }
            else
            {
                std::unordered_map<std::uint32_t, std::uint32_t> local;
                local.reserve(static_cast<std::size_t>(node_count) * 2);
                for (std::uint32_t i = 0; i < node_count; ++i)
                    local.emplace(nodes[i], i);
                for (std::uint32_t i = 0; i < edge_count; ++i)
                {
                    const std::uint32_t edge = edges[i];
                    sources[i] = local.at(component_sources[edge]);
                    targets[i] = local.at(component_targets[edge]);
                    draft.input_edges.push_back(edge);
                    draft.input_orientations.push_back(1u);
                    draft.input_local_endpoints.push_back(GraphEdgeRecord{sources[i], targets[i]});
                }
            }

            build_block_tail(bc, block, draft, sources, targets, profile, capture_spqr_view,
                             skip_legacy_tree_payload);
            return draft;
        }

        // Finish the caller-owned draft after its inputs are built, preserving NRVO in the caller.
        void build_block_tail(const SpqrBCTreeFFI *bc, std::uint32_t block, BlockDraft &draft,
                              const std::vector<std::uint32_t> &sources,
                              const std::vector<std::uint32_t> &targets,
                              std::string_view profile, bool capture_spqr_view,
                              bool skip_legacy_tree_payload)
        {
            std::uint32_t node_count = 0;
            std::uint32_t edge_count = 0;
            const std::uint32_t *nodes = spqr_bc_block_nodes(bc, block, &node_count);
            const std::uint32_t *edges = spqr_bc_block_edges(bc, block, &edge_count);
            if (sources.size() != edge_count || targets.size() != edge_count ||
                draft.nodes.size() != node_count)
            {
                throw std::runtime_error("BC-tree block input binding differs");
            }
            if (draft.input_edges.size() != edge_count ||
                draft.input_orientations.size() != edge_count ||
                draft.input_local_endpoints.size() != edge_count)
            {
                throw std::runtime_error("BC-tree block input-edge order is incomplete");
            }

            if (node_count < 3 || edge_count < 2)
            {
                draft.loose_edges.assign(edges, edges + edge_count);
                return;
            }

            const std::string canonical_profile = canonical_graph_profile(profile);
            const bool use_wide_sp_reduction =
                capture_spqr_view &&
                (graph_profile_is_raw_or_parallel_subdivided(canonical_profile) ||
                 graph_profile_is_oriented_bidirected(canonical_profile));
            std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter> compression_handle;
            bool use_compression_bridge = false;
            const bool trace_observed_spqr_block = false && edge_count > 1000000u;
            if (use_wide_sp_reduction)
            {
                const auto compression_begin = std::chrono::steady_clock::now();
                compression_handle =
                    make_local_sp_reduction_handle(node_count, draft.input_local_endpoints);
                if (trace_observed_spqr_block)
                {
                    std::cerr << "[spqri-observer] block=" << block
                              << " phase=make_local_sp_reduction_handle seconds="
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               compression_begin)
                                     .count()
                              << " handle=" << static_cast<int>(compression_handle != nullptr)
                              << '\n';
                }
                if (compression_handle)
                {
                    draft.spqr_view_block.input_edge_count =
                        checked_u32(draft.input_edges.size(), "too many SPQRVIEW input edges");
                    if (capture_spqr_view && skip_legacy_tree_payload &&
                        can_persist_compact_without_sp_reduction_snapshot(
                            draft.spqr_view_block, node_count, draft.input_edges,
                            draft.input_local_endpoints, compression_handle.get()))
                    {
                        auto compact = spqrv::CompactSpqrTree::bind_handle(
                            block, edge_count, compression_handle.release());
                        draft.spqr_view_block = make_spqr_view_block_from_compact_tree(
                            block, edge_count, compact, {},
                            graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
                        return;
                    }
                    const auto snapshot_begin = std::chrono::steady_clock::now();
                    const bool snapshot_added = add_sp_reduction_snapshot_to_spqr_view(
                        draft.spqr_view_block, node_count, draft.input_edges,
                        draft.input_local_endpoints, true, compression_handle.get());
                    if (trace_observed_spqr_block)
                    {
                        std::cerr << "[spqri-observer] block=" << block
                                  << " phase=add_sp_reduction_snapshot seconds="
                                  << std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - snapshot_begin)
                                         .count()
                                  << " added=" << static_cast<int>(snapshot_added) << '\n';
                    }
                    if (snapshot_added)
                    {
                        if (draft.spqr_view_block.sp_reduction_stats.size() != 1u)
                        {
                            throw std::runtime_error(
                                "SPQRVIEW compression snapshot stats are missing");
                        }
                        const auto &reduction_stats =
                            draft.spqr_view_block.sp_reduction_stats.front();
                        const bool has_residual_header =
                            !draft.spqr_view_block.sp_reduction_core_tree_header.empty();
                        const bool residual_core_inverse_ready =
                            draft.spqr_view_block.sp_reduction_core_node_inv.empty() ||
                            draft.spqr_view_block.sp_reduction_core_node_inv.size() ==
                                static_cast<std::size_t>(reduction_stats.input_nodes) ||
                            draft.spqr_view_block.sp_reduction_core_node_inv.size() ==
                                draft.spqr_view_block.sp_reduction_core_nodes.size();
                        const bool residual_core_ready =
                            has_residual_header &&
                            draft.spqr_view_block.sp_reduction_core_tree_header.front().root !=
                                spqrv::invalid_id &&
                            draft.spqr_view_block.sp_reduction_core_tree_header.front()
                                    .node_count != 0 &&
                            draft.spqr_view_block.sp_reduction_core_tree_node_types.size() ==
                                static_cast<std::size_t>(
                                    draft.spqr_view_block.sp_reduction_core_tree_header.front()
                                        .node_count) &&
                            reduction_stats.core_edges_count != 0u &&
                            !draft.spqr_view_block.sp_reduction_core_nodes.empty() &&
                            residual_core_inverse_ready;
                        use_compression_bridge =
                            reduction_stats.macro_count != 0 &&
                            (reduction_stats.fully_sp_reducible != 0 || residual_core_ready);
                    }
                }
            }

            if (!use_compression_bridge)
            {
                compression_handle.reset();
                // The SP reduction may give no usable tree. Then drop its marker and use the tree built below
                clear_sp_reduction_snapshot(draft.spqr_view_block);
            }

            // fast path. Skip rebuilding the full tree, because the saved S/P reduction already has its data
            if (capture_spqr_view && skip_legacy_tree_payload && use_compression_bridge &&
                compression_handle)
            {
                // Store the data needed to walk the tree, not steps to rebuild it at load time
                auto compact = spqrv::CompactSpqrTree::bind_handle(block, edge_count,
                                                                   compression_handle.release());
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.spqr_view_block = make_spqr_view_block_from_compact_tree(
                    block, edge_count, compact, {},
                    graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
                return;
            }

            spqr_ffi::GraphPtr graph(
                spqr_graph_from_arrays(node_count, sources.data(), targets.data(), edge_count));
            if (!graph)
                throw std::runtime_error("cannot build local SPQR graph");
            OptionalPhaseMemScope spqr_build_mark("spqri/create/spqr_backend_build");
            const auto build_generic_result = [&]()
            {
                return graph_profile_is_parallel_subdivided(canonical_profile)
                           ? spqr_ffi::build_spqr_no_multi_edges(graph.get())
                           : spqr_ffi::build_spqr(graph.get());
            };
            spqr_ffi::SpqrResultPtr result;
            if (use_compression_bridge)
            {
                result.reset(sp_compress_handle_reconstruct_graph_ffi(compression_handle.release(),
                                                                      graph.get()));
            }
            if (!result)
            {
                result = build_generic_result();
            }
            if (!result)
            {
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.loose_edges.assign(edges, edges + edge_count);
                return;
            }

            const SpqrTree *tree = spqr_result_tree(result.get());
            if (tree == nullptr)
            {
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.loose_edges.assign(edges, edges + edge_count);
                return;
            }
            const std::uint32_t tree_count = spqr_tree_len(tree);
            if (tree_count == 0)
            {
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.loose_edges.assign(edges, edges + edge_count);
                return;
            }
            if (capture_spqr_view)
            {
                draft.spqr_view_block = make_spqr_view_block_from_tree(
                    block, checked_u32(draft.input_edges.size(), "too many SPQRVIEW input edges"),
                    tree, std::move(draft.spqr_view_block),
                    graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
            }
            draft.tree_nodes.resize(tree_count);
            std::vector<std::uint8_t> assigned(edge_count, 0);

            OptionalPhaseMemScope inner_tree_mark("spqri/create/inner_index_tree_draft");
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
            return;
        }

        BlockDraft prepare_block_input(const SpqrBCTreeFFI *bc, std::uint32_t block,
                                       const std::uint32_t *component_sources,
                                       const std::uint32_t *component_targets)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/prepare_block_input");
            std::uint32_t node_count = 0;
            std::uint32_t edge_count = 0;
            const std::uint32_t *nodes = spqr_bc_block_nodes(bc, block, &node_count);
            const std::uint32_t *edges = spqr_bc_block_edges(bc, block, &edge_count);

            BlockDraft draft;
            draft.nodes.assign(nodes, nodes + node_count);

            std::vector<std::uint32_t> sources(edge_count);
            std::vector<std::uint32_t> targets(edge_count);
            draft.input_edges.reserve(edge_count);
            draft.input_orientations.reserve(edge_count);
            draft.input_local_endpoints.reserve(edge_count);

            std::uint32_t max_block_node = 0;
            for (std::uint32_t i = 0; i < node_count; ++i)
            {
                max_block_node = std::max(max_block_node, nodes[i]);
            }
            constexpr std::uint32_t invalid_local_node = std::numeric_limits<std::uint32_t>::max();
            const bool dense_lookup = node_count >= (1u << 20) &&
                                      max_block_node < std::numeric_limits<std::uint32_t>::max() &&
                                      static_cast<std::uint64_t>(max_block_node) + 1u <=
                                          static_cast<std::uint64_t>(node_count) * 2u;
            if (dense_lookup)
            {
                std::vector<std::uint32_t> local(static_cast<std::size_t>(max_block_node) + 1u,
                                                 invalid_local_node);
                for (std::uint32_t i = 0; i < node_count; ++i)
                    local[nodes[i]] = i;
                for (std::uint32_t i = 0; i < edge_count; ++i)
                {
                    const std::uint32_t edge = edges[i];
                    const std::uint32_t source = component_sources[edge];
                    const std::uint32_t target = component_targets[edge];
                    if (source > max_block_node || target > max_block_node ||
                        local[source] == invalid_local_node || local[target] == invalid_local_node)
                    {
                        throw std::runtime_error(
                            "BC-tree block edge endpoint is outside its block");
                    }
                    sources[i] = local[source];
                    targets[i] = local[target];
                    draft.input_edges.push_back(edge);
                    draft.input_orientations.push_back(1u);
                    draft.input_local_endpoints.push_back(GraphEdgeRecord{sources[i], targets[i]});
                }
            }
            else
            {
                std::unordered_map<std::uint32_t, std::uint32_t> local;
                local.reserve(static_cast<std::size_t>(node_count) * 2);
                for (std::uint32_t i = 0; i < node_count; ++i)
                    local.emplace(nodes[i], i);
                for (std::uint32_t i = 0; i < edge_count; ++i)
                {
                    const std::uint32_t edge = edges[i];
                    sources[i] = local.at(component_sources[edge]);
                    targets[i] = local.at(component_targets[edge]);
                    draft.input_edges.push_back(edge);
                    draft.input_orientations.push_back(1u);
                    draft.input_local_endpoints.push_back(GraphEdgeRecord{sources[i], targets[i]});
                }
            }

            if (draft.input_edges.size() != edge_count ||
                draft.input_orientations.size() != edge_count ||
                draft.input_local_endpoints.size() != edge_count)
            {
                throw std::runtime_error("BC-tree block input-edge order is incomplete");
            }

            return draft;
        }

        BlockDraft build_block_from_prepared_input(const SpqrBCTreeFFI *bc, std::uint32_t block,
                                                   BlockInputDraft &&input,
                                                   std::string_view profile, bool capture_spqr_view,
                                                   bool skip_legacy_tree_payload)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/build_block_total");
            BlockDraft draft;
            if (capture_spqr_view)
            {
                draft.spqr_view_block = make_empty_spqr_view_block(block);
            }
            draft.nodes = std::move(input.nodes);
            draft.input_edges = std::move(input.input_edges);
            draft.input_local_endpoints = std::move(input.input_local_endpoints);
            draft.input_orientations.assign(draft.input_edges.size(), 1u);
            std::vector<std::uint32_t> sources(draft.input_local_endpoints.size());
            std::vector<std::uint32_t> targets(draft.input_local_endpoints.size());
            for (std::size_t i = 0; i < draft.input_local_endpoints.size(); ++i)
            {
                sources[i] = draft.input_local_endpoints[i].src;
                targets[i] = draft.input_local_endpoints[i].dst;
            }
            build_block_tail(bc, block, draft, sources, targets, profile, capture_spqr_view,
                             skip_legacy_tree_payload);
            return draft;
        }

        void prepare_transient_dir_spqr_catalogue_layout(const SpqrBCTreeFFI *bc,
                                                         std::uint32_t block_count,
                                                         std::uint32_t arc_count,
                                                         splitv::SplitGraphData &graph)
        {
            if (!graph.components.empty() || !graph.blocks.empty() ||
                !graph.block_vertices.empty() || !graph.block_arcs.empty())
            {
                throw std::invalid_argument(
                    "DIRSPQR transient block catalogue is already populated");
            }

            graph.blocks.resize(block_count);
            std::uint64_t vertex_cursor = 0;
            std::uint64_t arc_cursor = 0;
            for (std::uint32_t block = 0; block < block_count; ++block)
            {
                std::uint32_t node_count = 0;
                std::uint32_t edge_count = 0;
                const std::uint32_t *nodes = spqr_bc_block_nodes(bc, block, &node_count);
                const std::uint32_t *edges = spqr_bc_block_edges(bc, block, &edge_count);
                if (node_count == 0u || edge_count == 0u || nodes == nullptr || edges == nullptr)
                {
                    throw std::runtime_error("invalid DIRSPQR transient BC block");
                }
                auto &output = graph.blocks[block];
                output.component = 0u;
                output.spqr_block = block;
                output.vertex_begin = vertex_cursor;
                vertex_cursor = checked_add(vertex_cursor, node_count,
                                            "too many DIRSPQR transient block vertices");
                output.vertex_end = vertex_cursor;
                output.arc_begin = arc_cursor;
                arc_cursor =
                    checked_add(arc_cursor, edge_count, "too many DIRSPQR transient block arcs");
                output.arc_end = arc_cursor;
            }
            if (arc_cursor != arc_count)
            {
                throw std::runtime_error("DIRSPQR transient BC edge catalogue is incomplete");
            }
            graph.block_vertices.resize(
                checked_size(vertex_cursor, "too many DIRSPQR transient block vertices"));
            graph.block_arcs.resize(
                checked_size(arc_cursor, "too many DIRSPQR transient block arcs"));
            splitv::SplitComponentRecord component{};
            component.vertex_end = graph.vertex_degrees.size();
            component.arc_end = graph.arcs.size();
            component.block_end = graph.blocks.size();
            graph.components.push_back(component);
        }

        void write_transient_dir_spqr_block(const BlockDraft &draft, std::uint32_t block_id,
                                            std::uint32_t arc_count, splitv::SplitGraphData &graph)
        {
            if (block_id >= graph.blocks.size())
            {
                throw std::runtime_error("DIRSPQR transient block id is outside its catalogue");
            }
            const auto &output = graph.blocks[block_id];
            const std::uint64_t local_vertex_count = output.vertex_end - output.vertex_begin;
            const std::uint64_t local_arc_count = output.arc_end - output.arc_begin;
            if (output.component != 0u || output.spqr_block != block_id ||
                output.vertex_end > graph.block_vertices.size() ||
                output.arc_end > graph.block_arcs.size() ||
                draft.nodes.size() != local_vertex_count ||
                draft.input_edges.size() != local_arc_count ||
                draft.input_edges.size() != draft.input_local_endpoints.size())
            {
                throw std::runtime_error("invalid DIRSPQR transient block input");
            }

            for (std::size_t local = 0; local < draft.nodes.size(); ++local)
            {
                const std::uint32_t node = draft.nodes[local];
                if (node >= graph.vertex_degrees.size())
                {
                    throw std::runtime_error(
                        "DIRSPQR transient block node is outside the split graph");
                }
                auto &vertex = graph.block_vertices[checked_size(
                    output.vertex_begin + local, "DIRSPQR transient block vertex offset")];
                vertex.split_vertex = node;
                vertex.local_in = 0u;
                vertex.local_out = 0u;
            }
            for (std::size_t position = 0; position < draft.input_edges.size(); ++position)
            {
                const std::uint32_t arc_id = draft.input_edges[position];
                const auto &endpoints = draft.input_local_endpoints[position];
                if (arc_id >= arc_count || endpoints.src >= local_vertex_count ||
                    endpoints.dst >= local_vertex_count)
                {
                    throw std::runtime_error("invalid DIRSPQR transient block arc");
                }
                auto &arc = graph.block_arcs[checked_size(output.arc_begin + position,
                                                          "DIRSPQR transient block arc offset")];
                arc.source = endpoints.src;
                arc.target = endpoints.dst;
                arc.arc = arc_id;
                auto &source_vertex = graph.block_vertices[checked_size(
                    output.vertex_begin + endpoints.src, "DIRSPQR transient block source offset")];
                auto &target_vertex = graph.block_vertices[checked_size(
                    output.vertex_begin + endpoints.dst, "DIRSPQR transient block target offset")];
                if (source_vertex.local_out == std::numeric_limits<std::uint32_t>::max() ||
                    target_vertex.local_in == std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::overflow_error("DIRSPQR transient block degree overflow");
                }
                ++source_vertex.local_out;
                ++target_vertex.local_in;
            }
        }

        BlockDraft build_block_spqr(std::uint32_t worker_index, std::uint32_t block,
                                    std::string_view profile, bool capture_spqr_view,
                                    bool skip_legacy_tree_payload, bool capture_compact_plan,
                                    BlockDraft draft, const topov::TopologyViewData *topology,
                                    const topov::MappedTopologyView *validated_topology,
                                    const LiveSpqrBlockObserver *observer,
                                    std::atomic<std::uint64_t> *observer_callback_count)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/build_block_spqr");
            const std::uint32_t node_count =
                checked_u32(draft.nodes.size(), "too many prepared SPQR block nodes");
            const std::uint32_t edge_count =
                checked_u32(draft.input_edges.size(), "too many prepared SPQR block edges");
            const std::uint32_t *nodes = draft.nodes.data();
            const std::uint32_t *edges = draft.input_edges.data();
            if (topology != nullptr)
            {
                if (block >= topology->blocks.size())
                {
                    throw std::runtime_error("prepared SPQR block is missing from TOPOLOGY");
                }
                const auto &topology_block = topology->blocks[block];
                if (topology_block.block != block ||
                    topology_block.node_end - topology_block.node_begin != node_count ||
                    topology_block.input_edge_end - topology_block.input_edge_begin != edge_count)
                {
                    throw std::runtime_error("prepared SPQR block disagrees with TOPOLOGY");
                }
            }
            const bool capture_spqr_snapshot = capture_spqr_view || observer != nullptr;
            const bool materialize_spqr_view = capture_spqr_snapshot || capture_compact_plan;
            if (capture_spqr_snapshot)
            {
                draft.spqr_view_block = make_empty_spqr_view_block(block);
            }
            if (draft.input_local_endpoints.size() != edge_count)
            {
                throw std::runtime_error("prepared SPQR block endpoints are incomplete");
            }
            const auto observe = [&](const spqrv::BorrowedSpqrTree *view)
            {
                if (observer != nullptr)
                {
                    if (validated_topology == nullptr || observer_callback_count == nullptr)
                    {
                        throw std::logic_error(
                            "TOPVIEW observer is missing its validated shard facade");
                    }
                    (*observer)(worker_index, block, view, *validated_topology);
                    observer_callback_count->fetch_add(1u, std::memory_order_relaxed);
                }
            };

            if (node_count < 3 || edge_count < 2)
            {
                observe(nullptr);
                if (skip_legacy_tree_payload)
                {
                    return draft;
                }
                draft.loose_edges.assign(edges, edges + edge_count);
                return draft;
            }

            const std::string canonical_profile = canonical_graph_profile(profile);
            if (observer != nullptr && !capture_spqr_view && skip_legacy_tree_payload &&
                construction_sp_reduction.load(std::memory_order_relaxed) &&
                edge_count <= 0x80000000u &&
                graph_profile_is_raw_or_parallel_subdivided(canonical_profile))
            {
                auto compact =
                    make_local_compact_spqr_plan(block, node_count, draft.input_local_endpoints);
                const auto facade = spqrv::BorrowedSpqrTree::bind_compact(compact);
                observe(&facade);
                return draft;
            }
            if (capture_compact_plan)
            {
                if (!graph_profile_is_oriented_bidirected(canonical_profile) ||
                    !skip_legacy_tree_payload)
                {
                    throw std::logic_error("transient compact SPQR plan requires the exclusive "
                                           "oriented structural-only route");
                }
                draft.transient_compact_spqr_tree =
                    make_local_compact_spqr_plan(block, node_count, draft.input_local_endpoints);
                return draft;
            }
            const bool use_wide_sp_reduction =
                materialize_spqr_view &&
                (graph_profile_is_raw_or_parallel_subdivided(canonical_profile) ||
                 graph_profile_is_oriented_bidirected(canonical_profile));
            std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter> compression_handle;
            bool use_compression_bridge = false;
            const bool trace_observed_spqr_block = false && edge_count > 1000000u;
            if (use_wide_sp_reduction)
            {
                const auto compression_begin = std::chrono::steady_clock::now();
                compression_handle =
                    make_local_sp_reduction_handle(node_count, draft.input_local_endpoints);
                if (trace_observed_spqr_block)
                {
                    std::cerr << "[spqri-observer] block=" << block
                              << " phase=make_local_sp_reduction_handle seconds="
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               compression_begin)
                                     .count()
                              << " handle=" << static_cast<int>(compression_handle != nullptr)
                              << '\n';
                }
                if (compression_handle)
                {
                    draft.spqr_view_block.input_edge_count =
                        checked_u32(draft.input_edges.size(), "too many SPQRVIEW input edges");
                    if (observer == nullptr && materialize_spqr_view && skip_legacy_tree_payload &&
                        can_persist_compact_without_sp_reduction_snapshot(
                            draft.spqr_view_block, node_count, draft.input_edges,
                            draft.input_local_endpoints, compression_handle.get()))
                    {
                        auto compact = spqrv::CompactSpqrTree::bind_handle(
                            block, edge_count, compression_handle.release());
                        draft.spqr_view_block = make_spqr_view_block_from_compact_tree(
                            block, edge_count, compact, {},
                            graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
                        return draft;
                    }
                    const auto snapshot_begin = std::chrono::steady_clock::now();
                    const bool snapshot_added = add_sp_reduction_snapshot_to_spqr_view(
                        draft.spqr_view_block, node_count, draft.input_edges,
                        draft.input_local_endpoints, true, compression_handle.get());
                    if (trace_observed_spqr_block)
                    {
                        std::cerr << "[spqri-observer] block=" << block
                                  << " phase=add_sp_reduction_snapshot seconds="
                                  << std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - snapshot_begin)
                                         .count()
                                  << " added=" << static_cast<int>(snapshot_added) << '\n';
                    }
                    if (snapshot_added)
                    {
                        if (draft.spqr_view_block.sp_reduction_stats.size() != 1u)
                        {
                            throw std::runtime_error(
                                "SPQRVIEW compression snapshot stats are missing");
                        }
                        const auto &reduction_stats =
                            draft.spqr_view_block.sp_reduction_stats.front();
                        const bool has_residual_header =
                            !draft.spqr_view_block.sp_reduction_core_tree_header.empty();
                        const bool residual_core_inverse_ready =
                            draft.spqr_view_block.sp_reduction_core_node_inv.empty() ||
                            draft.spqr_view_block.sp_reduction_core_node_inv.size() ==
                                static_cast<std::size_t>(reduction_stats.input_nodes) ||
                            draft.spqr_view_block.sp_reduction_core_node_inv.size() ==
                                draft.spqr_view_block.sp_reduction_core_nodes.size();
                        const bool residual_core_ready =
                            has_residual_header &&
                            draft.spqr_view_block.sp_reduction_core_tree_header.front().root !=
                                spqrv::invalid_id &&
                            draft.spqr_view_block.sp_reduction_core_tree_header.front()
                                    .node_count != 0 &&
                            draft.spqr_view_block.sp_reduction_core_tree_node_types.size() ==
                                static_cast<std::size_t>(
                                    draft.spqr_view_block.sp_reduction_core_tree_header.front()
                                        .node_count) &&
                            reduction_stats.core_edges_count != 0u &&
                            !draft.spqr_view_block.sp_reduction_core_nodes.empty() &&
                            residual_core_inverse_ready;
                        use_compression_bridge =
                            reduction_stats.macro_count != 0 &&
                            (reduction_stats.fully_sp_reducible != 0 || residual_core_ready);
                    }
                }
            }

            if (!use_compression_bridge)
            {
                compression_handle.reset();
                // Keep the compressed tree only when it is complete. Otherwise readers would skip the good plain tree
                clear_sp_reduction_snapshot(draft.spqr_view_block);
            }

            // fast path only when the S/P reduction result is complete. Other blocks use the generic builder
            if (observer == nullptr && materialize_spqr_view && use_compression_bridge &&
                compression_handle &&
                (graph_profile_is_raw_or_parallel_subdivided(canonical_profile) ||
                 graph_profile_is_oriented_bidirected(canonical_profile)))
            {
                if (!skip_legacy_tree_payload)
                {
                    throw std::logic_error(
                        "compact SP-reduction snapshot cannot materialize a legacy tree");
                }
                auto compact = spqrv::CompactSpqrTree::bind_handle(block, edge_count,
                                                                   compression_handle.release());
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.spqr_view_block = make_spqr_view_block_from_compact_tree(
                    block, edge_count, compact, {},
                    graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
                return draft;
            }

            if (observer != nullptr && materialize_spqr_view && skip_legacy_tree_payload &&
                use_compression_bridge && compression_handle &&
                (graph_profile_is_raw_or_parallel_subdivided(canonical_profile) ||
                 graph_profile_is_oriented_bidirected(canonical_profile)))
            {
                const auto compact_begin = std::chrono::steady_clock::now();
                spqrv::CompactSpqrTree compact_tree = spqrv::CompactSpqrTree::bind_handle(
                    block, checked_u32(draft.input_edges.size(), "too many SPQRVIEW input edges"),
                    compression_handle.release());
                if (trace_observed_spqr_block)
                {
                    std::cerr << "[spqri-observer] block=" << block
                              << " phase=bind_compact_logical_plan seconds="
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               compact_begin)
                                     .count()
                              << '\n';
                }
                // Queries write no SPQR tree section and read compact_tree directly
                const bool use_compact_topview_observer = !capture_spqr_view;
                if (!use_compact_topview_observer)
                {
                    // Expand the tree once here. The code below walks it many times,
                    // and the compressed form would rebuild each skeleton on every walk
                    const auto materialize_begin = std::chrono::steady_clock::now();
                    const auto logical_tree_nodes = compact_tree.tree_node_count();
                    draft.spqr_view_block = make_empty_spqr_view_block(block);
                    draft.spqr_view_block = make_spqr_view_block_from_compact_tree(
                        block,
                        checked_u32(draft.input_edges.size(), "too many SPQRVIEW input edges"),
                        compact_tree, std::move(draft.spqr_view_block),
                        graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
                    // Free the Rust compressed tree before the big buffers are allocated
                    compact_tree = spqrv::CompactSpqrTree{};
                    const spqrv::BorrowedSpqrTree expanded_facade =
                        spqrv::BorrowedSpqrTree::bind_owned(draft.spqr_view_block);
                    observe(&expanded_facade);
                    // keep the plain tree columns, never a reduction result that must be rebuilt on load
                    if (trace_observed_spqr_block)
                    {
                        std::cerr << "[spqri-observer] block=" << block
                                  << " phase=observe_topview_expanded seconds="
                                  << std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - materialize_begin)
                                         .count()
                                  << " tree_nodes=" << logical_tree_nodes << '\n';
                    }
                }
                else
                {
                    draft.spqr_view_block = make_empty_spqr_view_block(block);
                    compact_tree.prepare_readers();
                    const spqrv::BorrowedSpqrTree compact_facade =
                        spqrv::BorrowedSpqrTree::bind_compact(compact_tree);
                    const auto observe_begin = std::chrono::steady_clock::now();
                    observe(&compact_facade);
                    if (trace_observed_spqr_block)
                    {
                        std::cerr << "[spqri-observer] block=" << block
                                  << " phase=observe_topview_compact seconds="
                                  << std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - observe_begin)
                                         .count()
                                  << " tree_nodes=" << compact_tree.tree_node_count() << '\n';
                    }
                }
                return draft;
            }

            const auto endpoint_columns_begin = std::chrono::steady_clock::now();
            std::vector<std::uint32_t> sources(edge_count);
            std::vector<std::uint32_t> targets(edge_count);
            for (std::uint32_t edge = 0; edge < edge_count; ++edge)
            {
                sources[edge] = draft.input_local_endpoints[edge].src;
                targets[edge] = draft.input_local_endpoints[edge].dst;
            }
            if (trace_observed_spqr_block)
            {
                std::cerr << "[spqri-observer] block=" << block
                          << " phase=endpoint_columns seconds="
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                           endpoint_columns_begin)
                                 .count()
                          << '\n';
            }
            const auto graph_begin = std::chrono::steady_clock::now();
            spqr_ffi::GraphPtr graph(
                spqr_graph_from_arrays(node_count, sources.data(), targets.data(), edge_count));
            if (!graph)
                throw std::runtime_error("cannot build local SPQR graph");
            if (trace_observed_spqr_block)
            {
                std::cerr << "[spqri-observer] block=" << block
                          << " phase=spqr_graph_from_arrays seconds="
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                           graph_begin)
                                 .count()
                          << '\n';
            }
            OptionalPhaseMemScope spqr_build_mark("spqri/create/spqr_backend_build");
            const auto build_generic_result = [&]()
            {
                return graph_profile_is_parallel_subdivided(profile)
                           ? spqr_ffi::build_spqr_no_multi_edges(graph.get())
                           : spqr_ffi::build_spqr(graph.get());
            };
            spqr_ffi::SpqrResultPtr result;
            if (use_compression_bridge)
            {
                const auto reconstruct_begin = std::chrono::steady_clock::now();
                result.reset(sp_compress_handle_reconstruct_graph_ffi(compression_handle.release(),
                                                                      graph.get()));
                if (trace_observed_spqr_block)
                {
                    std::cerr << "[spqri-observer] block=" << block
                              << " phase=reconstruct_graph seconds="
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               reconstruct_begin)
                                     .count()
                              << " result=" << static_cast<int>(result != nullptr) << '\n';
                }
                if (!result && observer != nullptr)
                {
                    throw std::runtime_error(
                        "observed SPQR compression backend returned no result; "
                        "generic retry is forbidden");
                }
            }
            if (!result)
            {
                result = build_generic_result();
            }
            if (!result)
            {
                if (observer != nullptr)
                {
                    throw std::runtime_error(
                        "SPQR backend returned no tree for nontrivial TOPVIEW block");
                }
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.loose_edges.assign(edges, edges + edge_count);
                return draft;
            }

            const SpqrTree *tree = spqr_result_tree(result.get());
            if (tree == nullptr)
            {
                if (observer != nullptr)
                {
                    throw std::runtime_error(
                        "SPQR result has no tree for nontrivial TOPVIEW block");
                }
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.loose_edges.assign(edges, edges + edge_count);
                return draft;
            }
            const std::uint32_t tree_count = spqr_tree_len(tree);
            if (tree_count == 0)
            {
                if (observer != nullptr)
                {
                    throw std::runtime_error(
                        "SPQR result has an empty tree for nontrivial TOPVIEW block");
                }
                draft.spqr_view_block = make_empty_spqr_view_block(block);
                draft.loose_edges.assign(edges, edges + edge_count);
                return draft;
            }
            if (materialize_spqr_view)
            {
                const auto materialize_begin = std::chrono::steady_clock::now();
                draft.spqr_view_block = make_spqr_view_block_from_tree(
                    block, checked_u32(draft.input_edges.size(), "too many SPQRVIEW input edges"),
                    tree, std::move(draft.spqr_view_block),
                    graph_profile_is_raw_or_parallel_subdivided(canonical_profile));
                if (trace_observed_spqr_block)
                {
                    std::cerr << "[spqri-observer] block=" << block
                              << " phase=make_spqr_view_block_from_tree seconds="
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               materialize_begin)
                                     .count()
                              << " tree_nodes=" << tree_count << '\n';
                }
            }
            {
                const auto observe_begin = std::chrono::steady_clock::now();
                std::optional<spqrv::BorrowedSpqrTree> observer_tree;
                if (observer != nullptr)
                {
                    observer_tree.emplace(
                        spqrv::BorrowedSpqrTree::bind_owned(draft.spqr_view_block));
                }
                observe(observer_tree ? &*observer_tree : nullptr);
                if (trace_observed_spqr_block)
                {
                    std::cerr << "[spqri-observer] block=" << block
                              << " phase=observe_topview seconds="
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               observe_begin)
                                     .count()
                              << '\n';
                }
            }
            if (skip_legacy_tree_payload)
            {
                if (has_local_sp_reduction_snapshot(draft.spqr_view_block))
                {
                    const auto clear_begin = std::chrono::steady_clock::now();
                    clear_static_spqr_tree_columns(draft.spqr_view_block);
                    if (trace_observed_spqr_block)
                    {
                        std::cerr << "[spqri-observer] block=" << block
                                  << " phase=clear_static_spqr_tree_columns seconds="
                                  << std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - clear_begin)
                                         .count()
                                  << '\n';
                    }
                }
                return draft;
            }
            draft.tree_nodes.resize(tree_count);
            std::vector<std::uint8_t> assigned(edge_count, 0);

            OptionalPhaseMemScope inner_tree_mark("spqri/create/inner_index_tree_draft");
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
            const std::uint8_t orientation =
                component_edge_orientation(orientations, component_edge);
            const std::uint8_t source_type = (orientation & 1u) == 0 ? 1u : 2u;
            const std::uint8_t target_type = (orientation & 2u) == 0 ? 2u : 1u;
            index.real_edge_type_pairs.push_back(
                static_cast<std::uint8_t>((source_type << 4u) | target_type));
        }

        void append_compact_tree_node_count(std::vector<std::uint16_t> &counts16,
                                            std::vector<std::uint32_t> &overflow_nodes,
                                            std::vector<std::uint32_t> &overflow_values,
                                            std::uint32_t node, std::uint32_t count)
        {
            constexpr std::uint16_t sentinel = std::numeric_limits<std::uint16_t>::max();
            if (count < sentinel)
            {
                counts16.push_back(static_cast<std::uint16_t>(count));
                return;
            }
            counts16.push_back(sentinel);
            overflow_nodes.push_back(node);
            overflow_values.push_back(count);
        }

        void append_block_input_order(IndexedSpqrTree &index, const BlockDraft &draft)
        {
            if (draft.input_edges.size() != draft.input_local_endpoints.size() ||
                draft.input_edges.size() != draft.input_orientations.size())
            {
                throw std::runtime_error("SPQR block input-edge order table is inconsistent");
            }
            if (index.block_input_edge_offsets.empty())
            {
                index.block_input_edge_offsets.push_back(0u);
            }
            const auto reserve_extra = [](auto &values, std::size_t extra, const char *what)
            {
                if (extra > values.max_size() - values.size())
                {
                    throw std::overflow_error(what);
                }
                // grow by half, so many small appends don't copy the whole column each time
                const auto required = values.size() + extra;
                if (required > values.capacity())
                {
                    const auto growth = std::max<std::size_t>(values.capacity() / 2u, 1u);
                    const auto grown =
                        values.capacity() + std::min(growth, values.max_size() - values.capacity());
                    values.reserve(std::max(required, grown));
                }
            };
            reserve_extra(index.block_input_edges, draft.input_edges.size(),
                          "too many block input edges");
            reserve_extra(index.block_input_edge_orientations, draft.input_orientations.size(),
                          "too many block input-edge orientations");
            reserve_extra(index.block_input_edge_local_endpoints,
                          draft.input_local_endpoints.size(),
                          "too many block input-edge endpoints");
            index.block_input_edges.insert(index.block_input_edges.end(), draft.input_edges.begin(),
                                           draft.input_edges.end());
            index.block_input_edge_orientations.insert(index.block_input_edge_orientations.end(),
                                                       draft.input_orientations.begin(),
                                                       draft.input_orientations.end());
            index.block_input_edge_local_endpoints.insert(
                index.block_input_edge_local_endpoints.end(), draft.input_local_endpoints.begin(),
                draft.input_local_endpoints.end());
            index.block_input_edge_offsets.push_back(
                checked_u32(index.block_input_edges.size(), "too many block input-edge offsets"));
        }

        void append_block_slim(IndexedSpqrTree &index, const BlockDraft &draft,
                               const std::uint32_t *sources, const std::uint32_t *targets,
                               const std::uint8_t *orientations)
        {
            const auto reserve_extra = [](auto &values, std::size_t extra, const char *what)
            {
                if (extra > values.max_size() - values.size())
                {
                    throw std::overflow_error(what);
                }
                const auto required = values.size() + extra;
                if (required > values.capacity())
                {
                    const auto growth = std::max<std::size_t>(values.capacity() / 2u, 1u);
                    const auto grown =
                        values.capacity() + std::min(growth, values.max_size() - values.capacity());
                    values.reserve(std::max(required, grown));
                }
            };

            std::size_t tree_original_nodes_extra = 0;
            std::size_t tree_real_edges_extra = 0;
            for (const auto &node : draft.tree_nodes)
            {
                if (node.nodes.size() >
                    std::numeric_limits<std::size_t>::max() - tree_original_nodes_extra)
                {
                    throw std::overflow_error("too many tree-node original nodes");
                }
                tree_original_nodes_extra += node.nodes.size();
                if (node.edges.size() >
                    std::numeric_limits<std::size_t>::max() - tree_real_edges_extra)
                {
                    throw std::overflow_error("too many tree-node real edges");
                }
                tree_real_edges_extra += node.edges.size();
            }

            std::vector<std::uint32_t> virtual_offsets(draft.tree_nodes.size() + 1u, 0u);
            for (const auto &edge : draft.virtual_edges)
            {
                if (edge.first >= draft.tree_nodes.size() || edge.second >= draft.tree_nodes.size())
                {
                    throw std::runtime_error("SPQR virtual edge endpoint is outside its block");
                }
                ++virtual_offsets[static_cast<std::size_t>(edge.first) + 1u];
                ++virtual_offsets[static_cast<std::size_t>(edge.second) + 1u];
            }
            for (std::size_t i = 1; i < virtual_offsets.size(); ++i)
            {
                if (virtual_offsets[i] >
                    std::numeric_limits<std::uint32_t>::max() - virtual_offsets[i - 1])
                {
                    throw std::overflow_error("too many tree-node virtual edges");
                }
                virtual_offsets[i] += virtual_offsets[i - 1];
            }

            reserve_extra(index.block_nodes, draft.nodes.size(), "too many block nodes");
            reserve_extra(index.slim_blocks, 1u, "too many blocks");
            reserve_extra(index.slim_tree_node_types, draft.tree_nodes.size(),
                          "too many SPQR tree nodes");
            reserve_extra(index.compact_tree_node_node_begins, draft.tree_nodes.size(),
                          "too many tree-node begin records");
            reserve_extra(index.compact_tree_node_real_edge_begins, draft.tree_nodes.size(),
                          "too many tree-node real-edge begin records");
            reserve_extra(index.compact_tree_node_virtual_edge_begins, draft.tree_nodes.size(),
                          "too many tree-node virtual-edge begin records");
            reserve_extra(index.compact_tree_node_node_counts16, draft.tree_nodes.size(),
                          "too many tree-node count records");
            reserve_extra(index.compact_tree_node_real_edge_counts16, draft.tree_nodes.size(),
                          "too many tree-node real-edge count records");
            reserve_extra(index.compact_tree_node_virtual_edge_counts16, draft.tree_nodes.size(),
                          "too many tree-node virtual-edge count records");
            reserve_extra(index.tree_node_original_nodes, tree_original_nodes_extra,
                          "too many tree-node mappings");
            reserve_extra(index.real_edge_endpoints,
                          tree_real_edges_extra + draft.loose_edges.size(), "too many real edges");
            reserve_extra(index.real_edge_type_pairs,
                          tree_real_edges_extra + draft.loose_edges.size(),
                          "too many real edge types");
            reserve_extra(index.slim_virtual_edges, draft.virtual_edges.size(),
                          "too many virtual edges");
            reserve_extra(index.tree_node_virtual_edges, draft.virtual_edges.size() * 2u,
                          "too many tree-node virtual edges");

            index.slim_record_tables = true;
            index.block_to_tree_nodes_identity = true;
            index.tree_node_real_edges_identity = true;

            const std::uint32_t block_index =
                checked_u32(index.slim_blocks.size(), "too many blocks");
            const std::uint32_t tree_base =
                checked_u32(index.slim_tree_node_types.size(), "too many SPQR tree nodes");
            const std::size_t tree_real_begin = index.real_edge_endpoints.size();
            const std::size_t tree_virtual_begin = index.tree_node_virtual_edges.size();

            SlimBlockRecord block{};
            block.node_begin = checked_u32(index.block_nodes.size(), "too many block nodes");
            index.block_nodes.insert(index.block_nodes.end(), draft.nodes.begin(),
                                     draft.nodes.end());
            block.node_end = checked_u32(index.block_nodes.size(), "too many block nodes");
            block.spqr_begin = tree_base;

            const std::size_t virtual_begin = index.tree_node_virtual_edges.size();
            index.tree_node_virtual_edges.resize(virtual_begin +
                                                 static_cast<std::size_t>(virtual_offsets.back()));

            for (std::size_t i = 0; i < draft.tree_nodes.size(); ++i)
            {
                const auto &node = draft.tree_nodes[i];
                const std::uint32_t tree_node_index = tree_base + static_cast<std::uint32_t>(i);
                (void)block_index;
                index.slim_tree_node_types.push_back(node.type);

                index.compact_tree_node_node_begins.push_back(checked_u32(
                    index.tree_node_original_nodes.size(), "too many tree-node mappings"));
                index.tree_node_original_nodes.insert(index.tree_node_original_nodes.end(),
                                                      node.nodes.begin(), node.nodes.end());
                append_compact_tree_node_count(
                    index.compact_tree_node_node_counts16,
                    index.compact_tree_node_node_count_overflow_nodes,
                    index.compact_tree_node_node_count_overflow_values, tree_node_index,
                    checked_u32(node.nodes.size(), "too many tree-node mappings"));

                const std::uint32_t real_begin =
                    checked_u32(index.real_edge_endpoints.size(), "too many real edges");
                index.compact_tree_node_real_edge_begins.push_back(real_begin);
                for (std::uint32_t edge : node.edges)
                {
                    append_real_edge(index, edge, sources, targets, orientations);
                }
                const std::uint32_t real_count = checked_u32(
                    index.real_edge_endpoints.size() - real_begin, "too many tree-node real edges");
                append_compact_tree_node_count(
                    index.compact_tree_node_real_edge_counts16,
                    index.compact_tree_node_real_edge_count_overflow_nodes,
                    index.compact_tree_node_real_edge_count_overflow_values, tree_node_index,
                    real_count);

                index.compact_tree_node_virtual_edge_begins.push_back(
                    checked_u32(virtual_begin + static_cast<std::size_t>(virtual_offsets[i]),
                                "too many tree-node virtual edges"));
                append_compact_tree_node_count(
                    index.compact_tree_node_virtual_edge_counts16,
                    index.compact_tree_node_virtual_edge_count_overflow_nodes,
                    index.compact_tree_node_virtual_edge_count_overflow_values, tree_node_index,
                    virtual_offsets[i + 1u] - virtual_offsets[i]);
            }
            block.spqr_end =
                checked_u32(index.slim_tree_node_types.size(), "too many SPQR tree nodes");

            std::vector<std::uint32_t> virtual_cursor = virtual_offsets;
            for (const auto &edge : draft.virtual_edges)
            {
                const std::uint32_t virtual_id =
                    checked_u32(index.slim_virtual_edges.size(), "too many virtual edges");
                index.slim_virtual_edges.push_back(SlimVirtualEdgeRecord{
                    tree_base + edge.first, tree_base + edge.second, edge.pole1, edge.pole2});
                index.tree_node_virtual_edges[virtual_begin + virtual_cursor[edge.first]++] =
                    virtual_id;
                index.tree_node_virtual_edges[virtual_begin + virtual_cursor[edge.second]++] =
                    virtual_id;
            }

            block.real_edge_begin =
                checked_u32(index.real_edge_endpoints.size(), "too many real edges");
            for (std::uint32_t edge : draft.loose_edges)
            {
                append_real_edge(index, edge, sources, targets, orientations);
            }
            block.real_edge_end =
                checked_u32(index.real_edge_endpoints.size(), "too many real edges");
            block.tree_real_edge_count = checked_u32(index.real_edge_endpoints.size() -
                                                         tree_real_begin - draft.loose_edges.size(),
                                                     "too many tree real edges");
            block.tree_virtual_edge_count =
                checked_u32(index.tree_node_virtual_edges.size() - tree_virtual_begin,
                            "too many tree virtual edges");
            index.slim_blocks.push_back(block);
            append_block_input_order(index, draft);
        }

        void append_block(IndexedSpqrTree &index, const BlockDraft &draft,
                          const std::uint32_t *sources, const std::uint32_t *targets,
                          const std::uint8_t *orientations)
        {
            if (index.slim_record_tables)
            {
                append_block_slim(index, draft, sources, targets, orientations);
                return;
            }
            const auto reserve_extra = [](auto &values, std::size_t extra, const char *what)
            {
                if (extra > values.max_size() - values.size())
                {
                    throw std::overflow_error(what);
                }
                const auto required = values.size() + extra;
                if (required > values.capacity())
                {
                    const auto growth = std::max<std::size_t>(values.capacity() / 2u, 1u);
                    const auto grown =
                        values.capacity() + std::min(growth, values.max_size() - values.capacity());
                    values.reserve(std::max(required, grown));
                }
            };
            std::size_t tree_original_nodes_extra = 0;
            std::size_t tree_real_edges_extra = 0;
            for (const auto &node : draft.tree_nodes)
            {
                if (node.nodes.size() >
                    std::numeric_limits<std::size_t>::max() - tree_original_nodes_extra)
                {
                    throw std::overflow_error("too many tree-node original nodes");
                }
                tree_original_nodes_extra += node.nodes.size();
                if (node.edges.size() >
                    std::numeric_limits<std::size_t>::max() - tree_real_edges_extra)
                {
                    throw std::overflow_error("too many tree-node real edges");
                }
                tree_real_edges_extra += node.edges.size();
            }
            reserve_extra(index.block_nodes, draft.nodes.size(), "too many block nodes");
            reserve_extra(index.block_to_tree_nodes, draft.tree_nodes.size(),
                          "too many block/tree links");
            reserve_extra(index.tree_nodes, draft.tree_nodes.size(), "too many SPQR tree nodes");
            reserve_extra(index.tree_node_original_nodes, tree_original_nodes_extra,
                          "too many tree-node mappings");
            reserve_extra(index.tree_node_real_edges, tree_real_edges_extra,
                          "too many tree-node real edges");
            reserve_extra(index.real_edge_endpoints,
                          tree_real_edges_extra + draft.loose_edges.size(), "too many real edges");
            reserve_extra(index.real_edge_type_pairs,
                          tree_real_edges_extra + draft.loose_edges.size(),
                          "too many real edge types");
            reserve_extra(index.virtual_edges, draft.virtual_edges.size(),
                          "too many virtual edges");
            reserve_extra(index.tree_node_virtual_edges, draft.virtual_edges.size() * 2u,
                          "too many tree-node virtual edges");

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

            std::vector<std::uint32_t> virtual_offsets(draft.tree_nodes.size() + 1u, 0u);
            for (const auto &edge : draft.virtual_edges)
            {
                if (edge.first >= draft.tree_nodes.size() || edge.second >= draft.tree_nodes.size())
                {
                    throw std::runtime_error("SPQR virtual edge endpoint is outside its block");
                }
                ++virtual_offsets[static_cast<std::size_t>(edge.first) + 1u];
                ++virtual_offsets[static_cast<std::size_t>(edge.second) + 1u];
            }
            for (std::size_t i = 1; i < virtual_offsets.size(); ++i)
            {
                if (virtual_offsets[i] >
                    std::numeric_limits<std::uint32_t>::max() - virtual_offsets[i - 1])
                {
                    throw std::overflow_error("too many tree-node virtual edges");
                }
                virtual_offsets[i] += virtual_offsets[i - 1];
            }
            const std::size_t virtual_begin = index.tree_node_virtual_edges.size();
            index.tree_node_virtual_edges.resize(virtual_begin +
                                                 static_cast<std::size_t>(virtual_offsets.back()));
            std::vector<std::uint32_t> virtual_cursor = virtual_offsets;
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
                index.tree_node_virtual_edges[virtual_begin + virtual_cursor[edge.first]++] =
                    virtual_id;
                index.tree_node_virtual_edges[virtual_begin + virtual_cursor[edge.second]++] =
                    virtual_id;
            }
            for (std::size_t i = 0; i < draft.tree_nodes.size(); ++i)
            {
                auto &node = index.tree_nodes[tree_base + i];
                node.virtual_edge_begin =
                    checked_u32(virtual_begin + static_cast<std::size_t>(virtual_offsets[i]),
                                "too many tree-node virtual edges");
                node.virtual_edge_end =
                    checked_u32(virtual_begin + static_cast<std::size_t>(virtual_offsets[i + 1u]),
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

        static constexpr std::uint32_t macro_tree_cache_min_edges = 64u;

        struct MacroCacheBuildStats
        {
            std::uint64_t candidates = 0;
            std::uint64_t disabled = 0;
            std::uint64_t node_lt3 = 0;
            std::uint64_t edge_lt_min = 0;
            std::uint64_t compress_fail = 0;
            std::uint64_t empty_or_endpoint_mismatch = 0;
            std::uint64_t core_raw_missing = 0;
            std::uint64_t records = 0;
            std::uint32_t max_nodes = 0;
            std::uint32_t max_edges = 0;
        };

        bool append_macro_tree_cache_for_draft(IndexedSpqrTree &index, std::uint32_t block_index,
                                               const BlockDraft &draft,
                                               const std::uint32_t *component_sources,
                                               const std::uint32_t *component_targets, bool enabled,
                                               MacroCacheBuildStats *stats)
        {
            if (!enabled)
            {
                if (stats)
                    ++stats->disabled;
                return false;
            }
            if (stats)
                ++stats->candidates;
            const std::uint32_t node_count =
                checked_u32(draft.nodes.size(), "macro-cache block node count");
            if (stats)
                stats->max_nodes = std::max(stats->max_nodes, node_count);
            if (node_count < 3)
            {
                if (stats)
                    ++stats->node_lt3;
                return false;
            }

            std::vector<std::uint32_t> input_edge_ids;
            for (const auto &node : draft.tree_nodes)
            {
                input_edge_ids.insert(input_edge_ids.end(), node.edges.begin(), node.edges.end());
            }
            input_edge_ids.insert(input_edge_ids.end(), draft.loose_edges.begin(),
                                  draft.loose_edges.end());
            const std::uint32_t edge_count =
                checked_u32(input_edge_ids.size(), "macro-cache block edge count");
            if (stats)
                stats->max_edges = std::max(stats->max_edges, edge_count);
            if (edge_count < macro_tree_cache_min_edges)
            {
                if (stats)
                    ++stats->edge_lt_min;
                return false;
            }
            const bool log_large_macro_candidate = edge_count >= 1000000u;
            if (log_large_macro_candidate)
            {
                std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                          << " nodes=" << node_count << " edges=" << edge_count << " begin" << '\n';
            }

            constexpr std::uint32_t missing = std::numeric_limits<std::uint32_t>::max();
            std::uint32_t max_node = 0;
            for (std::uint32_t node : draft.nodes)
                max_node = std::max(max_node, node);

            std::vector<std::uint32_t> local_dense;
            std::unordered_map<std::uint32_t, std::uint32_t> local_sparse;
            const bool use_dense = max_node < std::numeric_limits<std::uint32_t>::max() &&
                                   static_cast<std::uint64_t>(max_node) + 1u <=
                                       static_cast<std::uint64_t>(draft.nodes.size()) * 2u;
            if (use_dense)
            {
                local_dense.assign(static_cast<std::size_t>(max_node) + 1u, missing);
                for (std::uint32_t i = 0; i < node_count; ++i)
                    local_dense[draft.nodes[i]] = i;
            }
            else
            {
                local_sparse.reserve(draft.nodes.size() * 2u);
                for (std::uint32_t i = 0; i < node_count; ++i)
                    local_sparse.emplace(draft.nodes[i], i);
            }
            auto local_of = [&](std::uint32_t component_node) -> std::uint32_t
            {
                if (use_dense)
                {
                    if (component_node >= local_dense.size() ||
                        local_dense[component_node] == missing)
                    {
                        throw std::runtime_error("macro-cache block endpoint is outside its block");
                    }
                    return local_dense[component_node];
                }
                auto it = local_sparse.find(component_node);
                if (it == local_sparse.end())
                {
                    throw std::runtime_error("macro-cache block endpoint is outside its block");
                }
                return it->second;
            };

            std::vector<std::uint32_t> sources(edge_count);
            std::vector<std::uint32_t> targets(edge_count);
            std::vector<std::uint8_t> degree(node_count, 0u);
            for (std::uint32_t i = 0; i < edge_count; ++i)
            {
                const std::uint32_t edge = input_edge_ids[i];
                const std::uint32_t u = local_of(component_sources[edge]);
                const std::uint32_t v = local_of(component_targets[edge]);
                sources[i] = u;
                targets[i] = v;
                if (degree[u] < 255u)
                    ++degree[u];
                if (degree[v] < 255u)
                    ++degree[v];
            }

            std::vector<std::uint8_t> contractible(node_count, 0u);
            for (std::uint32_t i = 0; i < node_count; ++i)
            {
                contractible[i] = static_cast<std::uint8_t>(degree[i] == 2u);
            }

            std::vector<SpCompressInputEdge> sp_reduction_edges;
            sp_reduction_edges.reserve(edge_count);
            for (std::uint32_t i = 0; i < edge_count; ++i)
            {
                sp_reduction_edges.push_back(SpCompressInputEdge{sources[i], targets[i], i});
            }

            std::unique_ptr<SpCompressHandle, LocalSpCompressHandleDeleter> handle(sp_compress_ffi(
                node_count, sp_reduction_edges.empty() ? nullptr : sp_reduction_edges.data(),
                edge_count, edge_count == 0 ? 0u : edge_count - 1u,
                contractible.empty() ? nullptr : contractible.data(), node_count, 1));
            if (!handle || sp_compress_success(handle.get()) == 0)
            {
                if (stats)
                    ++stats->compress_fail;
                if (log_large_macro_candidate)
                {
                    std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                              << " compress_fail" << '\n';
                }
                return false;
            }

            SpCompressTreeView view = sp_compress_get_tree(handle.get());
            const std::uint64_t expected_input_endpoints =
                2u * static_cast<std::uint64_t>(edge_count);
            const bool ffi_input_endpoints_usable =
                view.input_endpoints_ptr != nullptr &&
                view.input_endpoints_len == expected_input_endpoints;
            if (view.macros_len == 0)
            {
                SpCompressTreeView64 view64 = sp_compress_get_tree_u64(handle.get());
                if (view64.macros_len == 0)
                {
                    if (stats)
                        ++stats->empty_or_endpoint_mismatch;
                    if (log_large_macro_candidate)
                    {
                        std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                                  << " empty_macro input_endpoints=" << view.input_endpoints_len
                                  << " wide_macros=" << view64.macros_len
                                  << " wide_input_endpoints=" << view64.input_endpoints_len
                                  << " expected=" << expected_input_endpoints << '\n';
                    }
                    return false;
                }

                auto u64_size_wide = [](std::size_t value) -> std::uint64_t
                { return static_cast<std::uint64_t>(value); };
                auto narrow_u64 = [](std::uint64_t value, const char *what) -> std::uint32_t
                {
                    if (value >
                        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
                    {
                        throw std::runtime_error(
                            std::string("SPQRI macro-cache wide value exceeds u32: ") + what);
                    }
                    return static_cast<std::uint32_t>(value);
                };
                auto narrow_invalid_u64 = [&](std::uint64_t value,
                                              const char *what) -> std::uint32_t
                {
                    if (value == std::numeric_limits<std::uint64_t>::max())
                        return invalid_id;
                    return narrow_u64(value, what);
                };

                const bool ffi64_input_endpoints_usable =
                    view64.input_endpoints_ptr != nullptr &&
                    view64.input_endpoints_len == expected_input_endpoints;
                if (!ffi64_input_endpoints_usable && stats)
                    ++stats->empty_or_endpoint_mismatch;
                if (log_large_macro_candidate)
                {
                    std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                              << " wide_view macros=" << view64.macros_len
                              << " input_endpoints=" << view64.input_endpoints_len
                              << " expected=" << expected_input_endpoints
                              << " core_edges=" << view64.core_edges_len
                              << " core_nodes=" << view64.core_nodes_len << " fully_sp="
                              << static_cast<unsigned>(view64.stats.fully_sp_reducible)
                              << (ffi64_input_endpoints_usable ? "" : " endpoint_fallback") << '\n';
                }

                MacroCacheBlockRecord rec{};
                rec.block = block_index;
                if (view64.stats.fully_sp_reducible != 0)
                {
                    rec.flags |= macro_cache_block_fully_sp_reducible_flag;
                }

                rec.macro_begin = u64_size_wide(index.macro_cache_nodes.size());
                for (std::uint64_t i = 0; i < view64.macros_len; ++i)
                {
                    const SpCompressNode64 &node = view64.macros_ptr[i];
                    MacroCacheNodeRecord out{};
                    out.kind = node.kind;
                    out.left = narrow_u64(node.left, "macro node left");
                    out.right = narrow_u64(node.right, "macro node right");
                    out.children_offset = node.children_offset;
                    out.children_count = node.children_count;
                    index.macro_cache_nodes.push_back(out);
                }
                rec.macro_end = u64_size_wide(index.macro_cache_nodes.size());

                rec.child_begin = u64_size_wide(index.macro_cache_children.size());
                if (view64.children_len != 0 && view64.children_ptr != nullptr)
                {
                    index.macro_cache_children.insert(index.macro_cache_children.end(),
                                                      view64.children_ptr,
                                                      view64.children_ptr + view64.children_len);
                }
                rec.child_end = u64_size_wide(index.macro_cache_children.size());

                rec.core_edge_begin = u64_size_wide(index.macro_cache_core_edges.size());
                if (view64.core_edges_len != 0 && view64.core_edges_ptr != nullptr)
                {
                    for (std::uint64_t i = 0; i < view64.core_edges_len; ++i)
                    {
                        const SpCompressCoreEdge64 &edge = view64.core_edges_ptr[i];
                        MacroCacheCoreEdgeRecord out{};
                        out.u = narrow_u64(edge.u, "macro core edge u");
                        out.v = narrow_u64(edge.v, "macro core edge v");
                        out.child = edge.child;
                        index.macro_cache_core_edges.push_back(out);
                    }
                }
                rec.core_edge_end = u64_size_wide(index.macro_cache_core_edges.size());

                rec.core_node_begin = u64_size_wide(index.macro_cache_core_nodes.size());
                if (view64.core_nodes_len != 0 && view64.core_nodes_ptr != nullptr)
                {
                    index.macro_cache_core_nodes.reserve(
                        index.macro_cache_core_nodes.size() +
                        static_cast<std::size_t>(view64.core_nodes_len));
                    for (std::uint64_t i = 0; i < view64.core_nodes_len; ++i)
                    {
                        index.macro_cache_core_nodes.push_back(
                            narrow_u64(view64.core_nodes_ptr[i], "macro core node"));
                    }
                }
                rec.core_node_end = u64_size_wide(index.macro_cache_core_nodes.size());

                rec.input_endpoint_begin = u64_size_wide(index.macro_cache_input_endpoints.size());
                index.macro_cache_input_endpoints.reserve(
                    index.macro_cache_input_endpoints.size() +
                    static_cast<std::size_t>(expected_input_endpoints));
                if (ffi64_input_endpoints_usable)
                {
                    for (std::uint64_t i = 0; i < view64.input_endpoints_len; ++i)
                    {
                        index.macro_cache_input_endpoints.push_back(
                            narrow_u64(view64.input_endpoints_ptr[i], "macro input endpoint"));
                    }
                }
                else
                {
                    for (std::uint32_t i = 0; i < edge_count; ++i)
                    {
                        index.macro_cache_input_endpoints.push_back(sp_reduction_edges[i].u);
                        index.macro_cache_input_endpoints.push_back(sp_reduction_edges[i].v);
                    }
                }
                rec.input_endpoint_end = u64_size_wide(index.macro_cache_input_endpoints.size());

                index.macro_cache_input_edge_ids.insert(index.macro_cache_input_edge_ids.end(),
                                                        input_edge_ids.begin(),
                                                        input_edge_ids.end());

                std::uint64_t core_inv_len64 = 0;
                const std::uint64_t *core_inv64 =
                    sp_compress_core_node_inv_u64(handle.get(), &core_inv_len64);
                rec.core_node_inv_begin = u64_size_wide(index.macro_cache_core_node_inv.size());
                if (core_inv_len64 != 0 && core_inv64 != nullptr)
                {
                    index.macro_cache_core_node_inv.reserve(
                        index.macro_cache_core_node_inv.size() +
                        static_cast<std::size_t>(core_inv_len64));
                    for (std::uint64_t i = 0; i < core_inv_len64; ++i)
                    {
                        index.macro_cache_core_node_inv.push_back(
                            narrow_u64(core_inv64[i], "macro core node inverse"));
                    }
                }
                rec.core_node_inv_end = u64_size_wide(index.macro_cache_core_node_inv.size());

                const SpqrTree64 *core_tree64 = sp_compress_get_core_spqr_u64(handle.get());
                if (core_tree64 != nullptr)
                {
                    std::uint64_t core_node_count64 = 0;
                    std::uint64_t core_root64 = std::numeric_limits<std::uint64_t>::max();
                    spqr_tree_info_u64(core_tree64, &core_node_count64, &core_root64);
                    if (core_node_count64 != 0)
                    {
                        const std::uint32_t core_node_count =
                            narrow_u64(core_node_count64, "macro core tree node count");
                        rec.core_root = narrow_invalid_u64(core_root64, "macro core root");
                        rec.core_tree_node_count = core_node_count;
                        const std::uint8_t *types = spqr_tree_node_types_raw_u64(core_tree64);
                        const std::uint64_t *parents = spqr_tree_node_parents_raw_u64(core_tree64);
                        const std::uint64_t *child_offsets =
                            spqr_tree_children_offsets_raw_u64(core_tree64);
                        std::uint64_t children_len64 = 0;
                        const std::uint64_t *children =
                            spqr_tree_children_raw_u64(core_tree64, &children_len64);
                        const std::uint64_t *skel_offsets =
                            spqr_tree_skeleton_offsets_raw_u64(core_tree64);
                        std::uint64_t skel_edges_len64 = 0;
                        const SkeletonEdge64 *skel_edges =
                            spqr_tree_skeleton_edges_raw_u64(core_tree64, &skel_edges_len64);
                        const std::uint64_t *mapping_offsets = nullptr;
                        const std::uint64_t *mapping = nullptr;
                        std::uint64_t mapping_len64 = 0;
                        spqr_tree_node_mapping_raw_u64(core_tree64, &mapping_offsets, &mapping,
                                                       &mapping_len64);
                        const std::uint64_t *skel_num_nodes =
                            spqr_tree_skeleton_num_nodes_raw_u64(core_tree64);
                        if (!types || !parents || !child_offsets || !skel_offsets ||
                            !mapping_offsets || !skel_num_nodes ||
                            (children_len64 != 0 && !children) ||
                            (skel_edges_len64 != 0 && !skel_edges) ||
                            (mapping_len64 != 0 && !mapping))
                        {
                            if (stats)
                                ++stats->core_raw_missing;
                            return false;
                        }

                        rec.core_tree_node_type_begin =
                            u64_size_wide(index.macro_cache_core_tree_node_types.size());
                        index.macro_cache_core_tree_node_types.insert(
                            index.macro_cache_core_tree_node_types.end(), types,
                            types + core_node_count);
                        rec.core_tree_node_type_end =
                            u64_size_wide(index.macro_cache_core_tree_node_types.size());

                        rec.core_tree_parent_begin =
                            u64_size_wide(index.macro_cache_core_tree_parents.size());
                        index.macro_cache_core_tree_parents.reserve(
                            index.macro_cache_core_tree_parents.size() + core_node_count);
                        for (std::uint64_t i = 0; i < core_node_count64; ++i)
                        {
                            index.macro_cache_core_tree_parents.push_back(
                                narrow_invalid_u64(parents[i], "macro core parent"));
                        }
                        rec.core_tree_parent_end =
                            u64_size_wide(index.macro_cache_core_tree_parents.size());

                        rec.core_tree_child_offset_begin =
                            u64_size_wide(index.macro_cache_core_tree_child_offsets.size());
                        index.macro_cache_core_tree_child_offsets.reserve(
                            index.macro_cache_core_tree_child_offsets.size() +
                            static_cast<std::size_t>(core_node_count64) + 1u);
                        for (std::uint64_t i = 0; i < core_node_count64 + 1u; ++i)
                        {
                            index.macro_cache_core_tree_child_offsets.push_back(
                                narrow_u64(child_offsets[i], "macro core child offset"));
                        }
                        rec.core_tree_child_offset_end =
                            u64_size_wide(index.macro_cache_core_tree_child_offsets.size());

                        rec.core_tree_child_begin =
                            u64_size_wide(index.macro_cache_core_tree_children.size());
                        if (children_len64 != 0)
                        {
                            index.macro_cache_core_tree_children.reserve(
                                index.macro_cache_core_tree_children.size() +
                                static_cast<std::size_t>(children_len64));
                            for (std::uint64_t i = 0; i < children_len64; ++i)
                            {
                                index.macro_cache_core_tree_children.push_back(
                                    narrow_u64(children[i], "macro core child"));
                            }
                        }
                        rec.core_tree_child_end =
                            u64_size_wide(index.macro_cache_core_tree_children.size());

                        rec.core_tree_skeleton_offset_begin =
                            u64_size_wide(index.macro_cache_core_tree_skeleton_offsets.size());
                        index.macro_cache_core_tree_skeleton_offsets.reserve(
                            index.macro_cache_core_tree_skeleton_offsets.size() +
                            static_cast<std::size_t>(core_node_count64) + 1u);
                        for (std::uint64_t i = 0; i < core_node_count64 + 1u; ++i)
                        {
                            index.macro_cache_core_tree_skeleton_offsets.push_back(
                                narrow_u64(skel_offsets[i], "macro core skeleton offset"));
                        }
                        rec.core_tree_skeleton_offset_end =
                            u64_size_wide(index.macro_cache_core_tree_skeleton_offsets.size());

                        rec.core_tree_skeleton_edge_begin =
                            u64_size_wide(index.macro_cache_core_tree_skeleton_edges.size());
                        for (std::uint64_t i = 0; i < skel_edges_len64; ++i)
                        {
                            const SkeletonEdge64 &edge = skel_edges[i];
                            MacroCacheSkeletonEdgeRecord out{};
                            out.src = narrow_u64(edge.src, "macro skeleton src");
                            out.dst = narrow_u64(edge.dst, "macro skeleton dst");
                            out.real_edge =
                                narrow_invalid_u64(edge.real_edge, "macro skeleton real edge");
                            out.virtual_id =
                                narrow_invalid_u64(edge.virtual_id, "macro skeleton virtual id");
                            out.twin_tree_node =
                                narrow_invalid_u64(edge.twin_tree_node, "macro skeleton twin node");
                            out.twin_edge_idx =
                                narrow_invalid_u64(edge.twin_edge_idx, "macro skeleton twin edge");
                            index.macro_cache_core_tree_skeleton_edges.push_back(out);
                        }
                        rec.core_tree_skeleton_edge_end =
                            u64_size_wide(index.macro_cache_core_tree_skeleton_edges.size());

                        rec.core_tree_mapping_offset_begin =
                            u64_size_wide(index.macro_cache_core_tree_mapping_offsets.size());
                        index.macro_cache_core_tree_mapping_offsets.reserve(
                            index.macro_cache_core_tree_mapping_offsets.size() +
                            static_cast<std::size_t>(core_node_count64) + 1u);
                        for (std::uint64_t i = 0; i < core_node_count64 + 1u; ++i)
                        {
                            index.macro_cache_core_tree_mapping_offsets.push_back(
                                narrow_u64(mapping_offsets[i], "macro core mapping offset"));
                        }
                        rec.core_tree_mapping_offset_end =
                            u64_size_wide(index.macro_cache_core_tree_mapping_offsets.size());

                        rec.core_tree_mapping_begin =
                            u64_size_wide(index.macro_cache_core_tree_mapping.size());
                        if (mapping_len64 != 0)
                        {
                            index.macro_cache_core_tree_mapping.reserve(
                                index.macro_cache_core_tree_mapping.size() +
                                static_cast<std::size_t>(mapping_len64));
                            for (std::uint64_t i = 0; i < mapping_len64; ++i)
                            {
                                index.macro_cache_core_tree_mapping.push_back(
                                    narrow_u64(mapping[i], "macro core mapping"));
                            }
                        }
                        rec.core_tree_mapping_end =
                            u64_size_wide(index.macro_cache_core_tree_mapping.size());

                        rec.core_tree_skeleton_num_nodes_begin =
                            u64_size_wide(index.macro_cache_core_tree_skeleton_num_nodes.size());
                        index.macro_cache_core_tree_skeleton_num_nodes.reserve(
                            index.macro_cache_core_tree_skeleton_num_nodes.size() +
                            core_node_count);
                        for (std::uint64_t i = 0; i < core_node_count64; ++i)
                        {
                            index.macro_cache_core_tree_skeleton_num_nodes.push_back(
                                narrow_u64(skel_num_nodes[i], "macro core skeleton node count"));
                        }
                        rec.core_tree_skeleton_num_nodes_end =
                            u64_size_wide(index.macro_cache_core_tree_skeleton_num_nodes.size());
                    }
                }

                index.macro_cache_blocks.push_back(rec);
                if (stats)
                    ++stats->records;
                if (log_large_macro_candidate)
                {
                    std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                              << " stored_wide_downcast" << '\n';
                }
                return true;
            }
            if (!ffi_input_endpoints_usable)
            {
                if (stats)
                    ++stats->empty_or_endpoint_mismatch;
                if (log_large_macro_candidate)
                {
                    std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                              << " endpoint_fallback macros=" << view.macros_len
                              << " input_endpoints=" << view.input_endpoints_len
                              << " expected=" << expected_input_endpoints << '\n';
                }
            }
            if (log_large_macro_candidate)
            {
                std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                          << " compressed macros=" << view.macros_len
                          << " core_edges=" << view.core_edges_len
                          << " core_nodes=" << view.core_nodes_len << '\n';
            }

            auto u64_size = [](std::size_t value) -> std::uint64_t
            { return static_cast<std::uint64_t>(value); };

            MacroCacheBlockRecord rec{};
            rec.block = block_index;
            if (view.stats.fully_sp_reducible != 0)
            {
                rec.flags |= macro_cache_block_fully_sp_reducible_flag;
            }

            rec.macro_begin = u64_size(index.macro_cache_nodes.size());
            for (std::uint64_t i = 0; i < view.macros_len; ++i)
            {
                const SpCompressNode &node = view.macros_ptr[i];
                MacroCacheNodeRecord out{};
                out.kind = node.kind;
                out.left = node.left;
                out.right = node.right;
                out.children_offset = node.children_offset;
                out.children_count = node.children_count;
                index.macro_cache_nodes.push_back(out);
            }
            rec.macro_end = u64_size(index.macro_cache_nodes.size());

            rec.child_begin = u64_size(index.macro_cache_children.size());
            if (view.children_len != 0 && view.children_ptr != nullptr)
            {
                index.macro_cache_children.insert(index.macro_cache_children.end(),
                                                  view.children_ptr,
                                                  view.children_ptr + view.children_len);
            }
            rec.child_end = u64_size(index.macro_cache_children.size());

            rec.core_edge_begin = u64_size(index.macro_cache_core_edges.size());
            if (view.core_edges_len != 0 && view.core_edges_ptr != nullptr)
            {
                for (std::uint64_t i = 0; i < view.core_edges_len; ++i)
                {
                    const SpCompressCoreEdge &edge = view.core_edges_ptr[i];
                    MacroCacheCoreEdgeRecord out{};
                    out.u = edge.u;
                    out.v = edge.v;
                    out.child = edge.child;
                    index.macro_cache_core_edges.push_back(out);
                }
            }
            rec.core_edge_end = u64_size(index.macro_cache_core_edges.size());

            rec.core_node_begin = u64_size(index.macro_cache_core_nodes.size());
            if (view.core_nodes_len != 0 && view.core_nodes_ptr != nullptr)
            {
                index.macro_cache_core_nodes.insert(index.macro_cache_core_nodes.end(),
                                                    view.core_nodes_ptr,
                                                    view.core_nodes_ptr + view.core_nodes_len);
            }
            rec.core_node_end = u64_size(index.macro_cache_core_nodes.size());

            rec.input_endpoint_begin = u64_size(index.macro_cache_input_endpoints.size());
            if (ffi_input_endpoints_usable)
            {
                index.macro_cache_input_endpoints.insert(
                    index.macro_cache_input_endpoints.end(), view.input_endpoints_ptr,
                    view.input_endpoints_ptr + view.input_endpoints_len);
            }
            else
            {
                index.macro_cache_input_endpoints.reserve(
                    index.macro_cache_input_endpoints.size() +
                    static_cast<std::size_t>(expected_input_endpoints));
                for (std::uint32_t i = 0; i < edge_count; ++i)
                {
                    index.macro_cache_input_endpoints.push_back(sp_reduction_edges[i].u);
                    index.macro_cache_input_endpoints.push_back(sp_reduction_edges[i].v);
                }
            }
            rec.input_endpoint_end = u64_size(index.macro_cache_input_endpoints.size());

            index.macro_cache_input_edge_ids.insert(index.macro_cache_input_edge_ids.end(),
                                                    input_edge_ids.begin(), input_edge_ids.end());

            std::uint32_t core_inv_len = 0;
            const std::uint32_t *core_inv = sp_compress_core_node_inv(handle.get(), &core_inv_len);
            rec.core_node_inv_begin = u64_size(index.macro_cache_core_node_inv.size());
            if (core_inv_len != 0 && core_inv != nullptr)
            {
                index.macro_cache_core_node_inv.insert(index.macro_cache_core_node_inv.end(),
                                                       core_inv, core_inv + core_inv_len);
            }
            rec.core_node_inv_end = u64_size(index.macro_cache_core_node_inv.size());

            const SpqrTree *core_tree = sp_compress_get_core_spqr(handle.get());
            if (core_tree != nullptr)
            {
                std::uint32_t core_node_count = 0;
                std::uint32_t core_root = invalid_id;
                spqr_tree_info(core_tree, &core_node_count, &core_root);
                if (core_node_count != 0)
                {
                    rec.core_root = core_root;
                    rec.core_tree_node_count = core_node_count;
                    const std::uint8_t *types = spqr_tree_node_types_raw(core_tree);
                    const std::uint32_t *parents = spqr_tree_node_parents_raw(core_tree);
                    const std::uint32_t *child_offsets = spqr_tree_children_offsets_raw(core_tree);
                    std::uint32_t children_len = 0;
                    const std::uint32_t *children =
                        spqr_tree_children_raw(core_tree, &children_len);
                    const std::uint32_t *skel_offsets = spqr_tree_skeleton_offsets_raw(core_tree);
                    std::uint32_t skel_edges_len = 0;
                    const SkeletonEdge *skel_edges =
                        spqr_tree_skeleton_edges_raw(core_tree, &skel_edges_len);
                    const std::uint32_t *mapping_offsets = nullptr;
                    const std::uint32_t *mapping = nullptr;
                    std::uint32_t mapping_len = 0;
                    spqr_tree_node_mapping_raw(core_tree, &mapping_offsets, &mapping, &mapping_len);
                    const std::uint32_t *skel_num_nodes =
                        spqr_tree_skeleton_num_nodes_raw(core_tree);
                    if (!types || !parents || !child_offsets || !skel_offsets || !mapping_offsets ||
                        !skel_num_nodes || (children_len != 0 && !children) ||
                        (skel_edges_len != 0 && !skel_edges) || (mapping_len != 0 && !mapping))
                    {
                        if (stats)
                            ++stats->core_raw_missing;
                        return false;
                    }

                    rec.core_tree_node_type_begin =
                        u64_size(index.macro_cache_core_tree_node_types.size());
                    index.macro_cache_core_tree_node_types.insert(
                        index.macro_cache_core_tree_node_types.end(), types,
                        types + core_node_count);
                    rec.core_tree_node_type_end =
                        u64_size(index.macro_cache_core_tree_node_types.size());

                    rec.core_tree_parent_begin =
                        u64_size(index.macro_cache_core_tree_parents.size());
                    index.macro_cache_core_tree_parents.insert(
                        index.macro_cache_core_tree_parents.end(), parents,
                        parents + core_node_count);
                    rec.core_tree_parent_end = u64_size(index.macro_cache_core_tree_parents.size());

                    rec.core_tree_child_offset_begin =
                        u64_size(index.macro_cache_core_tree_child_offsets.size());
                    index.macro_cache_core_tree_child_offsets.insert(
                        index.macro_cache_core_tree_child_offsets.end(), child_offsets,
                        child_offsets + static_cast<std::size_t>(core_node_count) + 1u);
                    rec.core_tree_child_offset_end =
                        u64_size(index.macro_cache_core_tree_child_offsets.size());

                    rec.core_tree_child_begin =
                        u64_size(index.macro_cache_core_tree_children.size());
                    if (children_len != 0)
                    {
                        index.macro_cache_core_tree_children.insert(
                            index.macro_cache_core_tree_children.end(), children,
                            children + children_len);
                    }
                    rec.core_tree_child_end = u64_size(index.macro_cache_core_tree_children.size());

                    rec.core_tree_skeleton_offset_begin =
                        u64_size(index.macro_cache_core_tree_skeleton_offsets.size());
                    index.macro_cache_core_tree_skeleton_offsets.insert(
                        index.macro_cache_core_tree_skeleton_offsets.end(), skel_offsets,
                        skel_offsets + static_cast<std::size_t>(core_node_count) + 1u);
                    rec.core_tree_skeleton_offset_end =
                        u64_size(index.macro_cache_core_tree_skeleton_offsets.size());

                    rec.core_tree_skeleton_edge_begin =
                        u64_size(index.macro_cache_core_tree_skeleton_edges.size());
                    for (std::uint32_t i = 0; i < skel_edges_len; ++i)
                    {
                        const SkeletonEdge &edge = skel_edges[i];
                        MacroCacheSkeletonEdgeRecord out{};
                        out.src = edge.src;
                        out.dst = edge.dst;
                        out.real_edge = edge.real_edge;
                        out.virtual_id = edge.virtual_id;
                        out.twin_tree_node = edge.twin_tree_node;
                        out.twin_edge_idx = edge.twin_edge_idx;
                        index.macro_cache_core_tree_skeleton_edges.push_back(out);
                    }
                    rec.core_tree_skeleton_edge_end =
                        u64_size(index.macro_cache_core_tree_skeleton_edges.size());

                    rec.core_tree_mapping_offset_begin =
                        u64_size(index.macro_cache_core_tree_mapping_offsets.size());
                    index.macro_cache_core_tree_mapping_offsets.insert(
                        index.macro_cache_core_tree_mapping_offsets.end(), mapping_offsets,
                        mapping_offsets + static_cast<std::size_t>(core_node_count) + 1u);
                    rec.core_tree_mapping_offset_end =
                        u64_size(index.macro_cache_core_tree_mapping_offsets.size());

                    rec.core_tree_mapping_begin =
                        u64_size(index.macro_cache_core_tree_mapping.size());
                    if (mapping_len != 0)
                    {
                        index.macro_cache_core_tree_mapping.insert(
                            index.macro_cache_core_tree_mapping.end(), mapping,
                            mapping + mapping_len);
                    }
                    rec.core_tree_mapping_end =
                        u64_size(index.macro_cache_core_tree_mapping.size());

                    rec.core_tree_skeleton_num_nodes_begin =
                        u64_size(index.macro_cache_core_tree_skeleton_num_nodes.size());
                    index.macro_cache_core_tree_skeleton_num_nodes.insert(
                        index.macro_cache_core_tree_skeleton_num_nodes.end(), skel_num_nodes,
                        skel_num_nodes + core_node_count);
                    rec.core_tree_skeleton_num_nodes_end =
                        u64_size(index.macro_cache_core_tree_skeleton_num_nodes.size());
                }
            }

            index.macro_cache_blocks.push_back(rec);
            if (stats)
                ++stats->records;
            if (log_large_macro_candidate)
            {
                std::cerr << "[spqri] macro-cache large candidate block=" << block_index
                          << " stored" << '\n';
            }
            return true;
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
                      bool macro_tree_cache, std::uint64_t *output_block_count,
                      spqrv::SpqrViewData *spqr_view_out = nullptr,
                      topov::TopologyViewData *topology_view_out = nullptr,
                      topov::SpooledTopologyViewCollector *topology_spool_out = nullptr,
                      const SpqrViewStreamBegin *spqr_view_stream_begin = nullptr,
                      const SpqrViewStreamAppend *spqr_view_stream_append = nullptr,
                      bool force_structural_only = false,
                      const LiveSpqrBlockObserver *live_spqr_observer = nullptr,
                      const LiveTopologyPreparedObserver *live_topology_prepared_observer = nullptr,
                      const topov::LiveTopologyLogicalBinding *live_topology_binding = nullptr,
                      std::vector<spqrv::CompactSpqrTree> *transient_compact_spqr_out = nullptr,
                      splitv::SplitGraphData *transient_split_catalogue_out = nullptr,
                      TransientDirSpqrStreamContext *transient_dir_stream = nullptr,
                      const TopologyBeforeSpqr *topology_before_spqr = nullptr)
    {
        const bool direct_split_catalogue = transient_split_catalogue_out != nullptr;
        if ((node_count != 0 && local_to_global == nullptr && !direct_split_catalogue) ||
            (edge_count != 0 && (sources == nullptr || targets == nullptr)))
        {
            throw std::invalid_argument("invalid local SPQR graph");
        }
        const bool block_observation = live_spqr_observer != nullptr;
        const bool prepared_observation = live_topology_prepared_observer != nullptr;
        const bool logical_binding = live_topology_binding != nullptr;
        const bool live_observation = prepared_observation || block_observation;
        if (!valid_live_topology_observer_configuration(block_observation, prepared_observation,
                                                        logical_binding))
        {
            throw std::invalid_argument(
                "TOPVIEW prepared observer and logical binding must be supplied "
                "together; a block observer requires that pair");
        }
        const bool need_topology = topology_view_out != nullptr || topology_spool_out != nullptr ||
                                   live_topology_prepared_observer != nullptr ||
                                   live_spqr_observer != nullptr;
        const bool stream_spqr_view =
            spqr_view_stream_begin != nullptr || spqr_view_stream_append != nullptr;
        const bool capture_compact_plan =
            transient_compact_spqr_out != nullptr || transient_dir_stream != nullptr;
        const bool use_prepared_block_path = live_observation || capture_compact_plan;
        if (transient_dir_stream != nullptr)
            transient_dir_stream->completed = false;
        if (direct_split_catalogue &&
            (!capture_compact_plan || topology_view_out != nullptr ||
             topology_spool_out != nullptr || live_observation || spqr_view_out != nullptr ||
             stream_spqr_view || !force_structural_only ||
             !graph_profile_is_oriented_bidirected(canonical_graph_profile(profile))))
        {
            throw std::invalid_argument(
                "transient DIRSPQR catalogue requires the exclusive compact "
                "oriented route");
        }
        if (transient_dir_stream != nullptr &&
            (!direct_split_catalogue || transient_dir_stream->raw_projection == nullptr ||
             transient_dir_stream->hook == nullptr ||
             transient_dir_stream->hook->workspace == nullptr ||
             transient_dir_stream->hook->directed_sink == nullptr ||
             transient_dir_stream->hook->certificate_sink == nullptr))
        {
            throw std::invalid_argument("invalid transient DIRSPQR stream");
        }
        const bool skip_legacy_index_payload =
            force_structural_only || (stream_spqr_view && spqri_snapshot_only_large_on_enabled() &&
                                      !spqri_keep_legacy_shard_payload());
        if (force_structural_only && !stream_spqr_view && !capture_compact_plan &&
            !live_spqr_observer)
        {
            throw std::invalid_argument("structural-only SPQR build requires a tree output");
        }
        if (capture_compact_plan &&
            (stream_spqr_view || spqr_view_out != nullptr || live_spqr_observer != nullptr ||
             !force_structural_only ||
             !graph_profile_is_oriented_bidirected(canonical_graph_profile(profile))))
        {
            throw std::invalid_argument("transient compact SPQR output requires the exclusive "
                                        "structural-only oriented route");
        }
        if ((spqr_view_stream_begin == nullptr) != (spqr_view_stream_append == nullptr))
        {
            throw std::invalid_argument("incomplete SPQRVIEW stream callbacks");
        }
        if (stream_spqr_view && spqr_view_out != nullptr)
        {
            throw std::invalid_argument("SPQRVIEW cannot be buffered and streamed together");
        }

        if (topology_view_out != nullptr && topology_spool_out != nullptr)
        {
            throw std::invalid_argument("TOPOLOGY cannot be buffered and spooled together");
        }
        if (topology_spool_out != nullptr &&
            (live_topology_prepared_observer != nullptr || live_spqr_observer != nullptr))
        {
            throw std::invalid_argument("live TOPVIEW observers cannot use a TOPOLOGY spool");
        }

        spqr_ffi::GraphPtr component_graph(
            spqr_graph_from_arrays(node_count, sources, targets, edge_count));
        if (!component_graph)
            throw std::runtime_error("cannot build component graph");
        OptionalPhaseMemScope bc_mark("spqri/create/component_bc_tree_build");
        auto bc = spqr_ffi::build_bc_tree(component_graph.get());
        if (!bc)
            throw std::runtime_error("cannot build component BC-tree");
        component_graph.reset();

        const std::uint32_t block_count = spqr_bc_num_blocks(bc.get());
        const std::size_t workers =
            std::max<std::size_t>(1, std::min<std::size_t>(threads, block_count));
        if (output_block_count != nullptr)
            *output_block_count = block_count;
        if (spqr_view_stream_begin != nullptr)
        {
            (*spqr_view_stream_begin)(block_count);
        }
        if (transient_compact_spqr_out != nullptr && transient_dir_stream == nullptr)
        {
            transient_compact_spqr_out->clear();
            if (direct_split_catalogue)
            {
                transient_compact_spqr_out->resize(block_count);
            }
            else
            {
                transient_compact_spqr_out->reserve(block_count);
            }
        }

        if (direct_split_catalogue)
        {
            {
                OptionalPhaseMemScope phase_mark("spqri/create/prepare_transient_dir_spqr_layout");
                prepare_transient_dir_spqr_catalogue_layout(bc.get(), block_count, edge_count,
                                                            *transient_split_catalogue_out);
            }
            if (transient_dir_stream != nullptr)
            {
                // one very big block gets all threads instead of building blocks in parallel
                bool dominant_block = false;
                if (threads > 1u && edge_count >= 100000u)
                {
                    for (std::uint32_t block = 0u; block < block_count; ++block)
                    {
                        std::uint32_t block_edges = 0u;
                        spqr_bc_block_edges(bc.get(), block, &block_edges);
                        if (block_edges > edge_count - edge_count / 10u)
                        {
                            dominant_block = true;
                            break;
                        }
                    }
                }
                const bool parallel_compact =
                    threads > 1u && !env_flag_enabled("BF_DISABLE_PARALLEL_COMPACT_SUPERBUBBLES") &&
                    (dominant_block || env_flag_enabled("BF_ENABLE_PARALLEL_COMPACT_SUPERBUBBLES"));
                haplobubble::spqr_topology::OwnedSplitSuperbubbleComponentStream stream(
                    *transient_split_catalogue_out, *transient_dir_stream->raw_projection, 0u,
                    *transient_dir_stream->hook->workspace,
                    *transient_dir_stream->hook->directed_sink);
                const auto build_one = [&](std::uint32_t worker, std::uint32_t block)
                {
                    BlockDraft draft = prepare_block_input(bc.get(), block, sources, targets);
                    write_transient_dir_spqr_block(draft, block, edge_count,
                                                   *transient_split_catalogue_out);
                    draft = build_block_spqr(worker, block, profile, false, true, true,
                                             std::move(draft), nullptr, nullptr, nullptr, nullptr);
                    return std::move(draft.transient_compact_spqr_tree);
                };
                const auto consume_one = [&](std::uint32_t block, spqrv::CompactSpqrTree &&tree)
                {
                    stream.consume_block(
                        block, &tree,
                        parallel_compact ? checked_u32(threads, "compact superbubble worker count")
                                         : 1u);
                };

                if (parallel_compact || workers == 1u || block_count <= 1u)
                {
                    OptionalPhaseMemScope phase_mark(
                        "spqri/create/build_consume_transient_dir_spqr_blocks");
                    for (std::uint32_t block = 0; block < block_count; ++block)
                    {
                        consume_one(block, build_one(0u, block));
                    }
                }
                else
                {
                    // batch only runs of small blocks, a big block always goes alone
                    std::vector<std::uint32_t> batch_starts;
                    batch_starts.push_back(0u);
                    for (std::uint32_t first = 0; first < block_count;)
                    {
                        std::uint32_t end = first;
                        std::uint64_t edges = 0;
                        const std::uint32_t limit = block_count >= 1024u ? 32u : 1u;
                        while (end < block_count && end - first < limit)
                        {
                            std::uint32_t count = 0;
                            spqr_bc_block_edges(bc.get(), end, &count);
                            if (end != first && (count > 4096u || edges + count > 4096u))
                                break;
                            edges += count;
                            ++end;
                            if (edges >= 4096u)
                                break;
                        }
                        batch_starts.push_back(end);
                        first = end;
                    }
                    const std::uint64_t batch_count = batch_starts.size() - 1u;
                    struct ReadyPlanSlot
                    {
                        std::uint64_t batch = UINT64_MAX;
                        std::optional<std::vector<spqrv::CompactSpqrTree>> trees;
                    };
                    // the caller thread reads the results, so use one less producer
                    const std::size_t producer_count = workers - 1u;
                    const std::size_t capacity = producer_count;
                    std::vector<ReadyPlanSlot> slots(capacity);
                    std::atomic<std::uint64_t> next_batch{0u};
                    std::uint64_t consumed_batches = 0u;
                    std::uint64_t consumed_blocks = 0u;
                    bool cancelled = false;
                    std::exception_ptr error;
                    std::mutex queue_mutex;
                    std::condition_variable queue_changed;
                    util::thread_group pool;
                    pool.reserve(producer_count);
                    {
                        OptionalPhaseMemScope phase_mark(
                            "spqri/create/build_consume_transient_dir_spqr_blocks");
                        for (std::size_t worker = 0; worker < producer_count; ++worker)
                        {
                            pool.emplace_back(
                                [&, worker]()
                                {
                                    try
                                    {
                                        while (true)
                                        {
                                            const std::uint64_t batch =
                                                next_batch.fetch_add(1u, std::memory_order_relaxed);
                                            if (batch >= batch_count)
                                                break;
                                            {
                                                std::unique_lock<std::mutex> lock(queue_mutex);
                                                queue_changed.wait(
                                                    lock,
                                                    [&]() {
                                                        return cancelled ||
                                                               batch < consumed_batches + capacity;
                                                    });
                                                if (cancelled)
                                                    return;
                                            }
                                            std::vector<spqrv::CompactSpqrTree> trees;
                                            trees.reserve(batch_starts[batch + 1u] -
                                                          batch_starts[batch]);
                                            for (auto block = batch_starts[batch];
                                                 block < batch_starts[batch + 1u]; ++block)
                                                trees.push_back(build_one(
                                                    checked_u32(worker,
                                                                "DIRSPQR transient worker index"),
                                                    block));
                                            {
                                                std::lock_guard<std::mutex> lock(queue_mutex);
                                                if (cancelled)
                                                    return;
                                                ReadyPlanSlot &slot = slots[batch % capacity];
                                                if (slot.trees.has_value())
                                                {
                                                    throw std::logic_error(
                                                        "DIRSPQR plan ring overwrite");
                                                }
                                                slot.batch = batch;
                                                slot.trees.emplace(std::move(trees));
                                            }
                                            queue_changed.notify_all();
                                        }
                                    }
                                    catch (...)
                                    {
                                        {
                                            std::lock_guard<std::mutex> lock(queue_mutex);
                                            if (!error)
                                                error = std::current_exception();
                                            cancelled = true;
                                        }
                                        queue_changed.notify_all();
                                    }
                                });
                        }

                        for (std::uint64_t batch = 0; batch < batch_count; ++batch)
                        {
                            std::vector<spqrv::CompactSpqrTree> trees;
                            {
                                std::unique_lock<std::mutex> lock(queue_mutex);
                                ReadyPlanSlot &slot = slots[batch % capacity];
                                queue_changed.wait(lock,
                                                   [&]() {
                                                       return cancelled ||
                                                              (slot.trees.has_value() &&
                                                               slot.batch == batch);
                                                   });
                                if (cancelled && (!slot.trees.has_value() || slot.batch != batch))
                                {
                                    break;
                                }
                                trees = std::move(*slot.trees);
                                slot.trees.reset();
                                slot.batch = UINT64_MAX;
                            }
                            try
                            {
                                if (trees.size() != batch_starts[batch + 1u] - batch_starts[batch])
                                    throw std::logic_error("incomplete transient DIRSPQR batch");
                                for (auto block = batch_starts[batch];
                                     block < batch_starts[batch + 1u]; ++block)
                                {
                                    auto &tree = trees[block - batch_starts[batch]];
                                    consume_one(block, std::move(tree));
                                    tree = spqrv::CompactSpqrTree{};
                                    ++consumed_blocks;
                                }
                            }
                            catch (...)
                            {
                                {
                                    std::lock_guard<std::mutex> lock(queue_mutex);
                                    if (!error)
                                        error = std::current_exception();
                                    cancelled = true;
                                }
                                queue_changed.notify_all();
                                break;
                            }
                            {
                                std::lock_guard<std::mutex> lock(queue_mutex);
                                consumed_batches = batch + 1u;
                            }
                            queue_changed.notify_all();
                        }
                        for (auto &worker : pool)
                            worker.join();
                    }
                    if (error)
                        std::rethrow_exception(error);
                    if (consumed_blocks != block_count)
                    {
                        throw std::logic_error("incomplete transient DIRSPQR plan stream");
                    }
                }
                bc.reset();
                const auto certificate = stream.finish();
                transient_dir_stream->hook->certificate_sink->push(
                    transient_dir_stream->shard_index, certificate);
                transient_dir_stream->completed = true;
                auto index = std::make_unique<IndexedSpqrTree>();
                index->slim_record_tables = true;
                index->block_to_tree_nodes_identity = true;
                index->tree_node_real_edges_identity = true;
                index->format_version = "v0.4";
                index->format_url = "https://github.com/sebschmi/SPQR-tree-file-format";
                index->graph_view = canonical_graph_profile(profile);
                index->compact_graph_node_count = node_count;
                return index;
            }
            std::atomic<std::uint32_t> next{0};
            std::exception_ptr error;
            std::mutex error_mutex;
            {
                OptionalPhaseMemScope phase_mark("spqri/create/build_transient_dir_spqr_blocks");
                util::thread_group pool;
                pool.reserve(workers);
                for (std::size_t worker = 0; worker < workers; ++worker)
                {
                    pool.emplace_back(
                        [&, worker]()
                        {
                            try
                            {
                                while (true)
                                {
                                    const std::uint32_t block = next.fetch_add(1);
                                    if (block >= block_count)
                                        break;
                                    BlockDraft draft =
                                        prepare_block_input(bc.get(), block, sources, targets);
                                    write_transient_dir_spqr_block(draft, block, edge_count,
                                                                   *transient_split_catalogue_out);
                                    draft = build_block_spqr(
                                        checked_u32(worker, "DIRSPQR transient worker index"),
                                        block, profile, false, true, true, std::move(draft),
                                        nullptr, nullptr, nullptr, nullptr);
                                    (*transient_compact_spqr_out)[block] =
                                        std::move(draft.transient_compact_spqr_tree);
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
            }
            if (error)
                std::rethrow_exception(error);
            bc.reset();
            auto index = std::make_unique<IndexedSpqrTree>();
            index->slim_record_tables = true;
            index->block_to_tree_nodes_identity = true;
            index->tree_node_real_edges_identity = true;
            index->format_version = "v0.4";
            index->format_url = "https://github.com/sebschmi/SPQR-tree-file-format";
            index->graph_view = canonical_graph_profile(profile);
            index->compact_graph_node_count = node_count;
            return index;
        }

        // When streaming, keep only the topology inputs of each block,
        // not the whole block draft
        const bool slim_streaming_drafts = !use_prepared_block_path && skip_legacy_index_payload &&
                                           spqr_view_stream_append != nullptr && workers == 1u;
        if (topology_before_spqr != nullptr &&
            (!slim_streaming_drafts || topology_view_out == nullptr ||
             topology_spool_out != nullptr))
        {
            throw std::invalid_argument(
                "TOPOLOGY-before-SPQR requires the sequential structural-only "
                "streaming route with a TOPOLOGY output");
        }
        std::vector<BlockDraft> drafts(slim_streaming_drafts ? 0u : block_count);
        std::vector<BlockInputDraft> input_drafts;
        std::optional<topov::TopologyViewData> topology_view;
        bool spqr_view_stream_written_inline = false;
        bool topology_built_before_spqr = false;

        if (!use_prepared_block_path)
        {
            if (slim_streaming_drafts)
            {
                OptionalPhaseMemScope all_drafts_mark(
                    "spqri/create/build_all_block_drafts_streaming_spqrview");
                const bool keep_inputs =
                    topology_view_out != nullptr || topology_spool_out != nullptr;
                if (topology_before_spqr != nullptr)
                {
                    // The topology data needs only the block inputs, so build it first, then each SPQR tree
                    input_drafts.resize(block_count);
                    for (std::uint32_t block = 0; block < block_count; ++block)
                    {
                        BlockDraft draft = prepare_block_input(bc.get(), block, sources, targets);
                        auto &input = input_drafts[block];
                        input.nodes = std::move(draft.nodes);
                        input.input_edges = std::move(draft.input_edges);
                        input.input_local_endpoints = std::move(draft.input_local_endpoints);
                    }
                    {
                        OptionalPhaseMemScope phase_mark("spqri/create/build_topology_view");
                        build_topology_view_from_local_graph(
                            graph, local_to_global, node_count, sources, targets, orientations,
                            edge_count, bc.get(), input_drafts, *topology_view_out);
                    }
                    (*topology_before_spqr)(*topology_view_out);
                    topology_built_before_spqr = true;
                }
                if (topology_built_before_spqr)
                {
                    for (std::uint32_t block = 0; block < block_count; ++block)
                    {
                        BlockDraft draft = build_block_from_prepared_input(
                            bc.get(), block, std::move(input_drafts[block]), profile,
                            spqr_view_out != nullptr || stream_spqr_view,
                            skip_legacy_index_payload);
                        (*spqr_view_stream_append)(std::move(draft.spqr_view_block));
                    }
                    std::vector<BlockInputDraft>().swap(input_drafts);
                }
                else
                {
                    if (keep_inputs)
                        input_drafts.resize(block_count);
                    for (std::uint32_t block = 0; block < block_count; ++block)
                    {
                        BlockDraft draft = build_block(bc.get(), block, sources, targets, profile,
                                                       spqr_view_out != nullptr || stream_spqr_view,
                                                       skip_legacy_index_payload);
                        (*spqr_view_stream_append)(std::move(draft.spqr_view_block));
                        if (keep_inputs)
                        {
                            auto &input = input_drafts[block];
                            input.nodes = std::move(draft.nodes);
                            input.input_edges = std::move(draft.input_edges);
                            input.input_local_endpoints = std::move(draft.input_local_endpoints);
                        }
                    }
                }
                spqr_view_stream_written_inline = true;
            }
            else
            {
                std::atomic<std::uint32_t> next{0};
                std::exception_ptr error;
                std::mutex error_mutex;
                {
                    OptionalPhaseMemScope all_drafts_mark("spqri/create/build_all_block_drafts");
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
                                        drafts[block] = build_block(
                                            bc.get(), block, sources, targets, profile,
                                            spqr_view_out != nullptr || stream_spqr_view,
                                            skip_legacy_index_payload);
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
                }
                if (error)
                    std::rethrow_exception(error);
            }

            // write and free the SPQR blocks now, before the big topology columns
            if (spqr_view_stream_append != nullptr && !spqr_view_stream_written_inline)
            {
                OptionalPhaseMemScope phase_mark("spqri/create/write_spqrview_stream_blocks");
                for (std::uint32_t block = 0; block < block_count; ++block)
                {
                    (*spqr_view_stream_append)(std::move(drafts[block].spqr_view_block));
                    drafts[block].spqr_view_block = spqrv::SpqrTreeBlockData{};
                }
            }

            if (!topology_built_before_spqr)
                topology_view.emplace();
            if (!topology_built_before_spqr &&
                (topology_view_out != nullptr || topology_spool_out != nullptr))
            {
                OptionalPhaseMemScope phase_mark("spqri/create/build_topology_view");
                if (slim_streaming_drafts)
                {
                    build_topology_view_from_local_graph(graph, local_to_global, node_count,
                                                         sources, targets, orientations, edge_count,
                                                         bc.get(), input_drafts, *topology_view);
                    std::vector<BlockInputDraft>().swap(input_drafts);
                }
                else
                {
                    build_topology_view_from_local_graph(graph, local_to_global, node_count,
                                                         sources, targets, orientations, edge_count,
                                                         bc.get(), drafts, *topology_view);
                }
            }
        }
        else
        {

            // phase 1. Fix the block list and input order. No SPQR tree yet
            topov::TopologyViewData *observed_topology_view = nullptr;
            {
                OptionalPhaseMemScope phase_mark("spqri/create/prepare_all_block_inputs");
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
                                    drafts[block] =
                                        prepare_block_input(bc.get(), block, sources, targets);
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
            }

            // phase 2 builds the topology data before any SPQR tree
            if (need_topology)
            {
                // Saved pointers may point into this object, so build straight into the caller's object
                if (topology_view_out != nullptr)
                {
                    observed_topology_view = topology_view_out;
                }
                else
                {
                    topology_view.emplace();
                    observed_topology_view = &*topology_view;
                }
                OptionalPhaseMemScope phase_mark("spqri/create/build_topology_view");
                build_topology_view_from_local_graph(graph, local_to_global, node_count, sources,
                                                     targets, orientations, edge_count, bc.get(),
                                                     drafts, *observed_topology_view);
                if (observed_topology_view->blocks.size() != block_count)
                {
                    throw std::runtime_error("TOPOLOGY block catalogue differs from BC-tree");
                }
            }

            // Open the topology data once per index part. It must live until all SPQR workers are done
            std::optional<topov::MappedTopologyView> validated_topology;
            std::uint64_t topology_deep_bind_count = 0;
            if (live_topology_prepared_observer != nullptr)
            {
                topov::LiveTopologyLogicalBinding binding = *live_topology_binding;
                if (binding.counts.nodes != node_count || binding.counts.edges != edge_count ||
                    binding.counts.components != 1u ||
                    (binding.counts.blocks != 0u && binding.counts.blocks != block_count))
                {
                    throw std::runtime_error(
                        "TOPVIEW logical shard counts disagree with local graph");
                }
                binding.counts.blocks = block_count;
                validated_topology.emplace(
                    topov::MappedTopologyView::bind_owned_once(*observed_topology_view, binding));
                ++topology_deep_bind_count;
            }
            if (topology_deep_bind_count != (live_topology_prepared_observer == nullptr ? 0u : 1u))
            {
                throw std::logic_error("TOPVIEW owning facade bind count changed");
            }
            std::uint64_t topology_prepared_callback_count = 0;
            if (live_topology_prepared_observer != nullptr)
            {
                (*live_topology_prepared_observer)(*validated_topology);
                ++topology_prepared_callback_count;
            }
            if (topology_prepared_callback_count !=
                (live_topology_prepared_observer == nullptr ? 0u : 1u))
            {
                throw std::logic_error("TOPVIEW prepared observer callback count changed");
            }
            std::atomic<std::uint64_t> observer_callback_count{0};

            // Builds each SPQR tree once. Each worker writes only to its own buffer
            if (skip_legacy_index_payload && spqr_view_stream_append != nullptr && workers == 1u)
            {
                OptionalPhaseMemScope phase_mark("spqri/create/build_spqr_once_streaming_spqrview");
                for (std::uint32_t block = 0; block < block_count; ++block)
                {
                    drafts[block] = build_block_spqr(
                        0u, block, profile, spqr_view_out != nullptr || stream_spqr_view,
                        skip_legacy_index_payload, capture_compact_plan, std::move(drafts[block]),
                        observed_topology_view, validated_topology ? &*validated_topology : nullptr,
                        live_spqr_observer,
                        live_spqr_observer != nullptr ? &observer_callback_count : nullptr);
                    (*spqr_view_stream_append)(std::move(drafts[block].spqr_view_block));
                    drafts[block] = BlockDraft{};
                }
                spqr_view_stream_written_inline = true;
            }
            else
            {
                OptionalPhaseMemScope phase_mark("spqri/create/build_all_spqr_once");
                std::atomic<std::uint32_t> next{0};
                std::exception_ptr error;
                std::mutex error_mutex;
                util::thread_group pool;
                pool.reserve(workers);
                for (std::size_t worker = 0; worker < workers; ++worker)
                {
                    pool.emplace_back(
                        [&, worker]()
                        {
                            try
                            {
                                while (true)
                                {
                                    const std::uint32_t block = next.fetch_add(1);
                                    if (block >= block_count)
                                        break;
                                    drafts[block] = build_block_spqr(
                                        checked_u32(worker, "TOPVIEW worker index"), block, profile,
                                        spqr_view_out != nullptr || stream_spqr_view,
                                        skip_legacy_index_payload, capture_compact_plan,
                                        std::move(drafts[block]), observed_topology_view,
                                        validated_topology ? &*validated_topology : nullptr,
                                        live_spqr_observer,
                                        live_spqr_observer != nullptr ? &observer_callback_count
                                                                      : nullptr);
                                    if (skip_legacy_index_payload)
                                    {
                                        release_prepared_block_inputs(drafts[block]);
                                    }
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
            }

            if (transient_compact_spqr_out != nullptr)
            {
                for (std::uint32_t block = 0; block < block_count; ++block)
                {
                    transient_compact_spqr_out->push_back(
                        std::move(drafts[block].transient_compact_spqr_tree));
                }
            }

            const std::uint64_t observed_blocks =
                observer_callback_count.load(std::memory_order_relaxed);
            if ((live_spqr_observer != nullptr && observed_blocks != block_count) ||
                (live_spqr_observer == nullptr && observed_blocks != 0u))
            {
                throw std::runtime_error(
                    "TOPVIEW observer callback count differs from block catalogue");
            }

            if (spqr_view_stream_append != nullptr && !spqr_view_stream_written_inline)
            {
                OptionalPhaseMemScope phase_mark("spqri/create/write_spqrview_stream_blocks");
                for (std::uint32_t block = 0; block < block_count; ++block)
                {
                    (*spqr_view_stream_append)(std::move(drafts[block].spqr_view_block));
                    drafts[block].spqr_view_block = spqrv::SpqrTreeBlockData{};
                }
            }
        }

        if (topology_spool_out != nullptr)
        {
            OptionalPhaseMemScope phase_mark("spqri/create/spool_topology_view");
            collect_topology_view_for_spool(*topology_view, *topology_spool_out);
            topology_view.reset();
        }

        if (skip_legacy_index_payload)
        {
            if (topology_view_out != nullptr && !use_prepared_block_path &&
                !topology_built_before_spqr)
            {
                *topology_view_out = std::move(*topology_view);
            }
            else if (topology_view_out == nullptr)
            {
                topology_view.reset();
            }
            bc.reset();
            component_graph.reset();
            drafts.clear();
            auto index = std::make_unique<IndexedSpqrTree>();
            index->slim_record_tables = true;
            index->block_to_tree_nodes_identity = true;
            index->tree_node_real_edges_identity = true;
            index->format_version = "v0.4";
            index->format_url = "https://github.com/sebschmi/SPQR-tree-file-format";
            index->graph_view = canonical_graph_profile(profile);
            index->compact_graph_node_count = node_count;
            return index;
        }

        bc.reset();
        component_graph.reset();

        auto index = std::make_unique<IndexedSpqrTree>();
        index->slim_record_tables = true;
        index->block_to_tree_nodes_identity = true;
        index->tree_node_real_edges_identity = true;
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
            const std::uint8_t orientation = component_edge_orientation(orientations, edge);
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

        const bool write_macro_cache =
            macro_tree_cache && graph_profile_is_raw_or_parallel_subdivided(index->graph_view);
        MacroCacheBuildStats macro_cache_stats;
        spqrv::SpqrViewData spqr_view;
        if (spqr_view_out != nullptr)
        {
            spqr_view.tree_blocks.reserve(block_count);
        }
        {
            OptionalPhaseMemScope phase_mark("spqri/create/append_index_and_macro_cache");
            for (std::uint32_t block = 0; block < block_count; ++block)
            {
                auto &draft = drafts[block];
                const std::uint32_t block_index = index->block_count();
                append_block(*index, draft, sources, targets, orientations);
                append_macro_tree_cache_for_draft(*index, block_index, draft, sources, targets,
                                                  write_macro_cache, &macro_cache_stats);
                if (spqr_view_out != nullptr)
                {
                    spqr_view.tree_blocks.push_back(std::move(draft.spqr_view_block));
                }
                draft = BlockDraft{};
            }
        }
        if (macro_tree_cache)
        {
            std::cerr << "[spqri] macro-tree cache records in shard: " << macro_cache_stats.records
                      << " candidates=" << macro_cache_stats.candidates
                      << " disabled=" << macro_cache_stats.disabled
                      << " node_lt3=" << macro_cache_stats.node_lt3
                      << " edge_lt_min=" << macro_cache_stats.edge_lt_min
                      << " compress_fail=" << macro_cache_stats.compress_fail
                      << " empty_or_endpoint_mismatch="
                      << macro_cache_stats.empty_or_endpoint_mismatch
                      << " core_raw_missing=" << macro_cache_stats.core_raw_missing
                      << " max_nodes=" << macro_cache_stats.max_nodes
                      << " max_edges=" << macro_cache_stats.max_edges << '\n';
        }
        index->block_tree_edge_counts_ready = true;
        index->finalize_preindexed();
        if (spqr_view_out != nullptr)
        {
            *spqr_view_out = std::move(spqr_view);
        }
        if (topology_view_out != nullptr && !use_prepared_block_path)
        {
            *topology_view_out = std::move(*topology_view);
        }
        return index;
    }

    static std::unique_ptr<IndexedSpqrTree> build_component_index(
        const gfa_wide::Graph &graph, const gfa_wide::Partition &partition,
        std::size_t component_index, std::uint32_t threads, std::string_view profile,
        bool macro_tree_cache, std::uint64_t *output_block_count,
        spqrv::SpqrViewData *spqr_view_out = nullptr,
        topov::TopologyViewData *topology_view_out = nullptr,
        topov::SpooledTopologyViewCollector *topology_spool_out = nullptr,
        const SpqrViewStreamBegin *spqr_view_stream_begin = nullptr,
        const SpqrViewStreamAppend *spqr_view_stream_append = nullptr,
        const LiveSpqrBlockObserver *live_spqr_observer = nullptr,
        const LiveTopologyPreparedObserver *live_topology_prepared_observer = nullptr,
        const topov::LiveTopologyLogicalBinding *live_topology_binding = nullptr,
        bool transient_raw_query = false)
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
                                 threads, profile, macro_tree_cache, output_block_count,
                                 spqr_view_out, topology_view_out, topology_spool_out,
                                 spqr_view_stream_begin, spqr_view_stream_append,
                                 transient_raw_query, live_spqr_observer,
                                 live_topology_prepared_observer, live_topology_binding);
    }

    static std::vector<std::uint8_t> serialize_index(std::unique_ptr<IndexedSpqrTree> index)
    {
        OptionalPhaseMemScope phase_mark("spqri/create/serialize_index_payload_vector");
        std::vector<std::uint8_t> bytes;
        VectorBuffer buffer(bytes);
        std::ostream out(&buffer);
        index->save_binary(out);
        return bytes;
    }

    static void write_embedded_index_payload(std::ostream &outer, const IndexedSpqrTree &index)
    {
        OptionalPhaseMemScope phase_mark("spqri/create/serialize_index_payload_relative");
        RelativeOutputBuffer buffer(outer, "partitioned SPQR shard payload");
        std::ostream payload(&buffer);
        index.save_binary(payload);
        payload.flush();
        if (!payload)
        {
            throw std::runtime_error("cannot finish embedded partitioned SPQR shard payload");
        }
        buffer.finish();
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
        spqrv::SpqrViewData spqr_view;
        topov::TopologyViewData topology_view;
    };

    // keeps the tree only until the writer has streamed it, with no extra byte copy
    struct IndexedComponentFragment
    {
        std::unique_ptr<IndexedSpqrTree> index;
        std::uint64_t blocks = 0;
        spqrv::SpqrViewData spqr_view;
        // Declare the data before the view into it. The data is never moved while the view is used
        topov::TopologyViewData topology_view;
        std::optional<topov::MappedTopologyView> raw_projection;
        const IndexedComponentFragment *raw_projection_fragment_owner = nullptr;
        const topov::TopologyViewData *raw_projection_topology_owner = nullptr;
        const std::uint64_t *raw_projection_mapping = nullptr;
        std::uint64_t raw_projection_mapping_count = 0;
        std::uint64_t raw_projection_capture_count = 0;

        void require_raw_projection_owner(const topov::LiveTopologyLogicalBinding &binding,
                                          std::string_view phase) const
        {
            const auto fail_owner = [phase](const char *what)
            {
                throw std::logic_error(std::string("raw TOPOLOGY owner changed at ") +
                                       std::string(phase) + ": " + what);
            };
            if (!raw_projection.has_value() || raw_projection_capture_count != 1u ||
                raw_projection_fragment_owner != this ||
                raw_projection_topology_owner != &topology_view)
            {
                fail_owner("facade/fragment identity");
            }
            if (raw_projection_mapping != binding.local_to_global.data ||
                raw_projection_mapping_count != binding.local_to_global.size)
            {
                fail_owner("partition mapping address");
            }
            const auto require_column = [&](const auto &column, const auto &owner)
            {
                const auto *const owner_data = owner.empty() ? nullptr : owner.data();
                if (column.data != owner_data ||
                    column.size != static_cast<std::uint64_t>(owner.size()))
                {
                    fail_owner("native column address");
                }
            };
            require_column(raw_projection->components(), topology_view.components);
            require_column(raw_projection->nodes(), topology_view.nodes);
            require_column(raw_projection->edges(), topology_view.edges);
            require_column(raw_projection->csr_offsets(), topology_view.csr_offsets);
            require_column(raw_projection->csr_arcs(), topology_view.csr_arcs);
            require_column(raw_projection->blocks(), topology_view.blocks);
            require_column(raw_projection->block_nodes(), topology_view.block_nodes);
            require_column(raw_projection->block_node_degree_codes(),
                           topology_view.block_node_degree_codes);
            require_column(raw_projection->block_input_edge_ids(),
                           topology_view.block_input_edge_ids);
            require_column(raw_projection->block_input_orientations(),
                           topology_view.block_input_orientations);
            require_column(raw_projection->block_input_endpoints(),
                           topology_view.block_input_endpoints);
            require_column(raw_projection->cuts(), topology_view.cuts);
            require_column(raw_projection->cut_incidences(), topology_view.cut_incidences);
            if (raw_projection->header().node_count != binding.counts.nodes ||
                raw_projection->header().edge_count != binding.counts.edges ||
                raw_projection->header().component_count != binding.counts.components ||
                raw_projection->header().block_count != blocks ||
                raw_projection->counts().nodes != binding.counts.nodes ||
                raw_projection->counts().edges != binding.counts.edges ||
                raw_projection->counts().components != binding.counts.components ||
                raw_projection->counts().blocks != blocks)
            {
                fail_owner("logical counts");
            }
        }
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
        spqr_partition_index::WideSpqrGraph query_source_graph;
    };

    struct WideComponentInput
    {
        gfa_wide::EdgeColumns *edges = nullptr;
        std::size_t begin = 0;
        std::size_t count = 0;

        std::size_t size() const noexcept { return count; }
        bool owns_all_edges() const noexcept { return begin == 0 && count == edges->size(); }
        bool uses_u32() const noexcept { return edges->source.uses_u32(); }
        bool uses_u64() const noexcept { return edges->source.uses_u64(); }
        std::uint64_t source(std::size_t edge) const { return edges->source[begin + edge]; }
        std::uint64_t target(std::size_t edge) const { return edges->target[begin + edge]; }
        std::uint8_t orientation(std::size_t edge) const
        {
            return edges->orientation[begin + edge];
        }

        template <class Value> const Value *data_at(const Value *values) const noexcept
        {
            return count == 0 || values == nullptr ? nullptr : values + begin;
        }

        const std::uint32_t *source_u32() const noexcept
        {
            return data_at(edges->source.u32_data());
        }
        const std::uint32_t *target_u32() const noexcept
        {
            return data_at(edges->target.u32_data());
        }
        const std::uint32_t *source_low() const noexcept
        {
            return data_at(edges->source.low_data());
        }
        const std::uint8_t *source_high() const noexcept
        {
            return data_at(edges->source.high_data());
        }
        const std::uint32_t *target_low() const noexcept
        {
            return data_at(edges->target.low_data());
        }
        const std::uint8_t *target_high() const noexcept
        {
            return data_at(edges->target.high_data());
        }
        const std::uint64_t *source_u64() const noexcept
        {
            return data_at(edges->source.u64_data());
        }
        const std::uint64_t *target_u64() const noexcept
        {
            return data_at(edges->target.u64_data());
        }

        void release_source() { edges->source.clear(); }
        void release_target() { edges->target.clear(); }
        void release_orientation() { std::vector<std::uint8_t>().swap(edges->orientation); }
    };

    WideBlocks build_component_blocks(std::uint64_t nodes, const WideComponentInput &input,
                                      bool cyclic_only)
    {
        if (!cyclic_only)
        {
            if (input.uses_u32())
                return build_wide_blocks(nodes, input.source_u32(), input.target_u32(),
                                         input.size(), true);
            if (input.uses_u64())
                return build_wide_blocks(nodes, input.source_u64(), input.target_u64(),
                                         input.size());
            return build_wide_blocks(nodes, input.source_low(), input.source_high(),
                                     input.target_low(), input.target_high(), input.size(), true);
        }
        if (input.uses_u32())
        {
            return build_wide_cyclic_blocks(nodes, input.source_u32(), input.target_u32(),
                                            input.size());
        }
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
                              const std::uint64_t *mapping, bool identity_mapping,
                              const std::uint32_t *compact_mapping = nullptr)
            : manifest_(manifest), manifest_degrees_(manifest_degrees), cut_vertices_(cut_vertices),
              cut_degrees_(cut_degrees), mapping_(mapping), compact_mapping_(compact_mapping),
              identity_mapping_(identity_mapping)
        {
            // At most one node mapping, either the 64 bit one or its 32 bit copy
            if (cut_degrees_.size() != cut_vertices_.size() ||
                (mapping_ != nullptr && compact_mapping_ != nullptr) ||
                (!identity_mapping_ && mapping_ == nullptr && compact_mapping_ == nullptr))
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
                    : compact_mapping_ != nullptr
                        ? std::uint64_t{compact_mapping_[checked_size(node,
                                                                      "too many component nodes")]}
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
        const std::uint32_t *compact_mapping_ = nullptr;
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

    // The S/P reduction is done with this column, so free it before the tree of the remaining part is built
    void release_edge64_contractible_column(void *column)
    {
        std::vector<std::uint8_t>().swap(*static_cast<std::vector<std::uint8_t> *>(column));
    }

    WideFragment prepare_wide_block_payload(
        const std::uint64_t *component_node_mapping, std::uint64_t component_node_count,
        bool identity_mapping, WideComponentInput &input, WideBlocks &forest, std::size_t block,
        const CutIndex *cut_index, CutIncidenceCollector *cut_incidences,
        std::uint64_t manifest_block, std::uint32_t threads, bool release_input_columns,
        spqrv::CompactSpqrTree *query_compact_tree = nullptr,
        Edge64SourceReduction *query_edge64_reduction = nullptr, bool last_query_block = false,
        std::vector<std::uint32_t> *query_component_nodes = nullptr,
        const std::function<void()> &release_consumed_mapping = {},
        std::vector<std::uint32_t> *persisted_compact_mapping = nullptr)
    {
        check_wide_block(forest, block);
        const std::uint64_t node_begin = forest.node_offsets[block];
        const std::uint64_t edge_begin = forest.edge_offsets[block];
        const std::size_t node_count =
            checked_size(forest.node_offsets[block + 1] - node_begin, "too many block nodes");
        const std::size_t edge_count =
            checked_size(forest.edge_offsets[block + 1] - edge_begin, "too many block edges");
        if (edge_count <= 4096)
            threads = 1;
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
        {
            if (query_component_nodes)
                query_component_nodes->resize(node_count);
            else if (persisted_compact_mapping)
                persisted_compact_mapping->resize(node_count);
            else
                fragment.local_to_global.resize(node_count);
        }
        std::unique_ptr<LocalNodeMap> local_by_component;
        if (!direct_component_nodes)
        {
            local_by_component =
                std::make_unique<LocalNodeMap>(component_size, node_count, threads);
        }
        const auto record_node = [&](std::size_t local, std::uint64_t component_node)
        {
            if (query_component_nodes)
            {
                (*query_component_nodes)[local] =
                    spqr_partition_index::wide_query_detail::id32(component_node);
            }
            else
            {
                const auto global = identity_mapping
                                        ? component_node
                                        : component_node_mapping[checked_size(
                                              component_node, "too many component nodes")];
                // the caller checks that global ids fit in 32 bits (UINT32_MAX is valid)
                if (persisted_compact_mapping)
                    (*persisted_compact_mapping)[local] = static_cast<std::uint32_t>(global);
                else
                    fragment.local_to_global[local] = global;
            }
        };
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
                record_node(local, component_node);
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
                    record_node(next_local, component_node);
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

        // this block has its own mapping now, so the shared one can be freed
        if (release_consumed_mapping)
            release_consumed_mapping();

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

        // rows keep their order, sign and count. Edge numbers stay 64 bit
        const bool source_nontrivial = node_count >= 3u && edge_count >= 2u;
        const bool reduce_edge64 = query_edge64_reduction != nullptr && source_nontrivial &&
                                   construction_sp_reduction.load(std::memory_order_relaxed) &&
                                   !skip_edge64_tiny_cycle_reduction(node_count, edge_count);
        if (query_edge64_reduction != nullptr && (reduce_edge64 || !source_nontrivial))
        {
            auto &source = fragment.query_source_graph;
            source.source_node_count = source.node_count = node_count;
            source.source_edge_count = edge_count;
            source.orientations.resize(edge_count);
            const auto fill_source = [&](auto &sources, auto &targets)
            {
                using Endpoint = typename std::decay_t<decltype(sources)>::value_type;
                sources.resize(edge_count);
                targets.resize(edge_count);
                parallel_ranges(
                    edge_count, threads,
                    [&](std::size_t begin, std::size_t end)
                    {
                        for (auto e = begin; e < end; ++e)
                        {
                            const auto original = block_edge(e);
                            sources[e] = static_cast<Endpoint>(local_node(input.source(original)));
                            targets[e] = static_cast<Endpoint>(local_node(input.target(original)));
                            source.orientations[e] = input.orientation(original);
                        }
                    });
            };
            const bool compact_input = reduce_edge64 && node_count < UINT32_MAX &&
                                       !std::getenv("BF_DISABLE_EDGE64_COMPACT_REDUCTION_INPUT");
            if (compact_input)
                fill_source(query_edge64_reduction->sources, query_edge64_reduction->targets);
            else
                fill_source(source.sources, source.targets);
            if (release_input_columns)
            {
                input.release_source();
                input.release_target();
                input.release_orientation();
            }
            if (compact_input && last_query_block)
            {
                // the last block has copied all rows, so free them (cut vertices are kept)
                forest.nodes = {};
                forest.edges = {};
                spqr_wide_bc_tree_release_block_memberships_u64(forest.tree.get());
            }
            if (local_by_component)
                local_by_component->release();
            if (reduce_edge64)
            {
                if (edge_count >= SP_COMPRESS_TAG_BIT)
                    throw std::overflow_error(
                        "64-bit-edge compression source exceeds leaf tag domain");
                std::vector<std::uint8_t> contractible(node_count, 0u);
                const auto mark_contractible = [&](const auto &sources, const auto &targets)
                {
                    for (std::size_t e = 0; e < edge_count; ++e)
                    {
                        for (auto v : {sources[e], targets[e]})
                            if (contractible[v] < 3u)
                                ++contractible[v];
                    }
                    for (auto &degree : contractible)
                        degree = degree == 2u;
                    if (edge_count >= 1000000u)
                        std::cerr << "[wide-query-compress64] start nodes=" << node_count
                                  << " edges=" << edge_count << '\n';
                };
                auto &reduced = *query_edge64_reduction;
                if (compact_input)
                {
                    mark_contractible(reduced.sources, reduced.targets);
                    // metrics queries read the full core data, so keep it when they are on
                    const bool core_catalogue_readers =
                        bfcore::native_metrics::active() ||
                        bfcore::native_metrics::query_blocks_active();
                    const bool release_contractible =
                        std::getenv("BF_DISABLE_EDGE64_CONTRACTIBLE_RELEASE") == nullptr;
                    reduced.handle.reset(
                        core_catalogue_readers
                            ? sp_compress_indexed_query_ffi_u32(
                                  node_count, reduced.sources.data(), reduced.targets.data(),
                                  edge_count, contractible.data(), contractible.size())
                        : release_contractible
                            ? sp_compress_indexed_query_consuming_release_ffi_u32(
                                  node_count, reduced.sources.data(), reduced.targets.data(),
                                  edge_count, contractible.data(), contractible.size(),
                                  &release_edge64_contractible_column, &contractible)
                            : sp_compress_indexed_query_consuming_ffi_u32(
                                  node_count, reduced.sources.data(), reduced.targets.data(),
                                  edge_count, contractible.data(), contractible.size()));
                }
                else
                {
                    mark_contractible(source.sources, source.targets);
                    reduced.handle.reset(sp_compress_indexed_ffi_u64(
                        node_count, source.sources.data(), source.targets.data(), edge_count,
                        contractible.data(), contractible.size(), 1u));
                }
                if (!reduced.handle || !sp_compress_success(reduced.handle.get()))
                    throw std::runtime_error("64-bit-edge query source reduction failed");
                if (edge_count >= 1000000u)
                    bfcore::profile_query_memory("source_reducer_finished", node_count, edge_count);
            }
            return fragment;
        }

        // Only for queries. Reduce the original edges before parallel edges are split
        if (query_compact_tree != nullptr && node_count >= 3u && edge_count >= 2u &&
            node_count < UINT32_MAX && edge_count < UINT32_MAX)
        {
            if (!construction_sp_reduction.load(std::memory_order_relaxed))
                throw std::logic_error("wide compact query requested with compression OFF");
            auto &source = fragment.query_source_graph;
            source.source_node_count = source.node_count = node_count;
            source.source_edge_count = edge_count;
            source.sources.resize(edge_count);
            source.targets.resize(edge_count);
            source.orientations.resize(edge_count);
            std::vector<GraphEdgeRecord> endpoints(edge_count);
            parallel_ranges(edge_count, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t e = begin; e < end; ++e)
                                {
                                    const auto original = block_edge(e);
                                    const auto x = local_node(input.source(original));
                                    const auto y = local_node(input.target(original));
                                    source.sources[e] = x;
                                    source.targets[e] = y;
                                    source.orientations[e] = input.orientation(original);
                                    endpoints[e] = GraphEdgeRecord{static_cast<std::uint32_t>(x),
                                                                   static_cast<std::uint32_t>(y)};
                                }
                            });
            // all rows are copied, so on the last block the input columns and map can go
            if (release_input_columns)
            {
                input.release_source();
                input.release_target();
                input.release_orientation();
            }
            if (local_by_component)
                local_by_component->release();
            auto handle = [&]
            {
                auto reduction_input = prepare_local_sp_reduction_input(
                    static_cast<std::uint32_t>(node_count), endpoints);
                // The Rust call only reads reduction_input, so free the endpoint pairs now
                std::vector<GraphEdgeRecord>().swap(endpoints);
                return build_local_sp_reduction_handle(static_cast<std::uint32_t>(node_count),
                                                       reduction_input);
            }();
            if (!handle)
                throw std::runtime_error("cannot reduce wide query source block");
            *query_compact_tree = spqrv::CompactSpqrTree::bind_handle(
                checked_u32(manifest_block, "too many wide query blocks"),
                static_cast<std::uint32_t>(edge_count), handle.release());
            return fragment;
        }

        const auto edge_pair = [&](std::uint64_t local_edge)
        {
            const std::size_t edge = block_edge(static_cast<std::size_t>(local_edge));
            std::uint64_t source = local_node(input.source(edge));
            std::uint64_t target = local_node(input.target(edge));
            if (target < source)
                std::swap(source, target);
            return NodePair{source, target};
        };
        std::vector<std::uint8_t> multi;
        const auto mark_parallel_edges = [&](const auto &index_at)
        {
            multi.resize(edge_count);
            for (std::size_t first = 0; first < edge_count;)
            {
                const auto pair = edge_pair(index_at(first));
                std::size_t last = first + 1;
                while (last < edge_count && edge_pair(index_at(last)) == pair)
                {
                    ++last;
                }
                if (last - first > 1)
                {
                    for (std::size_t i = first; i < last; ++i)
                    {
                        multi[static_cast<std::size_t>(index_at(i))] = 1;
                    }
                }
                first = last;
            }
        };
        if (detail::use_compact_edge_order(edge_count, node_count, threads))
            bfcore::profile_query_memory("spqri_wide_edge_sort_begin", node_count, edge_count);
        with_sorted_node_pairs(edge_count, node_count, component_node_count, threads, edge_pair,
                               mark_parallel_edges,
                               [&] {
                                   bfcore::profile_query_memory("spqri_wide_edge_sort_buffers",
                                                                node_count, edge_count);
                               });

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
        const bool use_u32 = expanded_nodes <= std::numeric_limits<std::uint32_t>::max();
        const bool use_u64 = expanded_nodes > packed_limit;
        fragment.graph.reset(
            use_u32 ? spqr_graph_new_split_edge_storage_u32(expanded_nodes, expanded_edges)
            : use_u64
                ? spqr_graph_new_edge_storage_u64(expanded_nodes, expanded_edges)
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
        else if (use_u32)
        {
            if (fragment.graph &&
                spqr_graph_allocate_split_edge_storage_target_u32(fragment.graph.get()))
            {
                source_low = spqr_graph_split_edge_storage_source_mut_u32(fragment.graph.get());
                target_low = spqr_graph_split_edge_storage_target_mut_u32(fragment.graph.get());
            }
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
        if (!fragment.graph ||
            (expanded_edges != 0 &&
             (use_u64 ? edges_u64 == nullptr
                      : source_low == nullptr || target_low == nullptr ||
                            (!use_u32 && (source_high == nullptr || target_high == nullptr)))))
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
            target_low[edge] = static_cast<std::uint32_t>(target);
            if (!use_u32)
            {
                source_high[edge] = static_cast<std::uint8_t>(source >> 32);
                target_high[edge] = static_cast<std::uint8_t>(target >> 32);
            }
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

    void write_wide_block_payload(std::ostream &out, WideFragment &fragment,
                                  bfcore::spqr_live::Writer *progress = nullptr)
    {
        if (progress)
            progress->set_phase_deferred("prepare_spqr_blocks");
        if (!spqr_graph_finalize_edge_storage_u64(fragment.graph.get()))
        {
            throw std::runtime_error("cannot finalize wide local SPQR graph");
        }
        if (progress)
            progress->set_phase_deferred("write_spqri_payload");
        const std::streampos root_position =
            spqr_partition_index::write_wide_spqr_payload_prefix_from_graph(
                out, fragment.graph.get(), fragment.source_node_count, fragment.source_edge_count,
                spqr_graph_num_nodes_u64(fragment.graph.get()), fragment.orientations);
        std::vector<std::uint8_t>().swap(fragment.orientations);
        if (progress)
            progress->set_phase_deferred("build_spqr_trees");
        WideFragment::Result result{
            // simple graph here, because loops are in their own blocks and parallel edges were split
            spqr_build_u64_simple_payload_releasing(fragment.graph.get()),
            spqr_payload_result_free_u64};
        if (!result)
            throw std::runtime_error("cannot build wide local SPQR tree");
        if (progress)
            progress->set_phase_deferred("write_spqri_payload");
        fragment.graph.reset();
        spqr_partition_index::finish_wide_spqr_payload_from_graph_consuming(out, result.release(),
                                                                            root_position);
    }

    struct WideBlockPayloadWriter
    {
        WideFragment &fragment;
        bfcore::spqr_live::Writer *progress;

        void operator()(std::ostream &out) const
        {
            std::vector<std::uint64_t>().swap(fragment.local_to_global);
            write_wide_block_payload(out, fragment, progress);
        }
    };

    WideSnarlBlock keep_wide_snarl_block(WideFragment &&fragment)
    {
        if (!fragment.graph && fragment.query_source_graph.source_edge_count != 0u)
        {
            WideSnarlBlock block;
            block.local_to_global = std::move(fragment.local_to_global);
            block.graph = std::move(fragment.query_source_graph);
            return block;
        }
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
            checked_u32(edge_count, "too many block edges"), threads, profile, false,
            &fragment.blocks, &fragment.spqr_view, &fragment.topology_view);
        if (spqri_keep_legacy_shard_payload())
        {
            fragment.payload = serialize_index(std::move(index));
        }
        return fragment;
    }

    void append_wide_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                               std::size_t component_index, bool release_wide_input,
                               std::uint32_t threads, spqr_partition_index::Writer &writer,
                               spqr_partition_index::GlobalCounts &global,
                               spqr_partition_index::BlockCutManifest &manifest,
                               std::vector<std::uint8_t> &manifest_degrees,
                               std::vector<std::uint64_t> &shard_nodes,
                               std::vector<std::uint8_t> &oriented_shards, std::string_view profile,
                               bfcore::spqr_live::Writer *progress)
    {
        if (progress)
            progress->set_phase_deferred("prepare_spqr_blocks");
        const auto &component = partition.components[component_index];
        const std::uint64_t *mapping =
            component.identity_mapping ? nullptr : component_nodes(partition, component);
        WideComponentInput input =
            prepare_wide_component_input(partition, component, graph.node_count(), threads);
        if (progress)
            progress->set_phase_deferred("find_biconnected_blocks");
        WideBlocks forest = build_component_blocks(component.node_count, input, true);
        if (forest.component_count != 1)
        {
            throw std::runtime_error("wide BC-tree does not match its connected component");
        }
        if (forest.node_offsets.empty() || forest.node_offsets.size() != forest.edge_offsets.size())
        {
            throw std::runtime_error("invalid wide BC-tree layout");
        }
        if (progress)
            progress->set_phase_deferred("write_spqri_payload");
        writer.add_section(spqr_partition_index::wide_graph_component_section_type,
                           [&](std::ostream &out)
                           {
                               spqr_partition_index::write_wide_graph_component(
                                   out, partition, component, forest.cut_vertices.values,
                                   forest.cut_vertices.length, graph.node_count());
                           });

        if (progress)
            progress->set_phase_deferred("prepare_spqr_blocks");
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
            if (progress)
                progress->set_phase_deferred("prepare_spqr_blocks");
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
                const bool full_component = node_count == component.node_count;
                // Index parts keep node ids in 32 bits and the writer widens them.
                // Up to 2^32 nodes fit
                const bool compact_partial_mapping =
                    !full_component && graph.node_count() <= std::uint64_t{UINT32_MAX} + 1u;
                std::vector<std::uint32_t> compact_mapping;
                std::function<void()> release_consumed_mapping;
                // do this before the edge sort, because the kept map is no bigger than the sort buffers
                if (threads == 1 && release_wide_input && block == release_block &&
                    !full_component && !component.identity_mapping &&
                    partition.local_to_global_nodes.size() - component.node_count <= edge_count)
                {
                    release_consumed_mapping = [&]
                    {
                        finish_cuts();
                        keep_pending_component_nodes(partition);
                    };
                }
                WideFragment fragment = prepare_wide_block_payload(
                    mapping, component.node_count, component.identity_mapping, input, forest, block,
                    cut_index.get(), cut_incidences.get(), manifest.blocks.size(), threads,
                    release_input_columns, nullptr, nullptr, false, nullptr,
                    release_consumed_mapping, compact_partial_mapping ? &compact_mapping : nullptr);
                if (block == release_block)
                {
                    finish_cuts();
                    forest = {};
                    if (release_wide_input)
                    {
                        partition.wide_edge_indices.clear();
                        release_wide_input = false;
                        keep_component_nodes = !release_consumed_mapping;
                    }
                }
                const std::uint64_t shard = writer.shards().size();
                const spqr_partition_index::ShardCounts counts{node_count, edge_count, 1, 1};
                const auto write_payload = [&](std::ostream &out)
                {
                    // keep only the pending component rows before the Rust arrays are allocated
                    if (keep_component_nodes)
                    {
                        keep_pending_component_nodes(partition);
                        keep_component_nodes = false;
                    }
                    std::vector<std::uint32_t>().swap(compact_mapping);
                    WideBlockPayloadWriter{fragment, progress}(out);
                };
                if (progress)
                    progress->set_phase_deferred("write_spqri_payload");
                if (component.identity_mapping && full_component)
                {
                    writer.add_identity_shard(counts, write_payload);
                }
                else if (full_component)
                {
                    writer.add_shard(counts, mapping, component.node_count, write_payload);
                }
                else if (compact_partial_mapping)
                {
                    writer.add_compact_mapping_shard(counts, compact_mapping, write_payload);
                }
                else
                {
                    writer.add_shard(counts, fragment.local_to_global.data(), node_count,
                                     write_payload);
                }
                oriented_shards.push_back(static_cast<std::uint8_t>((component.root & 1u) == 0));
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
            if (progress)
                progress->set_phase_deferred("prepare_build_and_write_spqr_fragments");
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
                // join one piece at a time, because joining the whole batch would use more memory
                Fragment fragment = fragments[current - position].get();
                const std::uint64_t shard = writer.shards().size();
                std::unique_ptr<spqrv::SpqrViewStreamWriter> stream =
                    add_unbound_spqr_view_section(writer, shard, fragment.spqr_view);
                const std::uint64_t edge_count =
                    forest.edge_offsets[current_block + 1] - forest.edge_offsets[current_block];
                writer.add_shard({static_cast<std::uint64_t>(fragment.local_to_global.size()),
                                  edge_count, 1, fragment.blocks},
                                 fragment.local_to_global, fragment.payload);
                bind_spqr_view_section_for_last_shard(writer, shard, *stream);
                stream.reset();
                add_topology_view_section_for_last_shard(writer, shard, fragment.topology_view);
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

        if (progress)
            progress->set_phase_deferred("prepare_spqr_blocks");
        finish_cuts();
        if (release_wide_input)
        {
            partition.wide_edge_indices.clear();
            keep_pending_component_nodes(partition);
        }
    }

    static std::unique_ptr<IndexedComponentFragment> build_indexed_component_fragment(
        const gfa_wide::Graph &graph, const gfa_wide::Partition &partition,
        std::size_t component_index, std::uint32_t threads, std::string_view profile,
        bool macro_tree_cache, const SpqrViewStreamBegin *spqr_view_stream_begin = nullptr,
        const SpqrViewStreamAppend *spqr_view_stream_append = nullptr,
        topov::SpooledTopologyViewCollector *topology_spool_out = nullptr,
        const LiveSpqrBlockObserver *live_spqr_observer = nullptr,
        const LiveTopologyPreparedObserver *live_topology_prepared_observer = nullptr,
        const topov::LiveTopologyLogicalBinding *live_topology_binding = nullptr,
        bool transient_raw_query = false)
    {
        if ((live_spqr_observer != nullptr || live_topology_prepared_observer != nullptr) &&
            live_topology_binding == nullptr)
        {
            throw std::invalid_argument("fragment TOPVIEW callbacks require a logical binding");
        }
        if (topology_spool_out != nullptr &&
            (live_spqr_observer != nullptr || live_topology_prepared_observer != nullptr ||
             live_topology_binding != nullptr))
        {
            throw std::invalid_argument("fragment TOPVIEW cannot use a TOPOLOGY spool");
        }

        auto fragment = std::make_unique<IndexedComponentFragment>();
        const LiveTopologyPreparedObserver retain_raw_projection =
            [fragment_ptr = fragment.get(), live_topology_binding,
             live_topology_prepared_observer](const topov::MappedTopologyView &prepared)
        {
            if (live_topology_binding == nullptr ||
                fragment_ptr->raw_projection_capture_count != 0u ||
                fragment_ptr->raw_projection.has_value())
            {
                throw std::logic_error("raw TOPOLOGY prepared facade callback changed");
            }
            fragment_ptr->raw_projection.emplace(prepared);
            fragment_ptr->raw_projection_fragment_owner = fragment_ptr;
            fragment_ptr->raw_projection_topology_owner = &fragment_ptr->topology_view;
            fragment_ptr->raw_projection_mapping = live_topology_binding->local_to_global.data;
            fragment_ptr->raw_projection_mapping_count =
                live_topology_binding->local_to_global.size;
            ++fragment_ptr->raw_projection_capture_count;
            if (live_topology_prepared_observer != nullptr)
            {
                (*live_topology_prepared_observer)(prepared);
            }
        };
        const LiveTopologyPreparedObserver *effective_prepared_observer =
            live_topology_binding == nullptr ? nullptr : &retain_raw_projection;
        spqrv::SpqrViewData *buffered_view =
            !transient_raw_query && spqr_view_stream_append == nullptr ? &fragment->spqr_view
                                                                       : nullptr;
        topov::TopologyViewData *buffered_topology =
            topology_spool_out == nullptr ? &fragment->topology_view : nullptr;
        fragment->index = build_component_index(
            graph, partition, component_index, threads, profile, macro_tree_cache,
            &fragment->blocks, buffered_view, buffered_topology, topology_spool_out,
            spqr_view_stream_begin, spqr_view_stream_append, live_spqr_observer,
            effective_prepared_observer, live_topology_binding, transient_raw_query);
        if (live_topology_binding != nullptr)
        {
            fragment->require_raw_projection_owner(*live_topology_binding, "fragment build return");
        }
        else if (fragment->raw_projection_capture_count != 0u ||
                 fragment->raw_projection.has_value())
        {
            throw std::logic_error("raw TOPOLOGY facade exists without a logical binding");
        }
        return fragment;
    }

    void WideGraphDeleter::operator()(SpqrGraphFFI64 *graph) const
    {
        spqr_graph_free_u64(graph);
    }

    namespace
    {
        // Only small blocks can be smaller as a full tree than in compressed form
        constexpr std::uint64_t wide_developed_choice_edge_limit = 256u;

        template <class T> std::uint64_t column_bytes(const std::vector<T> &v)
        {
            return static_cast<std::uint64_t>(v.capacity()) * sizeof(T);
        }

        std::uint64_t spqr_block_heap_bytes(const spqrv::SpqrTreeBlockData &d)
        {
            return column_bytes(d.node_types) + column_bytes(d.node_parents) +
                   column_bytes(d.skeleton_node_counts) + column_bytes(d.child_offsets) +
                   column_bytes(d.children) + column_bytes(d.skeleton_offsets) +
                   column_bytes(d.skeleton_edges) + column_bytes(d.mapping_offsets) +
                   column_bytes(d.mappings) + column_bytes(d.skeleton_csr_ranges) +
                   column_bytes(d.skeleton_csr_offsets) + column_bytes(d.skeleton_csr_incidences) +
                   column_bytes(d.edge_to_tree_node) + column_bytes(d.traversal_preorder) +
                   column_bytes(d.traversal_postorder) + column_bytes(d.transient_parent_edge) +
                   column_bytes(d.transient_parent_twin_edge) +
                   column_bytes(d.s_membership_offsets) + column_bytes(d.s_membership_nodes) +
                   column_bytes(d.microtree_slots) + column_bytes(d.microtree_roots) +
                   column_bytes(d.microtree_preorder) + column_bytes(d.microtree_postorder);
        }

        // small blocks share one buffer. Many small frees left memory stuck in malloc
        // big blocks keep their own columns, they go back to the OS when freed
        struct SmallBlockSourcePool
        {
            static constexpr std::uint64_t max_block_edges = 4096u;
            std::vector<std::uint64_t> sources, targets;
            std::vector<std::uint8_t> orientations;
            std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges; // (begin, count)
            static constexpr std::uint64_t absent = std::numeric_limits<std::uint64_t>::max();
            void absorb(std::size_t block, spqr_partition_index::WideSpqrGraph &graph)
            {
                if (graph.sources.size() != graph.targets.size() ||
                    graph.sources.size() != graph.orientations.size())
                    throw std::logic_error("small block source rows differ in length");
                ranges.at(block) = {sources.size(), graph.sources.size()};
                sources.insert(sources.end(), graph.sources.begin(), graph.sources.end());
                targets.insert(targets.end(), graph.targets.begin(), graph.targets.end());
                orientations.insert(orientations.end(), graph.orientations.begin(),
                                    graph.orientations.end());
                std::vector<std::uint64_t>().swap(graph.sources);
                std::vector<std::uint64_t>().swap(graph.targets);
                std::vector<std::uint8_t>().swap(graph.orientations);
            }
            bool has(std::size_t block) const
            {
                return block < ranges.size() && ranges[block].first != absent;
            }
        };
        template <class T> struct PooledColumn
        {
            const T *data;
            std::size_t count;
            std::size_t size() const noexcept { return count; }
            const T &operator[](std::size_t i) const noexcept { return data[i]; }
        };

        std::optional<std::pair<spqrv::SpqrTreeBlockData, SpCompressStats>>
        develop_if_cheaper(const spqrv::CompactSpqrTree &owner, std::uint64_t source_edges)
        {
            if (!owner.valid() || source_edges > wide_developed_choice_edge_limit)
                return std::nullopt;
            const auto *native = owner.native_macro_view();
            if (native == nullptr)
                return std::nullopt;
            auto candidate = make_spqr_view_block_from_compact_tree(
                owner.block(), owner.input_edge_count(), owner);
            const std::uint64_t developed_bytes = spqr_block_heap_bytes(candidate) +
                                                  sizeof(spqrv::SpqrTreeBlockData) +
                                                  sizeof(std::pair<std::uint64_t, SpCompressStats>);
            if (developed_bytes >= owner.retained_heap_bytes())
                return std::nullopt;
            return std::make_pair(std::move(candidate), native->tree.stats);
        }
    }

    static WideSnarlBlock keep_wide_serialization_block(WideFragment &&fragment,
                                                        PreparedWideSerializationComponent &result,
                                                        std::size_t block_index);

    static WideSnarlBlocks build_wide_snarl_blocks_impl(
        gfa_wide::Graph &graph, gfa_wide::Partition &partition, std::size_t component_index,
        std::uint32_t threads, bool include_bridges, CompactTreeSlots *compact_trees,
        std::vector<Edge64SourceReduction> *edge64_reductions = nullptr,
        TreeSlots *early_developed = nullptr,
        std::vector<std::pair<std::uint64_t, SpCompressStats>> *early_stats = nullptr,
        SmallBlockSourcePool *source_pool = nullptr,
        PreparedWideSerializationComponent *serialization = nullptr,
        std::vector<std::vector<std::uint32_t>> *query_component_nodes = nullptr,
        const std::vector<std::uint32_t> *query_compact_mapping = nullptr)
    {
        if (component_index >= partition.components.size())
        {
            throw std::out_of_range("GFA component index");
        }
        const auto &component = partition.components[component_index];
        // the caller already copied global ids to u32 and freed the u64 range
        if (query_compact_mapping != nullptr &&
            (query_component_nodes == nullptr || component.identity_mapping ||
             query_compact_mapping->size() != component.node_count))
            throw std::logic_error("64-bit-edge compact component mapping binding");
        const std::uint64_t *mapping =
            component.identity_mapping || query_compact_mapping != nullptr
                ? nullptr
                : component_nodes(partition, component);
        gfa_wide::EdgeColumns local_edges;
        WideComponentInput input =
            make_wide_snarl_input(partition, component, graph.node_count(), threads, local_edges);
        WideBlocks forest = build_component_blocks(component.node_count, input, !include_bridges);
        if (forest.component_count != 1 || forest.node_offsets.empty() ||
            forest.node_offsets.size() != forest.edge_offsets.size())
        {
            throw std::runtime_error("invalid wide BC-tree layout");
        }

        WideSnarlBlocks result;
        const std::size_t block_count = forest.node_offsets.size() - 1;
        result.blocks.reserve(block_count);
        if (serialization != nullptr)
        {
            if (!serialization->payloads.empty() || !serialization->trivial_topologies.empty() ||
                compact_trees || edge64_reductions || early_developed || early_stats || source_pool)
                throw std::logic_error(
                    "wide serialization owners reused or mixed with query owners");
            serialization->payloads.resize(block_count);
            serialization->trivial_topologies.resize(block_count);
        }
        if (compact_trees != nullptr)
        {
            if (!compact_trees->empty())
                throw std::logic_error("wide compact owners reused");
            compact_trees->resize(block_count);
        }
        if (early_developed != nullptr)
        {
            if (compact_trees == nullptr || early_stats == nullptr || !early_developed->empty())
                throw std::logic_error("early developed trees require compact owners");
            early_developed->resize(block_count);
            if (source_pool != nullptr)
                source_pool->ranges.assign(block_count, {SmallBlockSourcePool::absent, 0u});
        }
        if (edge64_reductions != nullptr)
        {
            if (compact_trees || !edge64_reductions->empty())
                throw std::logic_error("ambiguous or reused wide reduction owners");
            edge64_reductions->resize(block_count);
        }
        // do the biggest block last so its input can be freed first. Output order is kept
        std::size_t release_block = block_count;
        std::uint64_t release_edges = 0;
        if ((compact_trees != nullptr ||
             (edge64_reductions != nullptr &&
              construction_sp_reduction.load(std::memory_order_relaxed))) &&
            input.owns_all_edges())
        {
            for (std::size_t block = 0; block < block_count; ++block)
            {
                const auto nodes = forest.node_offsets[block + 1] - forest.node_offsets[block];
                const auto edges = forest.edge_offsets[block + 1] - forest.edge_offsets[block];
                if (nodes >= 3u && nodes < UINT32_MAX && edges >= 2u &&
                    (edge64_reductions != nullptr || edges < UINT32_MAX) &&
                    (edge64_reductions == nullptr ||
                     !skip_edge64_tiny_cycle_reduction(nodes, edges)) &&
                    edges > release_edges)
                {
                    release_block = block;
                    release_edges = edges;
                }
            }
        }
        const bool releasing = release_block != block_count;
        if (query_component_nodes)
            query_component_nodes->resize(block_count);
        if (releasing)
        {
            result.blocks.resize(block_count);
            result.manifest.blocks.resize(block_count);
        }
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
                    result.cut_degrees, mapping, component.identity_mapping,
                    query_compact_mapping != nullptr ? query_compact_mapping->data() : nullptr);
            }
        }

        std::vector<std::uint64_t> shard_nodes;
        shard_nodes.reserve(block_count);
        if (releasing)
            shard_nodes.resize(block_count);
        for (std::size_t position = 0; position < block_count; ++position)
        {
            const std::size_t block = !releasing || position < release_block ? position
                                      : position + 1 == block_count          ? release_block
                                                                             : position + 1;
            const std::uint64_t node_count =
                forest.node_offsets[block + 1] - forest.node_offsets[block];
            const std::uint64_t edge_count =
                forest.edge_offsets[block + 1] - forest.edge_offsets[block];
            spqrv::CompactSpqrTree staged_compact;
            WideFragment fragment = prepare_wide_block_payload(
                mapping, component.node_count, component.identity_mapping, input, forest, block,
                cut_index.get(), cut_incidences.get(), block, threads,
                releasing && block == release_block,
                compact_trees == nullptr ? nullptr : &staged_compact,
                edge64_reductions == nullptr ? nullptr : &edge64_reductions->at(block),
                position + 1u == block_count,
                query_component_nodes ? &query_component_nodes->at(block) : nullptr);
            const bool staged_compact_bound = staged_compact.valid();
            if (compact_trees != nullptr && staged_compact.valid())
            {
                // Decide now if this compressed tree should be expanded, so small blocks never keep
                // a compressed copy next to the full trees
                auto developed = early_developed == nullptr
                                     ? std::nullopt
                                     : develop_if_cheaper(staged_compact, edge_count);
                if (developed)
                {
                    early_stats->emplace_back(static_cast<std::uint64_t>(block), developed->second);
                    early_developed->emplace(block, std::move(developed->first));
                }
                else
                    compact_trees->emplace(block, std::move(staged_compact));
            }
            WideSnarlBlock stored =
                serialization == nullptr
                    ? keep_wide_snarl_block(std::move(fragment))
                    : keep_wide_serialization_block(std::move(fragment), *serialization, block);
            if (source_pool != nullptr && staged_compact_bound &&
                stored.graph.source_edge_count <= SmallBlockSourcePool::max_block_edges)
                source_pool->absorb(block, stored.graph);
            if (!query_component_nodes && stored.local_to_global.empty())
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
            if (releasing)
            {
                shard_nodes[block] = node_count;
                result.blocks[block] = std::move(stored);
                result.manifest.blocks[block] = {static_cast<std::uint64_t>(block),
                                                 spqr_partition_index::block_cut_wide_spqr_flag};
            }
            else
            {
                shard_nodes.push_back(node_count);
                result.blocks.push_back(std::move(stored));
                result.manifest.blocks.push_back({static_cast<std::uint64_t>(block),
                                                  spqr_partition_index::block_cut_wide_spqr_flag});
            }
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

    WideSnarlBlocks build_wide_snarl_blocks(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                            std::size_t component_index, std::uint32_t threads,
                                            bool include_bridges)
    {
        return build_wide_snarl_blocks_impl(graph, partition, component_index, threads,
                                            include_bridges, nullptr);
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
        Result result{spqr_build_u64_payload_releasing(block.spqr_graph.get()),
                      spqr_payload_result_free_u64};
        // Rust frees the edge storage, but the handle is still ours to free
        block.spqr_graph.reset();
        if (!result)
            throw std::runtime_error("cannot build wide local SPQR tree");
        return spqr_partition_index::make_wide_spqr_payload_from_payload_tree(
            spqr_payload_result_tree_u64(result.get()), graph.source_node_count,
            graph.source_edge_count, graph.node_count, std::move(graph.sources),
            std::move(graph.targets), std::move(graph.orientations));
    }

    // One tree per block, full or compressed. Bridges get null
    struct Edge64QueryTreeOwner
    {
        using Reader = spqr_partition_index::query64::KernelTreeReader;
        virtual ~Edge64QueryTreeOwner() = default;
        virtual Reader reader() const = 0;
        virtual std::uint32_t tree_node_count() const = 0;
        virtual const spqr_partition_index::query64::Tree *developed() const { return nullptr; }
    };
    struct Edge64DevelopedTree final : Edge64QueryTreeOwner
    {
        spqr_partition_index::query64::Tree value;
        explicit Edge64DevelopedTree(spqr_partition_index::query64::Tree tree)
            : value(std::move(tree))
        {
        }
        Reader reader() const override { return Reader::bind_owned(value); }
        std::uint32_t tree_node_count() const override
        {
            return spqr_partition_index::query64::count32(value.node_types.size());
        }
        const spqr_partition_index::query64::Tree *developed() const override { return &value; }
    };
    struct Edge64CompactTree final : Edge64QueryTreeOwner
    {
        spqr_partition_index::query64::CompactTree value;
        explicit Edge64CompactTree(spqr_partition_index::query64::CompactTree tree)
            : value(std::move(tree))
        {
        }
        Reader reader() const override { return Reader::bind_compact(value); }
        std::uint32_t tree_node_count() const override { return value.tree_node_count(); }
    };
    static_assert(sizeof(std::unique_ptr<Edge64QueryTreeOwner>) == sizeof(void *),
                  "64-bit-edge sparse slot footprint");

    // max total edges of the small blocks after the big one,
    // limits how long its cache is kept while waiting
    constexpr std::uint64_t edge64_deferred_minimum_tail_edge_limit = std::uint64_t{1} << 20u;

    struct PreparedWideQueryEdge64
    {
        topov::QueryTopologyData64 topology_data;
        std::optional<topov::QueryMappedTopologyView64> topology;
        std::vector<std::uint32_t> compact_mapping;
        std::vector<std::unique_ptr<Edge64QueryTreeOwner>> trees;
        // stats only for blocks that went through the reducer, in block order
        std::vector<std::pair<std::uint64_t, SpCompressStats64>> reduction_stats;
        // The block with over half the edges, set only if no later block has a tree.
        // The tail fields count the blocks after it that have no tree
        std::uint32_t dominant_last_tree_block = UINT32_MAX;
        // same block, kept even if later blocks have trees
        std::uint32_t dominant_tree_block = UINT32_MAX;
        std::uint64_t dominant_tail_blocks = 0u, dominant_tail_edges = 0u;
        bool dominant_tail_one_vertex = true;
        std::uint64_t block_count() const { return trees.size(); }
        const Edge64QueryTreeOwner *tree(std::size_t block) const { return trees.at(block).get(); }
        spqr_partition_index::query64::KernelTreeReader reader(std::size_t block) const
        {
            const auto *result = tree(block);
            if (!result)
                throw std::logic_error("nontrivial 64-bit-edge block lacks SPQR tree");
            return result->reader();
        }
    };

    PreparedWideQueryComponent::PreparedWideQueryComponent() = default;
    PreparedWideQueryComponent::~PreparedWideQueryComponent() = default;

    spqr_partition_index::ShardCounts PreparedWideQueryComponent::counts() const
    {
        if (edge64 && edge64->topology)
            return edge64->topology->counts();
        if (topology)
            return topology->counts();
        throw std::logic_error("unbound wide query component counts");
    }

    // release_partition_mapping frees the u64 node map before the blocks are built
    static std::unique_ptr<PreparedWideQueryComponent>
    build_wide_query_component_edge64_impl(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                           std::size_t component_index, std::uint32_t threads,
                                           std::uint64_t logical_shard, bool use_query_compression,
                                           bool release_partition_mapping)
    {
        namespace spi = spqr_partition_index;
        namespace q64 = spi::query64;
        const auto &component = partition.components.at(component_index);
        (void)spi::wide_width::compression_source_width(graph.node_count(), component.node_count,
                                                        component.edge_count);
        if (!threads)
            throw std::invalid_argument("64-bit-edge query requires workers");
        const bool profile_large = component.edge_count >= (1u << 20u);
        if (profile_large)
            bfcore::profile_query_memory("wide_query_begin", component.node_count,
                                         component.edge_count);
        auto result = std::make_unique<PreparedWideQueryComponent>();
        result->edge64 = std::make_unique<PreparedWideQueryEdge64>();
        auto &wide = *result->edge64;
        const bool compressed =
            use_query_compression && construction_sp_reduction.load(std::memory_order_relaxed);
        const bool use_component_nodes =
            std::getenv("BF_DISABLE_EDGE64_LOCAL_BLOCK_NODES") == nullptr;
        const bool allow_compact_mapping =
            std::getenv("BF_DISABLE_EDGE64_COMPACT_COMPONENT_MAPPING") == nullptr;
        const bool implicit_mapping = allow_compact_mapping && component.identity_mapping;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        const bool use_compact_mapping =
            allow_compact_mapping && !component.identity_mapping &&
            graph.node_count() <= std::numeric_limits<std::uint32_t>::max();
#else
        constexpr bool use_compact_mapping = false;
#endif
        // This is the last use of the 64 bit node map
        // Copy the ids to 32 bit and free it before the reduction step
        const bool early_compact_mapping =
            release_partition_mapping && use_compact_mapping && use_component_nodes &&
            std::getenv("BF_DISABLE_EDGE64_EARLY_COMPACT_MAPPING") == nullptr;
        if (early_compact_mapping)
        {
            const auto *mapping = component_nodes(partition, component);
            wide.compact_mapping.reserve(component.node_count);
            for (std::uint64_t v = 0; v < component.node_count; ++v)
            {
                const auto global = mapping[v];
                if (global >= graph.node_count())
                    throw std::invalid_argument(
                        "64-bit-edge component mapping outside graph or duplicated");
                wide.compact_mapping.push_back(static_cast<std::uint32_t>(global));
            }
            const auto before = partition.local_to_global_nodes.size();
            keep_pending_component_nodes(partition);
            if (std::getenv("BF_PROFILE_QUERY_MEMORY"))
                std::fprintf(
                    stderr,
                    "[query-memory-column] name=wide_partition_mapping_early before_nodes=%zu after_nodes=%zu"
                    " released_bytes=%llu compact_mapping_bytes=%llu\n",
                    before, partition.local_to_global_nodes.size(),
                    static_cast<unsigned long long>(
                        (before - partition.local_to_global_nodes.size()) * sizeof(std::uint64_t)),
                    static_cast<unsigned long long>(wide.compact_mapping.capacity() *
                                                    sizeof(std::uint32_t)));
            if (profile_large)
                bfcore::profile_query_memory("wide_partition_mapping_released",
                                             component.node_count, component.edge_count);
        }
        std::vector<Edge64SourceReduction> reductions;
        std::vector<std::vector<std::uint32_t>> block_component_nodes;
        auto forest = build_wide_snarl_blocks_impl(
            graph, partition, component_index, threads, true, nullptr,
            compressed ? &reductions : nullptr, nullptr, nullptr, nullptr, nullptr,
            use_component_nodes ? &block_component_nodes : nullptr,
            early_compact_mapping ? &wide.compact_mapping : nullptr);
        std::unique_ptr<LocalNodeMap> inverse;
        if (component.identity_mapping)
        {
            if (!implicit_mapping)
            {
                result->mapping.resize(component.node_count);
                std::iota(result->mapping.begin(), result->mapping.end(), std::uint64_t{0});
            }
        }
        else if (!early_compact_mapping)
        {
            const auto *mapping = component_nodes(partition, component);
            if (!use_component_nodes)
                inverse = std::make_unique<LocalNodeMap>(graph.node_count(), component.node_count,
                                                         threads);
            if (use_compact_mapping)
                wide.compact_mapping.reserve(component.node_count);
            else
                result->mapping.reserve(component.node_count);
            for (std::uint32_t v = 0; v < component.node_count; ++v)
            {
                const auto global = mapping[v];
                if (global >= graph.node_count() ||
                    (inverse && inverse->get(global) != inverse->missing()))
                    throw std::invalid_argument(
                        "64-bit-edge component mapping outside graph or duplicated");
                if (inverse)
                    inverse->set(global, v);
                if (use_compact_mapping)
                    wide.compact_mapping.push_back(static_cast<std::uint32_t>(global));
                else
                    result->mapping.push_back(global);
            }
        }
        if (profile_large)
            bfcore::profile_query_memory("source_context_begin", component.node_count,
                                         component.edge_count);
        const bool share_input_endpoints =
            compressed && std::getenv("BF_DISABLE_EDGE64_SHARED_ENDPOINTS") == nullptr;
        spi::WideQueryTopologyBuilder64 context(component.node_count, share_input_endpoints);
        std::uint64_t source_memberships = 0u;
        for (const auto &block : forest.blocks)
        {
            const auto count = block.graph.source_node_count;
            if (count > std::numeric_limits<std::uint64_t>::max() - source_memberships)
                throw std::overflow_error("64-bit-edge source membership reservation overflow");
            source_memberships += count;
        }
        context.reserve_source_population(source_memberships, component.edge_count,
                                          forest.blocks.size());
        if (graph.trash_node_begin < graph.node_count())
        {
            for (std::uint32_t v = 0; v < component.node_count; ++v)
            {
                const auto global = component.identity_mapping ? std::uint64_t{v}
                                    : use_compact_mapping ? std::uint64_t{wide.compact_mapping[v]}
                                                          : result->mapping[v];
                if (global >= graph.trash_node_begin)
                    context.mark_trash(v);
            }
        }
        wide.trees.reserve(forest.blocks.size());
        // one more than the limit, so any bigger tail counts as too big
        constexpr std::uint64_t dominant_tail_edge_saturation =
            edge64_deferred_minimum_tail_edge_limit + 1u;
        for (std::size_t b = 0; b < forest.blocks.size(); ++b)
        {
            auto &block = forest.blocks[b];
            auto &raw = block.graph;
            auto *reduced = compressed ? &reductions.at(b) : nullptr;
            const bool has_reduction = reduced && bool(reduced->handle);
            const bool compact_input = has_reduction && !reduced->sources.empty();
            const bool nontrivial = raw.source_node_count >= 3u && raw.source_edge_count >= 2u;
            if (compressed && nontrivial && !has_reduction &&
                !skip_edge64_tiny_cycle_reduction(raw.source_node_count, raw.source_edge_count))
                throw std::logic_error("64-bit-edge ON lost its reduction owner");
            SpCompressTreeView64 view{};
            if (has_reduction)
            {
                view = sp_compress_get_tree_u64(reduced->handle.get());
                if (view.stats.input_nodes != raw.source_node_count ||
                    view.stats.input_edges != raw.source_edge_count)
                    throw std::logic_error("64-bit-edge reduction/source population mismatch");
                wide.reduction_stats.emplace_back(b, view.stats);
                if (raw.source_edge_count >= 1000000u)
                    std::cerr << "[wide-query-compress64] reduced input_edges="
                              << view.stats.input_edges
                              << " core_edges=" << view.stats.core_edges_count
                              << " macros=" << view.stats.macro_count << '\n';
            }
            if (bfcore::native_metrics::active() || bfcore::native_metrics::query_blocks_active())
            {
                const bool eligible =
                    raw.source_edge_count > 1u ||
                    (raw.source_edge_count == 1u && raw.sources.at(0) == raw.targets.at(0));
                if (eligible)
                {
                    bfcore::native_metrics::BlockMetrics metrics{
                        raw.source_node_count, raw.source_edge_count, raw.source_edge_count,
                        raw.source_node_count, raw.source_edge_count};
                    if (has_reduction)
                    {
                        const auto &s = view.stats;
                        metrics.spqr_edges = s.core_edges_count;
                        bfcore::native_metrics::record_compressed_block_metrics(
                            metrics, s.core_nodes, s.core_edges_count, s.macro_count,
                            s.series_reductions, s.parallel_reductions, view);
                    }
                    else if (compressed)
                        bfcore::native_metrics::record_compressed_block_metrics(
                            metrics, metrics.input_nodes, metrics.input_edges, 0u, 0u, 0u);
                    else
                        bfcore::native_metrics::record_uncompressed_block_metrics(metrics);
                }
            }
            // with compression off, use the split edges, and with it on, build straight on the original edges
            std::optional<spi::WideSpqrPayload> payload;
            // no reduction, so judge by the stored graph (two parallel edges become 4 vertices)
            const bool stored_nontrivial = raw.node_count >= 3u && raw.sources.size() >= 2u;
            if (!has_reduction && !stored_nontrivial &&
                (raw.node_count != raw.source_node_count ||
                 raw.sources.size() != raw.source_edge_count))
                throw std::invalid_argument("trivial wide block has unexpected subdivision");
            if (!has_reduction && stored_nontrivial)
            {
                payload.emplace(build_wide_snarl_payload(block, std::move(raw)));
                spi::project_wide_query_to_source(*payload);
            }
            // a trivial block builds no SPQR tree, so free its graph now
            if (!payload)
                block.spqr_graph.reset();
            const auto source_nodes = payload ? payload->source_node_count : raw.source_node_count;
            std::vector<std::uint32_t> vertices;
            if (use_component_nodes)
            {
                // The BC tree already gives local ids in block order, so use them directly
                vertices = std::move(block_component_nodes[b]);
                if (vertices.empty() && source_nodes == component.node_count)
                {
                    vertices.resize(source_nodes);
                    std::iota(vertices.begin(), vertices.end(), std::uint32_t{0});
                }
                if (vertices.size() != source_nodes)
                    throw std::logic_error("64-bit-edge block component membership count");
            }
            else
            {
                vertices.reserve(source_nodes);
                for (std::uint64_t v = 0; v < source_nodes; ++v)
                {
                    const auto global = block.identity_mapping ? v : block.local_to_global.at(v);
                    if (global >= graph.node_count())
                        throw std::out_of_range("64-bit-edge block outside graph");
                    const auto local = component.identity_mapping ? global : inverse->get(global);
                    if (local >= component.node_count)
                        throw std::invalid_argument("64-bit-edge block outside component");
                    vertices.push_back(q64::id32(local));
                }
            }
            const auto stage = [&](const char *phase)
            {
                if (raw.source_edge_count >= 1000000u)
                    std::cerr << "[wide-query-compress64] stage=" << phase
                              << " source_edges=" << raw.source_edge_count << " steady_ns="
                              << std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count()
                              << '\n';
            };
            stage("context_begin");
            const std::uint64_t block_edges = payload         ? payload->sources.size()
                                              : compact_input ? reduced->sources.size()
                                                              : raw.sources.size();
            const auto id =
                payload ? context.append(vertices, payload->sources, payload->targets,
                                         payload->orientations)
                : compact_input
                    ? context.append(vertices, reduced->sources, reduced->targets, raw.orientations)
                    : context.append(vertices, raw.sources, raw.targets, raw.orientations);
            std::vector<std::uint32_t>().swap(vertices);
            std::vector<std::uint64_t>().swap(block.local_to_global);
            // only the context reads orientations, free them before the rebuild below
            std::vector<std::uint8_t>().swap(raw.orientations);
            stage("context_complete");
            const auto release_source = [&]
            {
                std::vector<std::uint64_t>().swap(raw.sources);
                std::vector<std::uint64_t>().swap(raw.targets);
                std::vector<std::uint8_t>().swap(raw.orientations);
            };
            if (has_reduction)
            {
                // Big blocks share their endpoint list with the compressed tree instead of copying it
                auto shared_endpoints =
                    raw.source_edge_count > wide_developed_choice_edge_limit
                        ? context.share_block_input_endpoints(id)
                        : std::shared_ptr<const topov::TopologyEndpointRecord>{};
                if (!shared_endpoints)
                {
                    const auto attached = compact_input
                                              ? sp_compress_handle_attach_endpoints_ffi_u32(
                                                    reduced->handle.get(), reduced->sources.data(),
                                                    reduced->targets.data(), raw.source_edge_count)
                                              : sp_compress_handle_attach_endpoints_ffi_u64(
                                                    reduced->handle.get(), raw.sources.data(),
                                                    raw.targets.data(), raw.source_edge_count);
                    if (!attached)
                        throw std::runtime_error(
                            "cannot develop 64-bit-edge compressed query tree");
                }
                std::vector<std::uint32_t>().swap(reduced->sources);
                std::vector<std::uint32_t>().swap(reduced->targets);
                release_source();
                stage("compact_begin_source_released");
                auto compact_owner = q64::CompactTree::bind_handle(
                    id, raw.source_node_count, raw.source_edge_count, reduced->handle.release(),
                    std::move(shared_endpoints));
                auto small_developed = wide_retain_all_compact.load(std::memory_order_relaxed)
                                           ? std::optional<q64::Tree>{}
                                           : q64::develop_small_if_cheaper(
                                                 compact_owner, wide_developed_choice_edge_limit);
                if (small_developed)
                    wide.trees.push_back(
                        std::make_unique<Edge64DevelopedTree>(std::move(*small_developed)));
                else
                    wide.trees.push_back(
                        std::make_unique<Edge64CompactTree>(std::move(compact_owner)));
                stage("compact_complete");
            }
            else if (payload && nontrivial)
                wide.trees.push_back(
                    std::make_unique<Edge64DevelopedTree>(q64::make_tree(std::move(*payload), id)));
            else
            {
                // A split two vertex block keeps no tree, and readers handle it as a block with no tree
                wide.trees.emplace_back();
            }
            if (wide.trees.back() && wide.trees.back()->tree_node_count() == 0u)
                wide.trees.back().reset();
            if (wide.trees.back())
            {
                // only one block can have over half the edges, and a later tree block cancels it
                wide.dominant_last_tree_block =
                    block_edges > component.edge_count / 2u ? q64::id32(b) : UINT32_MAX;
                if (wide.dominant_last_tree_block != UINT32_MAX)
                    wide.dominant_tree_block = wide.dominant_last_tree_block;
                wide.dominant_tail_blocks = 0u;
                wide.dominant_tail_edges = 0u;
                wide.dominant_tail_one_vertex = true;
            }
            else if (wide.dominant_last_tree_block != UINT32_MAX)
            {
                ++wide.dominant_tail_blocks;
                wide.dominant_tail_edges =
                    std::min(dominant_tail_edge_saturation,
                             wide.dominant_tail_edges +
                                 std::min(block_edges, dominant_tail_edge_saturation));
                wide.dominant_tail_one_vertex &= source_nodes == 1u;
            }
            if (!has_reduction)
                release_source();
            stage("query_tree_complete");
        }
        std::vector<std::uint32_t> cuts;
        cuts.reserve(forest.cut_vertices.size());
        for (auto v : forest.cut_vertices)
            cuts.push_back(q64::id32(v));
        std::sort(cuts.begin(), cuts.end());
        inverse.reset();
        // free the per block data before finish() builds the CSR
        {
            auto consumed = std::move(forest);
        }
        std::vector<std::vector<std::uint32_t>>().swap(block_component_nodes);
        std::vector<Edge64SourceReduction>().swap(reductions);
        if (profile_large)
            bfcore::profile_query_memory("source_context_finish_begin", component.node_count,
                                         component.edge_count);
        wide.topology_data = context.finish(std::move(cuts));
        if (wide.topology_data.owned_input_endpoints().size() != component.edge_count)
            throw std::invalid_argument("64-bit-edge live source edge coverage");
        if (profile_large)
            bfcore::profile_query_memory("source_context_finished", component.node_count,
                                         component.edge_count);
        topov::LiveTopologyLogicalBinding binding;
        binding.shard_index = logical_shard;
        binding.global_node_count = graph.node_count();
        binding.counts = {component.node_count, component.edge_count, 1u, wide.trees.size()};
        if (!result->mapping.empty())
            binding.local_to_global = {result->mapping.data(), result->mapping.size()};
        const topov::QueryMappedGlobalNodeColumn compact_mapping{
            reinterpret_cast<const std::uint8_t *>(wide.compact_mapping.data()),
            wide.compact_mapping.size(), use_compact_mapping ? 4u : 0u};
        wide.topology.emplace(topov::QueryMappedTopologyView64::bind_owned_once(
            wide.topology_data, binding,
            use_compact_mapping ? compact_mapping : topov::QueryMappedGlobalNodeColumn{}));
        return result;
    }

    static std::unique_ptr<PreparedWideQueryComponent>
    build_wide_query_component_impl(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                    std::size_t component_index, std::uint32_t threads,
                                    std::uint64_t logical_shard, bool use_query_compression,
                                    bool release_partition_mapping);

    std::unique_ptr<PreparedWideQueryComponent>
    build_wide_query_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                               std::size_t component_index, std::uint32_t threads,
                               std::uint64_t logical_shard, bool use_query_compression)
    {
        return build_wide_query_component_impl(graph, partition, component_index, threads,
                                               logical_shard, use_query_compression, false);
    }

    static std::unique_ptr<PreparedWideQueryComponent>
    build_wide_query_component_impl(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                    std::size_t component_index, std::uint32_t threads,
                                    std::uint64_t logical_shard, bool use_query_compression,
                                    bool release_partition_mapping)
    {
        namespace spi = spqr_partition_index;
        using spi::wide_query_detail::id32;
        const auto &component = partition.components.at(component_index);
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        const bool force_edge64 = !component.uses_u32_local_ids &&
                                  std::getenv("BF_DIAGNOSTIC_FORCE_EDGE64_QUERY") != nullptr;
#else
        constexpr bool force_edge64 = false;
#endif
        if (force_edge64 || spi::wide_width::compression_source_width(
                                graph.node_count(), component.node_count, component.edge_count) ==
                                spi::wide_width::Width::edge64)
            return build_wide_query_component_edge64_impl(
                graph, partition, component_index, threads, logical_shard, use_query_compression,
                release_partition_mapping);
        id32(graph.node_count());
        id32(component.node_count);
        id32(component.edge_count);
        auto result = std::make_unique<PreparedWideQueryComponent>();
        const bool compact =
            use_query_compression && construction_sp_reduction.load(std::memory_order_relaxed);
        if (component.edge_count >= (1u << 20u))
            bfcore::profile_query_memory("wide_query_begin", component.node_count,
                                         component.edge_count);
        // When no stats are asked for, pick how each block is stored
        // while building the trees
        const bool early_choice =
            compact && !wide_retain_all_compact.load(std::memory_order_relaxed) &&
            !bfcore::native_metrics::active() && !bfcore::native_metrics::query_blocks_active();
        TreeSlots early_trees;
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        const bool use_source_pool = std::getenv("BF_DIAGNOSTIC_WIDE32_NO_SOURCE_POOL") == nullptr;
        if (!use_source_pool && early_choice)
            std::cerr << "[diagnostic-memory] wide32_source_pool=0\n";
#else
        constexpr bool use_source_pool = true;
#endif
        SmallBlockSourcePool source_pool;
        auto forest = build_wide_snarl_blocks_impl(
            graph, partition, component_index, threads, true,
            compact ? &result->compact_trees : nullptr, nullptr,
            early_choice ? &early_trees : nullptr,
            early_choice ? &result->developed_reduction_stats : nullptr,
            early_choice && use_source_pool ? &source_pool : nullptr);
        std::sort(result->developed_reduction_stats.begin(),
                  result->developed_reduction_stats.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        // give freed malloc pages back before the context is allocated (glibc only)
        if (!result->developed_reduction_stats.empty())
        {
            if (component.edge_count >= (1u << 20u))
                bfcore::profile_query_memory("wide32_choice_before_trim", component.node_count,
                                             component.edge_count);
#if defined(__GLIBC__)
            ::malloc_trim(0);
#endif
            if (component.edge_count >= (1u << 20u))
                bfcore::profile_query_memory("wide32_choice_trimmed", component.node_count,
                                             component.edge_count);
        }
        result->mapping.resize(component.node_count);
        if (component.identity_mapping)
            std::iota(result->mapping.begin(), result->mapping.end(), std::uint64_t{0});
        else
            std::copy_n(component_nodes(partition, component), component.node_count,
                        result->mapping.begin());
        // A small component must not clear a map as big as the graph. An identity mapping needs no map
        std::unique_ptr<LocalNodeMap> inverse;
        if (!component.identity_mapping)
        {
            inverse =
                std::make_unique<LocalNodeMap>(graph.node_count(), component.node_count, threads);
            for (std::uint32_t v = 0; v < result->mapping.size(); ++v)
            {
                const auto global = result->mapping[v];
                if (global >= graph.node_count())
                    throw std::out_of_range("wide live component mapping outside graph");
                if (inverse->get(global) != inverse->missing())
                    throw std::invalid_argument("wide live component mapping duplicate");
                inverse->set(global, v);
            }
        }
        else if (component.node_count > graph.node_count())
        {
            throw std::out_of_range("wide live component mapping outside graph");
        }
        if (component.edge_count >= (1u << 20u))
            bfcore::profile_query_memory("source_context_begin", component.node_count,
                                         component.edge_count);
        spi::WideQueryTopologyBuilder context(component.node_count);
        if (compact)
        {
            std::uint64_t memberships = 0;
            for (const auto &block : forest.blocks)
                add_count(memberships, block.graph.source_node_count,
                          "wide query source memberships");
            context.reserve_source_population(memberships, component.edge_count,
                                              forest.blocks.size());
        }
        for (std::uint32_t v = 0; v < result->mapping.size(); ++v)
            if (result->mapping[v] >= graph.trash_node_begin)
                context.mark_trash(v);
        result->trees.reserve(forest.blocks.size());
        for (std::size_t b = 0; b < forest.blocks.size(); ++b)
        {
            auto &block = forest.blocks[b];
            spi::WideSpqrPayload payload;
            // Take the tree built earlier by pointer. A new 1 KiB copy per block wastes heap memory
            std::unique_ptr<spqrv::SpqrTreeBlockData> developed;
            if (early_choice && early_trees.find(b) != nullptr)
                developed = early_trees.take(b);
            if (compact && (result->compact_trees.at(b).valid() || developed))
            {
                payload.source_node_count = payload.node_count = block.graph.source_node_count;
                payload.source_edge_count = block.graph.source_edge_count;
                payload.sources = std::move(block.graph.sources);
                payload.targets = std::move(block.graph.targets);
                payload.orientations = std::move(block.graph.orientations);
            }
            else if (block.graph.node_count < 3u || block.graph.sources.size() < 2u)
            {
                if (block.graph.node_count != block.graph.source_node_count ||
                    block.graph.sources.size() != block.graph.source_edge_count)
                    throw std::invalid_argument("trivial wide block has unexpected subdivision");
                payload.source_node_count = payload.node_count = block.graph.node_count;
                payload.source_edge_count = block.graph.source_edge_count;
                payload.sources = std::move(block.graph.sources);
                payload.targets = std::move(block.graph.targets);
                payload.orientations = std::move(block.graph.orientations);
                block.spqr_graph.reset();
            }
            else
            {
                payload = build_wide_snarl_payload(block, std::move(block.graph));
                spi::project_wide_query_to_source(payload);
            }
            if (bfcore::native_metrics::active() || bfcore::native_metrics::query_blocks_active())
            {
                // stats count only cycles, so keep loops and parallel edges, and skip single edge bridges
                const bool eligible = payload.source_edge_count > 1u ||
                                      (payload.source_edge_count == 1u &&
                                       payload.sources.at(0) == payload.targets.at(0));
                if (eligible)
                {
                    bfcore::native_metrics::BlockMetrics metrics{
                        payload.source_node_count, payload.source_edge_count,
                        payload.source_edge_count, payload.source_node_count,
                        payload.source_edge_count};
                    if (compact && result->compact_trees.at(b).valid())
                    {
                        const auto *native = result->compact_trees[b].native_macro_view();
                        if (!native || native->tree.stats.input_nodes != metrics.input_nodes ||
                            native->tree.stats.input_edges != metrics.input_edges)
                            throw std::logic_error("wide query stats/source owner mismatch");
                        const auto &stats = native->tree.stats;
                        metrics.spqr_edges = stats.core_edges_count;
                        bfcore::native_metrics::record_compressed_block_metrics(
                            metrics, stats.core_nodes, stats.core_edges_count, stats.macro_count,
                            stats.series_reductions, stats.parallel_reductions, *native);
                    }
                    else if (compact)
                    {
                        if (metrics.input_nodes >= 3u && metrics.input_edges >= 2u)
                            throw std::logic_error("wide ON lost nontrivial compact owner");
                        bfcore::native_metrics::record_compressed_block_metrics(
                            metrics, metrics.input_nodes, metrics.input_edges, 0, 0, 0);
                    }
                    else
                    {
                        bfcore::native_metrics::record_uncompressed_block_metrics(metrics);
                    }
                }
            }
            // Keep the full tree instead if it is smaller. Both give the same results
            if (!developed && !early_choice && compact &&
                !wide_retain_all_compact.load(std::memory_order_relaxed) &&
                result->compact_trees.at(b).valid())
            {
                if (auto chosen =
                        develop_if_cheaper(result->compact_trees.at(b), payload.source_edge_count))
                {
                    result->developed_reduction_stats.emplace_back(b, chosen->second);
                    developed =
                        std::make_unique<spqrv::SpqrTreeBlockData>(std::move(chosen->first));
                    result->compact_trees.reset(b);
                }
            }
            std::vector<std::uint32_t> vertices;
            vertices.reserve(payload.source_node_count);
            for (std::uint64_t v = 0; v < payload.source_node_count; ++v)
            {
                const auto global = block.identity_mapping ? v : block.local_to_global.at(v);
                if (global >= graph.node_count())
                    throw std::out_of_range("wide live block outside graph");
                const auto local = component.identity_mapping ? global : inverse->get(global);
                if (local >= component.node_count)
                    throw std::invalid_argument("wide live block outside component");
                vertices.push_back(id32(local));
            }
            const bool pooled = source_pool.has(b);
            const auto id = !pooled ? context.append(vertices, payload.sources, payload.targets,
                                                     payload.orientations)
                                    : [&]
            {
                const auto [begin, count] = source_pool.ranges[b];
                if (count != payload.source_edge_count)
                    throw std::logic_error("pooled small block source rows changed");
                return context.append(
                    vertices,
                    PooledColumn<std::uint64_t>{source_pool.sources.data() + begin, count},
                    PooledColumn<std::uint64_t>{source_pool.targets.data() + begin, count},
                    PooledColumn<std::uint8_t>{source_pool.orientations.data() + begin, count});
            }();
            if (developed)
            {
                developed->block = id;
                result->trees.push_back(std::move(developed));
            }
            else if (payload.tree_node_types.empty())
            {
                // A bridge, or a block that needs no SPQR tree
                result->trees.push_back_absent();
            }
            else
                result->trees.push_back(spi::make_wide_query_tree(payload, id));
        }
        std::vector<std::uint32_t> cuts;
        for (auto vertex : forest.cut_vertices)
            cuts.push_back(id32(vertex));
        std::sort(cuts.begin(), cuts.end());
        inverse.reset();
        {
            SmallBlockSourcePool released = std::move(source_pool);
        } // frees whole buffers at once
        if (!result->developed_reduction_stats.empty())
        {
            // drop the forest and give pages back before finish() builds the CSR (memory peak)
            {
                auto consumed = std::move(forest);
            }
            if (component.edge_count >= (1u << 20u))
                bfcore::profile_query_memory("wide32_forest_released", component.node_count,
                                             component.edge_count);
#if defined(__GLIBC__)
            ::malloc_trim(0);
#endif
            if (component.edge_count >= (1u << 20u))
                bfcore::profile_query_memory("wide32_forest_trimmed", component.node_count,
                                             component.edge_count);
        }
        result->topology_data = context.finish(std::move(cuts));
        if (result->topology_data.edges.size() != component.edge_count)
            throw std::invalid_argument("wide live source edge coverage");
        topov::LiveTopologyLogicalBinding binding;
        binding.shard_index = logical_shard;
        binding.global_node_count = graph.node_count();
        binding.counts = {component.node_count, component.edge_count, 1u, result->trees.size()};
        binding.local_to_global = {result->mapping.data(), result->mapping.size()};
        result->topology.emplace(
            topov::MappedTopologyView::bind_owned_once(result->topology_data, binding));
        // Big compressed trees share these endpoint rows instead of copying them.
        // The trees are freed before the topology data
        if (compact && std::getenv("BF_DISABLE_WIDE32_BORROWED_PLAN_ENDPOINTS") == nullptr)
        {
            static_assert(sizeof(topov::TopologyEndpointRecord) == 2u * sizeof(std::uint32_t),
                          "TOPOLOGY endpoint rows are u32 pairs");
            const auto &endpoints = result->topology_data.block_input_endpoints;
            const auto blocks = result->topology->blocks();
            for (std::size_t b = 0; b < result->compact_trees.size(); ++b)
            {
                auto *tree = result->compact_trees.get(b);
                if (tree == nullptr || !tree->valid())
                    continue;
                const auto record = blocks.at(b);
                const auto rows = record.input_edge_end - record.input_edge_begin;
                if (rows < (1u << 20u) || record.input_edge_end > endpoints.size())
                    continue;
                const auto released = tree->borrow_input_endpoints_for_consuming_query(
                    reinterpret_cast<const std::uint32_t *>(endpoints.data() +
                                                            record.input_edge_begin),
                    rows);
                if (std::getenv("BF_PROFILE_QUERY_MEMORY"))
                    std::fprintf(
                        stderr,
                        "[query-memory-column] name=wide32_plan_endpoints block=%zu rows=%llu released_bytes=%llu\n",
                        b, static_cast<unsigned long long>(rows),
                        static_cast<unsigned long long>(released));
            }
        }
        return result;
    }

    void WidePayloadResultDeleter::operator()(SpqrPayloadResult64 *result) const
    {
        spqr_payload_result_free_u64(result);
    }

    void PreparedWideSerializationPayload::write(std::ostream &out) const
    {
        spqr_partition_index::write_validated_wide_spqr_payload_tree(
            out, spqr_payload_result_tree_u64(result.get()), source_node_count, source_edge_count,
            node_count, graph);
    }

    static WideSnarlBlock keep_wide_serialization_block(WideFragment &&fragment,
                                                        PreparedWideSerializationComponent &result,
                                                        std::size_t block_index)
    {
        if (!fragment.graph || !spqr_graph_finalize_edge_storage_u64(fragment.graph.get()))
            throw std::runtime_error("cannot finalize retained wide SPQR graph");
        WideSnarlBlock block;
        block.local_to_global = std::move(fragment.local_to_global);
        block.graph.source_node_count = fragment.source_node_count;
        block.graph.source_edge_count = fragment.source_edge_count;
        block.graph.node_count = spqr_graph_num_nodes_u64(fragment.graph.get());
        const auto edge_count = spqr_graph_num_edges_u64(fragment.graph.get());
        if (edge_count != fragment.orientations.size())
            throw std::runtime_error("retained wide SPQR graph columns differ");

        auto payload = std::make_unique<PreparedWideSerializationPayload>();
        payload->source_node_count = fragment.source_node_count;
        payload->source_edge_count = fragment.source_edge_count;
        payload->node_count = block.graph.node_count;
        const auto count = checked_size(edge_count, "too many retained wide SPQR edges");
        const auto max_node = payload->node_count == 0 ? 0 : payload->node_count - 1;
        payload->graph.source.resize(count, max_node);
        payload->graph.target.resize(count, max_node);
        payload->graph.orientation = std::move(fragment.orientations);

        // copy straight into the packed columns. The Rust graph is freed right below
        SpqrPackedU40Column64 source{}, target{}, half_edges{};
        const auto value = [](const SpqrPackedU40Column64 &column, std::size_t i)
        { return std::uint64_t(column.low[i]) | (std::uint64_t(column.high[i]) << 32); };
        if (spqr_graph_split_packed_edges_u40(fragment.graph.get(), &source, &target))
        {
            if (source.count != edge_count || target.count != edge_count ||
                (edge_count != 0 && (!source.low || !source.high || !target.low || !target.high)))
                throw std::runtime_error("incomplete retained wide SPQR endpoint columns");
            for (std::size_t i = 0; i < count; ++i)
            {
                payload->graph.source[i] = value(source, i);
                payload->graph.target[i] = value(target, i);
            }
        }
        else if (edge_count <= UINT64_MAX / 2 &&
                 spqr_graph_packed_half_edges_u40(fragment.graph.get(), &half_edges))
        {
            if (half_edges.count != edge_count * 2 ||
                (edge_count != 0 && (!half_edges.low || !half_edges.high)))
                throw std::runtime_error("incomplete retained wide SPQR endpoint columns");
            for (std::size_t i = 0; i < count; ++i)
            {
                payload->graph.source[i] = value(half_edges, i * 2 + 1);
                payload->graph.target[i] = value(half_edges, i * 2);
            }
        }
        else
        {
            constexpr std::size_t chunk_size = 1u << 16;
            std::vector<std::uint64_t> sources(std::min(count, chunk_size));
            std::vector<std::uint64_t> targets(sources.size());
            for (std::size_t first = 0; first < count; first += chunk_size)
            {
                const auto size = std::min(chunk_size, count - first);
                if (!spqr_graph_copy_edges_u64(fragment.graph.get(), first, sources.data(),
                                               targets.data(), size))
                    throw std::runtime_error("cannot copy retained wide SPQR endpoints");
                for (std::size_t i = 0; i < size; ++i)
                {
                    payload->graph.source[first + i] = sources[i];
                    payload->graph.target[first + i] = targets[i];
                }
            }
        }

        if (payload->node_count < 3u || edge_count < 2u)
        {
            if (payload->node_count != payload->source_node_count ||
                edge_count != payload->source_edge_count)
                throw std::logic_error("trivial serialized wide block is subdivided");
            std::vector<std::uint32_t> vertices(payload->node_count);
            std::iota(vertices.begin(), vertices.end(), 0u);
            spqr_partition_index::WideQueryTopologyBuilder topology(payload->node_count);
            topology.append(vertices, payload->graph.source, payload->graph.target,
                            payload->graph.orientation);
            // only one block, so no cut points here. Component cuts are stored elsewhere
            result.trivial_topologies.at(block_index) =
                std::make_unique<topov::TopologyViewData>(topology.finish({}));
            return block;
        }

        // loops and parallel edges were split off earlier, so this graph is simple
        payload->result.reset(spqr_build_u64_simple_payload_releasing(fragment.graph.get()));
        fragment.graph.reset();
        if (!payload->result)
            throw std::runtime_error("cannot build retained wide SPQR tree");
        const auto *tree = spqr_payload_result_tree_u64(payload->result.get());
        spqr_partition_index::validate_wide_spqr_payload_tree(tree, payload->source_node_count,
                                                              payload->source_edge_count,
                                                              payload->node_count, payload->graph);
        SpqrPayloadTreeColumns64 columns{};
        if (!spqr_payload_tree_columns_u64(tree, &columns))
            throw std::runtime_error("retained wide SPQR tree columns missing");
        payload->tree_node_count = columns.tree_nodes;
        result.payloads.at(block_index) = std::move(payload);
        return block;
    }

    PreparedWideSerializationComponent
    prepare_wide_serialization_component(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                         std::size_t component_index, std::uint32_t threads)
    {
        PreparedWideSerializationComponent result;
        // each kept block keeps only its packed columns and its Rust tree
        result.forest =
            build_wide_snarl_blocks_impl(graph, partition, component_index, threads, false, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, &result);
        return result;
    }

    bool component_supports_dirspqr(const gfa_wide::ComponentRange &component) noexcept
    {
        constexpr std::uint64_t max_u32 = std::numeric_limits<std::uint32_t>::max();
        return component.node_count <= max_u32 / 2u && component.edge_count <= max_u32 / 2u;
    }

    splitv::SplitViewData build_dir_spqr_component(
        const gfa_wide::Graph &graph, const gfa_wide::Partition &partition,
        std::size_t component_index, std::uint32_t threads, std::uint64_t shard_index,
        std::uint64_t shard_offset, std::uint64_t shard_size, bool requested_compact_plans,
        const LiveSpqrBlockObserver *live_spqr_observer = nullptr,
        const LiveTopologyPreparedObserver *live_topology_prepared_observer = nullptr,
        const topov::LiveTopologyLogicalBinding *live_topology_binding = nullptr,
        const haplobubble::spqr_topology::SuperbubbleRawProjection *transient_raw_projection =
            nullptr,
        const DirSpqrSuperbubbleHook *transient_dir_hook = nullptr,
        bool *transient_dir_streamed = nullptr, std::ostream *streamed_section_out = nullptr)
    {
        const bool transient_compact_plans =
            requested_compact_plans && construction_sp_reduction.load(std::memory_order_relaxed);
        // Streamed write. The block list from topology goes first,
        // then each tree as it is built
        if (streamed_section_out != nullptr &&
            (transient_compact_plans || threads != 1u || live_spqr_observer != nullptr ||
             live_topology_prepared_observer != nullptr || live_topology_binding != nullptr ||
             transient_dir_hook != nullptr))
        {
            throw std::invalid_argument("streamed DIRSPQR requires the persistent j1 route");
        }
        if (transient_dir_streamed != nullptr)
            *transient_dir_streamed = false;
        const auto dir_total_begin = std::chrono::steady_clock::now();
        const auto log_dir_phase =
            [&](const char *label, std::chrono::steady_clock::time_point start)
        {
            std::cerr << "[spqri-dirspqr] " << label << " in " << elapsed_seconds_since(start)
                      << " s; total " << elapsed_seconds_since(dir_total_begin) << " s\n";
        };
        if (component_index >= partition.components.size())
        {
            throw std::out_of_range("DIRSPQR component index");
        }
        const auto &component = partition.components[component_index];
        if (!component.uses_u32_local_ids || !component_supports_dirspqr(component))
        {
            throw std::overflow_error("component does not fit directed split SPQR ids");
        }

        const std::uint32_t raw_node_count =
            checked_u32(component.node_count, "too many DIRSPQR raw nodes");
        const std::uint32_t raw_edge_count =
            checked_u32(component.edge_count, "too many DIRSPQR raw edges");
        const std::uint32_t split_vertex_count = checked_u32(
            checked_multiply(component.node_count, 2u, "too many DIRSPQR split vertices"),
            "too many DIRSPQR split vertices");
        const std::size_t edge_begin =
            checked_size(component.edge_begin, "too many DIRSPQR raw edges");
        const std::size_t edge_size =
            checked_size(component.edge_count, "too many DIRSPQR raw edges");
        if (edge_begin > partition.local_sources.size() ||
            edge_size > partition.local_sources.size() - edge_begin ||
            partition.local_targets.size() != partition.local_sources.size() ||
            partition.local_orientations.size() != partition.local_sources.size())
        {
            throw std::runtime_error("invalid DIRSPQR raw edge mapping");
        }
        const std::size_t candidate_count = checked_size(
            checked_multiply(component.edge_count, 2u, "too many DIRSPQR candidate arcs"),
            "too many DIRSPQR candidate arcs");

        splitv::SplitViewData data;
        data.graph.shard_index = shard_index;
        data.graph.shard_offset = shard_offset;
        data.graph.shard_size = shard_size;
        data.graph.graph_profile = splitv::GraphProfile::oriented_bidirected;
        data.graph.raw_node_count = raw_node_count;
        data.graph.raw_edge_count = raw_edge_count;
        data.graph.out_offsets.assign(static_cast<std::size_t>(split_vertex_count) + 1u, 0u);

        const auto split_endpoints =
            [&](std::size_t local_edge, std::uint32_t &source, std::uint32_t &target)
        {
            const std::size_t raw = edge_begin + local_edge;
            const std::uint32_t raw_source = partition.local_sources[raw];
            const std::uint32_t raw_target = partition.local_targets[raw];
            const std::uint8_t orientation = partition.local_orientations[raw];
            if (raw_source >= raw_node_count || raw_target >= raw_node_count || orientation > 3u)
            {
                throw std::runtime_error("invalid DIRSPQR raw edge");
            }
            source = static_cast<std::uint32_t>(raw_source * 2u + (orientation & 1u));
            target =
                static_cast<std::uint32_t>(raw_target * 2u + ((orientation & 2u) != 0 ? 1u : 0u));
        };

        const bool parallel_candidates = threads > 1u && edge_size > 1u;
        std::vector<std::uint32_t> serial_cursors;
        std::unique_ptr<std::atomic<std::uint32_t>[]> parallel_cursors;
        if (parallel_candidates)
        {
            parallel_cursors = std::make_unique<std::atomic<std::uint32_t>[]>(split_vertex_count);
            parallel_ranges(split_vertex_count, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t vertex = begin; vertex < end; ++vertex)
                                {
                                    parallel_cursors[vertex].store(0u, std::memory_order_relaxed);
                                }
                            });
            parallel_ranges(
                edge_size, threads,
                [&](std::size_t begin, std::size_t end)
                {
                    for (std::size_t local_edge = begin; local_edge < end; ++local_edge)
                    {
                        std::uint32_t source = 0;
                        std::uint32_t target = 0;
                        split_endpoints(local_edge, source, target);
                        parallel_cursors[source].fetch_add(1u, std::memory_order_relaxed);
                        parallel_cursors[target ^ 1u].fetch_add(1u, std::memory_order_relaxed);
                    }
                });
            parallel_ranges(split_vertex_count, threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t vertex = begin; vertex < end; ++vertex)
                                {
                                    data.graph.out_offsets[vertex + 1u] =
                                        parallel_cursors[vertex].load(std::memory_order_relaxed);
                                    parallel_cursors[vertex].store(0u, std::memory_order_relaxed);
                                }
                            });
        }
        else
        {
            serial_cursors.assign(split_vertex_count, 0u);
            for (std::size_t local_edge = 0; local_edge < edge_size; ++local_edge)
            {
                std::uint32_t source = 0;
                std::uint32_t target = 0;
                split_endpoints(local_edge, source, target);
                if (serial_cursors[source] == std::numeric_limits<std::uint32_t>::max() ||
                    serial_cursors[target ^ 1u] == std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::overflow_error("DIRSPQR candidate degree overflow");
                }
                ++serial_cursors[source];
                ++serial_cursors[target ^ 1u];
            }
            for (std::size_t vertex = 0; vertex < split_vertex_count; ++vertex)
            {
                data.graph.out_offsets[vertex + 1u] = serial_cursors[vertex];
                serial_cursors[vertex] = 0u;
            }
        }
        std::partial_sum(data.graph.out_offsets.begin(), data.graph.out_offsets.end(),
                         data.graph.out_offsets.begin());
        if (data.graph.out_offsets.back() != candidate_count)
        {
            throw std::runtime_error("DIRSPQR candidate CSR count is inconsistent");
        }
        log_dir_phase("candidate degree prefix", dir_total_begin);

        const auto candidate_scatter_begin = std::chrono::steady_clock::now();
        std::vector<splitv::SplitArcRecord> candidates(candidate_count);
        const auto write_candidate = [&](std::uint32_t source, std::uint32_t target,
                                         std::uint32_t raw_edge, std::uint8_t flags,
                                         std::uint32_t cursor)
        {
            const std::uint64_t slot = data.graph.out_offsets[source] + cursor;
            if (slot >= data.graph.out_offsets[source + 1u])
            {
                throw std::runtime_error("DIRSPQR candidate CSR scatter overflow");
            }
            auto &candidate = candidates[checked_size(slot, "DIRSPQR candidate CSR offset")];
            candidate = splitv::SplitArcRecord{};
            candidate.target = target;
            candidate.raw_edge = raw_edge;
            candidate.flags = flags;
        };

        if (parallel_candidates)
        {
            parallel_ranges(
                edge_size, threads,
                [&](std::size_t begin, std::size_t end)
                {
                    for (std::size_t local_edge = begin; local_edge < end; ++local_edge)
                    {
                        std::uint32_t source = 0;
                        std::uint32_t target = 0;
                        split_endpoints(local_edge, source, target);
                        const std::uint32_t forward_cursor =
                            parallel_cursors[source].fetch_add(1u, std::memory_order_relaxed);
                        write_candidate(source, target,
                                        checked_u32(local_edge, "too many DIRSPQR raw edges"), 0u,
                                        forward_cursor);
                        const std::uint32_t reverse_source = target ^ 1u;
                        const std::uint32_t reverse_cursor =
                            parallel_cursors[reverse_source].fetch_add(1u,
                                                                       std::memory_order_relaxed);
                        write_candidate(reverse_source, source ^ 1u,
                                        checked_u32(local_edge, "too many DIRSPQR raw edges"),
                                        splitv::reverse_complement_arc_flag, reverse_cursor);
                    }
                });
            parallel_ranges(
                split_vertex_count, threads,
                [&](std::size_t begin, std::size_t end)
                {
                    for (std::size_t vertex = begin; vertex < end; ++vertex)
                    {
                        if (parallel_cursors[vertex].load(std::memory_order_relaxed) !=
                            data.graph.out_offsets[vertex + 1u] - data.graph.out_offsets[vertex])
                        {
                            throw std::runtime_error("DIRSPQR candidate CSR scatter is incomplete");
                        }
                    }
                });
            parallel_cursors.reset();
        }
        else
        {
            for (std::size_t local_edge = 0; local_edge < edge_size; ++local_edge)
            {
                std::uint32_t source = 0;
                std::uint32_t target = 0;
                split_endpoints(local_edge, source, target);
                write_candidate(source, target,
                                checked_u32(local_edge, "too many DIRSPQR raw edges"), 0u,
                                serial_cursors[source]++);
                const std::uint32_t reverse_source = target ^ 1u;
                write_candidate(reverse_source, source ^ 1u,
                                checked_u32(local_edge, "too many DIRSPQR raw edges"),
                                splitv::reverse_complement_arc_flag,
                                serial_cursors[reverse_source]++);
            }
            std::vector<std::uint32_t>().swap(serial_cursors);
        }
        log_dir_phase("candidate scatter", candidate_scatter_begin);

        const auto candidate_sort_begin = std::chrono::steady_clock::now();
        parallel_ranges(
            split_vertex_count, threads,
            [&](std::size_t begin, std::size_t end)
            {
                const auto less =
                    [](const splitv::SplitArcRecord &left, const splitv::SplitArcRecord &right)
                {
                    if (left.target != right.target)
                        return left.target < right.target;
                    if (left.raw_edge != right.raw_edge)
                    {
                        return left.raw_edge < right.raw_edge;
                    }
                    return left.flags < right.flags;
                };
                for (std::size_t source = begin; source < end; ++source)
                {
                    const std::size_t first =
                        checked_size(data.graph.out_offsets[source], "DIRSPQR candidate CSR begin");
                    const std::size_t last = checked_size(data.graph.out_offsets[source + 1u],
                                                          "DIRSPQR candidate CSR end");
                    std::sort(candidates.begin() + first, candidates.begin() + last, less);
                }
            });
        log_dir_phase("candidate adjacency sort", candidate_sort_begin);

        const auto candidate_compact_begin = std::chrono::steady_clock::now();
        data.graph.vertex_degrees.assign(split_vertex_count, splitv::SplitVertexDegreeRecord{});
        std::uint64_t read_begin = 0;
        std::uint64_t write = 0;
        for (std::uint32_t source = 0; source < split_vertex_count; ++source)
        {
            const std::uint64_t read_end =
                data.graph.out_offsets[static_cast<std::size_t>(source) + 1u];
            data.graph.out_offsets[source] = write;
            std::uint64_t first = read_begin;
            while (first < read_end)
            {
                const splitv::SplitArcRecord selected =
                    candidates[checked_size(first, "DIRSPQR candidate CSR compact source")];
                if (selected.target >= split_vertex_count)
                {
                    throw std::runtime_error("DIRSPQR candidate target is outside the split graph");
                }
                candidates[checked_size(write, "DIRSPQR candidate CSR compact target")] = selected;
                auto &source_degree = data.graph.vertex_degrees[source].global_out;
                auto &target_degree = data.graph.vertex_degrees[selected.target].global_in;
                if (source_degree == std::numeric_limits<std::uint32_t>::max() ||
                    target_degree == std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::overflow_error("DIRSPQR global degree overflow");
                }
                ++source_degree;
                ++target_degree;
                ++write;
                do
                {
                    ++first;
                } while (
                    first < read_end &&
                    candidates[checked_size(first, "DIRSPQR candidate CSR duplicate")].target ==
                        selected.target);
            }
            read_begin = read_end;
        }
        data.graph.out_offsets[split_vertex_count] = write;
        const std::size_t compact_arc_count = checked_size(write, "too many DIRSPQR compact arcs");
        candidates.resize(compact_arc_count);
        // the array was sized for 2E and removing duplicates keeps about half, so free the rest
        candidates.shrink_to_fit();
        data.graph.arcs = std::move(candidates);
        log_dir_phase("candidate dedupe and degree materialization", candidate_compact_begin);

        const auto source_target_begin = std::chrono::steady_clock::now();
        const std::uint32_t arc_count =
            checked_u32(data.graph.arcs.size(), "too many DIRSPQR arcs");
        std::vector<std::uint32_t> sources(arc_count);
        std::vector<std::uint32_t> targets(arc_count);
        parallel_ranges(
            split_vertex_count, threads,
            [&](std::size_t begin, std::size_t end)
            {
                for (std::size_t source = begin; source < end; ++source)
                {
                    const std::size_t first =
                        checked_size(data.graph.out_offsets[source], "DIRSPQR compact CSR begin");
                    const std::size_t last = checked_size(data.graph.out_offsets[source + 1u],
                                                          "DIRSPQR compact CSR end");
                    for (std::size_t arc = first; arc < last; ++arc)
                    {
                        sources[arc] = checked_u32(source, "too many DIRSPQR split vertices");
                        targets[arc] = data.graph.arcs[arc].target;
                    }
                }
            });
        std::vector<std::uint64_t> split_to_global;
        if (!transient_compact_plans)
        {
            split_to_global.resize(split_vertex_count);
            const std::uint64_t *raw_to_global = component_nodes(partition, component);
            parallel_ranges(split_to_global.size(), threads,
                            [&](std::size_t begin, std::size_t end)
                            {
                                for (std::size_t split = begin; split < end; ++split)
                                {
                                    split_to_global[split] = raw_to_global[split >> 1u];
                                }
                            });
        }
        log_dir_phase("source/target vectors materialized", source_target_begin);

        const auto local_index_begin = std::chrono::steady_clock::now();
        std::uint64_t expected_blocks = splitv::invalid_u64;
        std::vector<spqrv::SpqrTreeBlockData> spqr_blocks;
        std::optional<splitv::SplitViewStreamWriter> section_stream;
        std::uint64_t streamed_blocks = 0;
        const SpqrViewStreamBegin begin = [&](std::uint64_t expected)
        {
            if (expected_blocks != splitv::invalid_u64)
            {
                throw std::runtime_error("DIRSPQR stream started more than once");
            }
            expected_blocks = expected;
            if (streamed_section_out == nullptr)
            {
                spqr_blocks.reserve(checked_size(expected, "too many DIRSPQR SPQR blocks"));
            }
        };
        const SpqrViewStreamAppend append = [&](spqrv::SpqrTreeBlockData &&tree)
        {
            if (streamed_section_out == nullptr)
            {
                spqr_blocks.push_back(std::move(tree));
                return;
            }
            if (!section_stream)
            {
                throw std::logic_error("DIRSPQR block streamed before its catalogue");
            }
            section_stream->append(tree);
            ++streamed_blocks;
        };
        std::optional<topov::TopologyViewData> topology;
        if (!transient_compact_plans)
            topology.emplace();
        if (transient_dir_hook != nullptr && transient_raw_projection == nullptr)
        {
            throw std::invalid_argument("incomplete transient DIRSPQR stream binding");
        }
        std::optional<TransientDirSpqrStreamContext> direct_stream;
        if (transient_compact_plans && transient_dir_hook != nullptr)
        {
            direct_stream.emplace();
            direct_stream->raw_projection = transient_raw_projection;
            direct_stream->hook = transient_dir_hook;
            direct_stream->shard_index = shard_index;
        }
        // fill the block list from the topology (before the first block when streaming)
        const auto materialize_catalogue = [&](const topov::TopologyViewData &topo)
        {
            const auto block_catalogue_begin = std::chrono::steady_clock::now();
            data.graph.block_vertices.reserve(topo.block_nodes.size());
            data.graph.block_arcs.reserve(topo.block_input_edge_ids.size());
            for (std::size_t block_id = 0; block_id < topo.blocks.size(); ++block_id)
            {
                const auto &input = topo.blocks[block_id];
                if (input.block != block_id || input.component != 0u ||
                    input.node_begin != data.graph.block_vertices.size() ||
                    input.input_edge_begin != data.graph.block_arcs.size() ||
                    input.node_begin >= input.node_end ||
                    input.node_end > topo.block_nodes.size() ||
                    input.input_edge_begin >= input.input_edge_end ||
                    input.input_edge_end > topo.block_input_edge_ids.size())
                {
                    throw std::runtime_error("invalid DIRSPQR block ranges");
                }
                splitv::SplitBlockRecord output{};
                output.component = 0u;
                output.spqr_block = checked_u32(block_id, "too many DIRSPQR SPQR blocks");
                output.vertex_begin = data.graph.block_vertices.size();
                for (std::uint64_t position = input.node_begin; position != input.node_end;
                     ++position)
                {
                    splitv::SplitBlockVertexRecord vertex{};
                    vertex.split_vertex =
                        topo.block_nodes[checked_size(position, "DIRSPQR block node offset")];
                    data.graph.block_vertices.push_back(vertex);
                }
                output.vertex_end = data.graph.block_vertices.size();
                output.arc_begin = data.graph.block_arcs.size();
                const std::uint64_t local_vertex_count = output.vertex_end - output.vertex_begin;
                for (std::uint64_t position = input.input_edge_begin;
                     position != input.input_edge_end; ++position)
                {
                    const std::size_t index = checked_size(position, "DIRSPQR block edge offset");
                    const std::uint32_t arc_id = topo.block_input_edge_ids[index];
                    const auto &endpoints = topo.block_input_endpoints[index];
                    if (topo.block_input_orientations[index] != 0u || arc_id >= arc_count ||
                        endpoints.source >= local_vertex_count ||
                        endpoints.target >= local_vertex_count)
                    {
                        throw std::runtime_error("invalid DIRSPQR block arc");
                    }
                    splitv::SplitBlockArcRecord arc{};
                    arc.source = endpoints.source;
                    arc.target = endpoints.target;
                    arc.arc = arc_id;
                    data.graph.block_arcs.push_back(arc);
                    auto &source_vertex = data.graph.block_vertices[checked_size(
                        output.vertex_begin + endpoints.source, "DIRSPQR block source offset")];
                    auto &target_vertex = data.graph.block_vertices[checked_size(
                        output.vertex_begin + endpoints.target, "DIRSPQR block target offset")];
                    if (source_vertex.local_out == std::numeric_limits<std::uint32_t>::max() ||
                        target_vertex.local_in == std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::overflow_error("DIRSPQR block degree overflow");
                    }
                    ++source_vertex.local_out;
                    ++target_vertex.local_in;
                }
                output.arc_end = data.graph.block_arcs.size();
                data.graph.blocks.push_back(output);
            }
            log_dir_phase("block catalogue materialized", block_catalogue_begin);
        };
        const auto bind_envelope = [&]()
        {
            splitv::SplitComponentRecord envelope{};
            envelope.vertex_end = split_vertex_count;
            envelope.arc_end = arc_count;
            envelope.block_end = data.graph.blocks.size();
            if (data.graph.components.empty())
            {
                data.graph.components.push_back(envelope);
            }
            else if (data.graph.components.size() != 1u ||
                     data.graph.components.front().vertex_begin != envelope.vertex_begin ||
                     data.graph.components.front().vertex_end != envelope.vertex_end ||
                     data.graph.components.front().arc_begin != envelope.arc_begin ||
                     data.graph.components.front().arc_end != envelope.arc_end ||
                     data.graph.components.front().block_begin != envelope.block_begin ||
                     data.graph.components.front().block_end != envelope.block_end)
            {
                throw std::runtime_error("DIRSPQR component envelope changed");
            }
        };
        const TopologyBeforeSpqr topology_ready = [&](topov::TopologyViewData &ready)
        {
            if (!topology || &ready != &*topology || expected_blocks == splitv::invalid_u64 ||
                ready.blocks.size() != expected_blocks ||
                ready.block_input_edge_ids.size() != ready.block_input_orientations.size() ||
                ready.block_input_edge_ids.size() != ready.block_input_endpoints.size())
            {
                throw std::runtime_error("DIRSPQR block edge columns differ");
            }
            materialize_catalogue(ready);
            ready = topov::TopologyViewData{};
            std::vector<std::uint64_t>().swap(split_to_global);
            bind_envelope();
            section_stream.emplace(*streamed_section_out, data.graph,
                                   splitv::SplitViewWriteMode::tree_traversal_only);
            std::cerr << "[spqri] DIRSPQR shard=" << shard_index
                      << " raw_nodes=" << data.graph.raw_node_count
                      << " raw_edges=" << data.graph.raw_edge_count
                      << " split_vertices=" << data.graph.vertex_degrees.size()
                      << " arcs=" << data.graph.arcs.size()
                      << " blocks=" << data.graph.blocks.size() << " streamed=1\n";
            // the rest of the graph is already written and not read again, free it now
            std::vector<splitv::SplitVertexDegreeRecord>().swap(data.graph.vertex_degrees);
            std::vector<std::uint64_t>().swap(data.graph.out_offsets);
            std::vector<splitv::SplitArcRecord>().swap(data.graph.arcs);
            std::vector<splitv::SplitBlockVertexRecord>().swap(data.graph.block_vertices);
        };
        std::uint64_t block_count = 0;
        auto structural_only = build_local_index(
            graph, transient_compact_plans ? nullptr : split_to_global.data(), split_vertex_count,
            sources.data(), targets.data(), nullptr, arc_count, threads,
            graph_profile_oriented_bidirected, false, &block_count, nullptr,
            transient_compact_plans ? nullptr : &*topology, nullptr,
            transient_compact_plans ? nullptr : &begin, transient_compact_plans ? nullptr : &append,
            true, live_spqr_observer, live_topology_prepared_observer, live_topology_binding,
            transient_compact_plans && !direct_stream.has_value()
                ? &data.transient_compact_spqr_blocks
                : nullptr,
            transient_compact_plans ? &data.graph : nullptr,
            direct_stream.has_value() ? &*direct_stream : nullptr,
            streamed_section_out != nullptr ? &topology_ready : nullptr);
        structural_only.reset();
        log_dir_phase("directed BC/SPQR build", local_index_begin);
        std::vector<std::uint64_t>().swap(split_to_global);
        std::vector<std::uint32_t>().swap(sources);
        std::vector<std::uint32_t>().swap(targets);
        const std::size_t checked_block_count =
            checked_size(block_count, "too many DIRSPQR SPQR blocks");
        if (streamed_section_out != nullptr)
        {
            if (!section_stream || expected_blocks != block_count ||
                streamed_blocks != block_count || !spqr_blocks.empty() ||
                data.graph.blocks.size() != checked_block_count)
            {
                throw std::runtime_error("DIRSPQR streamed block catalogue differs");
            }
            section_stream->finish();
            section_stream.reset();
            return data;
        }
        const bool compact_streamed = direct_stream.has_value() && direct_stream->completed;
        const bool compact_catalogue_ok =
            transient_compact_plans && expected_blocks == splitv::invalid_u64 &&
            spqr_blocks.empty() &&
            (compact_streamed ? data.transient_compact_spqr_blocks.empty()
                              : data.transient_compact_spqr_blocks.size() == checked_block_count);
        const bool persistent_catalogue_ok = !transient_compact_plans &&
                                             expected_blocks == block_count &&
                                             spqr_blocks.size() == checked_block_count;
        const bool block_catalogue_ok = transient_compact_plans
                                            ? data.graph.blocks.size() == checked_block_count
                                            : topology->blocks.size() == checked_block_count;
        if ((!compact_catalogue_ok && !persistent_catalogue_ok) || !block_catalogue_ok)
        {
            throw std::runtime_error("DIRSPQR block catalogues differ");
        }
        if (!transient_compact_plans &&
            (topology->block_input_edge_ids.size() != topology->block_input_orientations.size() ||
             topology->block_input_edge_ids.size() != topology->block_input_endpoints.size()))
        {
            throw std::runtime_error("DIRSPQR block edge columns differ");
        }

        if (!transient_compact_plans && streamed_section_out == nullptr)
        {
            materialize_catalogue(*topology);
        }

        if (streamed_section_out == nullptr)
            bind_envelope();
        if (!transient_compact_plans)
        {
            data.spqr_blocks = std::move(spqr_blocks);
        }
        if (transient_dir_streamed != nullptr)
        {
            *transient_dir_streamed = compact_streamed;
        }
        return data;
    }

    void compute_wide_snarl_component(const PreparedWideQueryComponent &component,
                                      haplobubble::spqr_topology::RawTopologySink &sink,
                                      std::uint32_t threads)
    {
        namespace algorithm = haplobubble::spqr_topology;
        if (component.edge64)
        {
            namespace aq = algorithm::query64;
            namespace q = spqr_partition_index::query64;
            const auto &wide = *component.edge64;
            if (!threads || !wide.topology || wide.topology->blocks().size != wide.block_count())
                throw std::invalid_argument("64-bit-edge snarl component binding");
            const auto &topology = *wide.topology;
            aq::SnarlWorkspace workspace;
            for (std::uint64_t c = 0; c < topology.components().size; ++c)
                aq::emit_cut_snarl_factors(topology, topology.components().at(c), c, workspace,
                                           sink);
            for (std::uint32_t b = 0; b < wide.block_count(); ++b)
            {
                const auto record = topology.blocks().at(b);
                const auto nodes = record.node_end - record.node_begin;
                const auto edges = record.input_edge_end - record.input_edge_begin;
                if (nodes == 2u && edges >= 2u)
                {
                    workspace.emit_native_two_pole_block(topology, record, sink);
                    continue;
                }
                if (nodes < 3u || edges < 2u)
                    continue;
                const auto reader = wide.reader(b);
                const auto plan = q::build_kernel_traversal_plan(reader);
                const auto schedule = q::make_kernel_subtree_schedule(reader, plan, 1u);
                aq::run_parallel_spqr_snarl_kernel(reader, topology, record, plan, schedule,
                                                   workspace, {&sink});
            }
            return;
        }
        if (!threads || !component.topology ||
            component.topology->blocks().size != component.trees.size())
            throw std::invalid_argument("wide snarl component binding");
        const auto &topology = *component.topology;
        algorithm::SnarlWorkspace workspace;
        for (std::uint64_t c = 0; c < topology.components().size; ++c)
            algorithm::emit_cut_snarl_factors(topology, topology.components().at(c), c, workspace,
                                              sink);
        for (std::uint32_t b = 0; b < component.trees.size(); ++b)
        {
            const auto record = topology.blocks().at(b);
            const auto nodes = record.node_end - record.node_begin;
            const auto edges = record.input_edge_end - record.input_edge_begin;
            if (nodes == 2u && edges >= 2u)
            {
                workspace.emit_native_two_pole_block(topology, record, sink);
                continue;
            }
            if (nodes < 3u || edges < 2u)
                continue;
            std::optional<spqrv::BorrowedSpqrTree> tree;
            if (!component.compact_trees.empty() && component.compact_trees.at(b).valid())
            {
                component.compact_trees[b].prepare_readers();
                tree.emplace(spqrv::BorrowedSpqrTree::bind_compact(component.compact_trees[b]));
            }
            else
            {
                if (component.trees[b].node_types.empty())
                    throw std::logic_error("nontrivial wide snarl block lacks SPQR tree");
                tree.emplace(spqrv::BorrowedSpqrTree::bind_owned(component.trees[b]));
            }
            const auto plan = algorithm::build_spqr_traversal_plan(*tree);
            // One worker only, so the collector never gets calls from several threads at once
            const algorithm::SpqrSubtreeSchedule schedule(*tree, plan, 1u);
            const std::vector<algorithm::RawTopologySink *> outputs{&sink};
            algorithm::run_parallel_spqr_snarl_kernel(*tree, topology, record, plan, schedule,
                                                      workspace, outputs);
        }
    }

    void
    compute_wide_ultrabubble_component(const PreparedWideQueryComponent &component,
                                       haplobubble::spqr_topology::SignedRawUltrabubbleSink &sink)
    {
        namespace algorithm = haplobubble::spqr_topology;
        if (component.edge64)
        {
            namespace aq = algorithm::query64;
            namespace q = spqr_partition_index::query64;
            const auto &wide = *component.edge64;
            if (!wide.topology || wide.topology->blocks().size != wide.block_count())
                throw std::invalid_argument("64-bit-edge ultrabubble component binding");
            struct Discard64 final : algorithm::RawTopologySink
            {
                void push_pair(const algorithm::RawTopologyPair &) override {}
                void push_clique(const algorithm::RawTopologyCliqueView &) override {}
            } discard;
            const auto &topology = *wide.topology;
            aq::UltrabubbleBlockWorkspace workspace;
            for (std::uint32_t b = 0; b < wide.block_count(); ++b)
            {
                const auto record = topology.blocks().at(b);
                if (record.node_end - record.node_begin < 3u ||
                    record.input_edge_end - record.input_edge_begin < 2u)
                    aq::run_non_tree_ultrabubble_kernel(topology, record, workspace, discard,
                                                        &sink);
                else
                {
                    const auto reader = wide.reader(b);
                    const auto plan = q::build_kernel_traversal_plan(reader);
                    aq::run_spqr_ultrabubble_kernel(reader, topology, record, plan, workspace,
                                                    discard, &sink);
                }
            }
            return;
        }
        if (!component.topology || component.topology->blocks().size != component.trees.size())
            throw std::invalid_argument("wide ultrabubble component binding");
        struct Discard final : algorithm::RawTopologySink
        {
            void push_pair(const algorithm::RawTopologyPair &) override {}
            void push_clique(const algorithm::RawTopologyCliqueView &) override {}
        } discard;
        algorithm::UltrabubbleBlockWorkspace workspace;
        const auto &topology = *component.topology;
        for (std::uint32_t b = 0; b < component.trees.size(); ++b)
        {
            const auto record = topology.blocks().at(b);
            const auto &data = component.trees[b];
            // decide on the original block size, not the split tree used for navigation
            if (record.node_end < record.node_begin ||
                record.input_edge_end < record.input_edge_begin)
                throw std::invalid_argument("wide ultrabubble block range");
            if (record.node_end - record.node_begin < 3u ||
                record.input_edge_end - record.input_edge_begin < 2u)
            {
                algorithm::run_non_tree_ultrabubble_kernel(topology, record, workspace, discard,
                                                           &sink);
            }
            else
            {
                std::optional<spqrv::BorrowedSpqrTree> tree;
                if (!component.compact_trees.empty() && component.compact_trees.at(b).valid())
                {
                    component.compact_trees[b].prepare_readers();
                    tree.emplace(spqrv::BorrowedSpqrTree::bind_compact(component.compact_trees[b]));
                }
                else
                {
                    if (data.node_types.empty())
                        throw std::invalid_argument(
                            "nontrivial wide ultrabubble block lacks SPQR tree");
                    tree.emplace(spqrv::BorrowedSpqrTree::bind_owned(data));
                }
                const auto plan = algorithm::build_spqr_traversal_plan(*tree);
                algorithm::run_spqr_ultrabubble_kernel(*tree, topology, record, plan, workspace,
                                                       discard, &sink);
            }
        }
    }

    bool compute_gfa_ultrabubbles(const std::string &path, std::uint32_t threads,
                                  haplobubble::spqr_topology::SignedRawUltrabubbleSink &sink,
                                  const std::function<void(const gfa_wide::Graph &)> &consume_names,
                                  bool synchronous_single_worker_sink)
    {
        namespace algorithm = haplobubble::spqr_topology;
        if (threads == 0u || !consume_names)
            throw std::invalid_argument("invalid standalone ultrabubble consumer");
        if (synchronous_single_worker_sink && threads != 1u)
            throw std::invalid_argument("synchronous UB sink requires one worker");
        auto graph = detail::ends_with_case_insensitive(path, ".gbz")
                         ? GBZParser::parse_owned_wide_file(path, static_cast<int>(threads), false)
                     : detail::ends_with_case_insensitive(path, ".gz")
                         ? gfa_wide::read_gzip(path, threads, false)
                         : gfa_wide::read_mmap(path, threads, false);
        apply_wide_spqr_profile(graph, "raw", threads);
        auto partition = gfa_wide::partition_connected_releasing_edges(graph, threads);
        // Give up before any output. Graphs too big for 32 bit ids use the 64 bit edge builder below
        if (graph.node_count() >= UINT32_MAX)
            return false;
        for (const auto &component : partition.components)
            if (component.node_count >= UINT32_MAX)
                return false;
        struct Discard final : algorithm::RawTopologySink
        {
            void push_pair(const algorithm::RawTopologyPair &) override {}
            void push_clique(const algorithm::RawTopologyCliqueView &) override {}
        };
        struct Capture final : algorithm::SignedRawUltrabubbleSink
        {
            std::vector<algorithm::SignedRawUltrabubbleEvent> events;
            void push(const algorithm::SignedRawUltrabubbleEvent &event) override
            {
                events.push_back(event);
            }
        };
        for (std::size_t c = 0; c != partition.components.size(); ++c)
        {
            const auto &component = partition.components[c];
            if (!component.uses_u32_local_ids)
            {
                auto owner = build_wide_query_component(graph, partition, c, threads, c, true);
                compute_wide_ultrabubble_component(*owner, sink);
                continue;
            }
            std::vector<algorithm::UltrabubbleBlockWorkspace> workspaces(threads);
            std::vector<Capture> captures(threads);
            topov::LiveTopologyLogicalBinding binding;
            binding.shard_index = c;
            binding.global_node_count = graph.node_count();
            binding.counts = {component.node_count, component.edge_count, 1u, 0u};
            if (!component.identity_mapping)
                binding.local_to_global = {component_nodes(partition, component),
                                           component.node_count};
            const LiveTopologyPreparedObserver prepared = [](const topov::MappedTopologyView &) {};
            const LiveSpqrBlockObserver observe = [&](std::uint32_t worker, std::uint32_t block,
                                                      const spqrv::BorrowedSpqrTree *tree,
                                                      const topov::MappedTopologyView &topology)
            {
                auto &workspace = workspaces.at(worker);
                auto &capture = captures.at(worker);
                auto *output = synchronous_single_worker_sink
                                   ? &sink
                                   : static_cast<algorithm::SignedRawUltrabubbleSink *>(&capture);
                Discard discard;
                const auto record = topology.blocks().at(block);
                if (tree)
                {
                    const auto plan = algorithm::build_spqr_traversal_plan(*tree);
                    algorithm::run_spqr_ultrabubble_kernel(*tree, topology, record, plan, workspace,
                                                           discard, output);
                }
                else
                {
                    algorithm::run_non_tree_ultrabubble_kernel(topology, record, workspace, discard,
                                                               output);
                }
            };
            const SpqrViewStreamBegin begin = [](std::uint64_t) {};
            const SpqrViewStreamAppend append = [](spqrv::SpqrTreeBlockData &&) {};
            auto fragment =
                build_indexed_component_fragment(graph, partition, c, threads, "raw", false, &begin,
                                                 &append, nullptr, &observe, &prepared, &binding);
            fragment.reset();
            for (auto &capture : captures)
                for (const auto &event : capture.events)
                    sink.push(event);
        }
        consume_names(graph);
        return true;
    }

    bool compute_gfa_superbubbles(const std::string &path, std::uint32_t threads,
                                  haplobubble::spqr_topology::DirectedRawSuperbubbleSink &sink,
                                  const std::function<void(const gfa_wide::Graph &)> &consume_names)
    {
        if (threads == 0u || !consume_names)
            throw std::invalid_argument("invalid standalone superbubble consumer");
        const auto begin = std::chrono::steady_clock::now();
        auto graph = detail::ends_with_case_insensitive(path, ".gbz")
                         ? GBZParser::parse_owned_wide_file(path, static_cast<int>(threads), false)
                     : detail::ends_with_case_insensitive(path, ".gz")
                         ? gfa_wide::read_gzip(path, threads, false)
                         : gfa_wide::read_mmap(path, threads, false);
        apply_wide_spqr_profile(graph, "raw", threads);
        std::cerr << "[superbubbles-shared] GFA read in " << elapsed_seconds_since(begin) << " s\n";
        auto partition = gfa_wide::partition_connected_releasing_edges(graph, threads);
        // Return false before writing anything,
        // so the caller can fall back to the 64 bit id code
        for (const auto &component : partition.components)
            if (!component_supports_dirspqr(component))
                return false;
        struct Certificates final : DirSpqrSuperbubbleCertificateSink
        {
            void push(std::uint64_t shard,
                      const haplobubble::spqr_topology::SuperbubbleKernelCertificate &c) override
            {
                std::cerr << "[superbubbles-shared] shard=" << shard << " mini=" << c.mini_pairs
                          << " spqr=" << c.spqr_pairs << " whole=" << c.whole_block_pairs << '\n';
            }
        } certificates;
        haplobubble::spqr_topology::SuperbubbleWorkspace workspace;
        DirSpqrSuperbubbleHook hook{&workspace, &sink, &certificates};
        for (std::size_t c = 0; c != partition.components.size(); ++c)
        {
            const auto &component = partition.components[c];
            if (!component_supports_dirspqr(component))
                throw std::overflow_error("standalone directed component exceeds u32 ids");
            const auto projection = haplobubble::spqr_topology::SuperbubbleRawProjection::live(
                c, component.node_count, component.edge_count, graph.node_count(),
                component.identity_mapping ? nullptr : component_nodes(partition, component),
                graph.trash_node_begin);
            bool streamed = false;
            auto product =
                build_dir_spqr_component(graph, partition, c, threads, c, 0u, 0u, true, nullptr,
                                         nullptr, nullptr, &projection, &hook, &streamed);
            if (construction_sp_reduction.load(std::memory_order_relaxed))
            {
                if (!streamed || !product.spqr_blocks.empty() ||
                    !product.transient_compact_spqr_blocks.empty())
                    throw std::logic_error("standalone superbubble stream was not consumed");
            }
            else
            {
                if (streamed || !product.transient_compact_spqr_blocks.empty())
                    throw std::logic_error(
                        "uncompressed superbubble constructor used a compact stream");
                const auto validated = splitv::validate_split_view_data_once(product);
                const auto certificate =
                    haplobubble::spqr_topology::run_owned_split_superbubble_component(
                        validated, projection, 0u, workspace, sink);
                certificates.push(c, certificate);
            }
        }
        // the scratch may hold the biggest component's state. Free it before names
        workspace = haplobubble::spqr_topology::SuperbubbleWorkspace{};
        consume_names(graph);
        return true;
    }

    void require_complete_dir_superbubble_hook(const DirSpqrSuperbubbleHook &hook)
    {
        if (hook.workspace == nullptr || hook.directed_sink == nullptr ||
            hook.certificate_sink == nullptr)
        {
            throw std::invalid_argument("incomplete worker-local DIRSPQR superbubble hook");
        }
    }

    void run_dir_spqr_superbubble_hook(std::uint64_t shard_index,
                                       const splitv::ValidatedSplitViewData &validated,
                                       const topov::MappedTopologyView &raw_projection,
                                       const DirSpqrSuperbubbleHook &hook)
    {
        require_complete_dir_superbubble_hook(hook);
        // Workers have joined, so this runs once on the writer thread, the only user of this output
        std::uint64_t kernel_invocations = 0;
        std::uint64_t certificate_pushes = 0;
        const auto certificate = haplobubble::spqr_topology::run_owned_split_superbubble_component(
            validated, raw_projection, 0u, *hook.workspace, *hook.directed_sink);
        ++kernel_invocations;
        hook.certificate_sink->push(shard_index, certificate);
        ++certificate_pushes;
        if (kernel_invocations != 1u || certificate_pushes != 1u)
        {
            throw std::logic_error("DIRSPQR whole-component hook invocation count changed");
        }
    }

    struct CompactBufferedDirectedSuperbubbleEvent
    {
        std::uint32_t source_raw_ordinal = 0;
        std::uint32_t target_raw_ordinal = 0;
        std::uint8_t flags = 0;
        std::uint8_t origin = 0;
        std::uint8_t kind = 0;
        std::uint8_t reserved = 0;
    };
    static_assert(sizeof(CompactBufferedDirectedSuperbubbleEvent) == 12u,
                  "async directed event buffer must remain compact");

    inline constexpr std::uint8_t compact_directed_source_reverse = 1u << 0u;
    inline constexpr std::uint8_t compact_directed_target_reverse = 1u << 1u;
    inline constexpr std::uint8_t compact_directed_nontrivial = 1u << 2u;

    class BufferedDirectedSuperbubbleSink final
        : public haplobubble::spqr_topology::DirectedRawSuperbubbleSink
    {
      public:
        explicit BufferedDirectedSuperbubbleSink(std::uint64_t raw_node_count)
            : raw_node_count_(raw_node_count)
        {
            if (raw_node_count_ == 0u ||
                raw_node_count_ > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument("async directed event buffer requires u32 raw ids");
            }
        }

        void push(const haplobubble::spqr_topology::DirectedRawSuperbubbleEvent &event) override
        {
            if (event.source_global_raw_ordinal == event.target_global_raw_ordinal ||
                event.source_raw_ordinal >= raw_node_count_ ||
                event.target_raw_ordinal >= raw_node_count_ ||
                event.origin >
                    haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::whole_block ||
                event.kind > haplobubble::spqr_topology::DirectedRawSuperbubbleKind::whole_block)
            {
                throw std::runtime_error("invalid buffered directed superbubble event");
            }
            CompactBufferedDirectedSuperbubbleEvent compact{};
            compact.source_raw_ordinal = static_cast<std::uint32_t>(event.source_raw_ordinal);
            compact.target_raw_ordinal = static_cast<std::uint32_t>(event.target_raw_ordinal);
            if (event.source_reverse)
            {
                compact.flags |= compact_directed_source_reverse;
            }
            if (event.target_reverse)
            {
                compact.flags |= compact_directed_target_reverse;
            }
            if (event.nontrivial)
            {
                compact.flags |= compact_directed_nontrivial;
            }
            compact.origin = static_cast<std::uint8_t>(event.origin);
            compact.kind = static_cast<std::uint8_t>(event.kind);
            events_.push_back(compact);
        }

        std::vector<CompactBufferedDirectedSuperbubbleEvent> &&release()
        {
            return std::move(events_);
        }

      private:
        std::uint64_t raw_node_count_ = 0u;
        std::vector<CompactBufferedDirectedSuperbubbleEvent> events_;
    };

    struct CompactBufferedDirectedCandidateProbe
    {
        std::uint32_t source_raw_ordinal = 0;
        std::uint32_t target_raw_ordinal = 0;
        std::uint32_t rejection_mask = 0;
        std::uint8_t flags = 0;
        std::uint8_t kind = 0;
        std::uint16_t reserved = 0;
    };
    static_assert(sizeof(CompactBufferedDirectedCandidateProbe) == 16u,
                  "async directed probe buffer must remain compact");

    class BufferedDirectedCandidateProbeSink final
        : public haplobubble::spqr_topology::DirectedSpqrCandidateProbeSink
    {
      public:
        explicit BufferedDirectedCandidateProbeSink(std::uint64_t raw_node_count)
            : raw_node_count_(raw_node_count)
        {
            if (raw_node_count_ == 0u ||
                raw_node_count_ > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument("async directed probe buffer requires u32 raw ids");
            }
        }

        void
        push(const haplobubble::spqr_topology::DirectedSpqrCandidateProbeRecord &record) override
        {
            const std::uint64_t source_raw = record.source_split / 2u;
            const std::uint64_t target_raw = record.target_split / 2u;
            if (source_raw >= raw_node_count_ || target_raw >= raw_node_count_ ||
                record.kind > haplobubble::spqr_topology::DirectedSpqrCandidateProbeKind::p_node)
            {
                throw std::runtime_error("invalid buffered directed candidate probe");
            }
            CompactBufferedDirectedCandidateProbe compact{};
            compact.source_raw_ordinal = static_cast<std::uint32_t>(source_raw);
            compact.target_raw_ordinal = static_cast<std::uint32_t>(target_raw);
            compact.rejection_mask = record.rejection_mask;
            if ((record.source_split & 1u) != 0u)
            {
                compact.flags |= topvw::directed_probe_source_reverse;
            }
            if ((record.target_split & 1u) != 0u)
            {
                compact.flags |= topvw::directed_probe_target_reverse;
            }
            compact.kind = static_cast<std::uint8_t>(record.kind);
            probes_.push_back(compact);
        }

        std::vector<CompactBufferedDirectedCandidateProbe> &&release()
        {
            return std::move(probes_);
        }

      private:
        std::uint64_t raw_node_count_ = 0u;
        std::vector<CompactBufferedDirectedCandidateProbe> probes_;
    };

    struct AsyncDirSpqrHookProduct
    {
        AsyncDirSpqrHookProduct() = default;
        AsyncDirSpqrHookProduct(const AsyncDirSpqrHookProduct &) = delete;
        AsyncDirSpqrHookProduct &operator=(const AsyncDirSpqrHookProduct &) = delete;
        AsyncDirSpqrHookProduct(AsyncDirSpqrHookProduct &&) noexcept = default;
        AsyncDirSpqrHookProduct &operator=(AsyncDirSpqrHookProduct &&) noexcept = default;

        std::unique_ptr<splitv::SplitViewData> data;
        std::optional<splitv::ValidatedSplitViewData> validated;
        std::vector<CompactBufferedDirectedSuperbubbleEvent> events;
        std::vector<CompactBufferedDirectedCandidateProbe> probes;
        haplobubble::spqr_topology::SuperbubbleKernelCertificate certificate{};
        double build_wait_seconds = 0.0;
        double validate_seconds = 0.0;
        double hook_seconds = 0.0;
    };

    class AsyncDirSpqrHookState final : public std::enable_shared_from_this<AsyncDirSpqrHookState>
    {
      public:
        AsyncDirSpqrHookState(std::uint64_t shard_index, std::size_t component_index,
                              std::uint64_t raw_node_count, std::uint64_t raw_edge_count)
            : shard_index_(shard_index), component_index_(component_index),
              raw_node_count_(raw_node_count), raw_edge_count_(raw_edge_count)
        {
        }

        void set_build_future(std::future<splitv::SplitViewData> &&future)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!future.valid() || build_future_.valid() || started_)
            {
                throw std::logic_error("invalid async DIRSPQR hook future");
            }
            build_future_ = std::move(future);
        }

        void start_after_topology(const topov::MappedTopologyView &raw_projection)
        {
            std::future<splitv::SplitViewData> build_future;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (started_ || hook_future_.valid() || !build_future_.valid())
                {
                    throw std::logic_error("invalid async DIRSPQR hook start lifecycle");
                }
                if (!raw_projection.valid() || raw_projection.physical_binding() ||
                    raw_projection.header().shard_index != shard_index_ ||
                    raw_projection.counts().nodes != raw_node_count_ ||
                    raw_projection.header().edge_count != raw_edge_count_)
                {
                    throw std::logic_error("invalid async DIRSPQR hook raw projection");
                }
                started_ = true;
                build_future = std::move(build_future_);
            }

            auto self = shared_from_this();
            topov::MappedTopologyView projection = raw_projection;
            std::cerr << "[spqri-dirspqr] shard=" << shard_index_
                      << " component=" << component_index_
                      << " async directed hook armed after raw TOPOLOGY\n";
            std::future<AsyncDirSpqrHookProduct> hook_future = std::async(
                std::launch::async, [self, projection, future = std::move(build_future)]() mutable
                { return self->run(std::move(future), projection); });
            {
                std::lock_guard<std::mutex> lock(mutex_);
                hook_future_ = std::move(hook_future);
            }
        }

        bool started() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return started_;
        }

        AsyncDirSpqrHookProduct finish_hook()
        {
            std::future<AsyncDirSpqrHookProduct> future;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!started_ || !hook_future_.valid())
                {
                    throw std::logic_error("async DIRSPQR hook was not started");
                }
                future = std::move(hook_future_);
            }
            return future.get();
        }

      private:
        AsyncDirSpqrHookProduct run(std::future<splitv::SplitViewData> &&build_future,
                                    const topov::MappedTopologyView &raw_projection)
        {
            AsyncDirSpqrHookProduct product;
            const auto wait_begin = std::chrono::steady_clock::now();
            product.data = std::make_unique<splitv::SplitViewData>(build_future.get());
            product.build_wait_seconds = elapsed_seconds_since(wait_begin);
            splitv::SplitViewData &data = *product.data;
            if (data.graph.shard_index != shard_index_ || data.graph.shard_offset != 0u ||
                data.graph.shard_size != 0u || data.graph.raw_node_count != raw_node_count_ ||
                data.graph.raw_edge_count != raw_edge_count_ ||
                data.graph.graph_profile != splitv::GraphProfile::oriented_bidirected ||
                data.transient_compact_spqr_blocks.size() != 0u)
            {
                throw std::logic_error("async DIRSPQR hook prebuilt component binding changed");
            }
            if (raw_projection.header().node_count != data.graph.raw_node_count ||
                raw_projection.counts().nodes != data.graph.raw_node_count ||
                raw_projection.header().edge_count != data.graph.raw_edge_count ||
                data.graph.raw_node_count > std::numeric_limits<std::uint64_t>::max() / 2u ||
                data.graph.vertex_degrees.size() != data.graph.raw_node_count * 2u)
            {
                throw std::runtime_error("async DIRSPQR hook raw N / directed split 2N mismatch");
            }

            const auto validate_begin = std::chrono::steady_clock::now();
            product.validated.emplace(splitv::validate_split_view_data_once(data));
            if (&product.validated->data() != product.data.get())
            {
                throw std::logic_error("async DIRSPQR validated token owner mismatch");
            }
            product.validate_seconds = elapsed_seconds_since(validate_begin);

            haplobubble::spqr_topology::SuperbubbleWorkspace workspace;
            BufferedDirectedSuperbubbleSink sink(data.graph.raw_node_count);
            const bool capture_probe = false;
            const auto hook_begin = std::chrono::steady_clock::now();
            if (capture_probe)
            {
                BufferedDirectedCandidateProbeSink probe_sink(data.graph.raw_node_count);
                product.certificate =
                    haplobubble::spqr_topology::run_owned_split_superbubble_component(
                        *product.validated, raw_projection, 0u, workspace, sink, probe_sink);
                product.probes = probe_sink.release();
            }
            else
            {
                product.certificate =
                    haplobubble::spqr_topology::run_owned_split_superbubble_component(
                        *product.validated, raw_projection, 0u, workspace, sink);
            }
            product.hook_seconds = elapsed_seconds_since(hook_begin);
            product.events = sink.release();

            std::cerr << "[spqri-dirspqr] shard=" << shard_index_
                      << " component=" << component_index_ << " async directed hook finished"
                      << " wait=" << product.build_wait_seconds
                      << " validate=" << product.validate_seconds
                      << " hook=" << product.hook_seconds << " events=" << product.events.size()
                      << " probes=" << product.probes.size() << '\n';
            return product;
        }

        std::uint64_t shard_index_ = 0u;
        std::size_t component_index_ = 0u;
        std::uint64_t raw_node_count_ = 0u;
        std::uint64_t raw_edge_count_ = 0u;
        mutable std::mutex mutex_;
        std::future<splitv::SplitViewData> build_future_;
        std::future<AsyncDirSpqrHookProduct> hook_future_;
        bool started_ = false;
    };

    void maybe_add_dir_spqr_section_for_last_shard(
        spqr_partition_index::Writer &writer, const gfa_wide::Graph &graph,
        const gfa_wide::Partition &partition, std::size_t component_index, std::uint32_t threads,
        std::string_view profile, const topov::MappedTopologyView *raw_projection,
        const DirSpqrSuperbubbleHook *dir_sb_hook, bool publish_section,
        std::future<splitv::SplitViewData> *prebuilt_data = nullptr,
        AsyncDirSpqrHookState *async_hook_state = nullptr,
        bfcore::spqr_live::Writer *progress = nullptr)
    {
        if (!graph_profile_is_raw(profile))
            return;
        if (progress)
            progress->set_phase_deferred("build_spqr_trees");
        if ((dir_sb_hook != nullptr && raw_projection == nullptr) ||
            (dir_sb_hook == nullptr && async_hook_state != nullptr))
        {
            throw std::invalid_argument(
                "DIRSPQR raw projection and hook must be supplied together");
        }
        if (dir_sb_hook != nullptr)
        {
            require_complete_dir_superbubble_hook(*dir_sb_hook);
        }
        // Query only, and the directed results are already stored, so skip the second build
        if (!publish_section && dir_sb_hook == nullptr && prebuilt_data == nullptr &&
            async_hook_state == nullptr)
        {
            return;
        }
        if (component_index >= partition.components.size())
        {
            throw std::out_of_range("DIRSPQR component index");
        }
        const auto &component = partition.components[component_index];
        if (!component_supports_dirspqr(component))
        {
            if (dir_sb_hook != nullptr)
            {
                throw std::overflow_error("DIRSPQR superbubble hook requires u32 split ids");
            }
            std::cerr << "[spqri] DIRSPQR omitted for shard "
                      << (writer.shards().empty() ? 0u : writer.shards().size() - 1u)
                      << ": directed split graph exceeds u32 structural ids\n";
            return;
        }
        const auto &shards = writer.shards();
        if (shards.empty())
        {
            throw std::runtime_error("DIRSPQR shard binding is missing");
        }
        const std::uint64_t shard_index = shards.size() - 1u;
        const auto &shard = shards.back();
        bool transient_dir_streamed = false;
        splitv::SplitViewData data;
        const splitv::SplitViewData *data_ref = &data;
        std::optional<AsyncDirSpqrHookProduct> async_hook_product;
        bool directed_hook_completed = false;
        if (async_hook_state != nullptr)
        {
            if (prebuilt_data != nullptr || dir_sb_hook == nullptr || raw_projection == nullptr)
            {
                throw std::invalid_argument(
                    "async DIRSPQR hook requires exclusive topview hook ownership");
            }
            const auto wait_begin = std::chrono::steady_clock::now();
            async_hook_product.emplace(async_hook_state->finish_hook());
            if (async_hook_product->data == nullptr || !async_hook_product->validated.has_value())
            {
                throw std::logic_error("async DIRSPQR hook returned incomplete product");
            }
            data_ref = async_hook_product->data.get();
            const auto &async_data = *data_ref;
            std::cerr << "[spqri-dirspqr] shard=" << shard_index << " component=" << component_index
                      << " async directed hook joined in " << elapsed_seconds_since(wait_begin)
                      << " s"
                      << " build_wait=" << async_hook_product->build_wait_seconds
                      << " validate=" << async_hook_product->validate_seconds
                      << " hook=" << async_hook_product->hook_seconds
                      << " events=" << async_hook_product->events.size()
                      << " probes=" << async_hook_product->probes.size() << '\n';
            if (async_data.graph.shard_index != shard_index ||
                async_data.graph.shard_offset != 0u || async_data.graph.shard_size != 0u)
            {
                throw std::logic_error("async DIRSPQR component was already bound");
            }
            if (async_data.graph.raw_node_count != component.node_count ||
                async_data.graph.raw_edge_count != component.edge_count ||
                async_data.graph.graph_profile != splitv::GraphProfile::oriented_bidirected ||
                async_data.transient_compact_spqr_blocks.size() != 0u)
            {
                throw std::logic_error("async DIRSPQR component binding changed");
            }
        }
        else if (prebuilt_data != nullptr && prebuilt_data->valid())
        {
            const auto wait_begin = std::chrono::steady_clock::now();
            data = prebuilt_data->get();
            data_ref = &data;
            std::cerr << "[spqri-dirspqr] shard=" << shard_index << " component=" << component_index
                      << " async prebuild joined in " << elapsed_seconds_since(wait_begin)
                      << " s\n";
            if (data.graph.shard_index != shard_index || data.graph.shard_offset != 0u ||
                data.graph.shard_size != 0u)
            {
                throw std::logic_error("prebuilt DIRSPQR component was already bound");
            }
            data.graph.shard_index = shard_index;
            data.graph.shard_offset = shard.offset;
            data.graph.shard_size = shard.size;
            if (data.graph.raw_node_count != component.node_count ||
                data.graph.raw_edge_count != component.edge_count ||
                data.graph.graph_profile != splitv::GraphProfile::oriented_bidirected ||
                data.transient_compact_spqr_blocks.size() != 0u)
            {
                throw std::logic_error("prebuilt DIRSPQR component binding changed");
            }
        }
        else if (publish_section && dir_sb_hook == nullptr && threads == 1u &&
                 !env_flag_enabled("BF_DISABLE_STREAMED_DIRSPQR"))
        {
            // No callback set, so build and write the section in one pass. Same output as below
            const auto stream_begin = std::chrono::steady_clock::now();
            writer.add_section(splitv::dir_spqr_section_type,
                               [&](std::ostream &out)
                               {
                                   data = build_dir_spqr_component(
                                       graph, partition, component_index, threads, shard_index,
                                       shard.offset, shard.size, false, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, &out);
                               });
            std::cerr << "[spqri-dirspqr] shard=" << shard_index
                      << " streamed split tree view built and written in "
                      << elapsed_seconds_since(stream_begin) << " s\n";
            return;
        }
        else
        {
            const auto endpoint_projection =
                raw_projection
                    ? haplobubble::spqr_topology::SuperbubbleRawProjection(*raw_projection)
                    : haplobubble::spqr_topology::SuperbubbleRawProjection{};
            data = build_dir_spqr_component(
                graph, partition, component_index, threads, shard_index, shard.offset, shard.size,
                !publish_section && dir_sb_hook != nullptr, nullptr, nullptr, nullptr,
                raw_projection ? &endpoint_projection : nullptr, dir_sb_hook,
                &transient_dir_streamed);
            data_ref = &data;
        }
        const splitv::SplitViewData &output_data = *data_ref;
        std::cerr << "[spqri] DIRSPQR shard=" << shard_index
                  << " raw_nodes=" << output_data.graph.raw_node_count
                  << " raw_edges=" << output_data.graph.raw_edge_count
                  << " split_vertices=" << output_data.graph.vertex_degrees.size()
                  << " arcs=" << output_data.graph.arcs.size()
                  << " blocks=" << output_data.graph.blocks.size() << '\n';
        if (transient_dir_streamed)
        {
            if (publish_section || dir_sb_hook == nullptr || !output_data.spqr_blocks.empty() ||
                !output_data.transient_compact_spqr_blocks.empty())
            {
                throw std::logic_error("invalid completed DIRSPQR transient stream");
            }
            return;
        }
        // check once, and the solver and the writer share the result
        std::optional<splitv::ValidatedSplitViewData> validated_storage;
        const splitv::ValidatedSplitViewData *validated_ptr = nullptr;
        if (async_hook_product.has_value())
        {
            validated_ptr = &*async_hook_product->validated;
            std::cerr << "[spqri-dirspqr] reused async validated split view\n";
        }
        else
        {
            const auto dir_validate_begin = std::chrono::steady_clock::now();
            validated_storage.emplace(splitv::validate_split_view_data_once(output_data));
            validated_ptr = &*validated_storage;
            std::cerr << "[spqri-dirspqr] validate split view in "
                      << elapsed_seconds_since(dir_validate_begin) << " s\n";
        }
        if (dir_sb_hook != nullptr)
        {
            if (raw_projection->header().node_count != output_data.graph.raw_node_count ||
                raw_projection->counts().nodes != output_data.graph.raw_node_count ||
                raw_projection->header().edge_count != output_data.graph.raw_edge_count ||
                output_data.graph.raw_node_count > std::numeric_limits<std::uint64_t>::max() / 2u ||
                output_data.graph.vertex_degrees.size() != output_data.graph.raw_node_count * 2u)
            {
                throw std::runtime_error("DIRSPQR raw N / directed split 2N projection mismatch");
            }
        }
        if (async_hook_product.has_value())
        {
            const auto replay_begin = std::chrono::steady_clock::now();
            for (const auto &compact : async_hook_product->events)
            {
                if (compact.source_raw_ordinal >= output_data.graph.raw_node_count ||
                    compact.target_raw_ordinal >= output_data.graph.raw_node_count ||
                    (compact.flags &
                     ~(compact_directed_source_reverse | compact_directed_target_reverse |
                       compact_directed_nontrivial)) != 0u ||
                    compact.reserved != 0u)
                {
                    throw std::runtime_error("invalid compact async directed superbubble event");
                }
                haplobubble::spqr_topology::DirectedRawSuperbubbleEvent event{};
                event.source_raw_ordinal = compact.source_raw_ordinal;
                event.target_raw_ordinal = compact.target_raw_ordinal;
                event.source_global_raw_ordinal =
                    raw_projection->global_node(compact.source_raw_ordinal);
                event.target_global_raw_ordinal =
                    raw_projection->global_node(compact.target_raw_ordinal);
                event.source_reverse = (compact.flags & compact_directed_source_reverse) != 0u;
                event.target_reverse = (compact.flags & compact_directed_target_reverse) != 0u;
                event.nontrivial = (compact.flags & compact_directed_nontrivial) != 0u;
                event.origin =
                    static_cast<haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin>(
                        compact.origin);
                event.kind = static_cast<haplobubble::spqr_topology::DirectedRawSuperbubbleKind>(
                    compact.kind);
                dir_sb_hook->directed_sink->push(event);
            }
            if (!async_hook_product->probes.empty())
            {
                topvw::ShardFactBuffer *fact_buffer =
                    dynamic_cast<topvw::ShardFactBuffer *>(dir_sb_hook->directed_sink);
                if (fact_buffer == nullptr)
                {
                    throw std::logic_error("directed candidate probes require TOPVIEW fact buffer");
                }
                for (const auto &compact_probe : async_hook_product->probes)
                {
                    const std::uint64_t source_global =
                        raw_projection->global_node(compact_probe.source_raw_ordinal);
                    const std::uint64_t target_global =
                        raw_projection->global_node(compact_probe.target_raw_ordinal);
                    if (source_global > std::numeric_limits<std::uint32_t>::max() ||
                        target_global > std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::overflow_error(
                            "directed candidate probe global raw id exceeds u32");
                    }
                    topvw::DirectedCandidateProbeFact fact{};
                    fact.source_raw_ordinal = static_cast<std::uint32_t>(source_global);
                    fact.target_raw_ordinal = static_cast<std::uint32_t>(target_global);
                    fact.rejection_mask = compact_probe.rejection_mask;
                    fact.flags = compact_probe.flags;
                    fact.kind = compact_probe.kind;
                    fact_buffer->push_probe(fact);
                }
                std::vector<CompactBufferedDirectedCandidateProbe>().swap(
                    async_hook_product->probes);
            }
            dir_sb_hook->certificate_sink->push(shard_index, async_hook_product->certificate);
            directed_hook_completed = true;
            std::cerr << "[spqri-dirspqr] replayed async directed hook in "
                      << elapsed_seconds_since(replay_begin) << " s"
                      << " events=" << async_hook_product->events.size() << '\n';
            std::vector<CompactBufferedDirectedSuperbubbleEvent>().swap(async_hook_product->events);
        }

        // Both only read the checked data, so run them at the same time,
        // and if either fails, nothing is published
        if (dir_sb_hook != nullptr && publish_section && !directed_hook_completed)
        {
            const auto overlap_begin = std::chrono::steady_clock::now();
            const splitv::ValidatedSplitViewData &validated = *validated_ptr;
            auto hook_future =
                std::async(std::launch::async,
                           [&]() -> double
                           {
                               const auto begin = std::chrono::steady_clock::now();
                               run_dir_spqr_superbubble_hook(shard_index, validated,
                                                             *raw_projection, *dir_sb_hook);
                               return elapsed_seconds_since(begin);
                           });

            std::exception_ptr write_failure;
            double write_seconds = 0.0;
            try
            {
                const auto begin = std::chrono::steady_clock::now();
                writer.add_section(splitv::dir_spqr_section_type,
                                   [&](std::ostream &out)
                                   {
                                       if (async_hook_product.has_value())
                                       {
                                           splitv::write_split_tree_view_validated_bound(
                                               out, *validated_ptr, shard.offset, shard.size);
                                       }
                                       else
                                       {
                                           splitv::write_split_tree_view_validated(out, validated);
                                       }
                                   });
                write_seconds = elapsed_seconds_since(begin);
            }
            catch (...)
            {
                write_failure = std::current_exception();
            }

            std::exception_ptr hook_failure;
            double hook_seconds = 0.0;
            try
            {
                hook_seconds = hook_future.get();
            }
            catch (...)
            {
                hook_failure = std::current_exception();
            }

            std::cerr << "[spqri-dirspqr] directed superbubble hook in " << hook_seconds
                      << " s (overlapped)\n"
                      << "[spqri-dirspqr] write split tree view in " << write_seconds
                      << " s (overlapped)\n"
                      << "[spqri-dirspqr] hook/write overlap completed in "
                      << elapsed_seconds_since(overlap_begin) << " s\n";
            if (write_failure)
                std::rethrow_exception(write_failure);
            if (hook_failure)
                std::rethrow_exception(hook_failure);
        }
        else
        {
            if (dir_sb_hook != nullptr && !directed_hook_completed)
            {
                const splitv::ValidatedSplitViewData &validated = *validated_ptr;
                const auto dir_hook_begin = std::chrono::steady_clock::now();
                run_dir_spqr_superbubble_hook(shard_index, validated, *raw_projection,
                                              *dir_sb_hook);
                std::cerr << "[spqri-dirspqr] directed superbubble hook in "
                          << elapsed_seconds_since(dir_hook_begin) << " s\n";
            }
            if (publish_section)
            {
                if (progress)
                    progress->set_phase_deferred("write_spqri_payload");
                const auto dir_write_begin = std::chrono::steady_clock::now();
                writer.add_section(splitv::dir_spqr_section_type,
                                   [&](std::ostream &out)
                                   {
                                       if (async_hook_product.has_value())
                                       {
                                           splitv::write_split_tree_view_validated_bound(
                                               out, *validated_ptr, shard.offset, shard.size);
                                       }
                                       else
                                       {
                                           const splitv::ValidatedSplitViewData &validated =
                                               *validated_ptr;
                                           splitv::write_split_tree_view_validated(out, validated);
                                       }
                                   });
                std::cerr << "[spqri-dirspqr] write split tree view in "
                          << elapsed_seconds_since(dir_write_begin) << " s\n";
            }
        }
    }

    enum class MetadataEmission
    {
        InlineGraph,
        AlreadyWritten,
    };

    enum class PublicationMode
    {
        FullIndex,
        TransientTopView,
    };

    void validate_dir_superbubble_configuration(std::string_view profile, bool build_dir_spqr,
                                                const DirSpqrSuperbubbleHook *dir_sb_hook)
    {
        if (dir_sb_hook == nullptr)
            return;
        if (!build_dir_spqr || !graph_profile_is_raw(profile))
        {
            throw std::invalid_argument("DIRSPQR superbubble hook requires raw DIRSPQR output");
        }
        require_complete_dir_superbubble_hook(*dir_sb_hook);
        const char *const spool = std::getenv("BUBBLEFINDER_TOPOLOGY_SPOOL_DIR");
        if (spool != nullptr && spool[0] != '\0')
        {
            throw std::invalid_argument(
                "live TOPVIEW is incompatible with BUBBLEFINDER_TOPOLOGY_SPOOL_DIR");
        }
    }

    bool topview_uses_dirspqr_superbubble_hook() noexcept
    {

        return std::getenv("BF_TOPVIEW_FORCE_DIRSPQR_DIRECTED_HOOK") != nullptr ||
               std::getenv("BF_TOPVIEW_DISABLE_FOUR_PORT_DIRECTED") != nullptr;
    }

    void validate_top_view_configuration(std::string_view profile, bool build_dir_spqr,
                                         const DirSpqrSuperbubbleHook *dir_sb_hook,
                                         bool build_top_view)
    {
        validate_dir_superbubble_configuration(profile, build_dir_spqr, dir_sb_hook);
        if (!build_top_view)
            return;
        if (!graph_profile_is_raw(profile) || !build_dir_spqr)
        {
            throw std::invalid_argument("TOPVIEW requires raw profile DIRSPQR output");
        }
        if (dir_sb_hook != nullptr)
        {
            throw std::invalid_argument("TOPVIEW owns its per-shard DIRSPQR hook");
        }
        const char *const spool = std::getenv("BUBBLEFINDER_TOPOLOGY_SPOOL_DIR");
        if (spool != nullptr && spool[0] != '\0')
        {
            throw std::invalid_argument(
                "TOPVIEW is incompatible with BUBBLEFINDER_TOPOLOGY_SPOOL_DIR");
        }
    }

    class TopViewShardState final : public DirSpqrSuperbubbleCertificateSink
    {
      public:
        TopViewShardState(const topvw::ValidatedCanonicalNameNamespaceView &names,
                          std::uint64_t shard_index, std::uint64_t shard_node_count,
                          std::uint32_t workers)
            : names_(names), shard_index_(shard_index), shard_node_count_(shard_node_count),
              intra_workers_(std::max<std::uint32_t>(1u, workers / 2u)),
              worker_buffers_(names, workers, 1u + 2u * intra_workers_)
        {
            if (shard_index_ > (std::numeric_limits<std::uint64_t>::max() >> 32u) ||
                shard_node_count_ == 0u || workers == 0u)
            {
                throw std::invalid_argument("invalid TOPVIEW shard state");
            }
            raw_workspaces_.reserve(workers);
            for (std::uint32_t worker = 0u; worker != workers; ++worker)
            {
                raw_workspaces_.emplace_back();
            }
            prepared_observer_ = [this](const topov::MappedTopologyView &topology)
            { observe_prepared(topology); };
            block_observer_ = [this](std::uint32_t worker_index, std::uint32_t block,
                                     const spqrv::BorrowedSpqrTree *tree,
                                     const topov::MappedTopologyView &topology)
            { observe_block(worker_index, block, tree, topology); };
            expect_dir_hook_ = topview_uses_dirspqr_superbubble_hook();
            if (expect_dir_hook_)
            {
                dir_hook_.workspace = &dir_workspace_;
                dir_hook_.directed_sink = &worker_buffers_.at(0u);
                dir_hook_.certificate_sink = this;
            }
        }

        const LiveTopologyPreparedObserver *prepared_observer() const noexcept
        {
            return &prepared_observer_;
        }

        const LiveSpqrBlockObserver *block_observer() const noexcept { return &block_observer_; }

        const DirSpqrSuperbubbleHook *dir_hook() const noexcept
        {
            return expect_dir_hook_ ? &dir_hook_ : nullptr;
        }

        // this block's minimality step runs after all other blocks are solved
        // call before the prepared callback, and only one block is allowed
        void defer_minimum_of_block(std::uint32_t block)
        {
            if (prepared_callbacks_ != 0u || finalized_ || deferred_minimum_block_ != UINT32_MAX ||
                block == UINT32_MAX)
                throw std::logic_error("invalid TOPVIEW deferred minimum binding");
            deferred_minimum_block_ = block;
        }

        bool deferred_minimum_pending() const noexcept { return deferred_minimum_.pending; }

        // After the last block, free the big workspaces. Nothing reads them later
        void
        retire_raw_workspaces_before_deferred_minimum(const topov::MappedTopologyView &topology)
        {
            if (!deferred_minimum_.pending || prepared_callbacks_ != 1u ||
                block_callbacks_.load(std::memory_order_relaxed) != expected_blocks_)
                throw std::logic_error("TOPVIEW workspaces retired before the last block callback");
            callback_facade_.require_same(topology);
            raw_workspaces_.clear();
        }

        void run_deferred_minimum(const spqrv::BorrowedSpqrTree &tree,
                                  const topov::MappedTopologyView &topology)
        {
            auto &deferred = deferred_minimum_;
            if (!deferred.pending || !tree.valid() || tree.block() != deferred.block ||
                tree.tree_node_count() != deferred.tree_nodes ||
                block_callbacks_.load(std::memory_order_relaxed) != expected_blocks_ ||
                callback_facade_released_)
                throw std::logic_error("TOPVIEW deferred minimum binding changed");
            const auto &record = topology.blocks().at(deferred.block);
            haplobubble::spqr_topology::SideTableView sides{};
            if (deferred.signed_minimum)
            {
                if (deferred.side_table.size() != deferred.tree_nodes)
                    throw std::logic_error("signed minimum: deferred side table lost");
                sides = {deferred.side_table.data(), deferred.side_table.size(), nullptr,
                         &deferred_real_side_unavailable};
            }
            bf_private_minimality::consume_completed_block(
                tree, topology, record, names_.graph_nodes(), deferred.global_block,
                deferred.two_sep, deferred.compact, deferred.signed_minimum ? &sides : nullptr);
            deferred = DeferredMinimum{};
        }

        void set_async_dir_spqr_hook(const std::shared_ptr<AsyncDirSpqrHookState> &state)
        {
            if (prepared_callbacks_ != 0u || finalized_ || !state)
            {
                throw std::logic_error("invalid TOPVIEW async DIRSPQR hook binding");
            }
            async_dir_hook_ = state;
        }

        void release_callback_facade_after_join(bool finalize_async = true)
        {
            if (callback_facade_released_ || !callback_facade_.active() ||
                block_callbacks_.load(std::memory_order_relaxed) != expected_blocks_ ||
                block_certificates_.load(std::memory_order_relaxed) != expected_blocks_)
            {
                throw std::logic_error("TOPVIEW callback facade released before a complete join");
            }
            callback_facade_.release_after_join();
            callback_facade_released_ = true;
            const auto join_begin = std::chrono::steady_clock::now();
            if (worker_buffers_.prepare_directed_join())
            {
                std::cerr << "[spqri-topview] shard=" << shard_index_
                          << " online directed join prepared in "
                          << elapsed_seconds_since(join_begin) << " s\n";
            }
            // all callbacks are done. Free the workspaces before the final sort buffers
            if (!finalize_async)
                raw_workspaces_.clear();
            if (finalize_async)
                start_finalize_async_if_ready();
        }

        void push(std::uint64_t shard_index,
                  const haplobubble::spqr_topology::SuperbubbleKernelCertificate &) override
        {
            if (!expect_dir_hook_ || shard_index != shard_index_ || dir_certificate_pushes_ != 0u)
            {
                throw std::logic_error("TOPVIEW DIRSPQR certificate identity/count changed");
            }
            ++dir_certificate_pushes_;
            start_finalize_async_if_ready();
        }

        spqr_partition_index::top_view::TopViewData finalize()
        {
            if (async_finalize_started_)
            {
                if (finalized_ || !async_finalize_future_.valid())
                {
                    throw std::logic_error("TOPVIEW async finalize lifecycle changed");
                }
                finalized_ = true;
                const auto wait_begin = std::chrono::steady_clock::now();
                auto result = async_finalize_future_.get();
                std::cerr << "[spqri-topview] shard=" << shard_index_
                          << " async finalize_shard joined in " << elapsed_seconds_since(wait_begin)
                          << " s"
                          << " pairs=" << result.pair_factors.size()
                          << " cliques=" << result.cliques.size()
                          << " relations=" << result.oriented_relations.size() << '\n';
                return result;
            }
            if (finalized_ || !ready_to_finalize())
            {
                throw std::logic_error("TOPVIEW shard callback/certificate lifecycle changed");
            }
            finalized_ = true;
            topvw::ShardBinding binding = make_binding();
            const auto begin = std::chrono::steady_clock::now();
            auto result =
                topvw::finalize_shard(names_, binding, std::move(worker_buffers_).release());
            std::cerr << "[spqri-topview] shard=" << shard_index_ << " finalize_shard in "
                      << elapsed_seconds_since(begin) << " s"
                      << " pairs=" << result.pair_factors.size()
                      << " cliques=" << result.cliques.size()
                      << " relations=" << result.oriented_relations.size() << '\n';
            return result;
        }

      private:
        topvw::ShardBinding make_binding() const
        {
            topvw::ShardBinding binding;
            binding.shard_index = shard_index_;
            binding.shard_node_count = shard_node_count_;
            return binding;
        }

        bool ready_to_finalize() const noexcept
        {
            return prepared_callbacks_ == 1u && callback_facade_released_ &&
                   !callback_facade_.active() && expected_blocks_ != 0u &&
                   block_callbacks_.load(std::memory_order_relaxed) == expected_blocks_ &&
                   block_certificates_.load(std::memory_order_relaxed) == expected_blocks_ &&
                   (!expect_dir_hook_ || dir_certificate_pushes_ == 1u);
        }

        void start_finalize_async_if_ready()
        {
            if (async_finalize_started_ || finalized_ || !ready_to_finalize())
            {
                return;
            }
            async_finalize_started_ = true;
            topvw::ShardBinding binding = make_binding();
            auto names = names_;
            auto buffers = std::move(worker_buffers_).release();
            const std::uint64_t shard_index = shard_index_;
            async_finalize_future_ = std::async(
                std::launch::async,
                [names, binding, shard_index, buffers = std::move(buffers)]() mutable
                {
                    const auto begin = std::chrono::steady_clock::now();
                    auto result = topvw::finalize_shard(names, binding, std::move(buffers));
                    std::cerr << "[spqri-topview] shard=" << shard_index
                              << " async finalize_shard in " << elapsed_seconds_since(begin) << " s"
                              << " pairs=" << result.pair_factors.size()
                              << " cliques=" << result.cliques.size()
                              << " relations=" << result.oriented_relations.size() << '\n';
                    return result;
                });
            std::cerr << "[spqri-topview] shard=" << shard_index_
                      << " async finalize_shard started\n";
        }

        void observe_prepared(const topov::MappedTopologyView &topology)
        {
            if (prepared_callbacks_ != 0u || !topology.valid() || topology.physical_binding() ||
                topology.header().shard_index != shard_index_ ||
                topology.logical_global_node_count() != names_.graph_nodes() ||
                topology.components().size != 1u || topology.counts().nodes != shard_node_count_ ||
                topology.blocks().empty())
            {
                throw std::logic_error("invalid TOPVIEW prepared callback");
            }
            callback_facade_.capture_once(topology, shard_index_, names_.graph_nodes());
            ++prepared_callbacks_;
            expected_blocks_ = topology.blocks().size;
            if (auto async = async_dir_hook_.lock())
            {
                async->start_after_topology(topology);
            }
            const auto certificate = haplobubble::spqr_topology::emit_owned_cut_snarl_component(
                topology, topology.components().at(0u), shard_index_, raw_workspaces_.at(0u),
                worker_buffers_.at(0u));
            if (topology.counts().edges >= (1u << 20u))
                bfcore::profile_query_memory("topview_cut_snarl_completed", topology.counts().nodes,
                                             topology.counts().edges);
            if (certificate.global_component != shard_index_)
            {
                throw std::logic_error("TOPVIEW CUT certificate component changed");
            }
        }

        void observe_block(std::uint32_t worker_index, std::uint32_t block,
                           const spqrv::BorrowedSpqrTree *tree,
                           const topov::MappedTopologyView &topology)
        {
            callback_facade_.require_same(topology);
            if (worker_index >= raw_workspaces_.size() || block >= topology.blocks().size ||
                topology.blocks().at(block).block != block ||
                topology.blocks().size != expected_blocks_)
            {
                throw std::logic_error("invalid TOPVIEW block callback");
            }
            topvw::ShardFactBuffer &sink = worker_buffers_.at(worker_index);
            const std::uint64_t global_block =
                (shard_index_ << 32u) | static_cast<std::uint64_t>(block);
            const auto &profiled_record = topology.blocks().at(block);
            const bool profile_memory =
                tree != nullptr &&
                profiled_record.input_edge_end - profiled_record.input_edge_begin >= (1u << 20u);
            const auto mark = [&](const char *stage)
            {
                if (profile_memory)
                    bfcore::profile_query_memory(stage, tree->tree_node_count(),
                                                 profiled_record.input_edge_end -
                                                     profiled_record.input_edge_begin);
            };
            mark("topview_block_begin");
            // Keep P nodes and small S nodes compressed during the query (compressed trees only)
            std::optional<topvw::QueryKnownPPairs> known_p;
            if (tree != nullptr && tree->compact_backed())
            {
                const bool concurrent =
                    raw_workspaces_.size() > 1u && tree->tree_node_count() >= 100000u;
                known_p.emplace(topvw::prepare_known_p_pairs(
                    *tree, topology, topology.blocks().at(block), names_, global_block,
                    names_.graph_nodes(), concurrent ? intra_workers_ : 1u, concurrent,
                    !bubblefinder::stats::query_expanded_pairs &&
                        !bubblefinder::stats::query_count_unique_pairs));
                for (std::uint32_t lane = 0u; lane < 1u + 2u * intra_workers_; ++lane)
                    worker_buffers_.at_lane(worker_index, lane).bind_known_p(&*known_p);
                mark("topview_known_p_prepared");
            }
            struct KnownPScope
            {
                topvw::ShardWorkerBuffers &buffers;
                std::uint32_t worker, lanes;
                bool bound;
                ~KnownPScope()
                {
                    if (bound)
                        for (std::uint32_t lane = 0u; lane < lanes; ++lane)
                            buffers.at_lane(worker, lane).bind_known_p(nullptr);
                }
            } known_p_scope{worker_buffers_, worker_index, 1u + 2u * intra_workers_,
                            known_p.has_value()};
            const bool parallel_raw = tree != nullptr;
            const auto certificate = [&]()
            {
                if (!parallel_raw)
                {
                    return haplobubble::spqr_topology::run_owned_combined_raw_block(
                        tree, topology, topology.blocks().at(block), names_.graph_nodes(),
                        global_block, raw_workspaces_.at(worker_index), sink, sink, &sink);
                }
                topvw::ShardFactBuffer &snarl_sink = worker_buffers_.at_lane(worker_index, 1u);
                topvw::ShardFactBuffer &ultrabubble_sink =
                    worker_buffers_.at_lane(worker_index, 2u);
                // only the big block (over half the edges) splits its work across threads
                const bool use_intra =
                    (intra_workers_ > 1u || raw_workspaces_.size() == 1u) &&
                    tree->tree_node_count() >= 100000u &&
                    tree->input_edge_count() > topology.block_input_edge_ids().size / 2u &&
                    std::getenv("BF_DISABLE_GFA_INTRA_SPQR") == nullptr;
                haplobubble::spqr_topology::IntraRawOutputs outputs;
                if (use_intra)
                {
                    for (std::uint32_t lane = 0u; lane < intra_workers_; ++lane)
                    {
                        outputs.snarls.push_back(&worker_buffers_.at_lane(worker_index, 1u + lane));
                        auto &ub =
                            worker_buffers_.at_lane(worker_index, 1u + intra_workers_ + lane);
                        outputs.ultrabubbles.push_back(&ub);
                        outputs.signed_ultrabubbles.push_back(&ub);
                    }
                }
                return haplobubble::spqr_topology::run_owned_parallel_raw_block(
                    tree, topology, topology.blocks().at(block), names_.graph_nodes(), global_block,
                    raw_workspaces_.at(worker_index), sink, snarl_sink, ultrabubble_sink,
                    &ultrabubble_sink, use_intra ? &outputs : nullptr,
                    // There are millions of small blocks, so do their extra work on this thread without starting new ones
                    raw_workspaces_.size() > 1u && tree->tree_node_count() >= 100000u,
                    command_macro_snarl.load(std::memory_order_relaxed));
            }();
            mark("topview_raw_block_completed");
            if (tree && bf_private_minimality::query_enabled())
            {
                // For the signed minimality step, use the side table kept for this block. It is freed right after
                auto &workspace = raw_workspaces_.at(worker_index);
                const bool signed_minimum = haplobubble::signed_endpoints::narrow_minimum_sides();
                const auto side_table =
                    signed_minimum ? workspace.minimum_side_table(block, tree->tree_node_count())
                                   : haplobubble::spqr_topology::SideTableView{};
                if (block == deferred_minimum_block_)
                {
                    // When delayed, copy the side table (1 byte per tree node),
                    // because later blocks reuse the workspace
                    if (deferred_minimum_.pending || worker_index != 0u ||
                        (signed_minimum && !side_table.valid()))
                        throw std::logic_error("TOPVIEW deferred minimum capture");
                    auto &deferred = deferred_minimum_;
                    deferred.pending = true;
                    deferred.block = block;
                    deferred.global_block = global_block;
                    deferred.tree_nodes = tree->tree_node_count();
                    deferred.two_sep = certificate.two_sep;
                    deferred.compact = tree->compact_backed();
                    deferred.signed_minimum = signed_minimum;
                    if (signed_minimum)
                    {
                        if (side_table.tree_nodes != deferred.tree_nodes)
                            throw std::logic_error("signed minimum: deferred side table size");
                        deferred.side_table.assign(side_table.bytes,
                                                   side_table.bytes + side_table.tree_nodes);
                    }
                    mark("topview_minimum_deferred");
                }
                else
                {
                    bf_private_minimality::consume_completed_block(
                        *tree, topology, topology.blocks().at(block), names_.graph_nodes(),
                        global_block, certificate.two_sep, tree->compact_backed(),
                        signed_minimum ? &side_table : nullptr);
                    mark("topview_minimum_completed");
                }
                if (signed_minimum)
                    workspace.release_minimum_side_table();
            }
            if (known_p)
                sink.finish_known_p(*known_p);
            mark("topview_block_finished");
            if (certificate.global_block != global_block ||
                (certificate.tree_backed != 0u) != (tree != nullptr))
            {
                throw std::logic_error("TOPVIEW raw block certificate binding changed");
            }
            block_certificates_.fetch_add(1u, std::memory_order_relaxed);
            block_callbacks_.fetch_add(1u, std::memory_order_relaxed);
        }

        topvw::ValidatedCanonicalNameNamespaceView names_;
        std::uint64_t shard_index_ = 0u;
        std::uint64_t shard_node_count_ = 0u;
        std::uint32_t intra_workers_ = 1u;
        topvw::ShardWorkerBuffers worker_buffers_;
        std::vector<haplobubble::spqr_topology::OwnedRawTopologyWorkspace> raw_workspaces_;
        haplobubble::spqr_topology::SuperbubbleWorkspace dir_workspace_;
        DirSpqrSuperbubbleHook dir_hook_{};
        std::weak_ptr<AsyncDirSpqrHookState> async_dir_hook_;
        LiveTopologyPreparedObserver prepared_observer_;
        LiveSpqrBlockObserver block_observer_;
        topov::LiveTopologyFacadeIdentity callback_facade_;
        std::uint64_t prepared_callbacks_ = 0u;
        std::uint64_t expected_blocks_ = 0u;
        std::atomic<std::uint64_t> block_callbacks_{0u};
        std::atomic<std::uint64_t> block_certificates_{0u};
        std::uint64_t dir_certificate_pushes_ = 0u;
        bool expect_dir_hook_ = false;
        bool callback_facade_released_ = false;
        bool async_finalize_started_ = false;
        std::future<spqr_partition_index::top_view::TopViewData> async_finalize_future_;
        bool finalized_ = false;
        struct DeferredMinimum
        {
            bool pending = false;
            bool compact = false;
            bool signed_minimum = false;
            std::uint32_t block = UINT32_MAX;
            std::uint64_t global_block = 0u;
            std::uint64_t tree_nodes = 0u;
            haplobubble::TwoSepBlockCertificate two_sep{};
            std::vector<std::uint8_t> side_table;
        };
        std::uint32_t deferred_minimum_block_ = UINT32_MAX;
        DeferredMinimum deferred_minimum_;
        // the delayed run reads real edge sides from the topology, never from here
        static std::uint8_t deferred_real_side_unavailable(const void *, std::uint64_t,
                                                           std::uint32_t)
        {
            throw std::logic_error("signed minimum: deferred side table has no real-edge reader");
        }
    };

    // Free the columns that only the block solvers read. The block minimum step still needs the rest
    static std::uint64_t release_wide32_traversal_columns(topov::TopologyViewData &data,
                                                          topov::MappedTopologyView &view)
    {
        using topov::TopologyViewArray;
        std::uint64_t bytes = 0u;
        const auto drop = [&](TopologyViewArray array, auto &column)
        {
            using Column = std::remove_reference_t<decltype(column)>;
            view.forget_owned_column(array);
            bytes +=
                static_cast<std::uint64_t>(column.capacity()) * sizeof(typename Column::value_type);
            Column().swap(column);
        };
        drop(TopologyViewArray::csr_arcs, data.csr_arcs);
        drop(TopologyViewArray::csr_offsets, data.csr_offsets);
        drop(TopologyViewArray::edge_records, data.edges);
        drop(TopologyViewArray::block_input_edge_ids, data.block_input_edge_ids);
        drop(TopologyViewArray::block_node_degree_codes, data.block_node_degree_codes);
        return bytes;
    }

    static spqr_partition_index::top_view::TopViewData
    compute_wide_top_view_component_impl(PreparedWideQueryComponent &component,
                                         const topvw::ValidatedCanonicalNameNamespaceView &names,
                                         std::uint64_t shard_index, std::uint32_t workers,
                                         std::unique_ptr<PreparedWideQueryComponent> *owner)
    {
        if (component.edge64)
        {
            namespace aq = haplobubble::spqr_topology::query64;
            const auto &wide = *component.edge64;
            if (!workers || shard_index > UINT32_MAX || !wide.topology ||
                wide.topology->blocks().size != wide.block_count() ||
                wide.topology->header().shard_index != shard_index)
                throw std::invalid_argument("64-bit-edge top-view component binding");
            if (topview_uses_dirspqr_superbubble_hook())
                throw std::invalid_argument(
                    "64-bit-edge query requires shared raw directed predictor");
            const auto &topology = *wide.topology;
            const auto lanes = std::max(1u, (workers - 1u) / 2u);
            const bool compact_p_cuts = bf_private_minimality::query_enabled() &&
                                        !bubblefinder::stats::query_expanded_pairs &&
                                        !bubblefinder::stats::query_count_unique_pairs &&
                                        !std::getenv("BF_DISABLE_SOURCE_P_CUT_STORAGE");
            std::uint64_t omitted_p_cuts = 0;
            const bool compact_single_pair_s3 = bf_private_minimality::query_enabled() &&
                                                names.canonical_names() == names.graph_nodes() &&
                                                !bubblefinder::stats::query_expanded_pairs &&
                                                !bubblefinder::stats::query_count_unique_pairs &&
                                                !std::getenv("BF_DISABLE_SOURCE_QUERY_SMALL_S3");
            topvw::ScopedSinglePairS3Storage compact_s3_storage(names, compact_single_pair_s3);
            topvw::ShardWorkerBuffers facts(names, 1u, 1u + 2u * lanes);
            aq::QueryOwnedRawWorkspace workspace;
            if (topology.counts().edges >= (1u << 20u))
                bfcore::profile_query_memory("topview_callbacks_begin", topology.counts().nodes,
                                             topology.counts().edges);
            for (std::uint64_t c = 0; c < topology.components().size; ++c)
                aq::emit_owned_query64_cut_snarl_component(topology, topology.components().at(c),
                                                           shard_index + c, workspace,
                                                           facts.at(0u));
            // Free the traversal CSR between the last block's solve step and its minimality step
            const bool release_after_last_kernel =
                owner != nullptr &&
                std::getenv("BF_DISABLE_QUERY64_CSR_RELEASE_AFTER_LAST_KERNEL") == nullptr;
            // By default only the big block's minimality step is delayed, if only loop blocks follow it
            // If asked, all later minimality steps wait too, in block order
            std::uint32_t deferred_minimum_from = UINT32_MAX;
            if (release_after_last_kernel && bf_private_minimality::query_enabled() &&
                std::getenv("BF_DISABLE_QUERY64_DEFERRED_DOMINANT_MINIMUM") == nullptr)
            {
                std::uint32_t dominant = UINT32_MAX;
                if (wide.dominant_last_tree_block != UINT32_MAX &&
                    wide.dominant_tail_blocks != 0u && wide.dominant_tail_one_vertex &&
                    wide.dominant_tail_edges <= edge64_deferred_minimum_tail_edge_limit)
                {
                    dominant = wide.dominant_last_tree_block;
                    if (std::uint64_t(dominant) + wide.dominant_tail_blocks !=
                        wide.block_count() - 1u)
                        throw std::logic_error(
                            "64-bit-edge deferred dominant minimum tail binding");
                }
                else if (wide.dominant_tree_block != UINT32_MAX &&
                         std::uint64_t(wide.dominant_tree_block) + 1u < wide.block_count() &&
                         std::getenv("BF_EXPERIMENTAL_QUERY64_DEFER_DOMINANT_MINIMUM_ANY_TAIL") !=
                             nullptr)
                    dominant = wide.dominant_tree_block;
                if (dominant != UINT32_MAX)
                {
                    const auto record = topology.blocks().at(dominant);
                    if (!wide.tree(dominant) || record.input_edge_end - record.input_edge_begin <=
                                                    topology.counts().edges / 2u)
                        throw std::logic_error("64-bit-edge deferred dominant minimum binding");
                    deferred_minimum_from = dominant;
                }
            }
            if (release_after_last_kernel && std::getenv("BF_PROFILE_QUERY_MEMORY"))
                std::fprintf(
                    stderr,
                    "[query-memory-column] name=query64_deferred_minimum admitted=%u deferred_from=%u"
                    " dominant_tree_block=%u dominant_block=%u"
                    " blocks=%llu tail_blocks=%llu tail_edges=%llu tail_one_vertex=%u\n",
                    unsigned(deferred_minimum_from != UINT32_MAX), deferred_minimum_from,
                    wide.dominant_tree_block, wide.dominant_last_tree_block,
                    static_cast<unsigned long long>(wide.block_count()),
                    static_cast<unsigned long long>(wide.dominant_tail_blocks),
                    static_cast<unsigned long long>(wide.dominant_tail_edges),
                    unsigned(wide.dominant_tail_one_vertex));
            const bool signed_minimum = haplobubble::signed_endpoints::query64_minimum_sides();
            const auto collect_minimum =
                [&](const spqr_partition_index::query64::KernelTreeReader &reader,
                    const topov::TopologyBlockRecord &record, std::uint64_t global_block,
                    const haplobubble::TwoSepBlockCertificate &two_sep, bool consume_rigid_cache,
                    const bf_private_minimality::MinimumSideTable *side_table)
            {
                if (signed_minimum && !side_table)
                    throw std::logic_error("signed minimum: 64-bit-edge block side table missing");
                std::vector<std::uint8_t> combos;
                auto *combo_output = signed_minimum ? &combos : nullptr;
                if (names.graph_nodes() <= UINT32_MAX &&
                    !std::getenv("BF_DISABLE_SOURCE_PACKED_RAW_MINIMUM"))
                {
                    auto pairs = bf_private_minimality::collect_minimum_pairs32(
                        reader, topology, record, names.graph_nodes(), global_block, two_sep,
                        consume_rigid_cache, side_table, combo_output);
                    bf_private_minimality::append_completed_pairs32(global_block, std::move(pairs),
                                                                    std::move(combos));
                }
                else
                {
                    auto pairs = bf_private_minimality::collect_minimum_pairs64(
                        reader, topology, record, names.graph_nodes(), global_block, two_sep,
                        consume_rigid_cache, side_table, combo_output);
                    bf_private_minimality::append_completed_pairs(global_block, std::move(pairs),
                                                                  std::move(combos));
                }
                if (record.input_edge_end - record.input_edge_begin >= (1u << 20u))
                    bfcore::profile_query_memory("topview_minimum_collection_completed",
                                                 record.node_end - record.node_begin,
                                                 record.input_edge_end - record.input_edge_begin);
            };
            struct DeferredMinimum
            {
                spqr_partition_index::query64::KernelTreeReader reader;
                std::uint32_t block;
                haplobubble::TwoSepBlockCertificate two_sep;
                bool consume_rigid_cache;
                // 1 byte per tree node, kept until the collector runs
                std::vector<std::uint8_t> side_table;
            };
            std::vector<DeferredMinimum> deferred_minima;
            for (std::uint32_t b = 0; b < wide.block_count(); ++b)
            {
                const auto record = topology.blocks().at(b);
                const auto *owner = wide.tree(b);
                const auto tree_nodes = owner ? owner->tree_node_count() : 0u;
                const bool intra = owner && tree_nodes >= 100000u &&
                                   (workers >= 5u || workers == 1u) &&
                                   std::getenv("BF_DISABLE_GFA_INTRA_SPQR") == nullptr;
                haplobubble::spqr_topology::IntraRawOutputs outputs;
                if (intra)
                    for (std::uint32_t lane = 0; lane < lanes; ++lane)
                    {
                        outputs.snarls.push_back(&facts.at_lane(0u, 1u + lane));
                        auto &ub = facts.at_lane(0u, 1u + lanes + lane);
                        outputs.ultrabubbles.push_back(&ub);
                        outputs.signed_ultrabubbles.push_back(&ub);
                    }
                auto &snarl = facts.at_lane(0u, 1u);
                auto &ultra = facts.at_lane(0u, 1u + lanes);
                const auto global_block = (shard_index << 32u) | b;
                const auto *developed = owner ? owner->developed() : nullptr;
                std::optional<spqr_partition_index::query64::KernelTreeReader> compact;
                if (owner && !developed)
                    compact.emplace(owner->reader());
                std::optional<spqr_partition_index::query64::KernelTreeReader> minimum_reader;
                if (owner && bf_private_minimality::query_enabled())
                    minimum_reader.emplace(
                        compact ? *compact
                                : spqr_partition_index::query64::KernelTreeReader::bind_owned(
                                      *developed));
                bf_private_minimality::CanonicalPCutStorageSink<
                    spqr_partition_index::query64::KernelTreeReader>
                    factor_storage(facts.at(0u), minimum_reader ? &*minimum_reader : nullptr,
                                   compact_p_cuts);
                auto &factor_output =
                    compact_p_cuts && minimum_reader
                        ? static_cast<haplobubble::CanonicalTwoSepSink &>(factor_storage)
                        : static_cast<haplobubble::CanonicalTwoSepSink &>(facts.at(0u));
                const auto certificate = aq::run_owned_query64_raw_block(
                    developed, topology, record, names.graph_nodes(), global_block, workspace,
                    factor_output, owner ? snarl : facts.at(0u), owner ? ultra : facts.at(0u),
                    owner ? &ultra : &facts.at(0u), intra ? &outputs : nullptr,
                    owner && workers > 1u && tree_nodes >= 100000u, nullptr,
                    compact ? &*compact : nullptr,
                    // With a tree, worker 0 handles the block list and workers 1 and up do the tree work
                    owner != nullptr);
                const bool profile_block =
                    record.input_edge_end - record.input_edge_begin >= (1u << 20u);
                if (profile_block)
                    bfcore::profile_query_memory("topview_native_callbacks_completed",
                                                 record.node_end - record.node_begin,
                                                 record.input_edge_end - record.input_edge_begin);
                const bool defer_minimum =
                    owner && deferred_minimum_from != UINT32_MAX && b >= deferred_minimum_from;
                // borrow the side table, or move it out if it must outlive the workspace
                std::vector<std::uint8_t> moved_side_table;
                bf_private_minimality::MinimumSideTable block_sides{};
                const bool signed_block =
                    owner && bf_private_minimality::query_enabled() && signed_minimum;
                if (signed_block)
                {
                    const auto table =
                        workspace.snarl.side_table(record.block, minimum_reader->tree_node_count());
                    if (!table.valid())
                        throw std::logic_error(
                            "signed minimum: 64-bit-edge block side table missing");
                    if (defer_minimum ||
                        (release_after_last_kernel && b + 1u == wide.block_count()))
                    {
                        moved_side_table = workspace.snarl.take_side_table();
                        block_sides = {moved_side_table.data(), moved_side_table.size()};
                    }
                    else
                        block_sides = {table.bytes, table.tree_nodes};
                }
                if (release_after_last_kernel && b + 1u == wide.block_count())
                {
                    // The last block is done, so free its workspace now. Nothing later uses it
                    {
                        auto retired = std::move(workspace);
                    }
                    const auto released =
                        topov::release_query64_traversal_columns(component.edge64->topology_data);
                    if (topology.counts().edges >= (1u << 20u))
                        bfcore::profile_query_memory("topview_query_csr_released",
                                                     topology.counts().nodes,
                                                     topology.counts().edges);
                    if (std::getenv("BF_PROFILE_QUERY_MEMORY"))
                        std::fprintf(stderr,
                                     "[query-memory-column] name=query64_csr after_block=%u"
                                     " released_bytes=%llu degree_bytes=%llu\n",
                                     b, static_cast<unsigned long long>(released.csr_bytes),
                                     static_cast<unsigned long long>(released.degree_bytes));
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
                    if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
                        std::cerr << "[diagnostic-memory] query64_csr_released=1 after_block=" << b
                                  << " released_bytes=" << released.csr_bytes
                                  << " degree_bytes=" << released.degree_bytes << '\n';
#endif
                }
                const auto consume_rigid_cache = [&] {
                    return compact.has_value() &&
                           !std::getenv("BF_DISABLE_SOURCE_RIGID_CACHE_RELEASE");
                };
                if (owner && bf_private_minimality::query_enabled() && !defer_minimum)
                {
                    collect_minimum(*minimum_reader, record, global_block, certificate.two_sep,
                                    consume_rigid_cache(), signed_block ? &block_sides : nullptr);
                    if (signed_block)
                    {
                        if (moved_side_table.empty())
                            workspace.snarl.release_side_table();
                        else
                            std::vector<std::uint8_t>().swap(moved_side_table);
                    }
                }
                omitted_p_cuts += factor_storage.omitted_pairs();
                if (certificate.global_block != global_block ||
                    bool(certificate.tree_backed) != bool(owner))
                    throw std::logic_error("64-bit-edge top-view traversal certificate binding");
                // move the existing reader, and never bind the tree again
                if (defer_minimum)
                    deferred_minima.push_back(
                        DeferredMinimum{std::move(*minimum_reader), b, certificate.two_sep,
                                        consume_rigid_cache(), std::move(moved_side_table)});
            }
            for (auto &item : deferred_minima)
            {
                const bf_private_minimality::MinimumSideTable side{item.side_table.data(),
                                                                   item.side_table.size()};
                collect_minimum(item.reader, topology.blocks().at(item.block),
                                (shard_index << 32u) | item.block, item.two_sep,
                                item.consume_rigid_cache, signed_minimum ? &side : nullptr);
                std::vector<std::uint8_t>().swap(item.side_table);
                item.reader = spqr_partition_index::query64::KernelTreeReader{};
            }
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            if (!deferred_minima.empty() && std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
                std::cerr << "[diagnostic-memory] query64_deferred_minimum_blocks="
                          << deferred_minima.size()
                          << " first_deferred_block=" << deferred_minimum_from
                          << " blocks=" << wide.block_count() << '\n';
#endif
            if (deferred_minimum_from != UINT32_MAX && std::getenv("BF_PROFILE_QUERY_MEMORY"))
                std::fprintf(stderr,
                             "[query-memory-column] name=query64_deferred_minima count=%zu\n",
                             deferred_minima.size());
            std::vector<DeferredMinimum>().swap(deferred_minima);
            facts.prepare_directed_join();
            topvw::ShardBinding binding;
            binding.shard_index = shard_index;
            binding.shard_node_count = topology.counts().nodes;
            // the query already has a name table, so keep its ranks instead of a second table
            binding.query_rank_endpoints = bf_private_minimality::query_enabled() &&
                                           names.canonical_names() == names.graph_nodes() &&
                                           !bubblefinder::stats::query_expanded_pairs &&
                                           !bubblefinder::stats::query_count_unique_pairs &&
                                           !std::getenv("BF_DISABLE_WIDE_QUERY_RANK_ENDPOINTS");
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            if (binding.query_rank_endpoints)
                std::cerr << "[diagnostic-memory] source_query_rank_endpoints=1\n";
#endif
            if (topology.counts().edges >= (1u << 20u))
                bfcore::profile_query_memory("topview_callbacks_joined", topology.counts().nodes,
                                             topology.counts().edges);
            // all results are in the joined buffers, so free trees and topology before the sort
            const auto counts = topology.counts();
            if (owner)
                owner->reset();
            if (owner && counts.edges >= (1u << 20u))
                bfcore::profile_query_memory("topview_source_owner_released", counts.nodes,
                                             counts.edges);
            // all readers are done, build the u32 name tables now, before the final sort
            names.materialize();
            auto result = topvw::finalize_shard(names, binding, std::move(facts).release());
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
                std::cerr << "[diagnostic-memory] source_small_s3_storage="
                          << unsigned(compact_single_pair_s3)
                          << " retained_s3=" << result.query_small_s3.size()
                          << " omitted_p_cut_pairs=" << omitted_p_cuts << " s3_capacity_bytes="
                          << result.query_small_s3.capacity() *
                                 sizeof(spqr_partition_index::top_view::QuerySmallS3Factor)
                          << " atom_capacity_bytes="
                          << result.atoms.capacity() *
                                 sizeof(spqr_partition_index::top_view::AtomRecord)
                          << " atom_rank_capacity_bytes="
                          << result.query_atom_ranks.capacity() * sizeof(std::uint32_t)
                          << " rank_membership_capacity_bytes="
                          << result.query_rank_membership.capacity() * sizeof(std::uint64_t)
                          << '\n';
#endif
            return result;
        }
        if (!component.topology || component.topology->blocks().size != component.trees.size())
            throw std::invalid_argument("wide top-view component binding");
        // no one uses this component after the query, so drop the build lookup early,
        // but a custom callback may still need all the data, so it keeps it
        const bool kernel_owner_unused =
            !command_macro_snarl.load(std::memory_order_relaxed) ||
            !command_macro_snarl_requires_core_owner_index.load(std::memory_order_relaxed);
        if (owner && kernel_owner_unused)
            for (std::size_t b = 0; b < component.compact_trees.size(); ++b)
                if (auto *compact = component.compact_trees.get(b))
                    compact->release_core_owner_index_for_consuming_query();
        TopViewShardState state(names, shard_index, component.mapping.size(), workers);
        if (state.dir_hook() != nullptr)
            throw std::invalid_argument(
                "wide live component requires the shared raw directed predictor");
        const auto &topology = *component.topology;
        if (topology.counts().edges >= (1u << 20u))
            bfcore::profile_query_memory("topview_callbacks_begin", topology.counts().nodes,
                                         topology.counts().edges);
        const auto bound_tree = [&](std::uint32_t b)
        {
            const auto record = topology.blocks().at(b);
            const bool nontrivial = record.node_end - record.node_begin >= 3u &&
                                    record.input_edge_end - record.input_edge_begin >= 2u;
            return nontrivial &&
                   ((!component.compact_trees.empty() && component.compact_trees.at(b).valid()) ||
                    !component.trees[b].node_types.empty());
        };
        // the big block's minimality step runs last, once workspaces and traversal data are freed
        // (by default only if loop blocks alone follow it)
        const bool wide32_release =
            owner != nullptr && bf_private_minimality::query_enabled() &&
            std::getenv("BF_DISABLE_WIDE32_TRAVERSAL_RELEASE") == nullptr &&
            std::getenv("BF_DISABLE_WIDE32_DEFERRED_DOMINANT_MINIMUM") == nullptr;
        std::uint32_t deferred_minimum_block = UINT32_MAX;
        std::uint32_t dominant_block = UINT32_MAX;
        std::uint64_t tail_blocks = 0u, tail_edges = 0u;
        bool tail_one_vertex = true, tail_has_tree = false;
        if (wide32_release)
        {
            const auto block_count = static_cast<std::uint32_t>(component.trees.size());
            for (std::uint32_t b = 0; b < block_count; ++b)
            {
                const auto record = topology.blocks().at(b);
                const auto edges = record.input_edge_end - record.input_edge_begin;
                if (dominant_block == UINT32_MAX)
                {
                    if (edges > topology.counts().edges / 2u && bound_tree(b))
                        dominant_block = b;
                    continue;
                }
                ++tail_blocks;
                tail_edges =
                    std::min(tail_edges + edges, edge64_deferred_minimum_tail_edge_limit + 1u);
                tail_one_vertex &= record.node_end - record.node_begin == 1u;
                tail_has_tree |= bound_tree(b);
            }
            if (dominant_block != UINT32_MAX &&
                ((!tail_has_tree && tail_one_vertex &&
                  tail_edges <= edge64_deferred_minimum_tail_edge_limit) ||
                 std::getenv("BF_EXPERIMENTAL_QUERY64_DEFER_DOMINANT_MINIMUM_ANY_TAIL") != nullptr))
                deferred_minimum_block = dominant_block;
            if (std::getenv("BF_PROFILE_QUERY_MEMORY"))
                std::fprintf(
                    stderr,
                    "[query-memory-column] name=wide32_deferred_minimum admitted=%u"
                    " dominant_block=%u blocks=%u tail_blocks=%llu tail_edges=%llu tail_one_vertex=%u tail_has_tree=%u\n",
                    unsigned(deferred_minimum_block != UINT32_MAX), dominant_block, block_count,
                    static_cast<unsigned long long>(tail_blocks),
                    static_cast<unsigned long long>(tail_edges), unsigned(tail_one_vertex),
                    unsigned(tail_has_tree));
        }
        if (deferred_minimum_block != UINT32_MAX)
            state.defer_minimum_of_block(deferred_minimum_block);
        std::optional<spqrv::BorrowedSpqrTree> deferred_tree;
        (*state.prepared_observer())(topology);
        for (std::uint32_t b = 0; b < component.trees.size(); ++b)
        {
            const auto &data = component.trees[b];
            const auto record = topology.blocks().at(b);
            if (record.node_end < record.node_begin ||
                record.input_edge_end < record.input_edge_begin)
                throw std::invalid_argument("wide top-view block range");
            const bool nontrivial = record.node_end - record.node_begin >= 3u &&
                                    record.input_edge_end - record.input_edge_begin >= 2u;
            std::optional<spqrv::BorrowedSpqrTree> tree;
            if (nontrivial && !component.compact_trees.empty() &&
                component.compact_trees.at(b).valid())
            {
                component.compact_trees[b].prepare_readers();
                tree.emplace(spqrv::BorrowedSpqrTree::bind_compact(component.compact_trees[b]));
            }
            else if (nontrivial && !data.node_types.empty())
                tree.emplace(spqrv::BorrowedSpqrTree::bind_owned(data));
            try
            {
                (*state.block_observer())(0u, b, tree ? &*tree : nullptr, topology);
            }
            catch (const std::exception &error)
            {
                throw std::runtime_error(
                    std::string(error.what()) + " [wide shard=" + std::to_string(shard_index) +
                    " block=" + std::to_string(b) + " source_nodes=" +
                    std::to_string(record.node_end - record.node_begin) + " source_edges=" +
                    std::to_string(record.input_edge_end - record.input_edge_begin) + "]");
            }
            if (b == deferred_minimum_block)
            {
                if (!tree || !state.deferred_minimum_pending())
                    throw std::logic_error("32-bit wide deferred minimum lost its tree");
                deferred_tree = std::move(tree);
            }
        }
        if (deferred_minimum_block != UINT32_MAX)
        {
            const bool profile_release = topology.counts().edges >= (1u << 20u);
            state.retire_raw_workspaces_before_deferred_minimum(topology);
            if (profile_release)
                bfcore::profile_query_memory("wide32_kernel_workspaces_retired",
                                             topology.counts().nodes, topology.counts().edges);
            const auto released =
                release_wide32_traversal_columns(component.topology_data, *component.topology);
            if (profile_release)
                bfcore::profile_query_memory("wide32_traversal_columns_released",
                                             topology.counts().nodes, topology.counts().edges);
            if (std::getenv("BF_PROFILE_QUERY_MEMORY"))
                std::fprintf(
                    stderr,
                    "[query-memory-column] name=wide32_traversal_columns block=%u released_bytes=%llu\n",
                    deferred_minimum_block, static_cast<unsigned long long>(released));
            state.run_deferred_minimum(*deferred_tree, topology);
            deferred_tree.reset();
            if (profile_release)
                bfcore::profile_query_memory("wide32_deferred_minimum_completed",
                                             topology.counts().nodes, topology.counts().edges);
        }
        // free topology and caches before the big final sort/join
        state.release_callback_facade_after_join(owner == nullptr);
        const auto counts = topology.counts();
        if (counts.edges >= (1u << 20u))
            bfcore::profile_query_memory("topview_callbacks_joined", counts.nodes, counts.edges);
        if (owner)
            owner->reset();
        if (counts.edges >= (1u << 20u))
            bfcore::profile_query_memory("topview_source_owner_released", counts.nodes,
                                         counts.edges);
        names.materialize();
        return state.finalize();
    }

    spqr_partition_index::top_view::TopViewData
    compute_wide_top_view_component(PreparedWideQueryComponent &component,
                                    const topvw::ValidatedCanonicalNameNamespaceView &names,
                                    std::uint64_t shard_index, std::uint32_t workers)
    {
        return compute_wide_top_view_component_impl(component, names, shard_index, workers,
                                                    nullptr);
    }

    spqr_partition_index::top_view::TopViewData
    compute_wide_top_view_component(std::unique_ptr<PreparedWideQueryComponent> component,
                                    const topvw::ValidatedCanonicalNameNamespaceView &names,
                                    std::uint64_t shard_index, std::uint32_t workers)
    {
        if (!component)
            throw std::invalid_argument("empty transient wide query owner");
        auto &source = *component;
        return compute_wide_top_view_component_impl(source, names, shard_index, workers,
                                                    &component);
    }

    class TopViewCatalogue
    {
      public:
        explicit TopViewCatalogue(const topvw::CanonicalNameNamespaceStorage &names)
            : names_(names.view())
        {
        }

        std::unique_ptr<TopViewShardState> make_shard(std::uint64_t shard_index,
                                                      std::uint64_t shard_node_count,
                                                      std::uint32_t workers) const
        {
            return std::make_unique<TopViewShardState>(names_, shard_index, shard_node_count,
                                                       workers);
        }

        void append(spqr_partition_index::top_view::TopViewData &&shard)
        {
            if (written_ || shard.shard_index != shards_.size())
            {
                throw std::logic_error("TOPVIEW shard catalogue order changed");
            }
            shards_.push_back(std::move(shard));
        }

        void append_wide(std::unique_ptr<PreparedWideQueryComponent> component,
                         std::uint64_t shard_index, std::uint32_t workers)
        {
            append(compute_wide_top_view_component(std::move(component), names_, shard_index,
                                                   workers));
        }

        std::vector<spqr_partition_index::top_view::TopViewData>
        finalize(const std::vector<spqr_partition_index::ShardDescriptor> &descriptors)
        {
            if (written_)
            {
                throw std::logic_error("TOPVIEW catalogue was consumed twice");
            }
            written_ = true;
            return topvw::finalize_top_view_catalogue(descriptors, std::move(shards_));
        }

        void write(spqr_partition_index::Writer &writer)
        {
            if (written_)
            {
                throw std::logic_error("TOPVIEW catalogue was written twice");
            }
            written_ = true;
            const auto finalize_begin = std::chrono::steady_clock::now();
            auto finalized =
                topvw::finalize_top_view_catalogue(writer.shards(), std::move(shards_));
            std::cerr << "[spqri-topview] global catalogue finalized in "
                      << elapsed_seconds_since(finalize_begin) << " s\n";

            const auto write_begin = std::chrono::steady_clock::now();
            for (const auto &data : finalized)
            {
                const auto shard_begin = std::chrono::steady_clock::now();
                writer.add_section(
                    spqr_partition_index::top_view::top_view_section_type, [&](std::ostream &out)
                    { spqr_partition_index::top_view::write_validated_top_view(out, data); });
                std::cerr << "[spqri-topview] shard=" << data.shard_index << " section written in "
                          << elapsed_seconds_since(shard_begin) << " s\n";
            }
            std::cerr << "[spqri-topview] all sections written in "
                      << elapsed_seconds_since(write_begin) << " s\n";
        }

      private:
        topvw::ValidatedCanonicalNameNamespaceView names_;
        std::vector<spqr_partition_index::top_view::TopViewData> shards_;
        bool written_ = false;
    };

    static void append_partition_body(
        spqr_partition_index::Writer &writer, gfa_wide::Graph &graph,
        gfa_wide::Partition &partition, spqr_partition_index::GlobalCounts &global,
        std::uint64_t graph_edges, std::uint64_t largest_component_edges,
        std::size_t last_wide_component, std::uint32_t threads, std::uint32_t max_component_workers,
        const std::string &view, bool macro_tree_cache, bool build_dir_spqr,
        const DirSpqrSuperbubbleHook *dir_sb_hook, TopViewCatalogue *top_view_catalogue,
        MetadataEmission metadata_emission, PublicationMode publication_mode,
        bfcore::spqr_live::Writer *progress = nullptr)
    {
        const bool publish_full_index = publication_mode == PublicationMode::FullIndex;
        if (publish_full_index && top_view_catalogue != nullptr)
        {
            throw std::invalid_argument(
                "persisted bubble catalogues are forbidden; use transient topology queries");
        }
        if (!publish_full_index && top_view_catalogue == nullptr)
        {
            throw std::invalid_argument(
                "transient TOPVIEW publication requires a TOPVIEW catalogue");
        }
        validate_top_view_configuration(view, build_dir_spqr, dir_sb_hook,
                                        top_view_catalogue != nullptr);
        if (dir_sb_hook != nullptr ||
            (top_view_catalogue != nullptr && topview_uses_dirspqr_superbubble_hook()))
        {
            for (const auto &component : partition.components)
            {
                if (component.edge_count != 0u &&
                    (!component.uses_u32_local_ids || !component_supports_dirspqr(component)))
                {
                    throw std::overflow_error(
                        "DIRSPQR superbubble hook cannot skip a raw component");
                }
            }
        }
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

        const char *const topology_spool_directory =
            workers == 1 ? std::getenv("BUBBLEFINDER_TOPOLOGY_SPOOL_DIR") : nullptr;
        const bool use_topology_spool =
            topology_spool_directory != nullptr && topology_spool_directory[0] != '\0';
        if (dir_sb_hook != nullptr && use_topology_spool)
        {
            throw std::invalid_argument("live TOPVIEW cannot use a TOPOLOGY spool");
        }

        for (std::size_t component = 0; component < partition.components.size();)
        {
            if (progress)
                progress->set_phase_deferred("find_biconnected_blocks");
            if (partition.components[component].edge_count == 0)
            {
                ++component;
                continue;
            }
            if (!partition.components[component].uses_u32_local_ids)
            {
                if (top_view_catalogue != nullptr && !publish_full_index)
                {
                    const auto shard_index = writer.shards().size();
                    // The last component may free the 64 bit node mapping early
                    auto query = build_wide_query_component_impl(graph, partition, component,
                                                                 threads, shard_index, true,
                                                                 component == last_wide_component);
                    const auto counts = query->counts();
                    const auto empty_payload = [](std::ostream &) {};
                    if (query->edge64 && !query->edge64->compact_mapping.empty())
                    {
                        writer.add_compact_mapping_shard(counts, query->edge64->compact_mapping,
                                                         empty_payload);
                    }
                    else if (query->edge64 && query->mapping.empty() &&
                             partition.components[component].identity_mapping)
                    {
                        writer.add_identity_shard(counts, empty_payload);
                    }
                    else
                    {
                        writer.add_shard(counts, query->mapping, empty_payload);
                    }
                    // After the last 64 bit component, keep only the 32 bit id mappings that later builders need
                    if (component == last_wide_component)
                    {
                        const auto before = partition.local_to_global_nodes.size();
                        keep_pending_component_nodes(partition);
                        if (std::getenv("BF_PROFILE_QUERY_MEMORY"))
                            std::fprintf(
                                stderr,
                                "[query-memory-column] name=wide_partition_mapping before_nodes=%zu after_nodes=%zu released_bytes=%llu\n",
                                before, partition.local_to_global_nodes.size(),
                                static_cast<unsigned long long>(
                                    (before - partition.local_to_global_nodes.size()) *
                                    sizeof(std::uint64_t)));
                    }
                    top_view_catalogue->append_wide(std::move(query), shard_index, threads);
                    add_count(global.blocks, counts.blocks, "wide live block coverage");
                    shard_nodes.push_back(counts.nodes);
                    oriented_shards.push_back(0u);
                    ++component;
                    continue;
                }
                append_wide_component(graph, partition, component, component == last_wide_component,
                                      threads, writer, global, manifest, manifest_degrees,
                                      shard_nodes, oriented_shards, view, progress);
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
            if (workers == 1)
            {
                // Built in place so its SPQR tree data goes straight into the file. Write order is SPQR data,
                // index part, topology, because the reader needs topology after its part
                for (std::size_t current = batch_begin; current < batch_end; ++current)
                {
                    const auto &range = partition.components[current];
                    const std::uint64_t shard_index = writer.shards().size();
                    std::unique_ptr<IndexedComponentFragment> fragment;
                    std::unique_ptr<spqrv::SpqrViewStreamWriter> stream;
                    std::unique_ptr<TopViewShardState> top_view_state =
                        top_view_catalogue == nullptr
                            ? nullptr
                            : top_view_catalogue->make_shard(shard_index, range.node_count,
                                                             child_threads);

                    std::optional<topov::LiveTopologyLogicalBinding> raw_binding;
                    if (dir_sb_hook != nullptr || top_view_state != nullptr)
                    {
                        raw_binding.emplace();
                        raw_binding->shard_index = shard_index;
                        raw_binding->global_node_count = graph.node_count();
                        raw_binding->global_node_begin = 0u;
                        raw_binding->counts = {range.node_count, range.edge_count, 1u, 0u};
                        if (!range.identity_mapping)
                        {
                            raw_binding->local_to_global = {component_nodes(partition, range),
                                                            range.node_count};
                        }
                    }

                    std::unique_ptr<topov::SpooledTopologyViewCollector> topology_spool;
                    if (use_topology_spool)
                    {
                        topology_spool = std::make_unique<topov::SpooledTopologyViewCollector>(
                            topology_spool_directory);
                    }
                    std::future<splitv::SplitViewData> prebuilt_dir_spqr;
                    std::shared_ptr<AsyncDirSpqrHookState> async_dir_spqr_hook;
                    const bool overlap_dir_spqr_build =
                        build_dir_spqr && publish_full_index && graph_profile_is_raw(view) &&
                        component_supports_dirspqr(range) &&
                        // on by default with several threads. The env variables still turn it on or off
                        (child_threads > 1u ||
                         std::getenv("BF_SPQRI_OVERLAP_DIRSPQR_BUILD") != nullptr) &&
                        std::getenv("BF_SPQRI_DISABLE_OVERLAP_DIRSPQR_BUILD") == nullptr;
                    const bool overlap_dir_spqr_hook =
                        overlap_dir_spqr_build && top_view_state != nullptr &&
                        top_view_state->dir_hook() != nullptr &&
                        std::getenv("BF_SPQRI_OVERLAP_DIRSPQR_HOOK") != nullptr &&
                        std::getenv("BF_SPQRI_DISABLE_OVERLAP_DIRSPQR_HOOK") == nullptr;
                    if (overlap_dir_spqr_build)
                    {
                        std::cerr << "[spqri-dirspqr] shard=" << shard_index
                                  << " component=" << current << " async prebuild begin"
                                  << " hook_overlap=" << (overlap_dir_spqr_hook ? 1 : 0) << "\n";
                        if (overlap_dir_spqr_hook)
                        {
                            auto build_future =
                                std::async(std::launch::async,
                                           [&, current, shard_index]()
                                           {
                                               return build_dir_spqr_component(
                                                   graph, partition, current, child_threads,
                                                   shard_index, 0u, 0u, false, nullptr, nullptr,
                                                   nullptr, nullptr, nullptr, nullptr);
                                           });
                            async_dir_spqr_hook = std::make_shared<AsyncDirSpqrHookState>(
                                shard_index, current, range.node_count, range.edge_count);
                            async_dir_spqr_hook->set_build_future(std::move(build_future));
                            top_view_state->set_async_dir_spqr_hook(async_dir_spqr_hook);
                        }
                        else
                        {
                            prebuilt_dir_spqr =
                                std::async(std::launch::async,
                                           [&, current, shard_index]()
                                           {
                                               return build_dir_spqr_component(
                                                   graph, partition, current, child_threads,
                                                   shard_index, 0u, 0u, false, nullptr, nullptr,
                                                   nullptr, nullptr, nullptr, nullptr);
                                           });
                        }
                    }

                    if (publish_full_index)
                    {
                        writer.add_section(
                            spqrv::spqr_view_section_type,
                            [&](std::ostream &out)
                            {
                                const SpqrViewStreamBegin begin =
                                    [&](std::uint64_t expected_tree_blocks)
                                {
                                    if (stream != nullptr)
                                    {
                                        throw std::runtime_error(
                                            "SPQRVIEW stream started more than once");
                                    }
                                    stream = std::make_unique<spqrv::SpqrViewStreamWriter>(
                                        out, shard_index, 0, 0, expected_tree_blocks);
                                    if (progress)
                                        progress->set_work_deferred(
                                            "build_spqr_trees",
                                            "raw_spqr_blocks/shard/" + std::to_string(shard_index),
                                            "blocks", 0, expected_tree_blocks);
                                };
                                const SpqrViewStreamAppend append =
                                    [&](spqrv::SpqrTreeBlockData &&tree)
                                {
                                    if (stream == nullptr)
                                    {
                                        throw std::runtime_error(
                                            "SPQRVIEW stream block arrived before its header");
                                    }
                                    stream->append(tree);
                                    if (progress)
                                        progress->advance_work_deferred();
                                };
                                const auto raw_build_begin = std::chrono::steady_clock::now();
                                std::cerr
                                    << "[spqri-raw] shard=" << shard_index
                                    << " component=" << current << " nodes=" << range.node_count
                                    << " edges=" << range.edge_count
                                    << " publish=1 topview=" << (top_view_state != nullptr ? 1 : 0)
                                    << " begin\n";
                                fragment = build_indexed_component_fragment(
                                    graph, partition, current, child_threads, view,
                                    macro_tree_cache, &begin, &append, topology_spool.get(),
                                    top_view_state ? top_view_state->block_observer() : nullptr,
                                    top_view_state ? top_view_state->prepared_observer() : nullptr,
                                    raw_binding ? &*raw_binding : nullptr);
                                std::cerr << "[spqri-raw] shard=" << shard_index
                                          << " component=" << current
                                          << " build_indexed_component_fragment in "
                                          << elapsed_seconds_since(raw_build_begin) << " s\n";
                                if (stream == nullptr)
                                {
                                    throw std::runtime_error("SPQRVIEW stream did not start");
                                }
                                stream->finish();
                            });
                    }
                    else
                    {
                        // Query only, and the block callback already checks the tree,
                        // so don't build a saved SPQR tree
                        const auto raw_build_begin = std::chrono::steady_clock::now();
                        std::cerr << "[spqri-raw] shard=" << shard_index << " component=" << current
                                  << " nodes=" << range.node_count << " edges=" << range.edge_count
                                  << " publish=0 topview=" << (top_view_state != nullptr ? 1 : 0)
                                  << " begin\n";
                        fragment = build_indexed_component_fragment(
                            graph, partition, current, child_threads, view, macro_tree_cache,
                            nullptr, nullptr, nullptr, top_view_state->block_observer(),
                            top_view_state->prepared_observer(),
                            raw_binding ? &*raw_binding : nullptr, true);
                        std::cerr << "[spqri-raw] shard=" << shard_index << " component=" << current
                                  << " build_indexed_component_fragment in "
                                  << elapsed_seconds_since(raw_build_begin) << " s\n";
                    }

                    if (top_view_state != nullptr)
                    {
                        top_view_state->release_callback_facade_after_join();
                    }

                    if (fragment == nullptr || fragment->index == nullptr ||
                        (publish_full_index && stream == nullptr))
                    {
                        throw std::runtime_error("incomplete streamed SPQR component");
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "before raw shard write");
                    }
                    if (progress)
                        progress->set_phase_deferred("write_spqri_payload");
                    add_count(global.blocks, fragment->blocks, "too many SPQR blocks");
                    const auto write_payload = [&](std::ostream &out)
                    {
                        if (!publish_full_index || !spqri_keep_legacy_shard_payload())
                        {
                            (void)out;
                            return;
                        }
                        write_embedded_index_payload(out, *fragment->index);
                    };
                    const spqr_partition_index::ShardCounts counts{
                        range.node_count, range.edge_count, 1, fragment->blocks};
                    if (range.identity_mapping)
                    {
                        writer.add_identity_shard(counts, write_payload);
                    }
                    else
                    {
                        writer.add_shard(counts, component_nodes(partition, range),
                                         range.node_count, write_payload);
                    }
                    fragment->index.reset();
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "after raw shard write");
                    }
                    if (publish_full_index)
                    {
                        bind_spqr_view_section_for_last_shard(writer, shard_index, *stream);
                        stream.reset();
                        if (topology_spool != nullptr)
                        {
                            add_spooled_topology_view_section_for_last_shard(writer, shard_index,
                                                                             *topology_spool);
                        }
                        else if (raw_binding)
                        {
                            add_owned_validated_topology_view_section_for_last_shard(
                                writer, shard_index, fragment->topology_view,
                                *fragment->raw_projection);
                        }
                        else
                        {
                            add_topology_view_section_for_last_shard(writer, shard_index,
                                                                     fragment->topology_view);
                        }
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "after raw TOPOLOGY write");
                    }
                    else
                    {
                        // Nothing uses this part's data now, so free it
                        fragment.reset();
                    }
                    if (build_dir_spqr)
                    {
                        const DirSpqrSuperbubbleHook *component_dir_hook =
                            top_view_state ? top_view_state->dir_hook() : dir_sb_hook;
                        const auto dir_section_begin = std::chrono::steady_clock::now();
                        std::cerr << "[spqri-dirspqr] shard=" << shard_index
                                  << " component=" << current
                                  << " section begin publish=" << (publish_full_index ? 1 : 0)
                                  << " topview=" << (component_dir_hook != nullptr ? 1 : 0) << "\n";
                        maybe_add_dir_spqr_section_for_last_shard(
                            writer, graph, partition, current, child_threads, view,
                            raw_binding ? &*fragment->raw_projection : nullptr, component_dir_hook,
                            publish_full_index,
                            prebuilt_dir_spqr.valid() ? &prebuilt_dir_spqr : nullptr,
                            async_dir_spqr_hook.get(), progress);
                        std::cerr << "[spqri-dirspqr] shard=" << shard_index
                                  << " component=" << current << " section done in "
                                  << elapsed_seconds_since(dir_section_begin) << " s\n";
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "after DIRSPQR hook/finalize");
                    }
                    if (top_view_state != nullptr)
                    {
                        top_view_catalogue->append(top_view_state->finalize());
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(
                            *raw_binding, "after DIRSPQR hook/finalize and TOPVIEW finalize");
                    }
                    shard_nodes.push_back(range.node_count);
                    oriented_shards.push_back(static_cast<std::uint8_t>((range.root & 1u) == 0));
                }
            }
            else
            {
                std::vector<std::optional<topov::LiveTopologyLogicalBinding>> raw_bindings(
                    batch_end - batch_begin);
                std::vector<std::unique_ptr<TopViewShardState>> top_view_states(batch_end -
                                                                                batch_begin);
                if (dir_sb_hook != nullptr || top_view_catalogue != nullptr)
                {
                    const std::uint64_t first_shard = writer.shards().size();
                    for (std::size_t current = batch_begin; current < batch_end; ++current)
                    {
                        const auto &range = partition.components[current];
                        const std::size_t batch_index = current - batch_begin;
                        auto &binding = raw_bindings[batch_index].emplace();
                        binding.shard_index = first_shard + current - batch_begin;
                        binding.global_node_count = graph.node_count();
                        binding.global_node_begin = 0u;
                        binding.counts = {range.node_count, range.edge_count, 1u, 0u};
                        if (!range.identity_mapping)
                        {
                            binding.local_to_global = {component_nodes(partition, range),
                                                       range.node_count};
                        }
                        if (top_view_catalogue != nullptr)
                        {
                            top_view_states[batch_index] = top_view_catalogue->make_shard(
                                binding.shard_index, range.node_count, child_threads);
                        }
                    }
                }
                std::vector<std::future<std::unique_ptr<IndexedComponentFragment>>> fragments;
                fragments.reserve(batch_end - batch_begin);
                for (std::size_t current = batch_begin; current < batch_end; ++current)
                {
                    fragments.push_back(std::async(
                        std::launch::async,
                        [&, current]()
                        {
                            const std::size_t batch_index = current - batch_begin;
                            auto &binding = raw_bindings[batch_index];
                            auto &top_view_state = top_view_states[batch_index];
                            if (!publish_full_index)
                            {
                                return build_indexed_component_fragment(
                                    graph, partition, current, child_threads, view,
                                    macro_tree_cache, nullptr, nullptr, nullptr,
                                    top_view_state->block_observer(),
                                    top_view_state->prepared_observer(),
                                    binding ? &*binding : nullptr, true);
                            }
                            return build_indexed_component_fragment(
                                graph, partition, current, child_threads, view, macro_tree_cache,
                                nullptr, nullptr, nullptr,
                                top_view_state ? top_view_state->block_observer() : nullptr,
                                top_view_state ? top_view_state->prepared_observer() : nullptr,
                                binding ? &*binding : nullptr);
                        }));
                }
                for (std::size_t current = batch_begin; current < batch_end; ++current)
                {
                    if (progress)
                        progress->set_work_deferred(
                            "build_spqr_trees",
                            "raw_component_batch/" + std::to_string(batch_begin), "components",
                            current - batch_begin, batch_end - batch_begin);
                    std::unique_ptr<IndexedComponentFragment> fragment =
                        fragments[current - batch_begin].get();
                    const auto &range = partition.components[current];
                    const std::size_t batch_index = current - batch_begin;
                    auto &raw_binding = raw_bindings[batch_index];
                    auto &top_view_state = top_view_states[batch_index];
                    if (top_view_state != nullptr)
                    {
                        top_view_state->release_callback_facade_after_join();
                    }
                    if (fragment == nullptr || fragment->index == nullptr)
                    {
                        throw std::runtime_error("incomplete parallel SPQR component");
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "parallel future join");
                    }
                    if (progress)
                        progress->set_phase_deferred("write_spqri_payload");
                    add_count(global.blocks, fragment->blocks, "too many SPQR blocks");
                    const auto write_payload = [&](std::ostream &out)
                    {
                        if (!publish_full_index || !spqri_keep_legacy_shard_payload())
                        {
                            (void)out;
                            return;
                        }
                        write_embedded_index_payload(out, *fragment->index);
                    };
                    const spqr_partition_index::ShardCounts counts{
                        range.node_count, range.edge_count, 1, fragment->blocks};
                    const std::uint64_t shard_index = writer.shards().size();
                    std::unique_ptr<spqrv::SpqrViewStreamWriter> stream;
                    if (publish_full_index)
                    {
                        stream =
                            add_unbound_spqr_view_section(writer, shard_index, fragment->spqr_view);
                    }
                    if (range.identity_mapping)
                    {
                        writer.add_identity_shard(counts, write_payload);
                    }
                    else
                    {
                        writer.add_shard(counts, component_nodes(partition, range),
                                         range.node_count, write_payload);
                    }
                    fragment->index.reset();
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "after raw shard write");
                    }
                    if (publish_full_index)
                    {
                        bind_spqr_view_section_for_last_shard(writer, shard_index, *stream);
                        stream.reset();
                        if (raw_binding)
                        {
                            add_owned_validated_topology_view_section_for_last_shard(
                                writer, shard_index, fragment->topology_view,
                                *fragment->raw_projection);
                            fragment->require_raw_projection_owner(*raw_binding,
                                                                   "after raw TOPOLOGY write");
                        }
                        else
                        {
                            add_topology_view_section_for_last_shard(writer, shard_index,
                                                                     fragment->topology_view);
                        }
                    }
                    if (build_dir_spqr)
                    {
                        const DirSpqrSuperbubbleHook *component_dir_hook =
                            top_view_state ? top_view_state->dir_hook() : dir_sb_hook;
                        maybe_add_dir_spqr_section_for_last_shard(
                            writer, graph, partition, current, child_threads, view,
                            raw_binding ? &*fragment->raw_projection : nullptr, component_dir_hook,
                            publish_full_index, nullptr, nullptr, progress);
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(*raw_binding,
                                                               "after DIRSPQR hook/finalize");
                    }
                    if (top_view_state != nullptr)
                    {
                        top_view_catalogue->append(top_view_state->finalize());
                    }
                    if (raw_binding)
                    {
                        fragment->require_raw_projection_owner(
                            *raw_binding, "after DIRSPQR hook/finalize and TOPVIEW finalize");
                    }
                    shard_nodes.push_back(range.node_count);
                    oriented_shards.push_back(static_cast<std::uint8_t>((range.root & 1u) == 0));
                }
            }
        }

        if (progress)
            progress->set_phase_deferred("write_spqri_payload");
        if (publish_full_index && graph_profile_is_oriented_bidirected(view))
        {
            if (oriented_shards.size() != writer.shards().size())
            {
                throw std::runtime_error("oriented shard selection count mismatch");
            }
            writer.add_section(spqr_partition_index::oriented_shards_section_type, oriented_shards);
        }
        if (publish_full_index && !manifest.blocks.empty())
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
        if (metadata_emission == MetadataEmission::InlineGraph)
        {
            const bool has_haplotype_evidence =
                !graph.haplotype_paths.empty() && !graph.haplotype_steps.empty();
            writer.add_section(spqr_partition_index::global_node_names_section_type,
                               [&](std::ostream &out)
                               { spqr_partition_index::write_global_node_names(out, graph); });
            if (has_haplotype_evidence)
            {
                writer.add_section(
                    spqr_partition_index::global_haplotypes_section_type, [&](std::ostream &out)
                    { spqr_partition_index::write_global_haplotypes(out, graph, threads); });
            }
        }
        writer.set_global_counts(global);
    }

    static bool has_complete_gfa_haplotype_evidence(const gfa_wide::Graph &graph)
    {
        if (graph.haplotype_paths.empty() != graph.haplotype_steps.empty())
        {
            throw std::runtime_error(
                "partitioned SPQRI haplotype paths and steps must be present together");
        }
        return !graph.haplotype_paths.empty();
    }

    class DiscardStreamBuffer final : public std::streambuf
    {
      protected:
        std::streamsize xsputn(const char *, std::streamsize count) override { return count; }

        int_type overflow(int_type value) override { return traits_type::not_eof(value); }
    };

    class StreamedGfaIndex final : public gfa_wide::private_detail::PresenceOnlyReceiver
    {
      public:
        explicit StreamedGfaIndex(const std::string &output_path)
            : writer_(output_path, {}), scratch_(output_path), presence_(presence_options(scratch_))
        {
        }

        gfa_wide::private_detail::GfaPresenceOnly read(const std::string &path,
                                                       gfa_wide::ReadProgress progress)
        {
            // begin() opens and complete() closes the section, and a declined layout writes nothing
            auto source = gfa_wide::private_detail::read_mmap_presence_only_deferred_names(
                path, 1u, *this, progress,
                [](gfa_wide::private_detail::PresenceOnlyReceiver &receiver,
                   std::uint64_t record, const std::uint64_t *nodes,
                   const std::uint8_t *reverse, std::size_t count)
                {
                    static_cast<StreamedGfaIndex &>(receiver).steps(record, nodes, reverse,
                                                                   count);
                });
            if (source.streamed && !globhaps_closed_)
                throw std::logic_error("streaming GLOBHAPS section was not closed");
            return source;
        }

        bool begin(const gfa_wide::Graph &graph, const std::vector<gfa_wide::HaplotypePath> &paths,
                   std::uint64_t source_steps) override
        {
            using Haplotypes = happosts::private_detail::StreamingGlobalHaplotypesV4;
            if (!Haplotypes::can_write(graph) || !presence_.begin(graph, paths, source_steps))
                return false;
            // When paths come only from GFA W lines, the haplotype section is written first. Otherwise names come first
            const bool w_only =
                std::all_of(paths.begin(), paths.end(),
                            [](const gfa_wide::HaplotypePath &path) { return path.kind == 'W'; });
            if (presence_.packed_events() || !w_only)
            {
                writer_.add_section(
                    spqr_partition_index::global_node_names_section_type,
                    [&](std::ostream &out) {
                        globnam_digest_.emplace(
                            happosts::write_global_node_names_with_receipt(out, graph).digest());
                    });
            }
            haplotypes_.emplace(
                writer_.begin_section(spqr_partition_index::global_haplotypes_section_type));
            if (!haplotypes_->begin(graph, paths, source_steps))
                throw std::logic_error("streaming GLOBHAPS admission changed");
            return true;
        }

        void step(std::uint64_t record, std::uint64_t node, std::uint8_t reverse) override
        {
            presence_.step(record, node, reverse);
            haplotypes_->step(record, node, reverse);
        }

        void steps(std::uint64_t record, const std::uint64_t *nodes,
                   const std::uint8_t *reverse, std::size_t count)
        {
            presence_.steps(record, nodes, reverse, count);
            haplotypes_->steps(record, nodes, reverse, count);
        }

        void complete(std::uint64_t records, std::uint64_t source_steps) override
        {
            presence_.complete(records, source_steps);
            haplotypes_->complete(records, source_steps);
            writer_.end_section();
            globhaps_closed_ = true;
        }

        spqr_partition_index::Writer &writer() noexcept { return writer_; }
        std::uint64_t source_steps() const noexcept { return presence_.source_steps(); }
        bool packed_presence() const noexcept { return presence_.packed_events(); }
        const std::optional<happosts::Sha256Digest> &prewritten_globnam_digest() const noexcept
        {
            return globnam_digest_;
        }

        happosts::Prepared prepare(const gfa_wide::Graph &graph) { return presence_.finish(graph); }

        happosts::GlobalHaplotypesReceipt receipt(const gfa_wide::Graph &graph,
                                                  const happosts::Prepared &postings) const
        {
            return haplotypes_->receipt(graph, postings);
        }

      private:
        static happosts::BuildOptions presence_options(const OutputSiblingScratch &scratch)
        {
            happosts::BuildOptions options;
            options.scratch_directory = scratch.path();
            options.capture_canonical_name_namespace = true;
            return options;
        }

        spqr_partition_index::Writer writer_;
        OutputSiblingScratch scratch_;
        happosts::private_detail::StreamingDensePresence presence_;
        std::optional<happosts::private_detail::StreamingGlobalHaplotypesV4> haplotypes_;
        std::optional<happosts::Sha256Digest> globnam_digest_;
        bool globhaps_closed_ = false;
    };

    static std::unique_ptr<topvw::CanonicalNameNamespaceStorage> write_gfa_partition_metadata(
        spqr_partition_index::Writer &writer, const gfa_wide::Graph &graph,
        const std::string &output_path, std::uint32_t threads, bool build_top_view,
        const spqr_partition_index::SourceCarrierMetadata *source_carriers = nullptr,
        StreamedGfaIndex *streamed = nullptr)
    {
        using Clock = std::chrono::steady_clock;
        const auto metadata_started = Clock::now();
        auto metadata_seconds_since = [](Clock::time_point point)
        { return std::chrono::duration<double>(Clock::now() - point).count(); };
        const auto log_metadata_phase = [&](const char *label, Clock::time_point point)
        {
            std::cerr << "[spqri-meta] " << label << " in " << metadata_seconds_since(point)
                      << " s; total " << metadata_seconds_since(metadata_started) << " s\n";
        };

        const bool has_haplotypes = has_complete_gfa_haplotype_evidence(graph);
        // store the empty profile table too, so queries without paths give Unknown

        const bool capture_names =
            build_top_view || (graph.node_count() != 0u &&
                               graph.node_count() <= std::numeric_limits<std::uint32_t>::max());
        std::optional<OutputSiblingScratch> scratch;
        happosts::BuildOptions options;
        options.capture_canonical_name_namespace = capture_names;
        auto prepare_started = Clock::now();
        auto postings = [&]
        {
            if (streamed)
                return streamed->prepare(graph);
            const auto logical = spqr_partition_index::logical_haplotypes::private_detail::
                group_explicit_source_profiles(graph);
            log_metadata_phase("logical haplotypes grouped", metadata_started);
            scratch.emplace(output_path);
            options.scratch_directory = scratch->path();
            prepare_started = Clock::now();
            return happosts::prepare(graph, logical, options);
        }();
        log_metadata_phase("haplotype postings prepared", prepare_started);

        std::optional<happosts::CanonicalNameNamespaceAuthority> standalone_authority;
        if (capture_names && postings.encoding() == happosts::Encoding::empty_implicit_zero)
        {
            standalone_authority.emplace(
                happosts::make_canonical_name_namespace_authority(graph, options));
        }

        std::optional<happosts::GlobalNodeNamesReceipt> globnam;
        const auto globnam_started = Clock::now();
        const auto write_globnam = [&](std::ostream &out)
        {
            if (standalone_authority)
            {
                globnam.emplace(happosts::write_global_node_names_with_receipt(
                    out, graph, *standalone_authority));
            }
            else
            {
                globnam.emplace(
                    happosts::write_global_node_names_with_receipt(out, graph, postings));
            }
        };
        if (streamed && streamed->prewritten_globnam_digest())
        {
            // names came first, so compute the digest on the final graph and check it matches
            DiscardStreamBuffer discard_buffer;
            std::ostream discard(&discard_buffer);
            write_globnam(discard);
            if (!globnam.has_value() || !discard ||
                globnam->digest() != *streamed->prewritten_globnam_digest())
            {
                throw std::runtime_error("streamed GLOBNAME differs from the final graph names");
            }
        }
        else
        {
            writer.add_section(spqr_partition_index::global_node_names_section_type, write_globnam);
        }
        if (!globnam.has_value())
        {
            throw std::runtime_error("GLOBNAM receipt was not emitted");
        }
        log_metadata_phase("GLOBNAME written", globnam_started);

        std::optional<happosts::GlobalHaplotypesReceipt> globhaps;
        if (streamed)
        {
            globhaps.emplace(streamed->receipt(graph, postings));
        }
        else if (has_haplotypes)
        {
            const auto globhaps_started = Clock::now();
            writer.add_section(spqr_partition_index::global_haplotypes_section_type,
                               [&](std::ostream &out)
                               {
                                   globhaps.emplace(happosts::write_global_haplotypes_with_receipt(
                                       out, graph, postings, threads));
                               });
            if (!globhaps.has_value())
            {
                throw std::runtime_error("GLOBHAPS receipt was not emitted");
            }
            log_metadata_phase("GLOBHAPS written", globhaps_started);
        }

        if (source_carriers != nullptr)
        {
            const auto carrier_started = Clock::now();
            const auto &binding = source_carriers->bindings();
            if (!globhaps || binding.graph_nodes != graph.node_count() ||
                binding.physical_records != graph.haplotype_paths.size() ||
                binding.source_steps != graph.haplotype_steps.size())
                throw std::runtime_error("CARRMETA source/graph metadata binding differs");
            writer.add_section(spqr_partition_index::source_carrier_metadata_section_type,
                               [&](std::ostream &out)
                               {
                                   // reuse the digests the writers already computed, and don't write the haplotypes twice
                                   spqr_partition_index::write_source_carrier_metadata(
                                       out, *source_carriers, globnam->digest(),
                                       globhaps->digest());
                               });
            log_metadata_phase("CARRMETA written", carrier_started);
        }

        const auto happosts_write_started = Clock::now();
        writer.add_section(spqr_partition_index::haplotype_postings_section_type,
                           [&](std::ostream &out)
                           { postings.write(out, *globnam, globhaps ? &*globhaps : nullptr); });
        log_metadata_phase("haplotype postings written", happosts_write_started);

        std::unique_ptr<topvw::CanonicalNameNamespaceStorage> storage;
        if (capture_names)
        {
            happosts::CanonicalNameNamespaceAuthority authority;
            if (standalone_authority)
            {
                authority = std::move(*standalone_authority);
            }
            else
            {
                authority = std::move(postings).take_canonical_name_namespace_authority(*globnam);
            }
            if (!authority.valid() || authority.has_projection_binding())
            {
                throw std::logic_error("GFA TOPVIEW namespace authority binding changed");
            }
            storage = std::make_unique<topvw::CanonicalNameNamespaceStorage>(std::move(authority));
            if (graph.node_count() <= std::numeric_limits<std::uint32_t>::max())
            {
                writer.add_section(topvw::canonical_names_section_type,
                                   [&](std::ostream &out) { storage->write_generic_index(out); });
            }
            if (!build_top_view)
                storage.reset();
        }
        // Free the mmap scratch memory before building components and SPQR trees
        postings = happosts::Prepared();
        log_metadata_phase("metadata finalized", metadata_started);
        return storage;
    }

    struct PreparedGfaTopViewMetadata
    {
        happosts::PreparedProfileView profiles;
        std::unique_ptr<topvw::CanonicalNameNamespaceStorage> names;
        std::unique_ptr<happosts::Prepared> retained_postings;
    };

    static PreparedGfaTopViewMetadata prepare_gfa_top_view_metadata_in_memory(
        const gfa_wide::Graph &graph, const std::string &scratch_anchor_path,
        bool retain_serialization_state = false,
        const TransientLogicalHaplotypeConsumer *logical_haplotype_consumer = nullptr,
        happosts::private_detail::StreamingDensePresence *streamed_presence = nullptr)
    {
        std::optional<spqr_partition_index::logical_haplotypes::LogicalHaplotypePartition> logical;
        if (streamed_presence)
        {
            if (!streamed_presence->completed() ||
                (logical_haplotype_consumer && *logical_haplotype_consumer))
                throw std::logic_error("invalid streamed presence metadata consumer");
        }
        else
        {
            (void)has_complete_gfa_haplotype_evidence(graph);
            logical.emplace(spqr_partition_index::logical_haplotypes::private_detail::
                                group_explicit_source_profiles(graph));
            if (logical_haplotype_consumer && *logical_haplotype_consumer)
                (*logical_haplotype_consumer)(graph, *logical);
        }

        OutputSiblingScratch scratch(scratch_anchor_path);
        happosts::BuildOptions options;
        options.scratch_directory = scratch.path();
        options.capture_canonical_name_namespace = true;
        auto postings = streamed_presence ? streamed_presence->finish(graph)
                                          : happosts::prepare(graph, *logical, options);

        std::optional<happosts::CanonicalNameNamespaceAuthority> standalone_authority;
        if (postings.encoding() == happosts::Encoding::empty_implicit_zero)
        {
            standalone_authority.emplace(
                happosts::make_canonical_name_namespace_authority(graph, options));
        }

        // write to a null stream just to get the digest of the name section
        DiscardStreamBuffer discard_buffer;
        std::ostream discard(&discard_buffer);
        std::optional<happosts::GlobalNodeNamesReceipt> globnam;
        if (standalone_authority)
        {
            globnam.emplace(happosts::write_global_node_names_with_receipt(discard, graph,
                                                                           *standalone_authority));
        }
        else
        {
            globnam.emplace(
                happosts::write_global_node_names_with_receipt(discard, graph, postings));
        }
        if (!globnam.has_value() || !discard)
        {
            throw std::runtime_error("direct TOPVIEW GLOBNAME fingerprint was not sealed");
        }

        PreparedGfaTopViewMetadata result;
        result.profiles = postings.profile_view();
        happosts::CanonicalNameNamespaceAuthority authority;
        if (standalone_authority)
        {
            authority = std::move(*standalone_authority);
        }
        else
        {
            authority = std::move(postings).take_canonical_name_namespace_authority(*globnam);
        }
        if (!authority.valid() || authority.has_projection_binding())
        {
            throw std::logic_error("direct GFA TOPVIEW namespace authority binding changed");
        }
        result.names = std::make_unique<topvw::CanonicalNameNamespaceStorage>(std::move(authority));
        if (retain_serialization_state)
            result.retained_postings = std::make_unique<happosts::Prepared>(std::move(postings));
        return result;
    }

    struct NativeStructuralReady::Impl
    {
        struct Shard
        {
            std::unique_ptr<PreparedWideQueryComponent> wide_query;
            std::unique_ptr<PreparedWideSerializationComponent> wide_serialization;
            std::size_t component_index = 0u;
            std::vector<std::uint64_t> mapping;
            topov::TopologyViewData topology_data;
            std::optional<topov::MappedTopologyView> topology;
            std::vector<spqrv::SpqrTreeBlockData> trees;
            std::unique_ptr<splitv::SplitViewData> directed_data;
            std::optional<splitv::ValidatedSplitViewData> directed_validated;
        };
        gfa_wide::Graph names;
        happosts::PreparedProfileView profiles;
        std::unique_ptr<happosts::Prepared> retained_postings;
        std::unique_ptr<topvw::CanonicalNameNamespaceStorage> canonical_names;
        std::vector<std::unique_ptr<Shard>> shards;
        std::unique_ptr<gfa_wide::Partition> serialization_partition;
        NativeStructuralReadyCertificate certificate;
    };

    NativeStructuralReady::NativeStructuralReady() = default;
    NativeStructuralReady::~NativeStructuralReady() = default;
    NativeStructuralReady::NativeStructuralReady(NativeStructuralReady &&) noexcept = default;
    NativeStructuralReady &
    NativeStructuralReady::operator=(NativeStructuralReady &&) noexcept = default;

    bool NativeStructuralReady::valid() const noexcept
    {
        return impl_ != nullptr;
    }

    const NativeStructuralReady::Impl &NativeStructuralReady::require_impl() const
    {
        if (!impl_)
            throw std::logic_error("native structural ready owner is empty");
        return *impl_;
    }

    const NativeStructuralReadyCertificate &NativeStructuralReady::certificate() const
    {
        return require_impl().certificate;
    }

    const gfa_wide::Graph &NativeStructuralReady::graph_names() const
    {
        return require_impl().names;
    }

    const happosts::PreparedProfileView &NativeStructuralReady::profiles() const
    {
        return require_impl().profiles;
    }

    const topvw::CanonicalNameNamespaceStorage &NativeStructuralReady::canonical_names() const
    {
        return *require_impl().canonical_names;
    }

    std::size_t NativeStructuralReady::shard_count() const
    {
        return require_impl().shards.size();
    }

    const topov::MappedTopologyView &NativeStructuralReady::topology(std::size_t shard) const
    {
        const auto &owner = *require_impl().shards.at(shard);
        if (owner.wide_serialization)
            throw std::logic_error(
                "wide serialization owner exposes WBSPQR columns, not a query topology view");
        return owner.wide_query ? *owner.wide_query->topology : *owner.topology;
    }

    spqrv::BorrowedSpqrTree NativeStructuralReady::raw_tree(std::size_t shard,
                                                            std::uint32_t block) const
    {
        const auto &owner = *require_impl().shards.at(shard);
        if (owner.wide_query && owner.wide_query->trees.find(block) == nullptr)
            return {};
        const auto &tree =
            owner.wide_query ? owner.wide_query->trees.at(block) : owner.trees.at(block);
        if (tree.block != block)
            throw std::logic_error("native structural block order changed");
        if (tree.node_types.empty())
            return {};
        return spqrv::BorrowedSpqrTree::bind_owned(tree);
    }

    splitv::SplitView NativeStructuralReady::directed(std::size_t shard) const
    {
        const auto &owner = *require_impl().shards.at(shard);
        if (!owner.directed_validated)
            throw std::logic_error("native structural directed state was not requested");
        return splitv::SplitView::bind_owned(*owner.directed_validated);
    }

    void NativeStructuralReady::write_partitioned(const std::string &path,
                                                  std::uint32_t threads) const
    {
        const auto &owner = require_impl();
        const auto &cert = owner.certificate;
        if (!owner.retained_postings || !cert.structural_bindings_validated ||
            !cert.include_directed || threads == 0u)
            throw std::logic_error(
                "partitioned serialization requires retained complete raw/directed state");
        spqr_partition_index::Writer writer(
            path, {cert.graph_nodes, cert.graph_edges, cert.graph_components, cert.raw_blocks});
        std::optional<happosts::GlobalNodeNamesReceipt> names_receipt;
        writer.add_section(spqr_partition_index::global_node_names_section_type,
                           [&](std::ostream &out)
                           {
                               names_receipt.emplace(happosts::write_global_node_names_with_receipt(
                                   out, owner.names, *owner.retained_postings));
                           });
        std::optional<happosts::GlobalHaplotypesReceipt> haps_receipt;
        if (!owner.names.haplotype_paths.empty())
        {
            writer.add_section(spqr_partition_index::global_haplotypes_section_type,
                               [&](std::ostream &out)
                               {
                                   haps_receipt.emplace(
                                       happosts::write_global_haplotypes_with_receipt(
                                           out, owner.names, *owner.retained_postings, threads));
                               });
        }
        writer.add_section(spqr_partition_index::haplotype_postings_section_type,
                           [&](std::ostream &out) {
                               owner.retained_postings->write(
                                   out, *names_receipt, haps_receipt ? &*haps_receipt : nullptr);
                           });
        writer.add_section(topvw::canonical_names_section_type, [&](std::ostream &out)
                           { owner.canonical_names->write_generic_index(out); });
        spqr_partition_index::BlockCutManifest manifest;
        std::vector<std::uint8_t> manifest_degrees;
        std::vector<std::uint64_t> shard_nodes;
        for (const auto &shard_ptr : owner.shards)
        {
            const auto &shard = *shard_ptr;
            const auto id = writer.shards().size();
            if (shard.wide_serialization)
            {
                if (!owner.serialization_partition)
                    throw std::logic_error("wide serialization source owner missing");
                const auto &wide = *shard.wide_serialization;
                const auto &partition = *owner.serialization_partition;
                const auto &component = partition.components.at(shard.component_index);
                writer.add_section(spqr_partition_index::wide_graph_component_section_type,
                                   [&](std::ostream &out)
                                   {
                                       spqr_partition_index::write_wide_graph_component(
                                           out, partition, component, wide.forest.cut_vertices,
                                           cert.graph_nodes);
                                   });
                const auto block_base = manifest.blocks.size();
                const auto incidence_base = manifest.incidences.size();
                for (const auto &c : wide.forest.manifest.components)
                    manifest.components.push_back({block_base + c.first_block, c.block_count});
                for (const auto &c : wide.forest.manifest.cuts)
                    manifest.cuts.push_back(
                        {c.global_node, incidence_base + c.first_incidence, c.incidence_count});
                for (const auto &i : wide.forest.manifest.incidences)
                    manifest.incidences.push_back({block_base + i.block, i.local_node});
                manifest_degrees.insert(manifest_degrees.end(),
                                        wide.forest.manifest_degrees.begin(),
                                        wide.forest.manifest_degrees.end());
                for (std::size_t b = 0; b < wide.payloads.size(); ++b)
                {
                    const auto &payload = wide.payloads[b];
                    const auto &block = wide.forest.blocks[b];
                    const auto physical_id = writer.shards().size();
                    const bool trivial = static_cast<bool>(wide.trivial_topologies[b]);
                    if (trivial == static_cast<bool>(payload))
                        throw std::logic_error("retained wide block tree/trivial binding changed");
                    const spqr_partition_index::ShardCounts counts{
                        block.graph.source_node_count, block.graph.source_edge_count, 1u, 1u};
                    const auto write = [&](std::ostream &out)
                    {
                        if (payload)
                            payload->write(out);
                    };
                    if (block.identity_mapping)
                        writer.add_identity_shard(counts, write);
                    else
                        writer.add_shard(counts, block.local_to_global, write);
                    if (trivial)
                    {
                        const auto &descriptor = writer.shards().back();
                        writer.add_section(spqrv::spqr_view_section_type,
                                           [&](std::ostream &out)
                                           {
                                               spqrv::SpqrViewStreamWriter stream(
                                                   out, physical_id, descriptor.offset,
                                                   descriptor.size, 1u);
                                               const auto tree = make_empty_spqr_view_block(0u);
                                               stream.append(tree);
                                               stream.finish();
                                           });
                        auto topology_data = *wide.trivial_topologies[b];
                        add_topology_view_section_for_last_shard(writer, physical_id,
                                                                 topology_data);
                    }
                    shard_nodes.push_back(counts.nodes);
                    manifest.blocks.push_back(
                        {physical_id,
                         trivial ? 0u : spqr_partition_index::block_cut_wide_spqr_flag});
                }
                continue;
            }
            if (shard.wide_query)
                throw std::logic_error("query-only wide owner cannot be serialized");
            const auto counts = shard.topology->counts();
            writer.add_shard({counts.nodes, counts.edges, counts.components, counts.blocks},
                             shard.mapping, [](std::ostream &) {});
            const auto &descriptor = writer.shards().back();
            writer.add_section(spqrv::spqr_view_section_type,
                               [&](std::ostream &out)
                               {
                                   spqrv::SpqrViewStreamWriter stream(out, id, descriptor.offset,
                                                                      descriptor.size,
                                                                      shard.trees.size());
                                   for (const auto &tree : shard.trees)
                                       stream.append(tree);
                                   stream.finish();
                               });
            add_owned_validated_topology_view_section_for_last_shard(
                writer, id, shard.topology_data, *shard.topology);
            writer.add_section(splitv::dir_spqr_section_type,
                               [&](std::ostream &out)
                               {
                                   splitv::write_split_tree_view_validated_bound(
                                       out, *shard.directed_validated, descriptor.offset,
                                       descriptor.size);
                               });
            shard_nodes.push_back(counts.nodes);
        }
        if (!manifest.blocks.empty())
        {
            manifest.validate(cert.graph_nodes, shard_nodes);
            writer.add_section(spqr_partition_index::block_cut_section_type,
                               [&](std::ostream &out) { manifest.write(out); });
            writer.add_section(spqr_partition_index::block_cut_degrees_section_type,
                               manifest_degrees);
        }
        writer.finish();
    }

    NativeStructuralReady
    build_native_gfa_structural_ready(const NativeStructuralReadyRequest &request,
                                      std::unique_ptr<gfa_wide::Graph> parsed_graph,
                                      std::unique_ptr<gfa_wide::Partition> prepared_partition)
    {
        if (prepared_partition && !parsed_graph)
            throw std::invalid_argument("prepared partition requires its owned source graph");
        if (request.input_path.empty() || request.scratch_anchor_path.empty() ||
            request.threads == 0u ||
            request.threads > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
        {
            throw std::invalid_argument(
                "native structural ready requires GFA, scratch anchor and positive threads");
        }
        if (!detail::ends_with_case_insensitive(request.input_path, ".gfa") &&
            !detail::ends_with_case_insensitive(request.input_path, ".gfa1") &&
            !detail::ends_with_case_insensitive(request.input_path, ".gfa2") &&
            !((request.retain_serialization_state || parsed_graph) &&
              detail::ends_with_case_insensitive(request.input_path, ".gbz")))
        {
            throw std::invalid_argument(
                "native structural ready requires GFA (or GBZ for owned serialization)");
        }
        struct stat input_stat
        {
        };
        if (::stat(request.input_path.c_str(), &input_stat) != 0 || !S_ISREG(input_stat.st_mode))
        {
            throw std::invalid_argument("native structural ready input must be a regular GFA file");
        }

        NativeStructuralReady ready;
        ready.impl_ = std::make_unique<NativeStructuralReady::Impl>();
        auto &owner = *ready.impl_;
        auto &certificate = owner.certificate;
        certificate.include_haplotypes = request.include_haplotypes;
        certificate.include_directed = request.include_directed;
        {
            std::unique_ptr<OutputSiblingScratch> streamed_scratch;
            std::unique_ptr<happosts::private_detail::StreamingDensePresence> streamed_presence;
            const bool private_stream_scope =
                !parsed_graph && request.include_haplotypes &&
                !request.retain_serialization_state && request.threads == 1u &&
                !detail::ends_with_case_insensitive(request.input_path, ".gbz");
            // on the heap so its address does not change
            if (private_stream_scope)
            {
                streamed_scratch =
                    std::make_unique<OutputSiblingScratch>(request.scratch_anchor_path);
                happosts::BuildOptions options;
                options.scratch_directory = streamed_scratch->path();
                options.capture_canonical_name_namespace = true;
                streamed_presence =
                    std::make_unique<happosts::private_detail::StreamingDensePresence>(options);
                auto parsed = gfa_wide::private_detail::read_mmap_presence_only_deferred_names(
                    request.input_path, request.threads, *streamed_presence);
                owner.names = std::move(parsed.topology);
                if (!parsed.streamed)
                {
                    streamed_presence.reset();
                    streamed_scratch.reset();
                }
                else
                    std::cerr << "[spqri-meta] streaming dense presence; source_steps="
                              << streamed_presence->source_steps()
                              << " physical_step_arrays=not_materialized presence="
                              << (streamed_presence->packed_events() ? "packed_events"
                                                                     : "dense_matrix")
                              << '\n';
            }
            else
            {
                owner.names = parsed_graph ? std::move(*parsed_graph)
                              : detail::ends_with_case_insensitive(request.input_path, ".gbz")
                                  ? GBZParser::parse_owned_wide_file(
                                        request.input_path, static_cast<int>(request.threads),
                                        request.include_haplotypes)
                              : (request.include_haplotypes && !request.retain_serialization_state)
                                  ? gfa_wide::read_mmap_for_haplotype_presence(request.input_path,
                                                                               request.threads)
                                  : gfa_wide::read_mmap(request.input_path, request.threads,
                                                        request.include_haplotypes);
            }
            auto &graph = owner.names;
            if (graph.node_count() == 0u ||
                graph.node_count() > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::overflow_error(
                    "native structural ready requires a nonempty u32 global namespace");
            }
            certificate.graph_nodes = graph.node_count();
            certificate.graph_edges = graph.edge_count();
            if (!request.include_haplotypes)
            {
                std::vector<gfa_wide::HaplotypePath>().swap(graph.haplotype_paths);
                graph.haplotype_steps.nodes.clear();
                std::vector<std::uint8_t>().swap(graph.haplotype_steps.reverse);
            }
            // compute profile digests while paths and edges are both still here
            auto metadata = prepare_gfa_top_view_metadata_in_memory(
                graph, request.scratch_anchor_path, request.retain_serialization_state, nullptr,
                streamed_presence.get());
            owner.retained_postings = std::move(metadata.retained_postings);
            owner.profiles = std::move(metadata.profiles);
            owner.canonical_names = std::move(metadata.names);
            if (!owner.profiles.valid() || !owner.canonical_names ||
                owner.profiles.counts().graph_nodes != graph.node_count() ||
                owner.canonical_names->view().graph_nodes() != graph.node_count())
            {
                throw std::runtime_error("native structural names/profiles binding");
            }
            certificate.canonical_names = owner.canonical_names->view().canonical_names();
            certificate.profile_count = owner.profiles.counts().profile_count;
            certificate.eligible_groups = owner.profiles.counts().eligible_groups;

            // free the source paths before partitioning. Only the haplotype section needs them
            if (!request.retain_serialization_state)
            {
                std::vector<gfa_wide::HaplotypePath>().swap(graph.haplotype_paths);
                graph.haplotype_steps.nodes.clear();
                std::vector<std::uint8_t>().swap(graph.haplotype_steps.reverse);
            }

            auto partition =
                prepared_partition
                    ? std::move(*prepared_partition)
                    : gfa_wide::partition_connected_releasing_edges(graph, request.threads);
            for (const auto &component : partition.components)
            {
                if (!component.uses_u32_local_ids && !request.retain_serialization_state &&
                    component.edge_count >= UINT32_MAX)
                    throw std::overflow_error(
                        "native retained structural facade requires u32 edge IDs; use the ordinary 64-bit-edge source query");
                if (!component.uses_u32_local_ids && request.allow_wide_components &&
                    (request.retain_serialization_state || !request.include_directed))
                    continue;
                if (!component.uses_u32_local_ids ||
                    component.node_count > std::numeric_limits<std::uint32_t>::max() ||
                    component.edge_count > std::numeric_limits<std::uint32_t>::max() ||
                    (request.include_directed && !component_supports_dirspqr(component)))
                {
                    throw std::overflow_error(
                        "native structural component exceeds supported raw/directed u32 ids");
                }
            }
            certificate.isolated_components = partition.isolated_components;
            certificate.graph_components = partition.isolated_components;
            add_count(certificate.graph_components, partition.components.size(),
                      "native structural component count");
            owner.shards.reserve(partition.components.size());
            std::uint64_t shard_edges = 0u;
            std::uint64_t physical_shards = 0u;
            for (std::size_t shard_id = 0; shard_id < partition.components.size(); ++shard_id)
            {
                const auto &component = partition.components[shard_id];
                if (!component.uses_u32_local_ids && request.retain_serialization_state)
                {
                    auto shard = std::make_unique<NativeStructuralReady::Impl::Shard>();
                    shard->component_index = shard_id;
                    shard->wide_serialization =
                        std::make_unique<PreparedWideSerializationComponent>(
                            prepare_wide_serialization_component(graph, partition, shard_id,
                                                                 request.threads));
                    const auto &wide = *shard->wide_serialization;
                    for (const auto &payload : wide.payloads)
                    {
                        if (payload)
                        {
                            add_count(certificate.raw_tree_nodes, payload->tree_node_count,
                                      "serialized wide tree nodes");
                            add_count(certificate.raw_tree_blocks, 1u,
                                      "serialized wide tree count");
                        }
                    }
                    add_count(certificate.raw_blocks, wide.payloads.size(),
                              "serialized wide blocks");
                    add_count(certificate.wide_blocks, wide.payloads.size(),
                              "serialized wide blocks");
                    add_count(certificate.wide_components, 1u, "serialized wide components");
                    if (request.include_directed)
                        add_count(certificate.directed_omitted_wide_components, 1u,
                                  "wide directed omissions");
                    add_count(physical_shards, wide.payloads.size(), "serialized wide shards");
                    add_count(shard_edges, component.edge_count, "serialized wide edge coverage");
                    owner.shards.push_back(std::move(shard));
                    continue;
                }
                if (!component.uses_u32_local_ids)
                {
                    auto shard = std::make_unique<NativeStructuralReady::Impl::Shard>();
                    shard->wide_query = build_wide_query_component(
                        graph, partition, shard_id, request.threads, owner.shards.size());
                    const auto &query = *shard->wide_query;
                    for (const auto &tree : query.trees)
                    {
                        add_count(certificate.raw_tree_nodes, tree.node_types.size(),
                                  "native wide tree nodes");
                        if (!tree.node_types.empty())
                            add_count(certificate.raw_tree_blocks, 1u, "native wide tree blocks");
                    }
                    add_count(certificate.raw_blocks, query.trees.size(), "native wide blocks");
                    add_count(certificate.wide_blocks, query.trees.size(), "native wide blocks");
                    add_count(certificate.wide_components, 1u, "native wide components");
                    add_count(shard_edges, component.edge_count, "native wide edge coverage");
                    owner.shards.push_back(std::move(shard));
                    ++physical_shards;
                    continue;
                }
                auto shard = std::make_unique<NativeStructuralReady::Impl::Shard>();
                const auto *mapping = component_nodes(partition, component);
                shard->mapping.assign(mapping,
                                      mapping + checked_size(component.node_count,
                                                             "native structural mapping count"));
                topov::LiveTopologyLogicalBinding binding;
                binding.shard_index = physical_shards;
                binding.global_node_count = graph.node_count();
                binding.counts = {component.node_count, component.edge_count, 1u, 0u};
                binding.local_to_global = {shard->mapping.data(), shard->mapping.size()};
                std::uint64_t expected_blocks = std::numeric_limits<std::uint64_t>::max();
                const SpqrViewStreamBegin begin = [&](std::uint64_t count)
                {
                    if (expected_blocks != std::numeric_limits<std::uint64_t>::max())
                        throw std::logic_error("native structural stream began twice");
                    expected_blocks = count;
                    shard->trees.reserve(checked_size(count, "native structural block count"));
                };
                const SpqrViewStreamAppend append = [&](spqrv::SpqrTreeBlockData &&tree)
                {
                    if (tree.block != shard->trees.size())
                        throw std::logic_error("native structural stream block order");
                    shard->trees.push_back(std::move(tree));
                };
                const LiveTopologyPreparedObserver prepared =
                    [&](const topov::MappedTopologyView &view)
                {
                    if (shard->topology)
                        throw std::logic_error("native topology bound twice");
                    shard->topology.emplace(view);
                };
                std::atomic<std::uint64_t> observations{0u};
                // only checks that each tree is expanded. It keeps nothing
                const LiveSpqrBlockObserver observed = [&](std::uint32_t, std::uint32_t,
                                                           const spqrv::BorrowedSpqrTree *tree,
                                                           const topov::MappedTopologyView &)
                {
                    if (tree != nullptr && (!tree->valid() || tree->compact_backed()))
                        throw std::runtime_error(
                            "native structural observer requires expanded tree columns");
                    observations.fetch_add(1u, std::memory_order_relaxed);
                };
                const auto edge_begin =
                    checked_size(component.edge_begin, "native structural edge begin");
                const auto edge_count =
                    checked_size(component.edge_count, "native structural edge count");
                if (edge_begin > partition.local_sources.size() ||
                    edge_count > partition.local_sources.size() - edge_begin ||
                    partition.local_targets.size() != partition.local_sources.size() ||
                    partition.local_orientations.size() != partition.local_sources.size())
                {
                    throw std::runtime_error("native structural component edge range");
                }
                std::uint64_t block_count = 0u;
                auto unused_index = build_local_index(
                    graph, shard->mapping.data(), checked_u32(component.node_count, "native nodes"),
                    partition.local_sources.data() + edge_begin,
                    partition.local_targets.data() + edge_begin,
                    partition.local_orientations.data() + edge_begin,
                    checked_u32(component.edge_count, "native edges"), request.threads, "raw",
                    false, &block_count, nullptr, &shard->topology_data, nullptr, &begin, &append,
                    true, &observed, &prepared, &binding);
                unused_index.reset();
                if (!shard->topology || expected_blocks != block_count ||
                    shard->trees.size() != block_count || observations.load() != block_count ||
                    shard->topology->blocks().size != block_count)
                {
                    throw std::runtime_error("native structural owner/block count mismatch");
                }
                spqrv::validate_spqr_tree_blocks(physical_shards, shard->trees);
                for (std::size_t b = 0; b < shard->trees.size(); ++b)
                {
                    const auto &data = shard->trees[b];
                    const auto block = shard->topology->blocks().at(b);
                    if (data.node_types.empty())
                    {
                        if (block.node_end - block.node_begin >= 3u &&
                            block.input_edge_end - block.input_edge_begin >= 2u)
                            throw std::runtime_error(
                                "native structural nontrivial block lacks a tree");
                        continue;
                    }
                    const auto tree = spqrv::BorrowedSpqrTree::bind_owned(data);
                    if (!tree.valid() || tree.compact_backed() ||
                        !tree.has_transient_parent_edges() || !tree.has_s_memberships())
                        throw std::runtime_error(
                            "native structural raw tree lacks direct navigation");
                    add_count(certificate.raw_tree_blocks, 1u, "native raw tree count");
                    add_count(certificate.raw_tree_nodes, tree.tree_node_count(),
                              "native raw tree nodes");
                }
                add_count(certificate.raw_blocks, block_count, "native raw block count");
                add_count(certificate.raw_observer_calls, observations.load(),
                          "native observer count");
                if (request.include_directed)
                {
                    shard->directed_data = std::make_unique<splitv::SplitViewData>(
                        build_dir_spqr_component(graph, partition, shard_id, request.threads,
                                                 physical_shards, 0u, 0u, false));
                    shard->directed_validated.emplace(
                        splitv::validate_split_view_data_once(*shard->directed_data));
                    const auto directed = splitv::SplitView::bind_owned(*shard->directed_validated);
                    (void)directed;
                    add_count(certificate.directed_blocks, shard->directed_data->spqr_blocks.size(),
                              "native directed block count");
                    for (const auto &tree : shard->directed_data->spqr_blocks)
                        add_count(certificate.directed_tree_nodes, tree.node_types.size(),
                                  "native directed tree nodes");
                }
                add_count(shard_edges, component.edge_count, "native shard edge sum");
                owner.shards.push_back(std::move(shard));
                ++physical_shards;
            }
            if (shard_edges != certificate.graph_edges)
                throw std::runtime_error("native structural shard edge coverage");
            certificate.shards = physical_shards;
            if (request.retain_serialization_state && certificate.wide_components)
                owner.serialization_partition =
                    std::make_unique<gfa_wide::Partition>(std::move(partition));
            graph.edges = gfa_wide::EdgeColumns{};
            if (!request.retain_serialization_state)
            {
                std::vector<gfa_wide::HaplotypePath>().swap(graph.haplotype_paths);
                graph.haplotype_steps.nodes.clear();
                std::vector<std::uint8_t>().swap(graph.haplotype_steps.reverse);
            }
            std::vector<std::uint64_t>().swap(graph.node_bp_lengths);
            std::vector<std::uint8_t>().swap(graph.node_bp_length_known);
        } // edge arrays and build scratch are freed before writing
        certificate.structural_bindings_validated = true;
        certificate.source_transients_released = !request.retain_serialization_state;
        return ready;
    }

    void build_partitioned_spqri(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                 const std::string &output_path, std::uint32_t threads,
                                 std::uint32_t max_component_workers, std::string_view profile,
                                 bool macro_tree_cache, bool build_dir_spqr,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook, bool build_top_view)
    {
        build_partitioned_spqri(graph, partition, output_path, threads, max_component_workers,
                                profile, macro_tree_cache, build_dir_spqr, dir_sb_hook,
                                build_top_view, nullptr);
    }

    void build_partitioned_spqri(gfa_wide::Graph &graph, gfa_wide::Partition &partition,
                                 const std::string &output_path, std::uint32_t threads,
                                 std::uint32_t max_component_workers, std::string_view profile,
                                 bool macro_tree_cache, bool build_dir_spqr,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook, bool build_top_view,
                                 bfcore::spqr_live::Writer *progress)
    {
        CreationReductionTimeline reduction_timeline(progress);
        const std::string view = canonical_graph_profile(profile);
        if (!graph_profile_is_supported_spqr_tree_profile(view))
        {
            throw std::invalid_argument("unsupported wide SPQR graph profile");
        }
        validate_top_view_configuration(view, build_dir_spqr, dir_sb_hook, build_top_view);
        if (has_complete_gfa_haplotype_evidence(graph))
        {
            throw std::runtime_error(
                "the prepartitioned Graph+Partition SPQRI builder cannot certify "
                "haplotype postings; use the live Graph or GFA-path overload");
        }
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
        std::unique_ptr<topvw::CanonicalNameNamespaceStorage> namespace_storage;
        std::unique_ptr<TopViewCatalogue> top_view_catalogue;
        MetadataEmission metadata_emission = MetadataEmission::InlineGraph;
        if (build_top_view)
        {
            namespace_storage =
                write_gfa_partition_metadata(writer, graph, output_path, threads, true);
            if (namespace_storage == nullptr)
            {
                throw std::logic_error("TOPVIEW namespace was not captured");
            }
            top_view_catalogue = std::make_unique<TopViewCatalogue>(*namespace_storage);
            metadata_emission = MetadataEmission::AlreadyWritten;
        }
        graph.edges.source.clear();
        graph.edges.target.clear();
        std::vector<std::uint8_t>().swap(graph.edges.orientation);
        append_partition_body(writer, graph, partition, global, graph_edges,
                              largest_component_edges, last_wide_component, threads,
                              max_component_workers, view, macro_tree_cache, build_dir_spqr,
                              dir_sb_hook, top_view_catalogue.get(), metadata_emission,
                              PublicationMode::FullIndex, progress);
        if (progress)
            progress->set_phase_deferred("write_spqri_payload");
        if (top_view_catalogue)
            top_view_catalogue->write(writer);
        writer.finish();
    }

    static const char *node_name_mode_label(gfa_wide::NodeNameMode mode) noexcept
    {
        switch (mode)
        {
        case gfa_wide::NodeNameMode::stored:
            return "stored";
        case gfa_wide::NodeNameMode::dense_zero_based:
            return "dense_zero_based";
        case gfa_wide::NodeNameMode::dense_one_based:
            return "dense_one_based";
        case gfa_wide::NodeNameMode::dense_numeric:
            return "dense_numeric";
        }
        return "unknown";
    }

    // one memory line per query, before the first component (bytes are capacities)
    static void log_query_memory_namespace(const gfa_wide::Graph &graph,
                                           const topvw::CanonicalNameNamespaceStorage &names,
                                           const happosts::PreparedProfileView *profiles,
                                           bool bp_released)
    {
        const auto view = names.view();
        const auto footprint = names.owned_footprint();
        std::cerr << "[query-memory-namespace] mode=" << node_name_mode_label(graph.node_name_mode)
                  << " base=";
        if (graph.has_numeric_node_names())
            std::cerr << graph.numeric_name_base();
        else
            std::cerr << "na";
        std::cerr << " N=" << view.graph_nodes() << " C=" << view.canonical_names() << " postings="
                  << (profiles == nullptr ? "na"
                      : profiles->encoding() == happosts::Encoding::empty_implicit_zero
                          ? "empty_implicit_zero"
                          : "profile_dict64")
                  << " rank_bytes=" << footprint.rank_bytes << " raws_bytes=" << footprint.raw_bytes
                  << " offsets_bytes=" << footprint.offset_bytes
                  << " bp_released=" << (bp_released ? 1 : 0) << '\n';
    }

    static void build_partitioned_spqri_from_live_gfa(
        gfa_wide::Graph &graph, const std::string &output_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool build_dir_spqr, const DirSpqrSuperbubbleHook *dir_sb_hook, bool build_top_view,
        PublicationMode publication_mode, const TransientTopViewConsumer *in_memory_consumer,
        const spqr_partition_index::SourceCarrierMetadata *source_carriers = nullptr,
        bfcore::spqr_live::Writer *progress = nullptr,
        const TransientLogicalHaplotypeConsumer *logical_haplotype_consumer = nullptr,
        happosts::private_detail::StreamingDensePresence *streamed_presence = nullptr,
        StreamedGfaIndex *streamed_index = nullptr, bool release_source_node_lengths = false)
    {
        const std::string view = canonical_graph_profile(profile);
        if (!graph_profile_is_supported_spqr_tree_profile(view))
        {
            throw std::invalid_argument("unsupported wide SPQR graph profile");
        }
        validate_top_view_configuration(view, build_dir_spqr, dir_sb_hook, build_top_view);
        if (source_carriers != nullptr && (publication_mode != PublicationMode::FullIndex ||
                                           in_memory_consumer != nullptr || view != "raw"))
            throw std::invalid_argument("CARRMETA requires a full raw structural index");
        const bool direct_in_memory = in_memory_consumer != nullptr;
        if (streamed_presence && (!streamed_presence->completed() || !direct_in_memory ||
                                  view != "raw" || threads != 1u || source_carriers ||
                                  (logical_haplotype_consumer && *logical_haplotype_consumer)))
            throw std::logic_error("streamed presence escaped its private query-only scope");
        if (direct_in_memory && (publication_mode != PublicationMode::TransientTopView ||
                                 !build_top_view || !*in_memory_consumer))
        {
            throw std::invalid_argument("invalid direct in-memory TOPVIEW consumer configuration");
        }
        using Clock = std::chrono::steady_clock;
        const auto phase0 = Clock::now();
        auto seconds_since = [](Clock::time_point point)
        { return std::chrono::duration<double>(Clock::now() - point).count(); };

        const bool has_haplotypes = streamed_index != nullptr || streamed_presence != nullptr ||
                                    has_complete_gfa_haplotype_evidence(graph);
        if (has_haplotypes && graph_profile_is_parallel_subdivided(view))
        {
            throw std::runtime_error(
                "parallel-subdivided GFA cannot certify exact haplotype-step projection");
        }

        if (progress)
            progress->set_phase_deferred("build_analysis_graph");
        // compute the GFA digests while topology and paths are both in memory
        std::optional<spqr_partition_index::Writer> local_writer;
        const spqr_partition_index::GlobalCounts counts{graph.node_count(), 0, 0, 0};
        if (!streamed_index)
            local_writer.emplace(output_path, counts);
        auto &writer = streamed_index ? streamed_index->writer() : *local_writer;
        if (streamed_index)
            writer.set_global_counts(counts);
        std::optional<PreparedGfaTopViewMetadata> direct_metadata;
        std::unique_ptr<topvw::CanonicalNameNamespaceStorage> namespace_storage;
        if (direct_in_memory)
        {
            direct_metadata.emplace(prepare_gfa_top_view_metadata_in_memory(
                graph, output_path, false, logical_haplotype_consumer, streamed_presence));
            namespace_storage = std::move(direct_metadata->names);
        }
        else
        {
            namespace_storage =
                write_gfa_partition_metadata(writer, graph, output_path, threads, build_top_view,
                                             source_carriers, streamed_index);
        }
        std::unique_ptr<TopViewCatalogue> top_view_catalogue;
        if (build_top_view)
        {
            if (namespace_storage == nullptr)
            {
                throw std::logic_error("TOPVIEW namespace was not captured");
            }
            top_view_catalogue = std::make_unique<TopViewCatalogue>(*namespace_storage);
        }
        std::cerr << "[spqri] metadata sections sealed in " << seconds_since(phase0) << " s\n";
        // metadata is done, and the query only needs names and profiles, so free the paths
        if (has_haplotypes)
        {
            std::vector<gfa_wide::HaplotypePath>().swap(graph.haplotype_paths);
            graph.haplotype_steps.nodes.clear();
            std::vector<std::uint8_t>().swap(graph.haplotype_steps.reverse);
        }
        if (release_source_node_lengths)
        {
            // metadata is done with the bp lengths, so free them (only when the caller asks)
            const std::uint64_t released_bytes =
                std::uint64_t{graph.node_bp_lengths.capacity()} * sizeof(std::uint64_t) +
                std::uint64_t{graph.node_bp_length_known.capacity()};
            std::vector<std::uint64_t>().swap(graph.node_bp_lengths);
            std::vector<std::uint8_t>().swap(graph.node_bp_length_known);
            std::cerr << "[spqri] source node lengths released bp_released=1 bytes="
                      << released_bytes << '\n';
        }
        const auto partition_started = Clock::now();
        if (progress)
            progress->set_phase_deferred("build_analysis_graph");
        auto partition = gfa_wide::partition_connected_releasing_edges(graph, threads);
        std::cerr << "[spqri] graph partitioned in " << seconds_since(partition_started) << " s\n";
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        if (std::getenv("BF_DIAGNOSTIC_FORCE_WIDE") != nullptr)
        {
            if (partition.components.empty() || partition.components.size() > 3u ||
                graph.node_count() > 5000000u || partition.local_sources.size() > 5000000u)
                throw std::logic_error("forced diagnostic outside bounded component domain");
            const auto *requested = std::getenv("BF_DIAGNOSTIC_FORCE_COMPONENT_INDEX");
            const auto index = requested ? std::stoull(requested) : 0u;
            auto &c = partition.components.at(index);
            if (!c.uses_u32_local_ids)
                throw std::logic_error("fixture already wide");
            partition.wide_edge_indices.resize(partition.local_sources.size());
            for (std::size_t e = 0; e < partition.local_sources.size(); ++e)
            {
                partition.wide_edge_indices.source[e] = partition.local_sources[e];
                partition.wide_edge_indices.target[e] = partition.local_targets[e];
                partition.wide_edge_indices.orientation[e] = partition.local_orientations[e];
            }
            c.uses_u32_local_ids = false;
            if (partition.components.size() == 1u)
            {
                std::vector<std::uint32_t>().swap(partition.local_sources);
                std::vector<std::uint32_t>().swap(partition.local_targets);
                std::vector<std::uint8_t>().swap(partition.local_orientations);
            }
            std::cerr << "[diagnostic-memory] forced_wide_single_bounded_component=1 index="
                      << index << "\n";
        }
#endif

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

        if (top_view_catalogue)
        {
            log_query_memory_namespace(graph, *namespace_storage,
                                       direct_metadata ? &direct_metadata->profiles : nullptr,
                                       release_source_node_lengths);
        }
        const auto body_started = Clock::now();
        append_partition_body(writer, graph, partition, global, graph_edges,
                              largest_component_edges, last_wide_component, threads,
                              max_component_workers, view, macro_tree_cache, build_dir_spqr,
                              dir_sb_hook, top_view_catalogue.get(),
                              MetadataEmission::AlreadyWritten, publication_mode, progress);

        std::cerr << "[spqri] SPQR shard body emitted in " << seconds_since(body_started) << " s\n";
        if (direct_in_memory)
        {
            if (top_view_catalogue == nullptr || !direct_metadata.has_value() ||
                !direct_metadata->profiles.valid())
            {
                throw std::logic_error("direct in-memory TOPVIEW owners were not retained");
            }
            const auto finalize_begin = Clock::now();
            auto top_views = top_view_catalogue->finalize(writer.shards());
            std::cerr << "[spqri-topview] in-memory catalogue finalized in "
                      << seconds_since(finalize_begin) << " s\n";
            const auto finish_begin = Clock::now();
            writer.finish();
            std::cerr << "[spqri] writer.finish in " << seconds_since(finish_begin) << " s\n";
            bf_private_minimality::ScopedCanonicalAuthority minimum_authority(
                namespace_storage->view());
            (*in_memory_consumer)(graph, direct_metadata->profiles, top_views);
        }
        else
        {
            if (top_view_catalogue)
            {
                const auto topview_begin = Clock::now();
                top_view_catalogue->write(writer);
                std::cerr << "[spqri-topview] catalogue write pipeline in "
                          << seconds_since(topview_begin) << " s\n";
            }
            const auto finish_begin = Clock::now();
            writer.finish();
            std::cerr << "[spqri] writer.finish in " << seconds_since(finish_begin) << " s\n";
        }
    }

    void build_partitioned_spqri(gfa_wide::Graph &graph, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers,
                                 std::string_view profile, bool macro_tree_cache,
                                 bool build_dir_spqr, const DirSpqrSuperbubbleHook *dir_sb_hook,
                                 bool build_top_view)
    {
        validate_top_view_configuration(canonical_graph_profile(profile), build_dir_spqr,
                                        dir_sb_hook, build_top_view);
        apply_wide_spqr_profile(graph, profile, threads);
        build_partitioned_spqri_from_live_gfa(
            graph, output_path, threads, max_component_workers, profile, macro_tree_cache,
            build_dir_spqr, dir_sb_hook, build_top_view, PublicationMode::FullIndex, nullptr);
    }

    static void build_partitioned_spqri_gfa_path(
        const std::string &gfa_path, const std::string &output_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool retain_source_metadata, bool build_dir_spqr, const DirSpqrSuperbubbleHook *dir_sb_hook,
        bool build_top_view, PublicationMode publication_mode,
        const TransientTopViewConsumer *in_memory_consumer, bool require_source_carriers = false,
        bfcore::spqr_live::Writer *progress = nullptr,
        const std::function<void()> *empty_haplotype_consumer = nullptr,
        const TransientLogicalHaplotypeConsumer *logical_haplotype_consumer = nullptr,
        bool topology_tsv_releases_source_node_lengths = false)
    {
        validate_top_view_configuration(canonical_graph_profile(profile), build_dir_spqr,
                                        dir_sb_hook, build_top_view);
        if (topology_tsv_releases_source_node_lengths &&
            (publication_mode != PublicationMode::TransientTopView || !in_memory_consumer ||
             !*in_memory_consumer || canonical_graph_profile(profile) != "raw" ||
             !retain_source_metadata || require_source_carriers ||
             (logical_haplotype_consumer && *logical_haplotype_consumer)))
            throw std::logic_error("source length release escaped the private ALL TSV handoff");
        if (require_source_carriers && (canonical_graph_profile(profile) != "raw" ||
                                        publication_mode != PublicationMode::FullIndex ||
                                        in_memory_consumer != nullptr || !retain_source_metadata))
            throw std::invalid_argument("CARRMETA requires full raw index and physical paths");
        struct stat carrier_source_before
        {
        };
        if (require_source_carriers && (::stat(gfa_path.c_str(), &carrier_source_before) != 0 ||
                                        !S_ISREG(carrier_source_before.st_mode)))
            throw std::runtime_error("CARRMETA source must be a regular GFA");
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        auto seconds_since = [](Clock::time_point point)
        { return std::chrono::duration<double>(Clock::now() - point).count(); };

        std::cerr << "[spqri] reading GFA with " << threads << " threads\n";
        CreationReductionTimeline reduction_timeline(progress);
        if (progress)
            progress->set_phase_deferred("read_input");
        const gfa_wide::ReadProgress read_progress =
            progress && progress->records_work_intervals()
                ? gfa_wide::ReadProgress{
                      progress,
                      [](void *context, const char *scope, std::uint64_t bytes)
                      {
                          static_cast<bfcore::spqr_live::Writer *>(context)->set_work_deferred(
                              "read_input", scope, "bytes", 0, bytes);
                      },
                      [](void *context, std::uint64_t bytes) {
                          static_cast<bfcore::spqr_live::Writer *>(context)->advance_work_deferred(
                              bytes);
                      },
                      [](void *context) {
                          static_cast<bfcore::spqr_live::Writer *>(context)->set_phase_deferred(
                              "read_input");
                      }}
                : gfa_wide::ReadProgress{};
        const bool presence_only = retain_source_metadata &&
                                   publication_mode == PublicationMode::TransientTopView &&
                                   in_memory_consumer != nullptr &&
                                   (!logical_haplotype_consumer || !*logical_haplotype_consumer) &&
                                   !require_source_carriers;
        // With the "raw" graph profile, paths stream through the same parser as `all`
        // Other profiles keep the full paths
        const bool index_metadata_only =
            retain_source_metadata && publication_mode == PublicationMode::FullIndex &&
            canonical_graph_profile(profile) == "raw" && !require_source_carriers &&
            (!logical_haplotype_consumer || !*logical_haplotype_consumer);
        std::unique_ptr<OutputSiblingScratch> streamed_scratch;
        std::unique_ptr<happosts::private_detail::StreamingDensePresence> streamed_presence;
        std::unique_ptr<StreamedGfaIndex> streamed_index;
        gfa_wide::Graph graph;
        if (index_metadata_only && threads == 1u)
        {
            streamed_index = std::make_unique<StreamedGfaIndex>(output_path);
            auto parsed = streamed_index->read(gfa_path, read_progress);
            graph = std::move(parsed.topology);
            if (!parsed.streamed)
            {
                // the stream was refused before writing, and the parser already built the full layout
                streamed_index.reset();
            }
            else
            {
                std::cerr << "[spqri-meta] persistent GFA traversal stream; source_steps="
                          << streamed_index->source_steps()
                          << " physical_step_arrays=not_materialized presence="
                          << (streamed_index->packed_presence() ? "packed_events" : "dense_matrix")
                          << " globname_first="
                          << streamed_index->prewritten_globnam_digest().has_value() << '\n';
            }
        }
        else if (presence_only && threads == 1u && canonical_graph_profile(profile) == "raw" &&
                 build_top_view)
        {
            streamed_scratch = std::make_unique<OutputSiblingScratch>(output_path);
            happosts::BuildOptions options;
            options.scratch_directory = streamed_scratch->path();
            options.capture_canonical_name_namespace = true;
            streamed_presence =
                std::make_unique<happosts::private_detail::StreamingDensePresence>(options);
            auto parsed = gfa_wide::private_detail::read_mmap_presence_only_deferred_names(
                gfa_path, threads, *streamed_presence, read_progress);
            graph = std::move(parsed.topology);
            if (!parsed.streamed)
            {
                streamed_presence.reset();
                streamed_scratch.reset();
            }
            else
            {
                std::cerr << "[spqri-meta] streaming dense presence; source_steps="
                          << streamed_presence->source_steps()
                          << " physical_step_arrays=not_materialized presence="
                          << (streamed_presence->packed_events() ? "packed_events" : "dense_matrix")
                          << '\n';
            }
        }
        else
        {
            graph =
                (presence_only || index_metadata_only)
                    ? gfa_wide::read_mmap_for_haplotype_presence(gfa_path, threads, read_progress)
                : read_progress.begin
                    ? gfa_wide::read_mmap_with_progress(gfa_path, threads, retain_source_metadata,
                                                        read_progress)
                    : gfa_wide::read_mmap(gfa_path, threads, retain_source_metadata);
        }
        if (index_metadata_only && !streamed_index)
        {
            std::cerr
                << "[spqri-meta] persistent raw GFA: redundant W walk text not retained; decoded steps preserved\n";
        }
        std::optional<spqr_partition_index::SourceCarrierMetadata> source_carriers;
        if (require_source_carriers)
        {
            const auto carrier_started = Clock::now();
            source_carriers.emplace(
                spqr_partition_index::prepare_source_carrier_metadata(gfa_path, graph));
            struct stat after
            {
            };
            if (::stat(gfa_path.c_str(), &after) != 0 ||
                after.st_dev != carrier_source_before.st_dev ||
                after.st_ino != carrier_source_before.st_ino ||
                after.st_size != carrier_source_before.st_size ||
                after.st_mtim.tv_sec != carrier_source_before.st_mtim.tv_sec ||
                after.st_mtim.tv_nsec != carrier_source_before.st_mtim.tv_nsec ||
                after.st_ctim.tv_sec != carrier_source_before.st_ctim.tv_sec ||
                after.st_ctim.tv_nsec != carrier_source_before.st_ctim.tv_nsec)
                throw std::runtime_error("CARRMETA source changed across wide/strict preparation");
            std::cerr
                << "[spqri-meta] CARRMETA strict-source preparation in "
                << seconds_since(carrier_started)
                << " s; source_read_passes_added=1 transient_source_paths_in_preparation_peak=1"
                << " physical_records=" << source_carriers->record_carrier_ids().size()
                << " biological_carriers=" << source_carriers->carriers().size()
                << " excluded_records=" << source_carriers->excluded_records() << '\n';
        }
        apply_wide_spqr_profile(graph, profile, threads);
        // call only after the full read, because topology alone can't tell if haplotypes exist
        if (empty_haplotype_consumer && *empty_haplotype_consumer && retain_source_metadata &&
            graph.node_count() != 0u && publication_mode == PublicationMode::TransientTopView &&
            in_memory_consumer && !require_source_carriers && !progress && !streamed_presence &&
            !has_complete_gfa_haplotype_evidence(graph))
        {
            (*empty_haplotype_consumer)();
            std::cerr << "[spqri] empty haplotype selection after validated GFA read in "
                      << seconds_since(started) << " s; structural query skipped\n";
            return;
        }
        const auto phase = Clock::now();
        std::cerr << "[spqri] GFA read in " << seconds_since(started)
                  << " s; sealing metadata and building shards\n";
        build_partitioned_spqri_from_live_gfa(
            graph, output_path, threads, max_component_workers, profile, macro_tree_cache,
            build_dir_spqr, dir_sb_hook, build_top_view, publication_mode, in_memory_consumer,
            source_carriers ? &*source_carriers : nullptr, progress, logical_haplotype_consumer,
            streamed_presence.get(), streamed_index.get(),
            publication_mode == PublicationMode::FullIndex ||
                topology_tsv_releases_source_node_lengths);
        std::cerr << "[spqri] metadata and shards written in " << seconds_since(phase)
                  << " s; total " << seconds_since(started) << " s\n";
    }

    void build_partitioned_spqri(const std::string &gfa_path, const std::string &output_path,
                                 std::uint32_t threads, std::uint32_t max_component_workers,
                                 std::string_view profile, bool macro_tree_cache,
                                 bool retain_source_metadata, bool build_dir_spqr,
                                 const DirSpqrSuperbubbleHook *dir_sb_hook, bool build_top_view,
                                 bfcore::spqr_live::Writer *progress)
    {
        build_partitioned_spqri_gfa_path(gfa_path, output_path, threads, max_component_workers,
                                         profile, macro_tree_cache, retain_source_metadata,
                                         build_dir_spqr, dir_sb_hook, build_top_view,
                                         PublicationMode::FullIndex, nullptr, false, progress);
    }

    void build_partitioned_spqri_with_source_carriers(
        const std::string &gfa_path, const std::string &output_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool build_dir_spqr, const DirSpqrSuperbubbleHook *dir_sb_hook, bool build_top_view,
        bfcore::spqr_live::Writer *progress)
    {
        build_partitioned_spqri_gfa_path(gfa_path, output_path, threads, max_component_workers,
                                         profile, macro_tree_cache, true, build_dir_spqr,
                                         dir_sb_hook, build_top_view, PublicationMode::FullIndex,
                                         nullptr, true, progress);
    }

    void build_transient_top_view_spqri(const std::string &gfa_path, const std::string &output_path,
                                        std::uint32_t threads, std::uint32_t max_component_workers,
                                        std::string_view profile, bool macro_tree_cache,
                                        bool retain_source_metadata)
    {
        build_partitioned_spqri_gfa_path(gfa_path, output_path, threads, max_component_workers,
                                         profile, macro_tree_cache, retain_source_metadata, true,
                                         nullptr, true, PublicationMode::TransientTopView, nullptr);
    }

    void build_transient_top_view_in_memory(
        const std::string &gfa_path, const std::string &descriptor_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool retain_source_metadata, const TransientTopViewConsumer &consumer,
        const std::function<void()> &empty_haplotype_consumer)
    {
        build_transient_top_view_in_memory(
            gfa_path, descriptor_path, threads, max_component_workers, profile, macro_tree_cache,
            retain_source_metadata, consumer, empty_haplotype_consumer, {});
    }

    void build_transient_top_view_in_memory(
        const std::string &gfa_path, const std::string &descriptor_path, std::uint32_t threads,
        std::uint32_t max_component_workers, std::string_view profile, bool macro_tree_cache,
        bool retain_source_metadata, const TransientTopViewConsumer &consumer,
        const std::function<void()> &empty_haplotype_consumer,
        const TransientLogicalHaplotypeConsumer &logical_haplotype_consumer)
    {
        if (!consumer)
        {
            throw std::invalid_argument("direct in-memory TOPVIEW consumer is empty");
        }
        build_partitioned_spqri_gfa_path(
            gfa_path, descriptor_path, threads, max_component_workers, profile, macro_tree_cache,
            retain_source_metadata, true, nullptr, true, PublicationMode::TransientTopView,
            &consumer, false, nullptr, &empty_haplotype_consumer, &logical_haplotype_consumer);
    }

    bool private_detail::all_topology_tsv_can_release_source_node_lengths() noexcept
    {
        // --report for ALL only needs time, RSS and output size, not the lengths
        return !bfcore::native_metrics::active() &&
               !bfcore::native_metrics::query_blocks_active() &&
               !bubblefinder::stats::query_expanded_pairs &&
               !bubblefinder::stats::query_count_unique_pairs &&
               !bubblefinder::stats::query_endpoint_hooks.read_ready &&
               !bubblefinder::stats::query_endpoint_hooks.output_begin &&
               !bubblefinder::stats::query_endpoint_hooks.output_end;
    }

    std::uint64_t private_detail::build_all_topology_tsv_with_released_source_node_lengths(
        const std::string &gfa_path, const std::string &descriptor_path,
        const std::string &output_path, std::uint32_t threads, std::uint32_t max_component_workers,
        bool macro_tree_cache, bool include_trivial)
    {
        if (!all_topology_tsv_can_release_source_node_lengths())
            throw std::logic_error(
                "ALL TSV source-length handoff has an annotation/export consumer");
        bool consumed = false;
        std::uint64_t emitted = 0u;
        const TransientTopViewConsumer consumer =
            [&](const gfa_wide::Graph &graph, const happosts::PreparedProfileView &profiles,
                const std::vector<spqr_partition_index::top_view::TopViewData> &top_views)
        {
            if (consumed)
                throw std::logic_error("ALL TSV source-length consumer replay");
            // This needs names and profiles, never node lengths
            if (!graph.node_bp_lengths.empty() || !graph.node_bp_length_known.empty())
                throw std::logic_error("ALL TSV source-length handoff retained annotations");
            consumed = true;
            const auto certificate = haplobubble::stream_prepared_top_view_to_tsv(
                top_views, graph, profiles, output_path, haplobubble::CompactSelection::All,
                include_trivial, threads);
            emitted = certificate.writer.sinks.empty()
                          ? 0u
                          : certificate.writer.sinks.front().emitted_pairs;
        };
        // same as the normal run, but also frees the length columns after metadata
        build_partitioned_spqri_gfa_path(gfa_path, descriptor_path, threads, max_component_workers,
                                         "raw", macro_tree_cache, true, true, nullptr, true,
                                         PublicationMode::TransientTopView, &consumer, false,
                                         nullptr, nullptr, nullptr, true);
        if (!consumed)
            throw std::logic_error("ALL TSV source-length consumer was not called");
        return emitted;
    }

    void build_partitioned_gbz_spqri(const std::string &gbz_path, const std::string &output_path,
                                     std::uint32_t threads, std::uint32_t max_component_workers,
                                     std::string_view profile, bool macro_tree_cache,
                                     bool build_dir_spqr, const DirSpqrSuperbubbleHook *dir_sb_hook,
                                     bool build_top_view, bfcore::spqr_live::Writer *progress)
    {
        if (threads == 0 || threads > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
        {
            throw std::invalid_argument(
                "partitioned GBZ thread count is outside the supported range");
        }
        const std::string view = canonical_graph_profile(profile);
        if (!graph_profile_is_raw(view))
        {
            throw std::invalid_argument(
                "partitioned GBZ SPQRI initially supports only the raw profile");
        }
        validate_top_view_configuration(view, build_dir_spqr, dir_sb_hook, build_top_view);

        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        auto seconds_since = [](Clock::time_point point)
        { return std::chrono::duration<double>(Clock::now() - point).count(); };

        OutputSiblingScratch scratch(output_path);
        CreationReductionTimeline reduction_timeline(progress);
        if (progress)
            progress->set_phase_deferred("read_input");
        std::cerr << "[spqri] reading GBZ once with " << threads << " threads\n";
        auto source = gbz_partitioned_source::load(gbz_path, static_cast<int>(threads));
        const auto loaded = Clock::now();
        if (progress)
            progress->set_phase_deferred("build_analysis_graph");
        std::cerr << "[spqri] GBZ read in " << seconds_since(started)
                  << " s; sealing haplotype evidence\n";

        spqr_partition_index::Writer writer(output_path, {source.graph().node_count(), 0, 0, 0});
        std::unique_ptr<topvw::CanonicalNameNamespaceStorage> namespace_storage;
        {
            const gfa_wide::Graph &graph = source.graph();
            const gbwtgraph::GBZ &gbz = *source.path_source();
            const gbwt::GBWT &index = gbz.index;

            std::optional<happosts::GlobalNodeNamesReceipt> globnam;
            writer.add_section(
                spqr_partition_index::global_node_names_section_type, [&](std::ostream &out)
                { globnam.emplace(happosts::write_global_node_names_with_receipt(out, graph)); });
            if (!globnam.has_value())
            {
                throw std::runtime_error("GLOBNAM receipt was not emitted");
            }

            auto projection = source.seal_hapmap_projection(*globnam);

            happosts::BuildOptions postings_options;
            postings_options.scratch_directory = scratch.path();
            postings_options.capture_canonical_name_namespace = build_top_view;
            auto scientific_names = happosts::make_scientific_name_layout(
                graph, *globnam, projection.view(), postings_options);
            auto eligibility = happosts::make_embedded_gbwt_v3_eligibility_authority(
                scientific_names, index, source.logical_grouping(), projection);

            planes::Options plane_options;
            plane_options.workers = threads;
            plane_options.scratch_storage = planes::ScratchStorage::TemporaryFile;
            plane_options.disk_limit_bytes = std::numeric_limits<std::uint64_t>::max();
            plane_options.disk_reserve_bytes = std::uint64_t{4} * 1024u * 1024u * 1024u;
            plane_options.scratch_directory = scratch.path();
            auto plane = planes::build_forward_presence_bit_plane(
                index, graph, projection, eligibility.logical_grouping_view(), plane_options);
            if (!plane.has_topology_receipt())
            {
                throw std::runtime_error("fused GBZ scan did not produce topology evidence");
            }
            const auto records = make_gbz_haplotype_records(graph, plane.topology_receipt());
            auto topology = happosts::make_source_bound_topology_receipt(plane.topology_receipt(),
                                                                         graph, index, projection);

            embedded::ProjectionDigest projection_digest;
            projection_digest.sha256 = projection.receipt().mapping_sha256;
            embedded::WriteOptions embedded_options;
            embedded_options.scratch_directory = scratch.path();
            auto embedded_prepared = embedded::prepare(index, projection_digest, embedded_options);
            std::optional<embedded::Receipt> hapgbwt;
            writer.add_section(spqr_partition_index::embedded_gbwt_section_type,
                               [&](std::ostream &out)
                               { hapgbwt.emplace(embedded_prepared.write(out)); });
            if (!hapgbwt.has_value())
            {
                throw std::runtime_error("HAPGBWT receipt was not emitted");
            }
            embedded_prepared = embedded::Prepared();

            std::optional<happosts::GlobalHaplotypesV3Receipt> globhaps;
            writer.add_section(
                spqr_partition_index::global_haplotypes_section_type,
                [&](std::ostream &out)
                {
                    globhaps.emplace(happosts::write_global_haplotypes_v3_with_receipt(
                        out, graph, index, records, *hapgbwt, projection, eligibility));
                });
            if (!globhaps.has_value())
            {
                throw std::runtime_error("GLOBHAPS v3 receipt was not emitted");
            }

            happosts::LogicalProfilePlaneSource plane_source(plane, threads);
            auto postings = happosts::prepare_from_profile_planes(
                plane_source, scientific_names, eligibility, topology, postings_options);
            writer.add_section(spqr_partition_index::haplotype_postings_section_type,
                               [&](std::ostream &out)
                               { postings.write(out, *globnam, *globhaps); });
            if (build_top_view)
            {
                auto authority =
                    std::move(scientific_names)
                        .take_canonical_name_namespace_authority(*globnam, projection.view());
                if (!authority.valid() || !authority.has_projection_binding())
                {
                    throw std::logic_error("GBZ TOPVIEW namespace projection binding changed");
                }
                namespace_storage =
                    std::make_unique<topvw::CanonicalNameNamespaceStorage>(std::move(authority));
            }
        }
        // Nothing reads from the GBZ any more, so free the path source
        source.release_path_source_after_evidence();

        std::unique_ptr<TopViewCatalogue> top_view_catalogue;
        if (build_top_view)
        {
            if (namespace_storage == nullptr)
            {
                throw std::logic_error("GBZ TOPVIEW namespace was not captured");
            }
            top_view_catalogue = std::make_unique<TopViewCatalogue>(*namespace_storage);
        }

        gfa_wide::Graph &graph = source.begin_partitioning();
        // lengths and paths are no longer needed. The builders below use topology and names
        std::vector<std::uint64_t>().swap(graph.node_bp_lengths);
        std::vector<std::uint8_t>().swap(graph.node_bp_length_known);
        std::vector<gfa_wide::HaplotypePath>().swap(graph.haplotype_paths);
        const auto evidence_finished = Clock::now();
        std::cerr << "[spqri] GBZ evidence sealed in "
                  << std::chrono::duration<double>(evidence_finished - loaded).count()
                  << " s; partitioning components\n";
        if (progress)
            progress->set_phase_deferred("build_analysis_graph");
        auto partition = gfa_wide::partition_connected_releasing_edges(graph, threads);
        graph.edges.source.clear();
        graph.edges.target.clear();
        std::vector<std::uint8_t>().swap(graph.edges.orientation);

        std::uint64_t graph_edges = 0;
        std::uint64_t largest_component_edges = 0;
        std::size_t last_wide_component = partition.components.size();
        for (std::size_t index = 0; index < partition.components.size(); ++index)
        {
            const auto &component = partition.components[index];
            add_count(graph_edges, component.edge_count, "too many GBZ edges");
            largest_component_edges = std::max(largest_component_edges, component.edge_count);
            if (!component.uses_u32_local_ids && component.edge_count != 0)
            {
                last_wide_component = index;
            }
        }
        std::uint64_t component_count = partition.isolated_components;
        add_count(component_count, static_cast<std::uint64_t>(partition.components.size()),
                  "too many GBZ components");
        spqr_partition_index::GlobalCounts global{graph.node_count(), graph_edges, component_count,
                                                  0};
        append_partition_body(
            writer, graph, partition, global, graph_edges, largest_component_edges,
            last_wide_component, threads, max_component_workers, view, macro_tree_cache,
            build_dir_spqr, dir_sb_hook, top_view_catalogue.get(), MetadataEmission::AlreadyWritten,
            PublicationMode::FullIndex, progress);
        if (top_view_catalogue)
            top_view_catalogue->write(writer);
        writer.finish();
        std::cerr << "[spqri] GBZ SPQRI written; total " << seconds_since(started) << " s\n";
    }

}
