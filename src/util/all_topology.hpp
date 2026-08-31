// One pass over all blocks of an index that finds every bubble type at once, for the all command. It also gives the
// metrics of each bubble and the two separations, the pairs of nodes whose removal splits a block.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "util/all_topology_metrics.hpp"
#include "util/spqr_partition_topology_overlay.hpp"
#include "util/spqr_partition_views.hpp"

// Scratch memory each worker thread reuses when the all command computes topology classes
namespace haplobubble::spqr_topology
{

    // Keeps prefix and suffix sums in child order, so all_except() costs one combine per call
    template <class State> class AllExceptChildWorkspace
    {
      public:
        AllExceptChildWorkspace() = default;
        AllExceptChildWorkspace(const AllExceptChildWorkspace &) = delete;
        AllExceptChildWorkspace &operator=(const AllExceptChildWorkspace &) = delete;
        AllExceptChildWorkspace(AllExceptChildWorkspace &&) noexcept = default;
        AllExceptChildWorkspace &operator=(AllExceptChildWorkspace &&) noexcept = default;

        void reserve_children(std::size_t child_count)
        {
            const std::size_t slots = checked_slots(child_count);
            prefix_.reserve(slots);
            suffix_.reserve(slots);
        }

        // combine is applied in child order and need not be commutative
        template <class ChildStateAt, class Combine>
        void build(std::size_t child_count, const State &identity, ChildStateAt &&child_state_at,
                   Combine &&combine)
        {
            const std::size_t slots = checked_slots(child_count);
            built_ = false;
            child_count_ = 0;
            prefix_.clear();
            suffix_.clear();
            prefix_.reserve(slots);
            suffix_.reserve(slots);

            auto &&state_at = child_state_at;
            auto &&operation = combine;
            prefix_.push_back(identity);
            for (std::size_t child = 0; child != child_count; ++child)
            {
                prefix_.push_back(operation(prefix_.back(), state_at(child)));
            }

            // Suffixes are stored backwards so they can be built with push_back()
            suffix_.push_back(identity);
            for (std::size_t child = child_count; child != 0u; --child)
            {
                const std::size_t index = child - 1u;
                suffix_.push_back(operation(state_at(index), suffix_.back()));
            }
            child_count_ = child_count;
            built_ = true;
        }

        template <class Combine> State all_except(std::size_t child_index, Combine &&combine) const
        {
            require_built();
            if (child_index >= child_count_)
            {
                throw std::out_of_range("all-except-child index is outside the built workspace");
            }
            auto &&operation = combine;
            const std::size_t following_children = child_count_ - child_index - 1u;
            return operation(prefix_[child_index], suffix_[following_children]);
        }

        const State &all_children() const
        {
            require_built();
            return prefix_.back();
        }

        void clear() noexcept
        {
            prefix_.clear();
            suffix_.clear();
            child_count_ = 0;
            built_ = false;
        }

        bool built() const noexcept { return built_; }
        std::size_t child_count() const noexcept { return child_count_; }

        std::uint64_t scratch_bytes() const
        {
            const std::uint64_t prefix_bytes = capacity_bytes(prefix_);
            const std::uint64_t suffix_bytes = capacity_bytes(suffix_);
            if (suffix_bytes > std::numeric_limits<std::uint64_t>::max() - prefix_bytes)
            {
                throw std::overflow_error("all-except-child scratch byte count overflow");
            }
            return prefix_bytes + suffix_bytes;
        }

      private:
        static std::size_t checked_slots(std::size_t child_count)
        {
            if (child_count == std::numeric_limits<std::size_t>::max())
            {
                throw std::length_error("all-except-child workspace exceeds addressable size");
            }
            return child_count + 1u;
        }

        static std::uint64_t capacity_bytes(const std::vector<State> &values)
        {
            const std::uint64_t capacity = static_cast<std::uint64_t>(values.capacity());
            if (capacity > std::numeric_limits<std::uint64_t>::max() / sizeof(State))
            {
                throw std::overflow_error("all-except-child scratch byte count overflow");
            }
            return capacity * sizeof(State);
        }

        void require_built() const
        {
            if (!built_)
            {
                throw std::logic_error("all-except-child workspace has not been built");
            }
        }

        std::vector<State> prefix_;
        std::vector<State> suffix_;
        std::size_t child_count_ = 0;
        bool built_ = false;
    };

    namespace all_topology_workspace_detail
    {

        inline std::uint64_t add_scratch_bytes(std::uint64_t first, std::uint64_t second)
        {
            if (second > std::numeric_limits<std::uint64_t>::max() - first)
            {
                throw std::overflow_error("all-topology scratch byte count overflow");
            }
            return first + second;
        }

        template <class Value> std::uint64_t vector_capacity_bytes(std::size_t capacity)
        {
            const std::uint64_t converted = static_cast<std::uint64_t>(capacity);
            if (converted > std::numeric_limits<std::uint64_t>::max() / sizeof(Value))
            {
                throw std::overflow_error("all-topology scratch byte count overflow");
            }
            return converted * sizeof(Value);
        }

        inline std::uint64_t worker_count(std::size_t count)
        {
            if constexpr (std::numeric_limits<std::size_t>::max() >
                          std::numeric_limits<std::uint64_t>::max())
            {
                if (count > std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::length_error("all-topology worker count exceeds u64");
                }
            }
            return static_cast<std::uint64_t>(count);
        }

    }

    template <class State> class AllTopologyWorkspacePool;

    // Buffers for one worker. Not thread safe, so only its own thread may use it
    template <class State> class AllTopologyWorkerScratch
    {
      public:
        explicit AllTopologyWorkerScratch(std::uint64_t raw_nodes) : overlay_collector_(raw_nodes)
        {
        }

        AllTopologyWorkerScratch(const AllTopologyWorkerScratch &) = delete;
        AllTopologyWorkerScratch &operator=(const AllTopologyWorkerScratch &) = delete;
        AllTopologyWorkerScratch(AllTopologyWorkerScratch &&) noexcept = default;
        AllTopologyWorkerScratch &operator=(AllTopologyWorkerScratch &&) noexcept = default;

        SpqrRerootWorkspace<State> &reroot() noexcept { return reroot_; }
        const SpqrRerootWorkspace<State> &reroot() const noexcept { return reroot_; }

        AllExceptChildWorkspace<State> &all_except() noexcept { return all_except_; }
        const AllExceptChildWorkspace<State> &all_except() const noexcept { return all_except_; }

        RawTopologySink &sink() noexcept { return overlay_collector_; }

        void reserve_tree_nodes(std::size_t node_count) { reroot_.reserve_nodes(node_count); }
        void reserve_children(std::size_t child_count)
        {
            all_except_.reserve_children(child_count);
        }
        void clear_tree_local() noexcept { all_except_.clear(); }

        std::uint64_t structural_scratch_bytes() const
        {
            using all_topology_workspace_detail::add_scratch_bytes;
            using all_topology_workspace_detail::vector_capacity_bytes;
            return add_scratch_bytes(vector_capacity_bytes<State>(reroot_.capacity()),
                                     all_except_.scratch_bytes());
        }

        std::uint64_t overlay_scratch_bytes() const noexcept
        {
            return overlay_collector_.scratch_bytes();
        }

        std::uint64_t scratch_bytes() const
        {
            return all_topology_workspace_detail::add_scratch_bytes(structural_scratch_bytes(),
                                                                    overlay_scratch_bytes());
        }

      private:
        friend class AllTopologyWorkspacePool<State>;

        SpqrRerootWorkspace<State> reroot_;
        AllExceptChildWorkspace<State> all_except_;
        PartitionTopologyOverlayCollector overlay_collector_;
    };

    // Merges the workers' results in worker id order into one, then reduces once
    template <class State> class AllTopologyWorkspacePool
    {
      public:
        AllTopologyWorkspacePool(std::size_t worker_count, std::uint64_t raw_nodes)
            : raw_nodes_(raw_nodes)
        {
            if (worker_count == 0u)
            {
                throw std::invalid_argument("all-topology workspace pool requires a worker");
            }
            workers_.reserve(worker_count);
            for (std::size_t worker = 0; worker != worker_count; ++worker)
            {
                workers_.emplace_back(raw_nodes_);
            }
        }

        AllTopologyWorkspacePool(const AllTopologyWorkspacePool &) = delete;
        AllTopologyWorkspacePool &operator=(const AllTopologyWorkspacePool &) = delete;
        AllTopologyWorkspacePool(AllTopologyWorkspacePool &&) noexcept = default;
        AllTopologyWorkspacePool &operator=(AllTopologyWorkspacePool &&) noexcept = default;

        std::size_t size() const noexcept { return workers_.size(); }

        AllTopologyWorkerScratch<State> &worker(std::size_t worker_id)
        {
            return workers_.at(worker_id);
        }
        const AllTopologyWorkerScratch<State> &worker(std::size_t worker_id) const
        {
            return workers_.at(worker_id);
        }

        std::uint64_t scratch_bytes() const
        {
            std::uint64_t total = 0;
            for (const auto &workspace : workers_)
            {
                total = all_topology_workspace_detail::add_scratch_bytes(total,
                                                                         workspace.scratch_bytes());
            }
            return total;
        }

        ReducedPartitionTopologyOverlay
        reduce_overlays(AllTopologyMetrics &metrics,
                        std::uint64_t retained_external_scratch_bytes = 0u)
        {
            if (reduction_started_)
            {
                throw std::logic_error("all-topology worker overlays were already reduced");
            }
            reduction_started_ = true;

            const std::uint64_t worker_total =
                all_topology_workspace_detail::worker_count(workers_.size());
            const auto observe_peak = [&](std::uint64_t internal_scratch_bytes)
            {
                metrics.observe_workspace(
                    worker_total, all_topology_workspace_detail::add_scratch_bytes(
                                      internal_scratch_bytes, retained_external_scratch_bytes));
            };
            observe_peak(scratch_bytes());

            PartitionTopologyOverlayCollector master(raw_nodes_);
            for (std::size_t worker_id = 0; worker_id != workers_.size(); ++worker_id)
            {
                auto &workspace = workers_[worker_id];
                const std::uint64_t pool_before = scratch_bytes();
                const std::uint64_t master_before = master.scratch_bytes();
                master.absorb_raw(std::move(workspace.overlay_collector_));
                const std::uint64_t master_after = master.scratch_bytes();

                // Estimate the peak memory as all worker buffers before the merge plus the old and new main buffer
                std::uint64_t conservative_peak_bytes =
                    all_topology_workspace_detail::add_scratch_bytes(pool_before, master_before);
                conservative_peak_bytes = all_topology_workspace_detail::add_scratch_bytes(
                    conservative_peak_bytes, master_after);
                observe_peak(conservative_peak_bytes);
            }

            observe_peak(all_topology_workspace_detail::add_scratch_bytes(
                scratch_bytes(), master.estimated_finish_peak_bytes()));
            ReducedPartitionTopologyOverlay result = master.finish();
            metrics.record_overlay_reduction(result.certificate());
            observe_peak(all_topology_workspace_detail::add_scratch_bytes(scratch_bytes(),
                                                                          master.scratch_bytes()));
            return result;
        }

      private:
        std::uint64_t raw_nodes_ = 0;
        std::vector<AllTopologyWorkerScratch<State>> workers_;
        bool reduction_started_ = false;
    };

}
