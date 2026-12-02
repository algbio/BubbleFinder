// Combines the bubble types found for each pair across index parts.
#pragma once

#include "util/spqr_topology_types.hpp"

#include <cstdint>
#include <vector>

namespace haplobubble
{

    struct ReducedRawTopologyClique
    {
        std::vector<std::uint64_t> endpoints;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::uint64_t factor_id = 0;
        std::vector<spqr_topology::RawTopologyCliqueException> exceptions;
    };

    struct PartitionTopologyOverlayCertificate
    {
        std::uint32_t reducer_version = 2;
        std::uint64_t raw_nodes = 0;
        std::uint64_t raw_pair_factor_count = 0;
        std::uint64_t reduced_pair_factor_count = 0;
        std::uint64_t duplicate_pair_factor_count = 0;
        std::uint64_t raw_clique_factor_count = 0;
        std::uint64_t raw_clique_endpoint_count = 0;
        std::uint64_t raw_clique_exception_count = 0;
        std::uint64_t raw_clique_full_exclusion_count = 0;
        std::uint64_t reduced_clique_factor_count = 0;
        std::uint64_t reduced_clique_endpoint_count = 0;
        std::uint64_t reduced_clique_exception_count = 0;
        std::uint64_t reduced_clique_full_exclusion_count = 0;
        std::uint64_t duplicate_clique_factor_count = 0;
        std::uint64_t duplicate_clique_endpoint_count = 0;
        std::uint64_t duplicate_clique_exception_count = 0;
        std::uint64_t duplicate_clique_full_exclusion_count = 0;
    };

    class ReducedPartitionTopologyOverlay
    {
      public:
        ReducedPartitionTopologyOverlay() = default;
        ReducedPartitionTopologyOverlay(const ReducedPartitionTopologyOverlay &) = delete;
        ReducedPartitionTopologyOverlay &
        operator=(const ReducedPartitionTopologyOverlay &) = delete;
        ReducedPartitionTopologyOverlay(ReducedPartitionTopologyOverlay &&) noexcept = default;
        ReducedPartitionTopologyOverlay &
        operator=(ReducedPartitionTopologyOverlay &&) noexcept = default;

        const std::vector<spqr_topology::RawTopologyPair> &pair_factors() const noexcept
        {
            return pair_factors_;
        }

        const std::vector<ReducedRawTopologyClique> &clique_factors() const noexcept
        {
            return clique_factors_;
        }

        const PartitionTopologyOverlayCertificate &certificate() const noexcept
        {
            return certificate_;
        }

      private:
        friend class PartitionTopologyOverlayCollector;

        std::vector<spqr_topology::RawTopologyPair> pair_factors_;
        std::vector<ReducedRawTopologyClique> clique_factors_;
        PartitionTopologyOverlayCertificate certificate_{};
    };

    class PartitionTopologyOverlayCollector final : public spqr_topology::RawTopologySink
    {
      public:
        explicit PartitionTopologyOverlayCollector(std::uint64_t raw_nodes);
        PartitionTopologyOverlayCollector(const PartitionTopologyOverlayCollector &) = delete;
        PartitionTopologyOverlayCollector &
        operator=(const PartitionTopologyOverlayCollector &) = delete;
        PartitionTopologyOverlayCollector(PartitionTopologyOverlayCollector &&) noexcept = default;
        PartitionTopologyOverlayCollector &
        operator=(PartitionTopologyOverlayCollector &&) noexcept = default;

        void push_pair(const spqr_topology::RawTopologyPair &pair) override;
        void push_clique(const spqr_topology::RawTopologyCliqueView &clique) override;

        // Appends a worker's collected data as is, without sorting, and empties the source
        void absorb_raw(PartitionTopologyOverlayCollector &&source);

        // Adds results from an index part that has already been read
        void absorb(ReducedPartitionTopologyOverlay &&overlay);
        std::uint64_t scratch_bytes() const noexcept;
        std::uint64_t estimated_finish_peak_bytes() const noexcept;
        ReducedPartitionTopologyOverlay finish();

      private:
        std::uint64_t raw_nodes_ = 0;
        std::vector<spqr_topology::RawTopologyPair> pair_factors_;
        std::vector<ReducedRawTopologyClique> clique_factors_;
        std::uint64_t raw_pair_factor_count_ = 0;
        std::uint64_t raw_clique_factor_count_ = 0;
        std::uint64_t raw_clique_endpoint_count_ = 0;
        std::uint64_t raw_clique_exception_count_ = 0;
        std::uint64_t raw_clique_full_exclusion_count_ = 0;
        bool finished_ = false;
    };

}
