// Merges extra topology data when a split index result is loaded again
#pragma once

#include "util/haplobubble.hpp"
#include "util/spqr_topology_types.hpp"

#include <cstdint>
#include <vector>

namespace haplobubble
{

    class PartitionCanonicalTwoSepCollector;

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
        friend class PartitionCanonicalTwoSepCollector;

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

        // For results that were already reduced. The worker pool never calls it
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

    struct CanonicalTopologyNameBinding
    {
        std::uint64_t raw_ordinal = 0;
        NameId canonical_name = 0;
    };

    struct CanonicalPartitionTopologyCliqueException
    {
        NameId first = 0;
        NameId second = 0;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
    };

    struct CanonicalPartitionTopologyClique
    {
        std::vector<NameId> endpoints;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::uint64_t factor_id = 0;
        std::uint64_t source_factor_id = 0;
        std::vector<CanonicalPartitionTopologyCliqueException> exceptions;
    };

    struct CanonicalTopologyMaskMatch
    {
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::uint64_t matched_clique_factors = 0;
        std::uint64_t matched_clique_exceptions = 0;
        std::uint64_t matched_clique_full_exclusions = 0;
    };

    struct CanonicalPartitionTopologyOverlayCertificate
    {
        std::uint32_t canonicalizer_version = 2;
        std::uint64_t input_clique_factor_count = 0;
        std::uint64_t input_clique_endpoint_count = 0;
        std::uint64_t input_clique_exception_count = 0;
        std::uint64_t input_clique_full_exclusion_count = 0;
        std::uint64_t preserved_clique_factor_count = 0;
        std::uint64_t preserved_clique_endpoint_count = 0;
        std::uint64_t preserved_clique_exception_count = 0;
        std::uint64_t preserved_clique_full_exclusion_count = 0;
        std::uint64_t dropped_clique_factor_count = 0;
        std::uint64_t dropped_clique_endpoint_count = 0;
        std::uint64_t dropped_clique_exception_count = 0;
        std::uint64_t dropped_clique_full_exclusion_count = 0;
    };

    class CanonicalPartitionTopologyOverlay
    {
      public:
        const std::vector<CanonicalPartitionTopologyClique> &cliques() const noexcept
        {
            return cliques_;
        }

        const CanonicalPartitionTopologyOverlayCertificate &certificate() const noexcept
        {
            return certificate_;
        }

        CanonicalTopologyMaskMatch resolve(NameId first, NameId second,
                                           std::uint64_t canonical_name_count) const;

      private:
        friend CanonicalPartitionTopologyOverlay
        canonicalize_partition_topology_overlay(std::vector<ReducedRawTopologyClique> &&,
                                                std::vector<CanonicalTopologyNameBinding> &&,
                                                std::uint64_t);

        struct CliqueExceptionMatch
        {
            std::uint64_t clique_index = 0;
            std::uint8_t topology_mask = 0;
            std::uint8_t nontrivial_topology_mask = 0;
        };

        std::vector<CanonicalPartitionTopologyClique> cliques_;
        std::vector<std::uint64_t> incidence_offsets_;
        std::vector<std::uint64_t> incidences_;
        std::vector<std::uint64_t> exception_group_keys_;
        std::vector<std::uint64_t> exception_group_offsets_;
        std::vector<CliqueExceptionMatch> exception_matches_;
        // Hash table of exception group index + 1. 0 means empty
        std::vector<std::uint64_t> exception_hash_table_;
        CanonicalPartitionTopologyOverlayCertificate certificate_{};
    };

    CanonicalPartitionTopologyOverlay
    canonicalize_partition_topology_overlay(std::vector<ReducedRawTopologyClique> &&cliques,
                                            std::vector<CanonicalTopologyNameBinding> &&bindings,
                                            std::uint64_t canonical_name_count);

}
