// Loads the GBZ file once when building an .spqri index split in parts
#pragma once

#include "io/partitioned_input.hpp"
#include "util/index_haplotypes.hpp"

#include <memory>
#include <string>

namespace gbwtgraph
{
    class GBZ;
}

namespace spqr_partition_index::haplotype_postings
{
    class GlobalNodeNamesReceipt;
}

namespace gbz_partitioned_source
{

    using StreamedPathSource = std::shared_ptr<const gbwtgraph::GBZ>;

    class PartitionedSource final
    {
      public:
        PartitionedSource(const PartitionedSource &) = delete;
        PartitionedSource &operator=(const PartitionedSource &) = delete;
        PartitionedSource(PartitionedSource &&) = delete;
        PartitionedSource &operator=(PartitionedSource &&) = delete;
        ~PartitionedSource() = default;

        const gfa_wide::Graph &graph() const noexcept { return graph_; }
        const StreamedPathSource &path_source() const noexcept { return path_source_; }
        const spqr_partition_index::gbwt_logical_haplotypes::Capability &
        logical_grouping() const noexcept
        {
            return logical_grouping_;
        }
        int threads() const noexcept { return threads_; }
        bool hapmap_projection_sealed() const noexcept { return hapmap_projection_sealed_; }

        spqr_haplotype_projection::ProjectionCapability seal_hapmap_projection(
            const spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt &globnam,
            const spqr_haplotype_projection::BuildOptions &options = {});

        // call once, and the graph object does not move
        gfa_wide::Graph &begin_partitioning();

      private:
        PartitionedSource(
            gfa_wide::Graph &&graph, StreamedPathSource path_source,
            spqr_partition_index::gbwt_logical_haplotypes::Capability &&logical_grouping,
            int threads);

        gfa_wide::Graph graph_;
        StreamedPathSource path_source_;
        spqr_partition_index::gbwt_logical_haplotypes::Capability logical_grouping_;
        int threads_ = 1;
        bool hapmap_projection_sealed_ = false;

        bool partitioning_started_ = false;
        friend PartitionedSource load(const std::string &, int);
    };

    PartitionedSource load(const std::string &gbz_path, int threads);

}
