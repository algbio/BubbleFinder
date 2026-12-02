// Loads a GBZ file for the partitioned index builder and checks its graph and path data.
#include "io/gbz_partitioned_source.hpp"

#include "io/gbz_parser.hpp"
#include "util/index_haplotypes.hpp"

#include <gbwtgraph/gbz.h>
#include <gbwtgraph/utils.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gbz_partitioned_source
{
    namespace
    {

        [[noreturn]] void fail(const char *message)
        {
            throw std::runtime_error(std::string("partitioned GBZ source: ") + message);
        }

        std::uint64_t encode_optional_path_number(std::size_t value)
        {
            if (value == gbwtgraph::GBWTGraph::NO_PHASE ||
                value == handlegraph::PathMetadata::NO_HAPLOTYPE ||
                value == handlegraph::PathMetadata::NO_PHASE_BLOCK)
            {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return static_cast<std::uint64_t>(value);
        }

        void validate_named_metadata_record(const gbwt::GBWT &index,
                                            const gbwtgraph::sample_name_set &reference_samples,
                                            std::size_t record, const gfa_wide::HaplotypePath &path)
        {
            const auto ordinal = static_cast<gbwt::size_type>(record);
            const auto sense = gbwtgraph::get_path_sense(index, ordinal, reference_samples);
            const auto subrange = gbwtgraph::get_path_subrange(index, ordinal, sense);
            if (path.name != gbwtgraph::compose_path_name(index, ordinal, sense) ||
                path.sample != gbwtgraph::get_path_sample_name(index, ordinal, sense) ||
                path.locus != gbwtgraph::get_path_locus_name(index, ordinal, sense) ||
                path.haplotype != encode_optional_path_number(
                                      gbwtgraph::get_path_haplotype(index, ordinal, sense)) ||
                path.phase_block != encode_optional_path_number(
                                        gbwtgraph::get_path_phase_block(index, ordinal, sense)) ||
                path.sense != static_cast<std::uint8_t>(sense) ||
                path.range_begin != encode_optional_path_number(subrange.first) ||
                path.range_end != encode_optional_path_number(subrange.second) ||
                !path.metadata.empty())
            {
                fail("Graph path metadata does not match its GBWT record");
            }
        }

        void validate_anonymous_metadata_record(const gfa_wide::HaplotypePath &path)
        {
            constexpr auto absent = std::numeric_limits<std::uint64_t>::max();
            if (path.kind != 'G' || !path.name.empty() || !path.sample.empty() ||
                !path.locus.empty() || !path.metadata.empty() || path.haplotype != absent ||
                path.phase_block != absent || path.sense != 0u || path.range_begin != absent ||
                path.range_end != absent)
            {
                fail("metadata-free GBWT produced a nonanonymous Graph record");
            }
        }

        void validate_stepless_graph(
            const gfa_wide::Graph &graph, const gbwtgraph::GBZ &source,
            const spqr_partition_index::gbwt_logical_haplotypes::Receipt &grouping)
        {
            if (!graph.haplotype_steps.nodes.empty() || !graph.haplotype_steps.reverse.empty())
            {
                fail("topology graph materialized haplotype steps");
            }
            if (graph.haplotype_paths.size() != grouping.physical_records)
            {
                fail("metadata record count does not match physical GBWT paths");
            }
            const bool has_named_metadata =
                source.index.hasMetadata() && source.index.metadata.hasPathNames();
            gbwtgraph::sample_name_set reference_samples;
            if (has_named_metadata)
            {
                if (source.index.metadata.paths() != grouping.physical_records)
                {
                    fail("GBWT metadata path count does not match grouping receipt");
                }
                reference_samples = gbwtgraph::parse_reference_samples_tag(source.index);
            }
            for (std::size_t record = 0; record != graph.haplotype_paths.size(); ++record)
            {
                const auto &path = graph.haplotype_paths[record];
                if (path.kind != 'G' || path.input_ordinal != static_cast<std::uint64_t>(record) ||
                    path.step_begin != 0u || path.step_end != 0u)
                {
                    fail("metadata record has a nonempty or nonordinal step range");
                }
                if (!path.eligible)
                {
                    fail("validated GBWT grouping unexpectedly excluded a record");
                }
                if (has_named_metadata)
                {
                    validate_named_metadata_record(source.index, reference_samples, record, path);
                }
                else
                {
                    validate_anonymous_metadata_record(path);
                }
            }
            if (grouping.eligible_groups != grouping.logical_groups ||
                grouping.excluded_groups != 0u)
            {
                fail("validated GBWT grouping eligibility counts changed");
            }
        }

    }

    PartitionedSource::PartitionedSource(
        gfa_wide::Graph &&graph, StreamedPathSource path_source,
        spqr_partition_index::gbwt_logical_haplotypes::Capability &&logical_grouping, int threads)
        : graph_(std::move(graph)), path_source_(std::move(path_source)),
          logical_grouping_(std::move(logical_grouping)), threads_(threads)
    {
        if (!path_source_)
            fail("path source owner is empty");
        logical_grouping_->require_source(path_source_->index);
        validate_stepless_graph(graph_, *path_source_, logical_grouping_->receipt());
    }

    const spqr_partition_index::gbwt_logical_haplotypes::Capability &
    PartitionedSource::logical_grouping() const
    {
        if (!logical_grouping_)
            fail("logical grouping was released");
        return *logical_grouping_;
    }

    spqr_haplotype_projection::ProjectionCapability PartitionedSource::seal_hapmap_projection(
        const spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt &globnam,
        const spqr_haplotype_projection::BuildOptions &options)
    {
        if (!path_source_)
            fail("path source was released");
        if (partitioning_started_)
        {
            fail("cannot seal HAPMAP projection after partitioning started");
        }
        if (hapmap_projection_sealed_)
        {
            fail("HAPMAP projection was already sealed");
        }
        globnam.require_source(graph_);
        logical_grouping_->require_source(path_source_->index);
        auto result = spqr_haplotype_projection::build_gbwt_projection(path_source_->graph, graph_,
                                                                       globnam, options);
        result.require_global_source(graph_);
        result.require_gbwt_source(path_source_->index);
        hapmap_projection_sealed_ = true;
        return result;
    }

    void PartitionedSource::release_path_source_after_evidence()
    {
        if (!hapmap_projection_sealed_)
        {
            fail("cannot release path source before HAPMAP projection is sealed");
        }
        if (partitioning_started_)
        {
            fail("cannot release path source after partitioning started");
        }
        if (!path_source_)
            fail("path source was already released");
        // Free the haplotype grouping first, because it points into the GBWT
        logical_grouping_.reset();
        path_source_.reset();
    }

    gfa_wide::Graph &PartitionedSource::begin_partitioning()
    {
        if (!hapmap_projection_sealed_)
        {
            fail("cannot partition before HAPMAP projection is sealed");
        }
        if (partitioning_started_)
        {
            fail("partitioning was already started");
        }
        partitioning_started_ = true;
        return graph_;
    }
    PartitionedSource load(const std::string &gbz_path, int threads)
    {
        if (threads < 1)
        {
            throw std::invalid_argument("partitioned GBZ source thread count must be positive");
        }

        // Load the GBZ file only once. Sharing it keeps the GBWT alive until paths are read
        auto mutable_path_source = std::make_shared<gbwtgraph::GBZ>(
            GBZParser::load_topology_file(gbz_path, threads, true));
        auto logical_grouping = spqr_partition_index::gbwt_logical_haplotypes::derive_default(
            mutable_path_source->index);
        gfa_wide::Graph graph = GBZParser::parse_partitioned_source(mutable_path_source, threads);
        StreamedPathSource path_source = std::move(mutable_path_source);
        return PartitionedSource(std::move(graph), std::move(path_source),
                                 std::move(logical_grouping), threads);
    }

}
