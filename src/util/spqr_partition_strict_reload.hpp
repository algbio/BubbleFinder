// Runs the all, isobubbles and allobubbles queries straight from one mapped index file
#pragma once

#include "util/all_topology.hpp"
#include "util/all_output.hpp"
#include "util/top_view.hpp"
#include "util/spqr_partition_views.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

namespace haplobubble
{

    // Checks the node names data against the hash stored with the haplotype section
    spqr_partition_index::MappedGlobalNodeNamesView bind_partition_strict_global_names(
        spqr_partition_index::MappedOuterV4Index::ByteSpan payload,
        const spqr_partition_index::haplotype_postings::View &postings,
        std::uint64_t expected_graph_nodes);

    // If no haplotype supports anything, write only the isobubbles/allobubbles header
    // Returns false and writes nothing otherwise (always false for all)
    bool try_write_empty_partition_haplotype_selection(const std::string &index_path,
                                                       const std::string &output_path,
                                                       CompactSelection selection);

    struct PartitionStrictMappedCertificate
    {
        std::uint32_t reload_version = 1;
        CompactSelection selection = CompactSelection::All;
        bool all_topology_route = false;
        std::uint32_t requested_workers = 0;
        std::uint32_t effective_workers = 0;
        std::uint64_t consumer_calls = 0;
        PartitionAllClassifierCertificate classifier{};
        PartitionRawTopologyOverlayCertificate overlay_merge{};
        spqr_topology::AllTopologyCertificate all_topology{};
    };

    // Called once while the file is mapped. The views it gets are valid only during the call
    using PartitionStrictMappedConsumer = std::function<PartitionAllClassifierCertificate(
        const CanonicalPartitionTwoSep &, const spqr_partition_index::haplotype_postings::View &)>;

    PartitionStrictMappedCertificate
    reload_partition_strict_mapped(const spqr_partition_index::Reader &reader,
                                   const std::string &outer_v4_path, std::uint32_t workers,
                                   CompactSelection selection,
                                   const PartitionStrictMappedConsumer &consumer);

    struct PartitionStrictStreamCertificate
    {
        std::uint32_t reload_version = 4;
        CompactSelection selection = CompactSelection::All;
        bool all_topology_route = false;
        std::uint32_t requested_workers = 0;
        std::uint32_t effective_workers = 0;
        PartitionAllStreamCertificate writer{};
        PartitionTopViewMergeCertificate top_view{};
        PartitionAllClassifierCertificate classifier{};
        PartitionAllOrientedOverlayCertificate oriented_overlay{};
        PartitionAllOrientedMergeCertificate oriented_merge{};
        PartitionRawTopologyOverlayCertificate overlay_merge{};
        spqr_topology::AllTopologyCertificate all_topology{};
    };

    // Checks the run summary, in production and in tests. A summary built from cached answers is not accepted
    void validate_partition_strict_stream_certificate(
        const PartitionStrictStreamCertificate &certificate);

    // Builds all rows in memory. isobubbles and allobubbles only use the 2 separation pairs
    // The returned rows do not point into the mapped file
    PartitionAllRows
    classify_mapped_partition_strict(const spqr_partition_index::MappedPartitionViews &mapped,
                                     CompactSelection selection);

    // Opens only the input and writes no file
    PartitionAllRows reload_partition_strict_rows(const std::string &outer_v4_path,
                                                  CompactSelection selection);

    // Main entry. Opens the index once and writes one TSV atomically.
    // Computes all bubbles from the saved trees. No bubble results are read from or saved to disk
    PartitionStrictStreamCertificate
    reload_partition_strict_to_tsv(const std::string &outer_v4_path, const std::string &output_path,
                                   CompactSelection selection, bool include_trivial,
                                   std::uint32_t workers);

    // Writes the 4 column TSV, header always included, to an open stream
    void write_partition_strict_tsv(std::FILE *output, const PartitionAllRows &classified);

}
