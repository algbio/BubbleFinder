// Gets the haplotype paths stored in a .spqri index.
// Can also write the index back as the GFA it came from.
#pragma once

#include "util/haplobubble.hpp"
#include "util/spqr_index.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace haplobubble
{

    // same paths as the GFA reader would give. Fails if the index has none
    std::vector<Path> paths_from_spqri(const spqr_index::IndexedSpqrTree &index);

    CompactEvidence compact_evidence_from_spqri(const spqr_index::IndexedSpqrTree &index);

    // groups by sample, then haplotype. Missing names get their own group
    CompactEvidence compact_evidence_from_native_records(
        CompactEvidence names, const std::vector<NameId> &node_name_ids,
        const std::vector<std::uint8_t> &generated,
        const std::vector<spqr_index::HaplotypePathRecord> &records,
        std::uint64_t source_step_count,
        const std::function<spqr_index::HaplotypeStepRecord(std::size_t)> &step_at);

    // check that each pair of steps is joined by a graph edge with the right sides
    // call while edge tables are loaded, and it does nothing if there are no paths
    void validate_spqri_haplotype_topology(const spqr_index::IndexedSpqrTree &index);

    // Writes a .spqri back as the GFA it came from, with segments, links and paths
    // The isobubble, allobubble and all modes then read that GFA, so both inputs give the same answer
    void write_raw_spqri_as_gfa(const spqr_index::IndexedSpqrTree &index, std::FILE *out);

    // Writes the index as GFA to a private temp file. The caller deletes it
    std::string materialize_raw_spqri_as_gfa(const std::string &spqri_path);

}
