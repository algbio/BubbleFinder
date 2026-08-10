// Gets the haplotype paths stored in a .spqri index.
// Can also write the index back as the GFA it came from.
#pragma once

#include "util/haplobubble.hpp"
#include "util/spqr_index.hpp"

#include <vector>

namespace haplobubble
{

    // same paths as the GFA reader would give. Fails if the index has none
    std::vector<Path> paths_from_spqri(const spqr_index::IndexedSpqrTree &index);

    CompactEvidence compact_evidence_from_spqri(const spqr_index::IndexedSpqrTree &index);

    // check that each pair of steps is joined by a graph edge with the right sides
    // call while edge tables are loaded, and it does nothing if there are no paths
    void validate_spqri_haplotype_topology(const spqr_index::IndexedSpqrTree &index);

}
