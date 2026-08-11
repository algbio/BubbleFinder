// Certificates check that SPQR trees are right without trusting the code that built them. A certificate is a
// SHA 256 hash of the SPQR trees written in one standard form, so it does not depend on node ids or on the order the
// trees were built in. Two runs, two builders or two .spqri files give the same certificate only when they hold the
// same SPQR trees. spqri-certificate checks an index on its own, and spqri-verify-fast checks it against its GFA.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "util/spqr_canonical_certificate.hpp"
#include "util/spqr_index.hpp"

// Makes checksums of an index so two indexes can be compared.
namespace bfcore::spqri_certificate
{

    // Rebuilds the certificate from the stored tree columns only, and no graph algorithm runs
    spqr::Certificate canonical_certificate_from_index(const spqr_index::IndexedSpqrTree &index);

    struct FastBlockDigest
    {
        std::string block_id;
        std::uint64_t original_vertex_count = 0;
        std::uint64_t original_edge_count = 0;
        std::uint64_t s_count = 0;
        std::uint64_t p_count = 0;
        std::uint64_t r_count = 0;
        std::uint64_t tree_edge_count = 0;
        std::string semantic_sha256;
    };

    struct FastVirtualTwinDiagnostic
    {
        std::uint32_t block_index = 0;
        std::uint32_t tree_node_index = 0;
        std::uint32_t tree_virtual_position = 0;
        std::uint32_t virtual_edge_index = 0;
        std::uint32_t twin_tree_node_index = 0;
        std::uint32_t raw_twin_real_edge_count = 0;
        std::uint32_t scientific_twin_real_edge_count = 0;
        std::uint32_t twin_virtual_position = 0;
        std::uint64_t legacy_raw_twin_edge_index = 0;
        std::uint64_t reconstructed_twin_edge_index = 0;
    };

    struct FastCertificate
    {
        std::vector<FastBlockDigest> blocks;
        std::string legacy_semantic_sha256;
        std::string ordered_merkle_sha256;
        std::string ownership_sha256;
        std::uint64_t raw_real_edges = 0;
        std::uint64_t block_owned_real_edges = 0;
        std::uint64_t tree_owned_real_edges = 0;
        std::uint64_t residual_component_real_edges = 0;
        std::uint64_t raw_tree_incidences = 0;
        std::uint64_t self_loop_real_edges = 0;
        std::uint64_t scientific_non_loop_real_edges = 0;
        std::uint64_t virtual_incidences_checked = 0;
        std::uint64_t self_loop_twin_index_adjustments = 0;
        std::optional<FastVirtualTwinDiagnostic> first_self_loop_twin_index_adjustment;
    };

    FastCertificate fast_certificate_from_index(const spqr_index::IndexedSpqrTree &index,
                                                std::uint32_t threads = 1);

}

// Command that quickly checks if two SPQRI files are equal.
namespace bfcore::spqri_fast_verify
{

    // Returns -1 if argv is not this command, else writes JSON and returns 0 (equal) or 2
    int maybe_run_cli(int argc, char **argv);

}
