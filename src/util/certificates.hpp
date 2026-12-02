// Certificates check that SPQR trees are right without trusting the code that built them. A certificate is a
// SHA 256 hash of the SPQR trees written in one standard form, so it does not depend on node ids or on the order the
// trees were built in. Two runs, two builders or two .spqri files give the same certificate only when they hold the
// same SPQR trees. spqri-certificate checks an index on its own, and spqri-verify-fast checks it against its GFA.
#pragma once

#include <cstdint>
#include <filesystem>
#include <istream>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "util/safe_files.hpp"
#include "util/spqr_index.hpp"

// Puts an SPQR block in one standard form and writes it as JSON, so two builds can be compared.
namespace bfcore::spqr
{

    enum class NodeKind : std::uint8_t
    {
        S = 0,
        P = 1,
        R = 2
    };

    struct OriginalEdge
    {
        std::uint64_t id = 0;
        std::string first;
        std::string second;
    };

    struct SkeletonEdge
    {
        std::string first;
        std::string second;
        std::optional<std::uint64_t> original_edge_id;
        std::optional<std::uint64_t> twin_node_id;
        std::optional<std::uint64_t> twin_edge_index;
    };

    struct TreeNode
    {
        std::uint64_t backend_id = 0;
        NodeKind kind = NodeKind::R;
        std::vector<std::string> original_vertices;
        std::vector<SkeletonEdge> skeleton_edges;
    };

    struct Block
    {
        std::string block_id;
        std::vector<OriginalEdge> original_edges;
        std::vector<TreeNode> tree_nodes;
    };

    struct BlockCertificate
    {
        struct VirtualIncidence
        {
            std::string first;
            std::string second;
            std::string first_node_sha256;
            std::string second_node_sha256;
        };

        struct NumericIncidence
        {
            std::uint64_t first;
            std::uint64_t second;
            Sha256Digest first_node_sha256;
            Sha256Digest second_node_sha256;
        };

        struct SeparationPair
        {
            std::string first;
            std::string second;
        };

        std::string block_id;
        std::uint64_t original_vertex_count = 0;
        std::uint64_t original_edge_count = 0;
        std::uint64_t s_count = 0;
        std::uint64_t p_count = 0;
        std::uint64_t r_count = 0;
        std::uint64_t tree_edge_count = 0;
        std::string semantic_sha256;
        std::vector<VirtualIncidence> virtual_incidences;
        std::vector<SeparationPair> separation_pairs;
        // Filled for Rust stats when node names are dense numbers
        std::vector<NumericIncidence> numeric_incidences;
    };

    struct Certificate
    {
        std::vector<BlockCertificate> blocks;
        std::string semantic_sha256;
    };

    BlockCertificate canonicalize_block(const Block &block);
    // Same result as one thread, but may use several threads inside one block
    BlockCertificate canonicalize_block(const Block &block, std::uint32_t threads);
    // Same checks and hash, but skips the arrays the fast check doesn't use
    BlockCertificate canonicalize_block_summary(const Block &block, std::uint32_t threads = 1u);
    Certificate canonicalize_block_certificates(std::vector<BlockCertificate> blocks,
                                                bool boundedMemory = false);
    Certificate canonicalize(const std::vector<Block> &blocks);
    void write_certificate_json_incidence_fields(std::ostream &output,
                                                 const BlockCertificate &block,
                                                 bool fastStrings = false);
    void write_certificate_json_value(std::ostream &output, const Certificate &certificate,
                                      bool fastStrings = false);
    void write_certificate_json(const std::filesystem::path &output, const Certificate &certificate,
                                std::string_view backend);

}

// Reads the binary SPQR summary that the Rust stats worker writes for one block.
namespace spqr_stats_io
{

    // optional coarse timings, with three clock reads per block, and none if timings is null
    struct NumericCertificateTimings
    {
        std::uint64_t read_validate_prepare_ns = 0;
        std::uint64_t canonicalization_ns = 0;
    };

    // Reads format version 3 output from the Rust stats worker.
    // No string is made per endpoint
    bfcore::spqr::BlockCertificate
    read_rust_numeric_certificate(std::istream &input, std::uint64_t expected_block,
                                  std::uint64_t expected_vertices, std::uint64_t expected_edges,
                                  NumericCertificateTimings *timings = nullptr);

}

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

#ifndef BUBBLEFINDER_SPQRI_SNARL_PREPARATION_CONTRACT_HPP
#define BUBBLEFINDER_SPQRI_SNARL_PREPARATION_CONTRACT_HPP

// Direct snarl preparation needs a format version that no index has yet,
// so it's off
namespace spqri_snarl_contract
{
    inline bool has_verified_direct_preparation_contract() noexcept
    {
        return false;
    }
}

#endif
