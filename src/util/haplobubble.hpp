// Haplobubbles are bubble pairs sorted by the haplotype paths that visit their two ends, into isobubbles and
// allobubbles. This header reads the haplotype paths, finds the candidate pairs and sorts them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iosfwd>
#include <istream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Reads paths from GFA lines, both P lines and W lines.
namespace haplobubble
{

    struct CompactEvidence;

    // reverse is true for '-' in a P line and '<' in a W line
    struct Endpoint
    {
        std::string name;
        bool reverse = false;

        bool operator==(const Endpoint &other) const
        {
            return name == other.name && reverse == other.reverse;
        }
    };

    // Records are not merged. source_thread_id says which line the data came from
    struct Path
    {
        // One based number of this P or W line in the input, stored as text
        std::string source_thread_id;
        std::uint64_t source_record_ordinal = 0;

        std::string name;
        std::string sample;
        std::string haplotype;
        std::string contig;

        // Empty if the optional tag is missing
        std::string completeness;
        std::string quality;

        std::vector<Endpoint> endpoints;
    };

    class GfaPathParseError : public std::runtime_error
    {
      public:
        explicit GfaPathParseError(const std::string &message) : std::runtime_error(message) {}
    };

    // Reads all P and W lines in file order and skips other lines. A bad P or W line throws
    std::vector<Path> parse_gfa_paths(std::istream &input,
                                      const std::string &source_name = "<stream>");

    // Plain text GFA only. Pass a decompressed stream to parse_gfa_paths if needed
    std::vector<Path> read_gfa_paths(const std::filesystem::path &path);

    // Each segment name is stored once, and path steps keep only integer ids
    CompactEvidence parse_gfa_compact_evidence(std::istream &input,
                                               const std::string &source_name = "<stream>");
    // Numeric names are used as ids, and others get dense ids and keep their name for output
    CompactEvidence read_gfa_compact_evidence(const std::filesystem::path &path);

    // Sorts bubbles into isobubbles and allobubbles, using the haplotype paths that visit their two ends.

    // paths are told apart by source_thread_id, not by sample or name
    struct EvidencePath
    {
        std::string source_thread_id;
        std::vector<Endpoint> endpoints;
        bool eligible = true;
    };

    // candidates are grouped by their two end node names (in any order)
    // the topology bits below do not depend on which haplotypes go through
    enum TopologyBits : std::uint8_t
    {
        TopologySnarl = 1u << 0,
        TopologySuperbubble = 1u << 1,
        TopologyUltrabubble = 1u << 2,
        TopologyTwoSep = 1u << 3,
    };

    struct CandidatePair
    {
        Endpoint first;
        Endpoint second;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
    };

    enum class StrengthClass
    {
        Unknown,
        Iso,
        Allo,
    };

    struct BubbleRecord
    {
        CandidatePair candidate;
        StrengthClass strength = StrengthClass::Unknown;
        std::size_t h_first_count = 0;
        std::size_t h_second_count = 0;
        std::size_t h_shared_count = 0;
        std::size_t h_first_only_count = 0;
        std::size_t h_second_only_count = 0;
        std::size_t ambiguous_path_count = 0;
        std::size_t excluded_path_count = 0;
    };

    // Index of bubble candidates and the haplotype paths that visit their ends.
    // Each node name is stored once, because names repeat millions of times.

    using NameId = std::uint32_t;
    using CompactPathId = std::uint32_t;

    struct CompactSide
    {
        NameId name = 0;
        bool reverse = false;
    };

    struct CompactEvidencePath
    {
        std::uint64_t step_begin = 0;
        std::uint64_t step_end = 0;
        bool eligible = true;
    };

    // Each name is stored once. Steps hold its index (names repeat millions of times)
    struct CompactEvidence
    {
        std::vector<std::string> names;
        bool dense_numeric_names = false;
        std::uint64_t dense_numeric_base = 0;
        std::uint64_t dense_numeric_count = 0;
        std::vector<CompactEvidencePath> paths;
        std::vector<NameId> steps;
    };

    struct CompactIdSnarlClique
    {
        std::vector<CompactSide> endpoints;
        bool default_nontrivial = true;
        std::vector<std::pair<std::size_t, std::size_t>> trivial_pairs;
    };

    struct CompactIdPair
    {
        CompactSide first;
        CompactSide second;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
    };

    struct CompactIdCandidates
    {
        std::vector<std::string> names;
        std::vector<CompactIdSnarlClique> snarls;
        std::vector<CompactIdPair> explicit_pairs;
    };

    // A snarl stays a clique, and trivial pairs are kept as exceptions until expanded
    struct CompactSnarlClique
    {
        std::vector<Endpoint> endpoints;
        bool default_nontrivial = true;
        std::vector<std::pair<std::size_t, std::size_t>> trivial_pairs;
    };

    // Superbubbles and ultrabubbles are kept as plain pairs. Snarls stay as cliques
    struct CompactCandidates
    {
        std::vector<CompactSnarlClique> snarls;
        std::vector<CandidatePair> explicit_pairs;
    };

    enum class CompactSelection : std::uint8_t
    {
        Iso = 1,  // isobubbles
        Allo = 2, // allobubbles
        All = 3,
        Haplo = 4, // haplobubbles are either isobubbles or allobubbles
    };

    struct CompactEndpointProfile
    {
        std::string name;
        std::vector<CompactPathId> single_paths;
        std::vector<CompactPathId> multivisit_paths;

        // Fast path for TSV output. It only needs |H(x)| and whether two H sets are equal
        bool presence_compact = false;
        std::uint32_t presence_profile_id = 0;
        std::uint64_t presence_count = 0;
    };

    struct CompactCliqueRecord
    {
        std::vector<std::uint64_t> sides;
        bool default_nontrivial = true;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> trivial_pairs;
    };

    struct CompactPairRecord
    {
        std::uint64_t first_side = 0;
        std::uint64_t second_side = 0;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
    };

    // Stores each snarl as a clique plus the selected filter, instead of listing all pairs
    struct CompactIndex
    {
        CompactSelection selection = CompactSelection::All;
        bool include_trivial = false;
        bool include_superbubbles = false;
        bool include_ultrabubbles = false;
        std::uint64_t path_count = 0;
        std::uint64_t excluded_path_count = 0;
        std::vector<CompactEndpointProfile> endpoints;
        std::vector<CompactCliqueRecord> snarls;
        std::vector<CompactPairRecord> explicit_pairs;

        // TSV only. If set, [i] is the class of explicit_pairs[i], but it is not saved in the archive
        std::vector<StrengthClass> explicit_pair_strengths;
    };

    // One pass over the path steps. Snarl cliques are never expanded into all pairs
    CompactIndex build_compact_index(const std::vector<EvidencePath> &paths,
                                     const CompactCandidates &candidates,
                                     CompactSelection selection, bool include_trivial,
                                     bool include_superbubbles, bool include_ultrabubbles);

    CompactIndex build_compact_index(const CompactEvidence &evidence,
                                     const CompactIdCandidates &candidates,
                                     CompactSelection selection, bool include_trivial,
                                     bool include_superbubbles, bool include_ultrabubbles);

    void append_compact_candidates(CompactCandidates &destination, CompactCandidates &&source);

    // Writes isobubble, allobubble or all results to a versioned binary file.
    // Workers of a split run also send results to each other in this format
    void write_compact_index(std::FILE *output, const CompactIndex &index);
    void write_compact_index(std::FILE *output, const CompactEvidence &evidence,
                             const CompactIdCandidates &candidates, CompactSelection selection,
                             bool include_trivial, bool include_superbubbles,
                             bool include_ultrabubbles);
    CompactIndex read_compact_index(std::istream &input);

    void write_compact_tsv(std::FILE *output, const CompactIndex &index);
    void write_compact_tsv(std::FILE *output, const CompactIndex &index,
                           CompactSelection selection);

    void write_compact_candidates(std::ostream &output, const CompactCandidates &candidates);
    CompactCandidates read_compact_candidates(std::istream &input);

}

// Reads haplotype paths from a GBZ file.
namespace gbwtgraph
{
    class GBZ;
}

namespace haplobubble
{

    class GbzPathParseError : public std::runtime_error
    {
      public:
        explicit GbzPathParseError(const std::string &message) : std::runtime_error(message) {}
    };

    // Reads a debug limit on the number of roots from the environment. Unset or 0 means the normal loader
    std::uint64_t memo_da_probe_roots_from_environment();

    // Returns every forward GBWT path and keeps duplicates.
    // The position in the vector is the GBWT path id
    std::vector<Path> extract_gbz_paths(const gbwtgraph::GBZ &gbz);
    CompactEvidence extract_gbz_compact_evidence(const gbwtgraph::GBZ &gbz);

    // Builds the index from GBZ paths for the given candidate pairs. Only forward paths are read
    CompactIndex build_gbz_compact_index_targeted(gbwtgraph::GBZ &gbz,
                                                  CompactIdCandidates candidates,
                                                  CompactSelection selection, bool include_trivial,
                                                  bool include_superbubbles,
                                                  bool include_ultrabubbles,
                                                  bool presence_only_for_tsv = false);

    std::vector<Path> read_gbz_paths(const std::filesystem::path &path);

}

// Reads the snarls, superbubbles and ultrabubbles the solver found, as candidates for the haplotype classes.
struct Context;

namespace haplobubble
{

    // parse `name+` or `name-`, keeping the orientation
    Endpoint parse_snarl_endpoint(std::string_view oriented_name);

    // read the solver's cliques as they are, never expand them into pairs
    CompactCandidates extract_snarl_factors(const Context &context);

    // For pair export. Keeps the solver's node names, even when the output stores only name ids
    CompactCandidates extract_snarl_factors_for_pair_export(const Context &context);

    // Stores each name once. Clique members refer to names by NameId
    CompactIdCandidates extract_snarl_factors_id(const Context &context);

    // Read only. Used when the all command optionally computes the bubble types again
    std::vector<CandidatePair> extract_superbubble_candidates(const Context &context);
    std::vector<CandidatePair> extract_ultrabubble_candidates(const Context &context,
                                                              bool mark_nontrivial);

}

// Reads the haplotype paths before the graph is built and keeps them for the isobubble and allobubble output.
struct Context;
namespace gbwtgraph
{
    class GBZ;
}

namespace haplobubble
{

    // Read GFA/GBZ paths before the graph is built. The input is checked again later
    void prepare_direct_path_evidence(const Context &context);

    void verify_direct_input_identity(const Context &context, const char *phase);

    // Paths and graph come from the same loaded GBZ, so they always match
    void store_prepared_direct_compact_evidence(const Context &context, CompactEvidence evidence);

    // Keep the loaded GBZ so it is not read a second time
    void store_prepared_direct_gbz_source(const Context &context,
                                          std::shared_ptr<gbwtgraph::GBZ> source);

    CompactEvidence take_prepared_direct_compact_evidence(const Context &context);

    // Takes the paths that were read earlier and checks the input again
    std::vector<EvidencePath> take_prepared_direct_path_evidence(const Context &context);

    // Called once with all factors, after partitioned runs have merged their parts
    void write_compact_output(const Context &context, const std::vector<EvidencePath> &paths,
                              CompactCandidates candidates, bool embedded_path_universe = false);

    void write_direct_snarl_output(const Context &context, CompactCandidates additional = {});

}
