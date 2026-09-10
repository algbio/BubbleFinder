// Provenance of bubbles, which haplotype paths go through each bubble, from reading the paths to the exported
// records.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <istream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "stats/provenance/export_jsonl.hpp"

// Small types that name an endpoint and a pair of endpoints.
namespace bubblefinder::stats::provenance
{

    struct Endpoint
    {
        std::string node;
        bool reverse = false;
    };

    struct Pair
    {
        Endpoint first;
        Endpoint second;
    };

    bool operator==(const Endpoint &left, const Endpoint &right) noexcept;
    bool operator<(const Endpoint &left, const Endpoint &right) noexcept;
    bool operator==(const Pair &left, const Pair &right) noexcept;
    bool operator<(const Pair &left, const Pair &right) noexcept;

    Pair canonical_pair(Endpoint first, Endpoint second);
    void validate_canonical_pair(const Pair &pair);

    std::string pair_payload_json(const Pair &pair);
    std::string pair_id(const Pair &pair);
    std::string pair_universe_sha256(std::vector<Pair> pairs);
    std::string json_string(std::string_view value);

    // Holds the rules for which haplotype slots a mapping needs, and checks them.

    // All fields are required. There is no default population or ploidy.
    // Several path fragments may belong to one haplotype slot
    struct MappingPolicy
    {
        std::string biological_release;
        std::string cohort_id;
        std::vector<std::string> required_haplotype_slots;
    };

    // Returns the haplotype slots sorted. Fails on empty, repeated or bad ids
    std::vector<std::string>
    canonical_required_haplotype_slots(const std::vector<std::string> &slots);
    void validate_mapping_policy(const MappingPolicy &policy);

}

// Parses paths (P and W lines) from a GFA file and reads their names and ends.
namespace bubblefinder::stats::provenance::source
{
    struct Endpoint
    {
        std::string name;
        bool reverse = false;
    };
    struct Path
    {
        std::string source_thread_id;
        std::uint64_t source_record_ordinal = 0;
        char record_type = '\0';
        std::string name, sample, haplotype, contig, completeness, quality;
        std::vector<Endpoint> endpoints;
        bool eligible = false;
    };
    class GfaPathParseError : public std::runtime_error
    {
      public:
        using std::runtime_error::runtime_error;
    };
    // P lines take samples from paired HS/HI tags or PanSN names
    // W lines use their own fields and matching optional tags
    std::vector<Path> parse_gfa_paths(std::istream &, const std::string &source_name);
    std::vector<Path> read_gfa_paths(const std::filesystem::path &);
}

// Reads the table that links individuals to haplotypes and translates source haplotypes with it.
namespace bubblefinder::stats::provenance
{

    enum class MappingPathRole
    {
        CohortHaplotype,
        FixedReference,
        ExcludedNonbiological,
    };

    struct IndividualPathMappingRecord
    {
        std::string record_type;
        std::string path_name;
        std::string individual_id;
        std::string haplotype_slot;
        MappingPathRole path_role = MappingPathRole::ExcludedNonbiological;
        std::string exclusion_reason;
    };

    class IndividualHaplotypeMapping
    {
      public:
        static IndividualHaplotypeMapping read_tsv(const std::filesystem::path &path,
                                                   const MappingPolicy &policy);

        const MappingPolicy &policy() const noexcept { return policy_; }

        const std::string &biological_release() const noexcept { return biological_release_; }
        const std::string &cohort_id() const noexcept { return cohort_id_; }
        const std::map<std::string, IndividualPathMappingRecord> &records() const noexcept
        {
            return records_;
        }

      private:
        MappingPolicy policy_;
        std::string biological_release_;
        std::string cohort_id_;
        std::map<std::string, IndividualPathMappingRecord> records_;
    };

    struct SourceCarrierKey
    {
        std::string sample;
        std::string haplotype;

        bool operator<(const SourceCarrierKey &other) const
        {
            if (sample != other.sample)
                return sample < other.sample;
            return haplotype < other.haplotype;
        }
        bool operator==(const SourceCarrierKey &other) const
        {
            return sample == other.sample && haplotype == other.haplotype;
        }
    };

    struct SourcePathCarrierBinding
    {
        // Data taken from the real P or W lines, not from a group name
        std::string record_type;                 // P or W
        std::uint64_t source_record_ordinal = 0; // 1 based number of the P or W line
        std::string path_name;
        SourceCarrierKey source_carrier;
        bool eligible = true;
    };

    struct CarrierProjection
    {
        // Same order as source_carriers. nullopt means no usable path, so it is left out of the haplotype sets H(x)
        std::vector<std::optional<CohortCarrierKey>> source_carrier_to_cohort;
    };

    // Each P or W path must map to exactly one entry. All fragments of one haplotype must map to the same
    // haplotype. Mixing grouped and ungrouped paths fails
    CarrierProjection
    project_source_carriers(const IndividualHaplotypeMapping &mapping,
                            const std::vector<SourceCarrierKey> &source_carriers,
                            const std::vector<SourcePathCarrierBinding> &physical_paths);

    // Decides if a pair of ends inside a factor (a clique row that stands for many pairs)
    // counts as nontrivial.

    // The caller must say where the factor came from. This code never guesses
    enum class FactorKind : std::uint8_t
    {
        LegacyTopology = 0,
        NativeSnarl = 1,
        RawSeparatorCandidate = 2,
    };

    bool
    clique_pair_nontrivial(std::size_t endpoint_count, bool default_nontrivial,
                           const std::vector<std::pair<std::size_t, std::size_t>> &trivial_pairs,
                           std::size_t first, std::size_t second);

    // A 2 separation pair counts only when it joins two different plain nodes with no topology bits
    // Other factors use the nontrivial mask
    bool explicit_pair_nontrivial(const Pair &boundaries, FactorKind kind,
                                  std::uint8_t topology_mask,
                                  std::uint8_t nontrivial_topology_mask);

}

// Builds the class index for bubble pairs and decides if each pair is an isobubble,
// an allobubble or unknown.
namespace bubblefinder::stats::class_index_v2
{

    // Builds haplotype classes on demand, instead of keeping an index per path
    enum class Selection : std::uint8_t
    {
        Iso = 1,
        Allo = 2,
        All = 3
    };
    enum class FactorKind : std::uint8_t
    {
        NativeSnarl = 1,
        RawSeparatorCandidate = 2
    };
    enum class SupportClass : std::uint8_t
    {
        Unknown = 0,
        Iso = 1,
        Allo = 2
    };
    struct NamedSide
    {
        std::string name;
        bool reverse = false;
    };
    struct NativeClique
    {
        FactorKind kind = FactorKind::NativeSnarl;
        std::vector<NamedSide> sides;
        bool default_nontrivial = true;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> trivial_pairs;
    };
    struct RawPair
    {
        FactorKind kind = FactorKind::RawSeparatorCandidate;
        NamedSide first, second;
    };
    struct Factors
    {
        // Order, counts, orientations and exceptions are kept as given
        std::vector<NativeClique> native_cliques;
        std::vector<RawPair> raw_pairs;
    };
    struct Carrier
    {
        std::string sample, haplotype;
    };
    struct Endpoint
    {
        std::string name;
        std::vector<std::uint64_t> carriers;
    };
    struct Clique
    {
        FactorKind kind = FactorKind::NativeSnarl;
        std::vector<std::uint64_t> sides; // (endpoint ID << 1) | orientation
        bool default_nontrivial = true;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> trivial_pairs;
    };
    struct Pair
    {
        FactorKind kind = FactorKind::RawSeparatorCandidate;
        std::uint64_t first_side = 0, second_side = 0;
    };
    struct Index
    {
        Selection selection = Selection::All;
        bool include_trivial = false;
        std::uint64_t source_path_count = 0, excluded_source_path_count = 0;
        std::vector<Carrier> carriers;
        std::vector<Endpoint> endpoints;
        std::vector<Clique> native_cliques;
        std::vector<Pair> raw_pairs;
    };

    // Pass the paths as read. All path pieces are counted, but only eligible ones go into H(x)
    // Endpoints are sorted by name text, not by number
    Index build_index(const std::vector<provenance::source::Path> &paths, const Factors &factors,
                      Selection selection = Selection::All, bool include_trivial = false);
    void validate_index(const Index &index);
    // Checks everything before writing. The caller then flushes, closes and moves the file into place
    void write_index(std::FILE *output, const Index &index);
    // Uses only the haplotype sets of the two endpoints. It does not check that the pair is a real bubble pair
    SupportClass classify_pair(const Index &index, std::uint64_t first_endpoint,
                               std::uint64_t second_endpoint);

    struct SupportClassCounts
    {
        std::uint64_t iso = 0, allo = 0, unknown = 0;
    };
    // Counts pairs in the chosen factors without listing every pair of a clique
    SupportClassCounts count_classes(const Index &index);

}
