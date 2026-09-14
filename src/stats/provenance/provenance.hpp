// Provenance of bubbles, which haplotype paths go through each bubble, from reading the paths to the exported
// records.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <istream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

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

// Holds region records and builds the nesting of closed regions.
namespace bubblefinder::stats::provenance
{

    struct RegionAtomEvidence
    {
        std::string branch;
        std::vector<std::string> stable_atom_ids;
        std::vector<std::string> technical_exclusion_codes;
        bool complete_region_atoms = false;
    };

    struct RegionProvenanceRecord
    {
        std::string source_region_id;
        std::vector<std::string> stable_atom_ids;
        std::vector<std::string> parent_region_ids;
        std::optional<std::uint64_t> depth;
        std::vector<std::string> technical_exclusion_codes;
        bool complete_region_atoms = false;
        bool complete_hierarchy = false;
    };

    // Parallel edges keep their own ids
    struct RegionSourceEdge
    {
        std::uint64_t id;
        std::uint32_t source, target;
        bool source_reverse, target_reverse;
    };
    class ClosedRegionIndex
    {
      public:
        ClosedRegionIndex(std::uint32_t nodes, std::vector<RegionSourceEdge> edges);
        RegionAtomEvidence resolve(std::uint32_t a, bool a_inward_reverse, std::uint32_t b,
                                   bool b_inward_reverse);
        // A pair given without sides is accepted only if every choice of inward sides
        // gives the same non empty set of region pieces
        RegionAtomEvidence resolve_unoriented(std::uint32_t a, std::uint32_t b);

      private:
        std::vector<RegionSourceEdge> edges_;
        std::vector<std::size_t> offsets_, incidences_;
        std::vector<std::uint64_t> seen_;
        std::uint64_t generation_ = 0;
    };

    using NativeRegionObserver = void (*)(std::string_view tag, std::string_view first_node,
                                          bool first_reverse, std::string_view second_node,
                                          bool second_reverse, const RegionAtomEvidence &evidence);

    void set_native_region_observer(NativeRegionObserver observer) noexcept;
    bool native_region_observer_enabled() noexcept;

    void notify_native_region(std::string_view tag, std::string_view first_node, bool first_reverse,
                              std::string_view second_node, bool second_reverse,
                              const RegionAtomEvidence &evidence);

    std::string stable_graph_edge_atom(std::uint64_t edge_id);

    RegionAtomEvidence complete_region_evidence(std::string branch,
                                                std::vector<std::string> stable_atom_ids);

    RegionAtomEvidence incomplete_region_evidence(std::string branch,
                                                  std::vector<std::string> partial_atom_ids,
                                                  std::string technical_exclusion_code);

    RegionAtomEvidence normalize_region_evidence(RegionAtomEvidence evidence);

    std::vector<std::string> atom_union(const std::vector<std::string> &first,
                                        const std::vector<std::string> &second);

    std::vector<std::string> atom_difference(const std::vector<std::string> &universe,
                                             const std::vector<std::string> &removed);

    // Sets each region's parent to the smallest region that fully contains it
    // Its depth is the longest path from a root
    void assign_minimal_containment_hierarchy(std::vector<RegionProvenanceRecord> &records);

    // Index of sequences in a GFA file, so a slice can be found fast.

    struct GfaSequenceSlice
    {
        std::uint64_t byte_offset = 0;
        std::uint64_t byte_length = 0;
        bool sequence_present = false;
    };

    // stores offsets only and never bases, so it needs one mmap scan, then pread per sequence
    class GfaSequenceIndex
    {
      public:
        static GfaSequenceIndex build_required(const std::filesystem::path &gfa_path,
                                               const std::vector<std::string> &required_nodes);

        ~GfaSequenceIndex();
        GfaSequenceIndex(const GfaSequenceIndex &) = delete;
        GfaSequenceIndex &operator=(const GfaSequenceIndex &) = delete;
        GfaSequenceIndex(GfaSequenceIndex &&other) noexcept;
        GfaSequenceIndex &operator=(GfaSequenceIndex &&other) noexcept;

        bool contains(std::string_view node) const;
        bool sequence_present(std::string_view node) const;
        const GfaSequenceSlice &slice(std::string_view node) const;

        // Returns the node sequence from its S line in upper case. Unknown letters are kept for the ambiguity table
        std::string read_sequence(std::string_view node) const;

        // Runs the same file check as read_sequence(), for readers that cached the bases
        void validate_source() const { require_stable_source(); }

        std::uint64_t source_bytes() const noexcept { return source_bytes_; }
        std::size_t indexed_node_count() const noexcept { return slices_.size(); }

      public:
        struct SourceStamp
        {
            std::uint64_t device = 0;
            std::uint64_t inode = 0;
            std::uint64_t size = 0;
            std::int64_t mtime_seconds = 0;
            std::int64_t mtime_nanoseconds = 0;
            std::int64_t ctime_seconds = 0;
            std::int64_t ctime_nanoseconds = 0;
        };

      private:
        GfaSequenceIndex(int descriptor, std::filesystem::path path, SourceStamp stamp,
                         std::unordered_map<std::string, GfaSequenceSlice> slices);

        void require_stable_source() const;

        int descriptor_ = -1;
        std::filesystem::path path_;
        SourceStamp stamp_;
        std::uint64_t source_bytes_ = 0;
        std::unordered_map<std::string, GfaSequenceSlice> slices_;
    };

    // Returns the reverse complement in upper case
    std::string reverse_complement_upper(std::string_view sequence);

    // Walks the haplotype paths that go through a pair of ends and lists each traversal.

    struct HaplotypePathRange
    {
        std::string haplotype_id;
        std::uint64_t step_begin = 0;
        std::uint64_t step_end = 0;
    };

    struct HaplotypeStep
    {
        std::uint64_t node = 0;
        bool reverse = false;
    };

    struct HaplotypeCorpus
    {
        std::vector<std::string> node_names;
        std::vector<HaplotypePathRange> paths;
        std::vector<HaplotypeStep> steps;
    };

    // Holds only references, so keep the data alive and do not modify it until visit returns
    struct HaplotypeCorpusView
    {
        const std::vector<std::string> &node_names;
        const std::vector<HaplotypePathRange> &paths;
        std::uint64_t step_count;
        std::function<HaplotypeStep(std::uint64_t)> step_at;
    };

    enum class TraversalStatus
    {
        Complete,
        Incomplete,
        AmbiguousBoundaries,
        MissingSequence
    };

    struct TraversalRecord
    {
        std::string traversal_id;
        std::string haplotype_id;
        TraversalStatus status = TraversalStatus::Incomplete;
        std::string sequence;
        std::string orientation;
        std::string reason;
    };

    struct PairTraversals
    {
        Pair boundaries;
        bool enumeration_complete = true;
        std::uint64_t haplotype_path_count = 0;
        std::vector<TraversalRecord> traversals;
    };

    // Snarls use inward facing sides. Plain node pairs and directed walk states are the other kinds
    struct TraversalBoundaryContext
    {
        enum class Kind
        {
            InwardSides,
            UnorientedNodes,
            DirectedWalkStates
        };
        Kind kind = Kind::InwardSides;
        bool walk_source_is_first = true;
    };

    // One scan finds the boundary nodes, then each pair joins those hits without a new scan.
    // The allele is made of the inner S line sequences, without the boundary ones
    std::vector<PairTraversals>
    enumerate_pair_traversals(const std::vector<Pair> &pairs, const HaplotypeCorpus &corpus,
                              const GfaSequenceIndex &sequences,
                              const std::vector<TraversalBoundaryContext> &boundary_contexts = {});

    // Same order as enumerate_pair_traversals, but holds only one pair's sequences at a time
    using PairTraversalVisitor = std::function<void(PairTraversals &&)>;
    void visit_pair_traversals(const std::vector<Pair> &pairs, const HaplotypeCorpusView &corpus,
                               const GfaSequenceIndex &sequences,
                               const PairTraversalVisitor &visitor,
                               const std::vector<TraversalBoundaryContext> &boundary_contexts = {});

    const char *traversal_status_name(TraversalStatus status) noexcept;

    // Writes the exported site and region files as JSON lines, without overwriting old files.

    // The caller fills and checks every field. The exporter does not guess any value
    struct ExportBinding
    {
        std::string dataset_id;
        std::string biological_release;
        std::string cohort_id;
        std::string physical_input_id;
        std::string candidate_universe;
        std::string source_sha256;
        std::vector<std::string> required_haplotype_slots;
        std::string region_atom_universe_sha256;
        std::string mapping_sha256;
    };

    // Four different file names without directories, chosen by the caller
    struct ExportBundleNames
    {
        std::string sites;
        std::string native_regions;
        std::string haplotype_traversals;
        std::string receipt;
    };

    struct CohortCarrierKey
    {
        std::string individual_id;
        std::string haplotype_slot;

        bool operator<(const CohortCarrierKey &other) const
        {
            if (individual_id != other.individual_id)
            {
                return individual_id < other.individual_id;
            }
            return haplotype_slot < other.haplotype_slot;
        }
        bool operator==(const CohortCarrierKey &other) const
        {
            return individual_id == other.individual_id && haplotype_slot == other.haplotype_slot;
        }
    };

    struct SiteExportRecord
    {
        std::string site_id;
        Pair boundaries;
        std::string haplotype_class;
        bool nontrivial = false;
        std::vector<std::string> region_atoms;
        std::vector<std::string> technical_exclusions;
        // False is allowed only when a technical exclusion is listed, so missing data never looks complete
        bool complete_region_atoms = false;
        // Haplotypes seen at each boundary, one key per individual and haplotype. Empty means unknown
        std::vector<CohortCarrierKey> boundary_1_carrier_keys;
        std::vector<CohortCarrierKey> boundary_2_carrier_keys;
        bool support_sets_complete = false;
        // Empty means sides point inward. Otherwise it says if pairs are plain node pairs or directed walk states
        std::string boundary_convention;
        bool walk_source_is_boundary_1 = true;
    };

    struct NativeRegionExportRecord
    {
        std::string snarl_id;
        Pair boundaries;
        std::vector<std::string> region_atoms;
        std::vector<std::string> parent_ids;
        std::uint64_t depth = 0;
        std::vector<std::string> technical_exclusions;
        bool complete_region_atoms = false;
        bool complete_hierarchy = false;
    };

    struct JsonlPublication
    {
        std::filesystem::path path;
        std::string sha256;
        std::uint64_t bytes = 0;
        std::uint64_t record_count = 0;
        std::uint64_t canonical_pair_count = 0;
    };

    struct ExportBundlePublication
    {
        std::filesystem::path output_directory;
        JsonlPublication sites;
        JsonlPublication native_regions;
        JsonlPublication haplotype_traversals;
        JsonlPublication receipt;
    };

    struct ExportTestHooks
    {
        // Test hook. 0 means off, and 1 to 4 make the export fail just before
        // writing sites, regions, traversals or the final record file
        std::uint32_t fail_before_member = 0;
    };

    // Writes all files in a temp folder, then moves it into place with one renameat2
    // Never replaces an existing output. A failed run leaves files only in staging_parent
    ExportBundlePublication
    write_export_bundle_no_clobber(const std::filesystem::path &output_directory,
                                   const std::filesystem::path &staging_parent,
                                   const ExportBinding &binding, const ExportBundleNames &names,
                                   const std::vector<SiteExportRecord> &sites,
                                   const std::vector<NativeRegionExportRecord> &native_regions,
                                   const std::vector<PairTraversals> &haplotype_traversals,
                                   const ExportTestHooks &test_hooks = {});

    // The producer must give each sorted pair of sites once. before_commit runs after all
    // files are written and before the folder is moved
    using PairTraversalProducer = std::function<void(const PairTraversalVisitor &)>;
    ExportBundlePublication write_export_bundle_streamed_no_clobber(
        const std::filesystem::path &output_directory, const std::filesystem::path &staging_parent,
        const ExportBinding &binding, const ExportBundleNames &names,
        const std::vector<SiteExportRecord> &sites,
        const std::vector<NativeRegionExportRecord> &native_regions,
        const PairTraversalProducer &produce, const std::function<void()> &before_commit = {},
        const ExportTestHooks &test_hooks = {});

    // Reads the table that links individuals to haplotypes and translates source haplotypes with it.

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

    // Translates the haplotypes seen at the two ends of a region into haplotype groups.

    // Builds the map from input haplotype ids to haplotype group ids once and reuses it for every endpoint.
    // project() is const and thread safe
    class CarrierSupportProjector
    {
      public:
        CarrierSupportProjector(const std::vector<SourceCarrierKey> &source_carriers,
                                const CarrierProjection &projection);

        std::vector<CohortCarrierKey>
        project(const std::vector<SourceCarrierKey> &endpoint_source_carriers) const;

      private:
        std::map<SourceCarrierKey, std::optional<CohortCarrierKey>> source_to_cohort_;
    };

    // Maps the haplotypes of one endpoint to group ids, by id only and without parsing names.
    // The result is sorted with no repeats. For many endpoints use CarrierSupportProjector
    std::vector<CohortCarrierKey>
    project_endpoint_carriers(const std::vector<SourceCarrierKey> &endpoint_source_carriers,
                              const std::vector<SourceCarrierKey> &source_carriers,
                              const CarrierProjection &projection);

    // Inputs are the sorted haplotype sets of the two endpoints.
    // Empty means unknown, equal means isobubble, else allobubble
    std::string classify_boundary_support(const std::vector<CohortCarrierKey> &first,
                                          const std::vector<CohortCarrierKey> &second);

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

    // Connects the region data to the JSONL export, and hashes the graph pieces in a region.

    struct NativeProvenanceExport
    {
        std::vector<NativeRegionExportRecord> native_regions;
        std::string region_atom_universe_sha256;
    };

    using NativePairVisitor = std::function<void(const Pair &)>;
    using NativePairStream = std::function<void(const NativePairVisitor &)>;

    // per call data, never stored, and each clique keeps only its endpoints
    // visit() merges clique pairs and explicit pairs into one sorted unique list
    struct NativePairFactors
    {
        std::vector<std::vector<Endpoint>> cliques;
        std::vector<Pair> explicit_pairs;
        void visit(const NativePairVisitor &consume) const;
    };

    class NativeProvenanceCollector
    {
      public:
        NativeProvenanceCollector();
        ~NativeProvenanceCollector();

        NativeProvenanceCollector(const NativeProvenanceCollector &) = delete;
        NativeProvenanceCollector &operator=(const NativeProvenanceCollector &) = delete;

        NativeProvenanceExport
        finish(const std::vector<Pair> &expected_native_pairs,
               const std::function<RegionAtomEvidence(const Pair &)> &resolve = {});

        // pairs must come sorted, with no repeats, all from the expected set
        NativeProvenanceExport
        finish_stream(const NativePairStream &expected_native_pairs,
                      const std::function<RegionAtomEvidence(const Pair &)> &resolve = {});

      private:
        struct Observation
        {
            std::string tag;
            RegionAtomEvidence evidence;
        };

        static void callback(std::string_view tag, std::string_view first_node, bool first_reverse,
                             std::string_view second_node, bool second_reverse,
                             const RegionAtomEvidence &evidence);

        void observe(std::string_view tag, std::string_view first_node, bool first_reverse,
                     std::string_view second_node, bool second_reverse,
                     const RegionAtomEvidence &evidence);
        void detach() noexcept;

        static std::mutex registry_mutex_;
        static NativeProvenanceCollector *active_;

        std::mutex observations_mutex_;
        std::map<Pair, std::vector<Observation>> observations_;
        bool attached_ = false;
        bool finished_ = false;
    };

    std::string region_atom_universe_sha256(std::vector<std::string> atoms);

    // The string_views only need to stay valid during this call
    std::string region_atom_universe_sha256_views(std::vector<std::string_view> atoms);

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
