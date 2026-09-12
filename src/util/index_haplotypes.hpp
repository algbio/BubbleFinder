// Haplotype paths stored in a .spqri index, next to its SPQR trees. For each node it keeps which haplotypes visit
// it, and for each bubble end the list of haplotypes that visit it (the postings). Haplobubbles need this to sort
// pairs into isobubbles and allobubbles without reading all the paths again.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"

// Maps the graph nodes on haplotypes to their global name index
namespace gfa_wide
{
    struct Graph;
}

namespace gbwt
{
    class GBWT;
}

namespace gbwtgraph
{
    class GBWTGraph;
}

namespace spqr_partition_index
{
    namespace haplotype_postings
    {
        class GlobalNodeNamesReceipt;
    }
}

namespace spqr_haplotype_projection
{

    using Sha256Digest = std::array<std::uint8_t, 32>;

    inline constexpr std::uint64_t missing_global_ordinal =
        std::numeric_limits<std::uint64_t>::max();
    inline constexpr std::uint8_t continue_forward = 1u << 0;
    inline constexpr std::uint8_t continue_reverse = 1u << 1;
    inline constexpr std::uint8_t known_continuation_flags = continue_forward | continue_reverse;

    enum class ProjectionSource : std::uint8_t
    {
        Gfa = 0,
        Gbwt = 1,
    };

    enum class ProjectionMode : std::uint8_t
    {
        IdentityOrdinal = 0,
        NodeOnly = 1,
        SegmentManyToOne = 2,
    };

    enum class ProjectionStorage : std::uint8_t
    {
        Identity = 0,
        Dense32 = 1,
        Rank = 2,
    };

    enum class OrientationPolicy : std::uint8_t
    {
        RawIdWithExplicitForwardReverseContinuation = 1,
    };

    struct ProjectionHit
    {
        std::uint64_t global_ordinal = missing_global_ordinal;
        std::uint8_t continuation_flags = 0;

        bool continues_forward() const noexcept
        {
            return (continuation_flags & continue_forward) != 0;
        }

        bool continues_reverse() const noexcept
        {
            return (continuation_flags & continue_reverse) != 0;
        }
    };

    struct ProjectionReceipt
    {
        ProjectionSource source = ProjectionSource::Gfa;
        ProjectionMode mode = ProjectionMode::IdentityOrdinal;
        ProjectionStorage storage = ProjectionStorage::Identity;
        OrientationPolicy orientation =
            OrientationPolicy::RawIdWithExplicitForwardReverseContinuation;

        std::uint64_t mapped_raw_nodes = 0;
        std::uint64_t global_ordinal_count = 0;
        std::uint64_t many_to_one_global_ordinals = 0;
        std::uint64_t forward_continuations = 0;
        std::uint64_t reverse_continuations = 0;

        // min and max are 0 when the count is 0
        std::uint64_t raw_id_min = 0;
        std::uint64_t raw_id_max = 0;
        std::uint64_t raw_id_span = 0;
        std::uint64_t global_ordinal_min = 0;
        std::uint64_t global_ordinal_max = 0;
        std::uint64_t global_ordinal_span = 0;

        // mapping_sha256 is computed over these parts.
        //   BE64(domain.size) || domain ||
        //   BE64(mapped_raw_nodes) ||
        //   then, in increasing raw_id order
        //     BE64(raw_id) || BE64(global_ordinal) || continuation_flags as u8
        // where domain is "spqr_haplotype_projection.raw_to_global.v1".
        // The storage kind is not hashed, so Dense32 and Rank give the same hash.
        Sha256Digest mapping_sha256{};
        Sha256Digest globnam_sha256{};
    };

    struct BuildOptions
    {
        // Dense32 only if every number is below UINT32_MAX and it fits in this size
        std::uint64_t dense32_max_bytes = std::uint64_t{1} * 1024u * 1024u * 1024u;

        // Memory limit for both kinds, checked before allocating
        std::uint64_t storage_max_bytes = std::uint64_t{2} * 1024u * 1024u * 1024u;
    };

    class ProjectionCapability;

    namespace test_support
    {
        class SealedFixtureInput;
        ProjectionCapability build_fixture(SealedFixtureInput &&input);
    }

    // holds no data of its own, and is invalid once its ProjectionCapability moves or dies
    // the Graph and GBWT it reads must outlive it too
    class ProjectionView
    {
      public:
        ProjectionView(const ProjectionView &) noexcept = default;
        ProjectionView &operator=(const ProjectionView &) noexcept = default;

        bool valid() const noexcept { return valid_; }
        ProjectionSource source() const noexcept { return receipt_->source; }
        ProjectionMode mode() const noexcept { return receipt_->mode; }
        ProjectionStorage storage() const noexcept { return receipt_->storage; }
        std::uint64_t global_ordinal_count() const noexcept
        {
            return receipt_->global_ordinal_count;
        }
        const Sha256Digest &fingerprint() const noexcept { return receipt_->mapping_sha256; }
        const ProjectionReceipt &receipt() const noexcept { return *receipt_; }

        void require_source(ProjectionSource expected) const;
        void require_global_source(const gfa_wide::Graph &source) const;
        void require_gbwt_source(const gbwt::GBWT &source) const;

        // Fast lookup. The flags say whether the node continues the same segment in each direction
        inline bool try_project(std::uint64_t raw_id, ProjectionHit &result) const noexcept
        {
            result.global_ordinal = missing_global_ordinal;
            result.continuation_flags = 0;

            if (!valid_)
                return false;
            if (receipt_->storage == ProjectionStorage::Identity)
            {
                if (raw_id >= receipt_->global_ordinal_count)
                    return false;
                result.global_ordinal = raw_id;
                return true;
            }

            if (raw_id < first_raw_id_)
                return false;
            const std::uint64_t offset = raw_id - first_raw_id_;
            if (offset >= raw_id_span_)
                return false;
            const std::size_t index = static_cast<std::size_t>(offset);
            const std::size_t word = index >> 6u;
            const unsigned bit = static_cast<unsigned>(index & 63u);

            if (receipt_->storage == ProjectionStorage::Dense32)
            {
                const std::uint32_t encoded = dense32_[index];
                if (encoded == std::numeric_limits<std::uint32_t>::max())
                {
                    return false;
                }
                result.global_ordinal = encoded;
            }
            else
            {
                if (!test_bit(occupied_words_, word, bit))
                    return false;
                if (receipt_->mode == ProjectionMode::NodeOnly)
                {
                    result.global_ordinal =
                        rank_prefix_[word] + popcount64(rank_words_[word] & lower_mask(bit));
                }
                else
                {
                    const std::uint64_t rank_inclusive =
                        rank_prefix_[word] + popcount64(rank_words_[word] & inclusive_mask(bit));
                    if (rank_inclusive == 0)
                        return false;
                    result.global_ordinal = rank_inclusive - 1u;
                }
            }

            if (test_bit(forward_words_, word, bit))
            {
                result.continuation_flags |= continue_forward;
            }
            if (test_bit(reverse_words_, word, bit))
            {
                result.continuation_flags |= continue_reverse;
            }
            return result.global_ordinal < receipt_->global_ordinal_count;
        }

        inline std::uint64_t global_or_missing(std::uint64_t raw_id) const noexcept
        {
            ProjectionHit result;
            return try_project(raw_id, result) ? result.global_ordinal : missing_global_ordinal;
        }

      private:
        ProjectionView(bool valid, const gfa_wide::Graph *global_source_identity,
                       const gbwt::GBWT *gbwt_source_identity, const ProjectionReceipt *receipt,
                       std::uint64_t first_raw_id, std::uint64_t raw_id_span,
                       const std::uint32_t *dense32, const std::uint64_t *occupied_words,
                       const std::uint64_t *rank_words, const std::uint64_t *rank_prefix,
                       const std::uint64_t *forward_words,
                       const std::uint64_t *reverse_words) noexcept
            : valid_(valid), global_source_identity_(global_source_identity),
              gbwt_source_identity_(gbwt_source_identity), receipt_(receipt),
              first_raw_id_(first_raw_id), raw_id_span_(raw_id_span), dense32_(dense32),
              occupied_words_(occupied_words), rank_words_(rank_words), rank_prefix_(rank_prefix),
              forward_words_(forward_words), reverse_words_(reverse_words)
        {
        }

        static inline std::uint64_t popcount64(std::uint64_t value) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            return static_cast<std::uint64_t>(__builtin_popcountll(value));
#else
            std::uint64_t count = 0;
            while (value != 0)
            {
                value &= value - 1u;
                ++count;
            }
            return count;
#endif
        }

        static inline std::uint64_t lower_mask(unsigned bit) noexcept
        {
            return bit == 0 ? 0u : ((std::uint64_t{1} << bit) - 1u);
        }

        static inline std::uint64_t inclusive_mask(unsigned bit) noexcept
        {
            return bit == 63u ? std::numeric_limits<std::uint64_t>::max()
                              : ((std::uint64_t{1} << (bit + 1u)) - 1u);
        }

        static inline bool test_bit(const std::uint64_t *words, std::size_t word,
                                    unsigned bit) noexcept
        {
            return words != nullptr && ((words[word] >> bit) & std::uint64_t{1}) != 0;
        }

        bool valid_;
        const gfa_wide::Graph *global_source_identity_;
        const gbwt::GBWT *gbwt_source_identity_;
        const ProjectionReceipt *receipt_;
        std::uint64_t first_raw_id_;
        std::uint64_t raw_id_span_;
        const std::uint32_t *dense32_;
        const std::uint64_t *occupied_words_;
        const std::uint64_t *rank_words_;
        const std::uint64_t *rank_prefix_;
        const std::uint64_t *forward_words_;
        const std::uint64_t *reverse_words_;

        friend class ProjectionCapability;
    };

    // Keeps the arrays. The Graph and GBWT it points to must outlive it
    class ProjectionCapability
    {
      public:
        ProjectionCapability(const ProjectionCapability &) = delete;
        ProjectionCapability &operator=(const ProjectionCapability &) = delete;
        ProjectionCapability(ProjectionCapability &&other) noexcept;
        ProjectionCapability &operator=(ProjectionCapability &&other) noexcept;
        ~ProjectionCapability() = default;

        ProjectionView view() const noexcept;
        const ProjectionReceipt &receipt() const noexcept { return receipt_; }
        void require_global_source(const gfa_wide::Graph &source) const;
        void require_gbwt_source(const gbwt::GBWT &source) const;

      private:
        ProjectionCapability(
            const gfa_wide::Graph *global_source_identity, const gbwt::GBWT *gbwt_source_identity,
            ProjectionReceipt receipt, std::uint64_t first_raw_id, std::uint64_t raw_id_span,
            std::vector<std::uint32_t> dense32, std::vector<std::uint64_t> occupied_words,
            std::vector<std::uint64_t> rank_words, std::vector<std::uint64_t> rank_prefix,
            std::vector<std::uint64_t> forward_words, std::vector<std::uint64_t> reverse_words);

        bool valid_ = false;
        const gfa_wide::Graph *global_source_identity_ = nullptr;
        const gbwt::GBWT *gbwt_source_identity_ = nullptr;
        ProjectionReceipt receipt_;
        std::uint64_t first_raw_id_ = 0;
        std::uint64_t raw_id_span_ = 0;
        std::vector<std::uint32_t> dense32_;
        std::vector<std::uint64_t> occupied_words_;
        std::vector<std::uint64_t> rank_words_;
        std::vector<std::uint64_t> rank_prefix_;
        std::vector<std::uint64_t> forward_words_;
        std::vector<std::uint64_t> reverse_words_;

        friend ProjectionCapability build_gfa_identity_projection(
            const gfa_wide::Graph &,
            const spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt &);
        friend ProjectionCapability build_gbwt_projection(
            const gbwtgraph::GBWTGraph &, const gfa_wide::Graph &,
            const spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt &,
            const BuildOptions &);
        friend ProjectionCapability
        test_support::build_fixture(test_support::SealedFixtureInput &&);
    };

    ProjectionCapability build_gfa_identity_projection(
        const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt &globnam);

    ProjectionCapability build_gbwt_projection(
        const gbwtgraph::GBWTGraph &source, const gfa_wide::Graph &global_graph,
        const spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt &globnam,
        const BuildOptions &options = {});

#if defined(BUBBLEFINDER_SPQR_HAPLOTYPE_PROJECTION_TESTING)
    namespace test_support
    {

        struct FixtureRecord
        {
            std::uint64_t raw_id = 0;
            std::uint64_t global_ordinal = 0;
            std::uint8_t continuation_flags = 0;
        };

        // only complete in unit tests, so normal code can't call build_fixture()
        class SealedFixtureInput
        {
          public:
            SealedFixtureInput(ProjectionSource source, ProjectionMode mode,
                               std::uint64_t global_ordinal_count, Sha256Digest globnam_sha256,
                               std::vector<FixtureRecord> records, BuildOptions options = {});

          private:
            ProjectionSource source_;
            ProjectionMode mode_;
            std::uint64_t global_ordinal_count_;
            Sha256Digest globnam_sha256_;
            std::vector<FixtureRecord> records_;
            BuildOptions options_;

            friend ProjectionCapability build_fixture(SealedFixtureInput &&);
        };

    }
#endif

}

// Builds haplotype presence bit tables by scanning the GBZ paths forward.
namespace gbwt
{
    class GBWT;
}

namespace gfa_wide
{
    struct Graph;
}

namespace gbz_presence_profiles
{

    inline constexpr std::size_t logical_groups_per_scan_chunk = 16u;
    inline constexpr std::size_t raw_nodes_per_transpose_tile = 4096u;

    enum class ScratchStorage : std::uint8_t
    {
        Memory = 0,
        TemporaryFile = 1,
    };

    // Haplotype groups in CSR form (offsets plus members). Members are GBWT sequence ids or GFA path numbers,
    // depending on the overload. A haplotype can have many fragments, but each one is in at most one group
    struct LogicalGroupingView
    {
        const std::vector<std::uint64_t> *group_offsets = nullptr;
        const std::vector<std::uint64_t> *forward_sequence_ids = nullptr;
        std::string fingerprint;
    };

    // Reads path steps in CSR form (offsets plus node ids) without copying node_ids
    struct GfaPathStepsView
    {
        const std::vector<std::uint64_t> *path_offsets = nullptr;
        const std::vector<std::uint64_t> *node_ids = nullptr;
        std::string source_fingerprint;
    };

    struct Options
    {
        // Required. The worker count comes from -j, never from OpenMP or the environment
        std::size_t workers = 0;

        ScratchStorage scratch_storage = ScratchStorage::Memory;
        std::uint64_t memory_limit_bytes = 0;
        std::uint64_t disk_limit_bytes = 0;
        std::uint64_t disk_reserve_bytes = 0;
        std::filesystem::path scratch_directory;
    };

    struct BuildStatistics
    {
        ScratchStorage scratch_storage = ScratchStorage::Memory;
        std::size_t workers_requested = 0;
        std::size_t workers_used = 0;
        std::uint64_t logical_groups = 0;
        std::uint64_t forward_sequences = 0;
        std::uint64_t raw_nodes = 0;
        std::uint64_t row_words = 0;
        std::uint64_t plane_bytes = 0;
        std::uint64_t scan_chunks = 0;
        std::uint64_t scanned_steps = 0;
        std::uint64_t unique_group_node_bits = 0;
        std::uint64_t duplicate_group_node_visits = 0;
        std::uint64_t admitted_memory_bytes = 0;
        std::uint64_t admitted_disk_bytes = 0;
        std::uint64_t disk_available_bytes = 0;
        std::uint64_t disk_reserve_bytes = 0;
        double build_index_seconds = 0.0;
        double scan_seconds = 0.0;
        spqr_haplotype_projection::ProjectionMode projection_mode =
            spqr_haplotype_projection::ProjectionMode::IdentityOrdinal;
        spqr_haplotype_projection::Sha256Digest projection_fingerprint{};
        std::string grouping_fingerprint;
        std::string source_fingerprint;
    };

    struct TransposeStatistics
    {
        std::size_t workers_requested = 0;
        std::size_t workers_used = 0;
        std::uint64_t tiles = 0;
        std::uint64_t raw_profiles = 0;
        std::uint64_t nonempty_profiles = 0;
        std::uint64_t profile_bits = 0;
        double transpose_seconds = 0.0;
        // Hash of which haplotypes visit each node. A GFA and a GBWT of the same data give the same hash
        std::string profile_content_sha256;
        spqr_haplotype_projection::Sha256Digest projection_receipt_sha256{};
    };

    class PresenceBitPlane;

    // Only the GBWT scan creates this. The presence table (which haplotypes visit each node), the graph
    // and the GBWT it points to must outlive it
    class ForwardScanTopologyReceipt
    {
      public:
        ForwardScanTopologyReceipt(const ForwardScanTopologyReceipt &) = delete;
        ForwardScanTopologyReceipt &operator=(const ForwardScanTopologyReceipt &) = delete;
        ForwardScanTopologyReceipt(ForwardScanTopologyReceipt &&) = delete;
        ForwardScanTopologyReceipt &operator=(ForwardScanTopologyReceipt &&) = delete;

        std::uint64_t graph_nodes() const noexcept { return graph_nodes_; }
        std::uint64_t graph_edges() const noexcept { return graph_edges_; }
        std::uint64_t physical_records() const noexcept { return physical_records_; }
        std::uint64_t forward_steps() const noexcept { return forward_steps_; }
        std::uint64_t checked_transitions() const noexcept { return checked_transitions_; }
        const std::vector<std::uint64_t> &forward_path_lengths() const noexcept
        {
            return forward_path_lengths_;
        }
        const std::string &forward_path_lengths_sha256() const noexcept
        {
            return forward_path_lengths_sha256_;
        }
        const spqr_haplotype_projection::Sha256Digest &projection_sha256() const noexcept
        {
            return projection_receipt_.mapping_sha256;
        }
        const std::string &grouping_fingerprint() const noexcept { return grouping_fingerprint_; }

        void
        require_sources(const gfa_wide::Graph &graph, const gbwt::GBWT &index,
                        const spqr_haplotype_projection::ProjectionCapability &projection) const;

      private:
        ForwardScanTopologyReceipt(const gfa_wide::Graph *graph_identity,
                                   const gbwt::GBWT *gbwt_identity,
                                   spqr_haplotype_projection::ProjectionReceipt projection_receipt,
                                   std::uint64_t graph_nodes, std::uint64_t graph_edges,
                                   std::uint64_t physical_records, std::uint64_t forward_steps,
                                   std::uint64_t checked_transitions,
                                   std::vector<std::uint64_t> forward_path_lengths,
                                   std::string forward_path_lengths_sha256,
                                   std::string grouping_fingerprint);

        const gfa_wide::Graph *graph_identity_ = nullptr;
        const gbwt::GBWT *gbwt_identity_ = nullptr;
        spqr_haplotype_projection::ProjectionReceipt projection_receipt_{};
        std::uint64_t graph_nodes_ = 0;
        std::uint64_t graph_edges_ = 0;
        std::uint64_t physical_records_ = 0;
        std::uint64_t forward_steps_ = 0;
        std::uint64_t checked_transitions_ = 0;
        std::vector<std::uint64_t> forward_path_lengths_;
        std::string forward_path_lengths_sha256_;
        std::string grouping_fingerprint_;

        friend class PresenceBitPlane;
        friend PresenceBitPlane
        build_forward_presence_bit_plane(const gbwt::GBWT &, const gfa_wide::Graph &,
                                         const spqr_haplotype_projection::ProjectionCapability &,
                                         const LogicalGroupingView &, const Options &);
    };

    class ProfileSink
    {
      public:
        virtual ~ProfileSink() = default;

        // Called on one thread, once per id in increasing order. The words array is valid only during the call
        virtual void consume(std::uint64_t raw_ordinal, const std::uint64_t *words,
                             std::size_t word_count, std::uint64_t cardinality) = 0;
    };

    class PresenceBitPlane
    {
      public:
        PresenceBitPlane(PresenceBitPlane &&) noexcept;
        PresenceBitPlane &operator=(PresenceBitPlane &&) noexcept;
        ~PresenceBitPlane();

        PresenceBitPlane(const PresenceBitPlane &) = delete;
        PresenceBitPlane &operator=(const PresenceBitPlane &) = delete;

        const BuildStatistics &statistics() const noexcept;
        bool has_topology_receipt() const noexcept;
        const ForwardScanTopologyReceipt &topology_receipt() const;
        TransposeStatistics transpose(ProfileSink &sink, std::size_t workers) const;

      private:
        struct Impl;
        explicit PresenceBitPlane(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;

        friend PresenceBitPlane
        build_forward_presence_bit_plane(const gbwt::GBWT &,
                                         const spqr_haplotype_projection::ProjectionView &,
                                         const LogicalGroupingView &, const Options &);
        friend PresenceBitPlane
        build_forward_presence_bit_plane(const gbwt::GBWT &, const gfa_wide::Graph &,
                                         const spqr_haplotype_projection::ProjectionCapability &,
                                         const LogicalGroupingView &, const Options &);
        friend PresenceBitPlane
        build_forward_presence_bit_plane(const GfaPathStepsView &,
                                         const spqr_haplotype_projection::ProjectionView &,
                                         const LogicalGroupingView &, const Options &);
    };

    PresenceBitPlane
    build_forward_presence_bit_plane(const gbwt::GBWT &index,
                                     const spqr_haplotype_projection::ProjectionView &projection,
                                     const LogicalGroupingView &grouping, const Options &options);

    PresenceBitPlane build_forward_presence_bit_plane(
        const gbwt::GBWT &index, const gfa_wide::Graph &graph,
        const spqr_haplotype_projection::ProjectionCapability &projection,
        const LogicalGroupingView &grouping, const Options &options);

    PresenceBitPlane
    build_forward_presence_bit_plane(const GfaPathStepsView &paths,
                                     const spqr_haplotype_projection::ProjectionView &projection,
                                     const LogicalGroupingView &grouping, const Options &options);

}

// Groups the paths of a GBWT index into haplotypes (by sample and haplotype number),
// with a saved summary to compare against.
namespace gbwt
{
    class GBWT;
}

namespace spqr_partition_index::gbwt_logical_haplotypes
{

    inline constexpr std::uint32_t mapping_format_version = 1;

    enum class RuleId : std::uint32_t
    {
        ExplicitDerivedFromGbwtMetadataV1 = 1,
        ExplicitPhysicalSingletonsV1 = 2,
    };

    using Sha256Digest = std::array<std::uint8_t, 32>;

    // Small summary of the mapping, for saving and comparing.
    // Use Capability to actually map haplotypes
    struct Receipt
    {
        std::uint32_t format_version = mapping_format_version;
        RuleId rule_id = RuleId::ExplicitPhysicalSingletonsV1;
        std::uint64_t physical_records = 0;
        std::uint64_t logical_groups = 0;
        std::uint64_t eligible_groups = 0; // Same as logical_groups under both grouping rules
        std::uint64_t excluded_groups = 0; // always 0 with the current grouping rules
        Sha256Digest mapping_sha256{};
    };

    // Grouped haplotype ids are numbered from 0 up, in the order each group first appears in the GBWT
    class Capability final
    {
      public:
        Capability(const Capability &) = delete;
        Capability &operator=(const Capability &) = delete;
        Capability(Capability &&other) noexcept;
        Capability &operator=(Capability &&other) noexcept;
        ~Capability() = default;

        const Receipt &receipt() const noexcept { return receipt_; }
        const std::vector<std::uint64_t> &record_to_logical() const noexcept
        {
            return record_to_logical_;
        }
        std::uint64_t logical_for_record(std::uint64_t record) const;
        void require_source(const gbwt::GBWT &source) const;

      private:
        Capability(const gbwt::GBWT *source_identity, Receipt receipt,
                   std::vector<std::uint64_t> record_to_logical) noexcept;

        const gbwt::GBWT *source_identity_ = nullptr;
        Receipt receipt_{};
        std::vector<std::uint64_t> record_to_logical_;

        friend Capability derive(const gbwt::GBWT &, RuleId);
    };

    // The metadata rule groups paths by (sample, phase), with ids in first seen order.
    // A missing phase is a normal value.
    // With PhysicalSingletons, each path p is its own haplotype p
    Capability derive(const gbwt::GBWT &source, RuleId rule);

    // Use the metadata rule when path names carry metadata, else make each path its own haplotype
    Capability derive_default(const gbwt::GBWT &source);

}

// Haplotype paths stored in the index next to its SPQR parts
namespace spqr_partition_index
{

    inline constexpr SectionType global_haplotypes_section_type = {'G', 'L', 'O', 'B',
                                                                   'H', 'A', 'P', 'S'};
    inline constexpr std::uint32_t global_haplotypes_v2_version = 2;
    inline constexpr std::uint32_t global_haplotypes_packed_v4_version = 4;

    struct GlobalHaplotypes
    {
        std::uint32_t source_version = 0;
        std::uint64_t graph_nodes = 0;
        std::vector<gfa_wide::HaplotypePath> paths;
        gfa_wide::HaplotypeSteps steps;

        bool has_explicit_eligibility() const noexcept
        {
            return source_version == global_haplotypes_v2_version ||
                   source_version == global_haplotypes_packed_v4_version;
        }
        void validate() const;
        static GlobalHaplotypes read(std::istream &in);
        static GlobalHaplotypes read(std::istream &in, std::uint64_t size);
    };

    void write_global_haplotypes(std::ostream &out, const gfa_wide::Graph &graph);
    void write_global_haplotypes(std::ostream &out, const gfa_wide::Graph &graph,
                                 std::uint32_t workers);
    bool can_write_global_haplotypes_v4(const gfa_wide::Graph &graph) noexcept;
    void write_global_haplotypes_v4(std::ostream &out, const gfa_wide::Graph &graph,
                                    std::uint32_t workers);

    // Optional section with sample and haplotype names for each path. It holds path data only
    inline constexpr SectionType source_carrier_metadata_section_type = {'C', 'A', 'R', 'R',
                                                                         'M', 'E', 'T', 'A'};
    using SourceCarrierDigest = std::array<std::uint8_t, 32>;
    struct SourceCarrierIdentity
    {
        std::string sample, haplotype;
    };
    struct SourceCarrierBindings
    {
        SourceCarrierDigest source_sha256{}, globname_sha256{}, globhaps_sha256{};
        std::uint64_t graph_nodes = 0, physical_records = 0, source_steps = 0;
        std::uint64_t excluded_records = 0; // checked against the global haplotype flags
    };
    class SourceCarrierMetadata
    {
      public:
        const std::vector<SourceCarrierIdentity> &carriers() const noexcept { return carriers_; }
        const std::vector<std::uint64_t> &record_carrier_ids() const noexcept { return records_; }
        std::uint64_t excluded_records() const noexcept { return excluded_; }
        const SourceCarrierBindings &bindings() const noexcept { return bindings_; }

      private:
        SourceCarrierBindings bindings_{};
        std::vector<SourceCarrierIdentity> carriers_;
        std::vector<std::uint64_t> records_;
        std::uint64_t excluded_ = 0;
        friend SourceCarrierMetadata prepare_source_carrier_metadata(const std::filesystem::path &,
                                                                     const gfa_wide::Graph &);
        friend void write_source_carrier_metadata(std::ostream &, const SourceCarrierMetadata &,
                                                  const SourceCarrierDigest &,
                                                  const SourceCarrierDigest &);
        friend SourceCarrierMetadata read_source_carrier_metadata(std::istream &, std::uint64_t,
                                                                  const SourceCarrierBindings &);
    };

    // Optional. Reads the whole input file again, and needs the graph paths still loaded
    // Path ids do not change, so normal results stay the same
    SourceCarrierMetadata prepare_source_carrier_metadata(const std::filesystem::path &source,
                                                          const gfa_wide::Graph &graph);
    // Reuses the digests the name and haplotype writers already made
    void write_source_carrier_metadata(std::ostream &, const SourceCarrierMetadata &,
                                       const SourceCarrierDigest &globname_sha256,
                                       const SourceCarrierDigest &globhaps_sha256);
    // A missing section means not supported. Never guess the path identities
    SourceCarrierMetadata read_source_carrier_metadata(std::istream &, std::uint64_t section_bytes,
                                                       const SourceCarrierBindings &);

}

// Groups paths into haplotypes (by sample and haplotype number) and picks those that can be used.
namespace spqr_partition_index::logical_haplotypes
{

    enum class EligibilityProvenance : std::uint8_t
    {
        Unknown = 0,
        ExplicitSource = 1,
        LegacyImplicit = 2,
    };

    struct LogicalHaplotypeGroup
    {
        std::size_t first_record = 0;
        std::size_t fragment_begin = 0;
        std::size_t fragment_end = 0;
        bool keyed = false;
        bool eligible = true;
    };

    struct LogicalHaplotypePartition
    {
        EligibilityProvenance eligibility_provenance = EligibilityProvenance::Unknown;

        // Groups are ordered by their first record in the input
        std::vector<LogicalHaplotypeGroup> groups;

        // Record indices for each group, stored flat with offsets, in file order
        std::vector<std::size_t> fragment_record_indices;

        std::vector<std::size_t> record_to_logical;

        void require_explicit_source() const;
        bool strict_group_eligible(std::size_t group) const;
    };

    // Takes no plain path list on purpose, because the input must say
    // where its paths come from
    LogicalHaplotypePartition group_logical_haplotypes(const GlobalHaplotypes &source);

}

// For each endpoint name, stores which haplotypes visit it
// Kept next to the global haplotype section
namespace spqr_partition_index
{

    namespace top_view::writer
    {
        class CanonicalNameNamespaceStorage;
    }

    namespace embedded_gbwt
    {
        class Receipt;
    }

    namespace gbwt_logical_haplotypes
    {
        class Capability;
    }

    namespace haplotypes_v3
    {
        class Metadata;
        struct Record;
    }
    inline constexpr SectionType haplotype_postings_section_type = {'H', 'A', 'P', 'P',
                                                                    'O', 'S', 'T', 'S'};

    namespace haplotype_postings
    {

        inline constexpr std::array<char, 8> magic = {'B', 'F', 'H', 'P', 'O', 'S', 'T', '1'};
        inline constexpr std::uint32_t format_version = 1;
        inline constexpr std::uint32_t preamble_bytes = 32;
        inline constexpr std::uint32_t disk_header_bytes = 256;
        inline constexpr std::uint64_t section_alignment = 64;

        enum class Encoding : std::uint32_t
        {
            empty_implicit_zero = 0,
            profile_dict64 = 1,
        };

        inline constexpr std::uint32_t has_globhaps_flag = 1u << 0;
        inline constexpr std::uint32_t exact_payload_fingerprints_flag = 1u << 1;
        inline constexpr std::uint32_t canonical_name_union_flag = 1u << 2;
        inline constexpr std::uint32_t topology_validated_flag = 1u << 3;
        inline constexpr std::uint32_t known_flags =
            has_globhaps_flag | exact_payload_fingerprints_flag | canonical_name_union_flag |
            topology_validated_flag;

        // These values are saved in files. Add a new value instead of changing a rule
        inline constexpr std::uint32_t grouping_sample_haplotype_first_v1 = 1;
        inline constexpr std::uint32_t grouping_gbwt_sample_phase_first_v1 = 2;
        inline constexpr std::uint32_t grouping_gbwt_physical_singletons_v1 = 3;
        inline constexpr std::uint32_t eligibility_fragment_and_v1 = 1;
        inline constexpr std::uint32_t eligibility_gbwt_all_explicit_v1 = 2;
        inline constexpr std::uint32_t name_exact_globname_union_v1 = 1;
        inline constexpr std::uint32_t profile_order_hash_bitmap_lex_v1 = 1;
        inline constexpr std::uint32_t profile_order_interned_v1 = 2;
        inline constexpr std::uint32_t explicit_globhaps_v2_version = 2;
        inline constexpr std::uint32_t embedded_globhaps_v3_version = 3;
        inline constexpr std::uint32_t explicit_globhaps_v4_version = 4;
        inline constexpr std::uint32_t explicit_globhaps_version = explicit_globhaps_v4_version;

        using Sha256Digest = std::array<std::uint8_t, 32>;

        class Prepared;
        class PreparedProfileView;
        class ScientificNameLayout;
        class CanonicalNameNamespaceAuthority;
        class ExplicitEligibilityAuthority;
        class LogicalProfilePlaneSource;
        struct BuildOptions;

        class GlobalNodeNamesReceipt
        {
          public:
            GlobalNodeNamesReceipt(const GlobalNodeNamesReceipt &) = delete;
            GlobalNodeNamesReceipt &operator=(const GlobalNodeNamesReceipt &) = delete;
            GlobalNodeNamesReceipt(GlobalNodeNamesReceipt &&) noexcept = default;
            GlobalNodeNamesReceipt &operator=(GlobalNodeNamesReceipt &&) noexcept = default;

            const Sha256Digest &digest() const noexcept { return digest_; }
            std::uint64_t graph_nodes() const noexcept { return graph_nodes_; }
            void require_source(const gfa_wide::Graph &graph) const;

          private:
            GlobalNodeNamesReceipt(Sha256Digest digest, std::uint64_t graph_nodes,
                                   const gfa_wide::Graph *source_identity) noexcept;

            Sha256Digest digest_{};
            std::uint64_t graph_nodes_ = 0;
            const gfa_wide::Graph *source_identity_ = nullptr;

            friend class Prepared;
            friend GlobalNodeNamesReceipt
            write_global_node_names_with_receipt(std::ostream &, const gfa_wide::Graph &);
            friend GlobalNodeNamesReceipt
            write_global_node_names_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                 const Prepared &);
            friend GlobalNodeNamesReceipt
            write_global_node_names_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                 CanonicalNameNamespaceAuthority &);
        };

        // Holds the global name groups. Built once, never sorted again, and can only be moved
        class CanonicalNameNamespaceAuthority
        {
          public:
            CanonicalNameNamespaceAuthority();
            ~CanonicalNameNamespaceAuthority();
            CanonicalNameNamespaceAuthority(const CanonicalNameNamespaceAuthority &) = delete;
            CanonicalNameNamespaceAuthority &
            operator=(const CanonicalNameNamespaceAuthority &) = delete;
            CanonicalNameNamespaceAuthority(CanonicalNameNamespaceAuthority &&) noexcept;
            CanonicalNameNamespaceAuthority &operator=(CanonicalNameNamespaceAuthority &&) noexcept;

            bool valid() const noexcept;
            bool has_projection_binding() const noexcept;
            std::uint64_t graph_nodes() const noexcept;
            std::uint64_t canonical_names() const noexcept;
            std::uint64_t aliased_ordinals() const noexcept;
            const Sha256Digest &globnam_digest() const noexcept;
            const Sha256Digest &projection_digest() const noexcept;
            const Sha256Digest &alias_certificate_digest() const noexcept;

          private:
            struct Impl;
            explicit CanonicalNameNamespaceAuthority(std::unique_ptr<Impl> impl);
            std::unique_ptr<Impl> impl_;

            friend class Prepared;
            friend class ScientificNameLayout;
            friend CanonicalNameNamespaceAuthority
            make_canonical_name_namespace_authority(const gfa_wide::Graph &, const BuildOptions &);
            friend GlobalNodeNamesReceipt
            write_global_node_names_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                 CanonicalNameNamespaceAuthority &);
            friend class spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage;
        };

        class GlobalHaplotypesReceipt
        {
          public:
            GlobalHaplotypesReceipt(const GlobalHaplotypesReceipt &) = delete;
            GlobalHaplotypesReceipt &operator=(const GlobalHaplotypesReceipt &) = delete;
            GlobalHaplotypesReceipt(GlobalHaplotypesReceipt &&) noexcept = default;
            GlobalHaplotypesReceipt &operator=(GlobalHaplotypesReceipt &&) noexcept = default;

            const Sha256Digest &digest() const noexcept { return digest_; }
            std::uint64_t graph_nodes() const noexcept { return graph_nodes_; }
            std::uint64_t physical_records() const noexcept { return physical_records_; }
            std::uint64_t source_steps() const noexcept { return source_steps_; }
            std::uint32_t version() const noexcept { return version_; }
            logical_haplotypes::EligibilityProvenance eligibility_provenance() const noexcept
            {
                return eligibility_provenance_;
            }

          private:
            GlobalHaplotypesReceipt(Sha256Digest digest, std::uint64_t graph_nodes,
                                    std::uint64_t physical_records, std::uint64_t source_steps,
                                    std::uint32_t version,
                                    const gfa_wide::Graph *source_identity) noexcept;

            Sha256Digest digest_{};
            std::uint64_t graph_nodes_ = 0;
            std::uint64_t physical_records_ = 0;
            std::uint64_t source_steps_ = 0;
            std::uint32_t version_ = 0;
            logical_haplotypes::EligibilityProvenance eligibility_provenance_ =
                logical_haplotypes::EligibilityProvenance::Unknown;
            const gfa_wide::Graph *source_identity_ = nullptr;

            friend class Prepared;
            friend GlobalHaplotypesReceipt
            write_global_haplotypes_v2_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                    const Prepared &, std::uint32_t workers);
            friend GlobalHaplotypesReceipt
            write_global_haplotypes_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                 const Prepared &, std::uint32_t workers);
            friend ExplicitEligibilityAuthority make_inline_v2_eligibility_authority(
                const ScientificNameLayout &, const gfa_wide::Graph &,
                const logical_haplotypes::LogicalHaplotypePartition &,
                const GlobalHaplotypesReceipt &);
        };

        class TopologyReceipt
        {
          public:
            TopologyReceipt(const TopologyReceipt &) = delete;
            TopologyReceipt &operator=(const TopologyReceipt &) = delete;
            TopologyReceipt(TopologyReceipt &&) noexcept = default;
            TopologyReceipt &operator=(TopologyReceipt &&) noexcept = default;

            std::uint64_t graph_nodes() const noexcept { return graph_nodes_; }
            std::uint64_t graph_edges() const noexcept { return graph_edges_; }
            std::uint64_t physical_records() const noexcept { return physical_records_; }
            std::uint64_t source_steps() const noexcept { return source_steps_; }
            std::uint64_t checked_transitions() const noexcept { return checked_transitions_; }
            bool validated() const noexcept { return validated_; }

          private:
            TopologyReceipt(const gfa_wide::Graph *source_identity, std::uint64_t graph_nodes,
                            std::uint64_t graph_edges, std::uint64_t physical_records,
                            std::uint64_t source_steps, std::uint64_t checked_transitions,
                            bool validated) noexcept;

            const gfa_wide::Graph *source_identity_ = nullptr;
            std::uint64_t graph_nodes_ = 0;
            std::uint64_t graph_edges_ = 0;
            std::uint64_t physical_records_ = 0;
            std::uint64_t source_steps_ = 0;
            std::uint64_t checked_transitions_ = 0;
            bool validated_ = false;

            friend class Prepared;
            friend Prepared prepare(const gfa_wide::Graph &,
                                    const logical_haplotypes::LogicalHaplotypePartition &,
                                    const BuildOptions &);
            friend Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &,
                                                        const ScientificNameLayout &,
                                                        const ExplicitEligibilityAuthority &,
                                                        const TopologyReceipt &,
                                                        const BuildOptions &);
            friend TopologyReceipt make_source_bound_topology_receipt(
                const gbz_presence_profiles::ForwardScanTopologyReceipt &, const gfa_wide::Graph &,
                const gbwt::GBWT &, const spqr_haplotype_projection::ProjectionCapability &);
        };

        TopologyReceipt make_source_bound_topology_receipt(
            const gbz_presence_profiles::ForwardScanTopologyReceipt &receipt,
            const gfa_wide::Graph &graph, const gbwt::GBWT &index,
            const spqr_haplotype_projection::ProjectionCapability &projection);

        struct Counts
        {
            std::uint64_t graph_nodes = 0;
            std::uint64_t physical_records = 0;
            std::uint64_t source_steps = 0;
            std::uint64_t logical_groups = 0;
            std::uint64_t eligible_groups = 0;
            std::uint64_t excluded_groups = 0;
            std::uint64_t words_per_profile = 0; // W = ceil(eligible_groups / 64)
            std::uint64_t profile_count = 1;     // profile 0 is the empty one
            std::uint64_t canonical_names = 0;
            std::uint64_t aliased_ordinals = 0;
        };

        struct BuildOptions
        {
            // Folder for temporary haplotype set files. It must be private to this user,
            // and files are unlinked right after creation
            std::string scratch_directory;

            // How often to give memory back while files are mapped. This does not cap memory use,
            // because the dense fill can touch all N*W*8 bytes
            std::uint64_t window_bytes = 256u * 1024u * 1024u;
            std::uint64_t sync_interval_steps = 16u * 1024u * 1024u;

            // Free disk space that must remain after each step that uses temporary files
            std::uint64_t scratch_reserve_bytes = std::uint64_t{4} * 1024u * 1024u * 1024u;

            // Off by default, because it adds name columns of size O(N). Only the result tables need it
            bool capture_canonical_name_namespace = false;

            // Full edge and path check, and slow (sorts all edges), so off by default
            // topology_validated_flag is only set when this is on
            bool validate_haplotype_topology = false;

            // Sorting profiles is slow and not needed, because ids are stored in node_ids
            bool canonicalize_profile_order = false;
        };

        enum class EvidenceKind : std::uint32_t
        {
            unknown = 0,
            inline_v2 = 2,
            embedded_gbwt_v3 = 3,
        };

        struct EligibilityCounts
        {
            std::uint64_t physical_records = 0;
            std::uint64_t source_steps = 0;
            std::uint64_t logical_groups = 0;
            std::uint64_t eligible_groups = 0;
            std::uint64_t excluded_groups = 0;
        };

        class GlobalHaplotypesV3Receipt
        {
          public:
            GlobalHaplotypesV3Receipt(const GlobalHaplotypesV3Receipt &) = delete;
            GlobalHaplotypesV3Receipt &operator=(const GlobalHaplotypesV3Receipt &) = delete;
            GlobalHaplotypesV3Receipt(GlobalHaplotypesV3Receipt &&) noexcept = default;
            GlobalHaplotypesV3Receipt &operator=(GlobalHaplotypesV3Receipt &&) noexcept = default;

            const Sha256Digest &digest() const noexcept { return digest_; }
            std::uint64_t graph_nodes() const noexcept { return graph_nodes_; }
            const EligibilityCounts &counts() const noexcept { return counts_; }
            const Sha256Digest &grouping_eligibility_digest() const noexcept
            {
                return grouping_eligibility_digest_;
            }

          private:
            GlobalHaplotypesV3Receipt(Sha256Digest digest, std::uint64_t graph_nodes,
                                      EligibilityCounts counts,
                                      Sha256Digest grouping_eligibility_digest,
                                      std::uint32_t grouping_policy,
                                      std::uint32_t eligibility_policy,
                                      const gfa_wide::Graph *source_identity) noexcept;

            Sha256Digest digest_{};
            std::uint64_t graph_nodes_ = 0;
            EligibilityCounts counts_{};
            Sha256Digest grouping_eligibility_digest_{};
            std::uint32_t grouping_policy_ = 0;
            std::uint32_t eligibility_policy_ = 0;
            const gfa_wide::Graph *source_identity_ = nullptr;

            friend class Prepared;
            friend GlobalHaplotypesV3Receipt write_global_haplotypes_v3_with_receipt(
                std::ostream &, const gfa_wide::Graph &, const gbwt::GBWT &,
                const std::vector<haplotypes_v3::Record> &, const embedded_gbwt::Receipt &,
                const spqr_haplotype_projection::ProjectionCapability &,
                const ExplicitEligibilityAuthority &);
        };
        // Groups names with the same text. May map a deleted temp file while alive
        class ScientificNameLayout
        {
          public:
            ScientificNameLayout(const ScientificNameLayout &) = delete;
            ScientificNameLayout &operator=(const ScientificNameLayout &) = delete;
            ScientificNameLayout(ScientificNameLayout &&) noexcept;
            ScientificNameLayout &operator=(ScientificNameLayout &&) noexcept;
            ~ScientificNameLayout();

            std::uint64_t graph_nodes() const noexcept;
            std::uint64_t canonical_names() const noexcept;
            std::uint64_t aliased_ordinals() const noexcept;
            const Sha256Digest &globnam_digest() const noexcept;
            const Sha256Digest &projection_digest() const noexcept;
            CanonicalNameNamespaceAuthority take_canonical_name_namespace_authority(
                const GlobalNodeNamesReceipt &names,
                const spqr_haplotype_projection::ProjectionView &projection) &&;

          private:
            struct Impl;
            explicit ScientificNameLayout(std::unique_ptr<Impl> impl);
            std::unique_ptr<Impl> impl_;

            friend ScientificNameLayout
            make_scientific_name_layout(const gfa_wide::Graph &, const GlobalNodeNamesReceipt &,
                                        const spqr_haplotype_projection::ProjectionView &,
                                        const BuildOptions &);
            friend ExplicitEligibilityAuthority make_inline_v2_eligibility_authority(
                const ScientificNameLayout &, const gfa_wide::Graph &,
                const logical_haplotypes::LogicalHaplotypePartition &,
                const GlobalHaplotypesReceipt &);
            friend ExplicitEligibilityAuthority make_embedded_gbwt_v3_eligibility_authority(
                const ScientificNameLayout &, const gbwt::GBWT &,
                const gbwt_logical_haplotypes::Capability &,
                const spqr_haplotype_projection::ProjectionCapability &);
            friend Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &,
                                                        const ScientificNameLayout &,
                                                        const ExplicitEligibilityAuthority &,
                                                        const TopologyReceipt &,
                                                        const BuildOptions &);
        };

        ScientificNameLayout
        make_scientific_name_layout(const gfa_wide::Graph &graph,
                                    const GlobalNodeNamesReceipt &names,
                                    const spqr_haplotype_projection::ProjectionView &projection,
                                    const BuildOptions &options);

        // Fixes the haplotype groups and which ones count, so the same data gives the same digest
        // in both format 2 and format 3
        class ExplicitEligibilityAuthority
        {
          public:
            ExplicitEligibilityAuthority(const ExplicitEligibilityAuthority &) = delete;
            ExplicitEligibilityAuthority &operator=(const ExplicitEligibilityAuthority &) = delete;
            ExplicitEligibilityAuthority(ExplicitEligibilityAuthority &&) noexcept;
            ExplicitEligibilityAuthority &operator=(ExplicitEligibilityAuthority &&) noexcept;
            ~ExplicitEligibilityAuthority();

            EvidenceKind evidence_kind() const noexcept;
            const EligibilityCounts &counts() const noexcept;
            const Sha256Digest &grouping_eligibility_digest() const noexcept;
            const std::string &grouping_fingerprint() const noexcept;
            gbz_presence_profiles::LogicalGroupingView logical_grouping_view() const;

          private:
            struct Impl;
            explicit ExplicitEligibilityAuthority(std::unique_ptr<Impl> impl);
            std::unique_ptr<Impl> impl_;

            friend ExplicitEligibilityAuthority make_inline_v2_eligibility_authority(
                const ScientificNameLayout &, const gfa_wide::Graph &,
                const logical_haplotypes::LogicalHaplotypePartition &,
                const GlobalHaplotypesReceipt &);
            friend ExplicitEligibilityAuthority make_embedded_gbwt_v3_eligibility_authority(
                const ScientificNameLayout &, const gbwt::GBWT &,
                const gbwt_logical_haplotypes::Capability &,
                const spqr_haplotype_projection::ProjectionCapability &);
            friend GlobalHaplotypesV3Receipt write_global_haplotypes_v3_with_receipt(
                std::ostream &, const gfa_wide::Graph &, const gbwt::GBWT &,
                const std::vector<haplotypes_v3::Record> &, const embedded_gbwt::Receipt &,
                const spqr_haplotype_projection::ProjectionCapability &,
                const ExplicitEligibilityAuthority &);
            friend Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &,
                                                        const ScientificNameLayout &,
                                                        const ExplicitEligibilityAuthority &,
                                                        const TopologyReceipt &,
                                                        const BuildOptions &);
        };

        ExplicitEligibilityAuthority make_inline_v2_eligibility_authority(
            const ScientificNameLayout &names, const gfa_wide::Graph &graph,
            const logical_haplotypes::LogicalHaplotypePartition &logical,
            const GlobalHaplotypesReceipt &globhaps);

        ExplicitEligibilityAuthority make_embedded_gbwt_v3_eligibility_authority(
            const ScientificNameLayout &names, const gbwt::GBWT &source,
            const gbwt_logical_haplotypes::Capability &logical,
            const spqr_haplotype_projection::ProjectionCapability &projection);

        // Borrows the bit plane, so keep it alive until prepare_from_profile_planes() returns
        class LogicalProfilePlaneSource
        {
          public:
            LogicalProfilePlaneSource(const gbz_presence_profiles::PresenceBitPlane &plane,
                                      std::size_t transpose_workers);

            const gbz_presence_profiles::BuildStatistics &statistics() const noexcept;
            std::size_t transpose_workers() const noexcept { return transpose_workers_; }

          private:
            const gbz_presence_profiles::PresenceBitPlane *plane_ = nullptr;
            std::size_t transpose_workers_ = 0;

            friend Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &,
                                                        const ScientificNameLayout &,
                                                        const ExplicitEligibilityAuthority &,
                                                        const TopologyReceipt &,
                                                        const BuildOptions &);
        };

        // Points into the view, which must stay alive. One bit per haplotype, no counts
        struct PreparedProfileWords
        {
            const std::uint64_t *data = nullptr;
            std::uint64_t size = 0;

            bool empty() const noexcept { return size == 0; }
            std::uint64_t at(std::uint64_t index) const;
        };

        // read only, stays valid after Prepared is gone, since it keeps the files mapped
        class PreparedProfileView
        {
          public:
            PreparedProfileView();
            ~PreparedProfileView();
            PreparedProfileView(const PreparedProfileView &) = delete;
            PreparedProfileView &operator=(const PreparedProfileView &) = delete;
            PreparedProfileView(PreparedProfileView &&) noexcept;
            PreparedProfileView &operator=(PreparedProfileView &&) noexcept;

            bool valid() const noexcept;
            Encoding encoding() const noexcept;
            const Counts &counts() const noexcept;
            std::uint32_t profile_id(std::uint64_t graph_node) const;
            PreparedProfileWords profile_words(std::uint32_t profile_id) const;

          private:
            struct Impl;
            explicit PreparedProfileView(std::unique_ptr<Impl> impl);
            std::unique_ptr<Impl> impl_;

            friend class Prepared;
        };

        class Prepared
        {
          public:
            Prepared();
            ~Prepared();
            Prepared(const Prepared &) = delete;
            Prepared &operator=(const Prepared &) = delete;
            Prepared(Prepared &&) noexcept;
            Prepared &operator=(Prepared &&) noexcept;

            Encoding encoding() const noexcept;
            const Counts &counts() const noexcept;
            bool topology_validated() const noexcept;
            const TopologyReceipt &topology_receipt() const;

            // Read only view of the prepared arrays. Nothing is copied
            PreparedProfileView profile_view() const;

            CanonicalNameNamespaceAuthority
            take_canonical_name_namespace_authority(const GlobalNodeNamesReceipt &names) &&;

            void write(std::ostream &out, const GlobalNodeNamesReceipt &names,
                       const GlobalHaplotypesReceipt *haplotypes) const;

            void write(std::ostream &out, const GlobalNodeNamesReceipt &names,
                       const GlobalHaplotypesV3Receipt &haplotypes) const;

          private:
            struct Impl;
            struct SiblingBinding;
            explicit Prepared(std::unique_ptr<Impl> impl);
            std::unique_ptr<Impl> impl_;

            void write_bound(std::ostream &, const GlobalNodeNamesReceipt &,
                             const SiblingBinding *) const;

            friend Prepared prepare(const gfa_wide::Graph &,
                                    const logical_haplotypes::LogicalHaplotypePartition &,
                                    const BuildOptions &);
            friend Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &,
                                                        const ScientificNameLayout &,
                                                        const ExplicitEligibilityAuthority &,
                                                        const TopologyReceipt &,
                                                        const BuildOptions &);
            friend GlobalNodeNamesReceipt
            write_global_node_names_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                 const Prepared &);
            friend GlobalHaplotypesReceipt
            write_global_haplotypes_v2_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                    const Prepared &, std::uint32_t workers);
            friend GlobalHaplotypesReceipt
            write_global_haplotypes_with_receipt(std::ostream &, const gfa_wide::Graph &,
                                                 const Prepared &, std::uint32_t workers);
        };

        Prepared prepare(const gfa_wide::Graph &graph,
                         const logical_haplotypes::LogicalHaplotypePartition &logical,
                         const BuildOptions &options);

        Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &source,
                                             const ScientificNameLayout &names,
                                             const ExplicitEligibilityAuthority &eligibility,
                                             const TopologyReceipt &topology,
                                             const BuildOptions &options);

        // For runs with no haplotype data. Call the name writer below before using this
        CanonicalNameNamespaceAuthority
        make_canonical_name_namespace_authority(const gfa_wide::Graph &graph,
                                                const BuildOptions &options);

        // Writing names needs no haplotype data, so this overload breaks the build cycle
        GlobalNodeNamesReceipt write_global_node_names_with_receipt(std::ostream &destination,
                                                                    const gfa_wide::Graph &graph);

        GlobalNodeNamesReceipt write_global_node_names_with_receipt(std::ostream &destination,
                                                                    const gfa_wide::Graph &graph,
                                                                    const Prepared &prepared);

        GlobalNodeNamesReceipt
        write_global_node_names_with_receipt(std::ostream &destination,
                                             const gfa_wide::Graph &graph,
                                             CanonicalNameNamespaceAuthority &authority);

        GlobalHaplotypesReceipt write_global_haplotypes_v2_with_receipt(
            std::ostream &destination, const gfa_wide::Graph &graph, const Prepared &prepared,
            std::uint32_t workers = 1u);

        GlobalHaplotypesReceipt write_global_haplotypes_with_receipt(std::ostream &destination,
                                                                     const gfa_wide::Graph &graph,
                                                                     const Prepared &prepared,
                                                                     std::uint32_t workers = 1u);

        GlobalHaplotypesV3Receipt write_global_haplotypes_v3_with_receipt(
            std::ostream &destination, const gfa_wide::Graph &graph, const gbwt::GBWT &source,
            const std::vector<haplotypes_v3::Record> &records,
            const embedded_gbwt::Receipt &hapgbwt,
            const spqr_haplotype_projection::ProjectionCapability &projection,
            const ExplicitEligibilityAuthority &eligibility);

        bool is_zero_digest(const Sha256Digest &digest) noexcept;

    }

    // Reads, in place, the index section that lists which haplotypes visit each node.
    // It is used to tell isobubbles from allobubbles.

    class MappedOuterV4Index;

    namespace haplotype_postings
    {

        enum class Relation : std::uint8_t
        {
            unknown = 0,
            iso = 1,
            allo = 2,
        };

        struct Header
        {
            Encoding encoding = Encoding::empty_implicit_zero;
            std::uint32_t flags = 0;
            std::uint64_t total_bytes = 0;
            std::uint64_t preamble_size = 0;
            std::uint64_t header_offset = 0;
            Counts counts{};
            std::uint64_t node_profile_ids_offset = 0;
            std::uint64_t node_profile_ids_bytes = 0;
            std::uint64_t cardinalities_offset = 0;
            std::uint64_t cardinalities_bytes = 0;
            std::uint64_t profile_words_offset = 0;
            std::uint64_t profile_words_bytes = 0;
            std::uint32_t grouping_policy = 0;
            std::uint32_t eligibility_policy = 0;
            std::uint32_t name_policy = 0;
            std::uint32_t globhaps_version = 0;
            std::uint32_t id_width = 0;
            std::uint32_t cardinality_width = 0;
            std::uint32_t word_width = 0;
            Sha256Digest globhaps_fingerprint{};
            std::uint32_t profile_order_policy = 0;
            Sha256Digest globname_fingerprint{};
        };

        struct ProfileWords
        {
            const std::uint64_t *data = nullptr;
            std::uint64_t size = 0;

            bool empty() const noexcept { return size == 0; }
            std::uint64_t at(std::uint64_t index) const;
        };

        // One sorted set of haplotype ids, read from the mapped file. Valid only while the file stays mapped
        // size counts the ids, not the bits
        struct PostingIdSpan
        {
            const std::uint64_t *words = nullptr;
            std::uint64_t word_count = 0;
            std::uint64_t path_count = 0;
            std::uint64_t size = 0;

            bool empty() const noexcept { return size == 0; }
            std::uint64_t word_at(std::uint64_t index) const;
            // Returns the id of the index th set bit, in increasing order. Fast code should use word_at()
            std::uint64_t at(std::uint64_t index) const;
        };

        // Presence only, and repeated visits are not counted
        struct ProfilePresenceView
        {
            PostingIdSpan present_paths;
        };

        class View
        {
          public:
            View() = default;

            // data must outlive the view. It may be unaligned (the inner header is aligned)
            static View bind(const std::uint8_t *data, std::uint64_t size,
                             std::uint64_t expected_graph_nodes);

            bool valid() const noexcept { return data_ != nullptr; }
            const Header &header() const noexcept { return header_; }
            Encoding encoding() const noexcept { return header_.encoding; }
            const Counts &counts() const noexcept { return header_.counts; }

            bool has_globhaps() const noexcept;
            bool has_exact_payload_fingerprints() const noexcept;
            bool has_canonical_name_union() const noexcept;
            bool topology_validated() const noexcept;

            std::uint32_t profile_id(std::uint64_t graph_node) const;
            std::uint32_t profile_cardinality_by_id(std::uint32_t profile_id) const;
            std::uint32_t profile_cardinality(std::uint64_t graph_node) const;
            ProfileWords profile_words(std::uint32_t profile_id) const;
            ProfilePresenceView profile_presence(std::uint32_t profile_id) const;

            Relation classify(std::uint64_t left, std::uint64_t right) const;

            // Slow full check for tests. Never call it in the hot path
            void validate_deep() const;

            void require_receipts(const GlobalNodeNamesReceipt &names,
                                  const GlobalHaplotypesReceipt *haplotypes) const;

            void require_receipts(const GlobalNodeNamesReceipt &names,
                                  const GlobalHaplotypesV3Receipt &haplotypes) const;

          private:
            void require_valid() const;

            const std::uint8_t *data_ = nullptr;
            Header header_{};
            const std::uint32_t *node_profile_ids_ = nullptr;
            const std::uint32_t *cardinalities_ = nullptr;
            const std::uint64_t *profile_words_ = nullptr;
        };

        View bind_unique(const MappedOuterV4Index &outer);

    }
}
