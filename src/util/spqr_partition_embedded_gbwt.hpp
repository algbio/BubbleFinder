// GBWT stored inside a .spqri index. The GBWT is the compressed haplotype index of a GBZ file. Keeping it in the
// index lets the haplotypes be read again without the GBZ file.
#pragma once

#include <array>
#include <cstdint>
#include <gbwt/gbwt.h>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "util/spqr_partition_index.hpp"
#include "util/index_haplotypes.hpp"

// Compressed GBWT data stored in its own section of the index file
namespace spqr_partition_index::haplotypes_v3
{

    inline constexpr std::uint32_t format_version = 3;
    inline constexpr std::uint32_t disk_header_bytes = 512;

    enum class EvidenceKind : std::uint32_t
    {
        unknown = 0,
        inline_gfa_steps = 1,
        embedded_hapgbwt = 2,
    };

    using Sha256Digest = std::array<std::uint8_t, 32>;

    struct Record
    {
        std::uint64_t record_ordinal = 0;
        std::string name;
        std::string sample;
        std::string locus;
        std::uint64_t haplotype = UINT64_MAX;
        std::uint64_t phase_block = UINT64_MAX;
        std::uint8_t sense = 0;
        std::uint64_t range_begin = 0;
        std::uint64_t range_end = 0;
        bool eligible = false;
    };

    class Metadata;
    Metadata read_global_haplotypes_v3(std::istream &, std::uint64_t);

    // Fields read from the haplotypes section of the file. Call require_bound_sources() before use
    class Receipt
    {
      public:
        EvidenceKind evidence_kind() const noexcept { return evidence_kind_; }
        std::uint64_t graph_nodes() const noexcept { return graph_nodes_; }
        std::uint64_t record_count() const noexcept { return record_count_; }
        std::uint64_t forward_step_count() const noexcept { return forward_step_count_; }
        std::uint64_t metadata_bytes() const noexcept { return metadata_bytes_; }

        const embedded_gbwt::Counts &hapgbwt_counts() const noexcept { return hapgbwt_counts_; }
        const embedded_gbwt::Digests &hapgbwt_digests() const noexcept { return hapgbwt_digests_; }
        const embedded_gbwt::ProjectionDigest &hapgbwt_projection() const noexcept
        {
            return hapgbwt_projection_;
        }
        const spqr_haplotype_projection::ProjectionReceipt &projection() const noexcept
        {
            return projection_;
        }
        const Sha256Digest &metadata_sha256() const noexcept { return metadata_sha256_; }
        const Sha256Digest &header_sha256() const noexcept { return header_sha256_; }

        // The GBWT section does not store checked path lengths yet, so this is always false
        bool path_ranges_verified_against_payload() const noexcept { return false; }

        void require_bound_sources(
            const embedded_gbwt::Receipt &hapgbwt,
            const spqr_haplotype_projection::ProjectionCapability &projection) const;

      private:
        Receipt() = default;

        EvidenceKind evidence_kind_ = EvidenceKind::embedded_hapgbwt;
        std::uint64_t graph_nodes_ = 0;
        std::uint64_t record_count_ = 0;
        std::uint64_t forward_step_count_ = 0;
        std::uint64_t metadata_bytes_ = 0;
        embedded_gbwt::Counts hapgbwt_counts_{};
        embedded_gbwt::Digests hapgbwt_digests_{};
        embedded_gbwt::ProjectionDigest hapgbwt_projection_{};
        spqr_haplotype_projection::ProjectionReceipt projection_{};
        Sha256Digest metadata_sha256_{};
        Sha256Digest header_sha256_{};

        friend class Metadata;
        friend Metadata read_global_haplotypes_v3(std::istream &, std::uint64_t);
    };

    class Metadata
    {
      public:
        const std::vector<Record> &records() const noexcept { return records_; }
        const Receipt &receipt() const noexcept { return receipt_; }

      private:
        Metadata(std::vector<Record> records, Receipt receipt)
            : records_(std::move(records)), receipt_(std::move(receipt))
        {
        }

        std::vector<Record> records_;
        Receipt receipt_;

        friend Metadata read_global_haplotypes_v3(std::istream &, std::uint64_t);
    };

    void
    write_global_haplotypes_v3(std::ostream &out, std::uint64_t graph_nodes,
                               const std::vector<Record> &records,
                               const embedded_gbwt::Receipt &hapgbwt,
                               const spqr_haplotype_projection::ProjectionCapability &projection);

    Metadata read_global_haplotypes_v3(std::istream &in);
    Metadata read_global_haplotypes_v3(std::istream &in, std::uint64_t size);

}
