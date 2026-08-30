namespace spqr_partition_index
{

    class MappedOuterV4Index;

    inline constexpr SectionType embedded_gbwt_section_type = {'H', 'A', 'P', 'G',
                                                               'B', 'W', 'T', '\0'};

    namespace embedded_gbwt
    {

        inline constexpr std::array<char, 8> magic = {'B', 'F', 'H', 'G', 'B', 'W', 'T', '1'};
        inline constexpr std::uint32_t format_version = 1;
        inline constexpr std::uint32_t disk_header_bytes = 256;

        enum class Serialization : std::uint32_t
        {
            gbwt_simple_sds = 1,
        };

        inline constexpr std::uint32_t bidirectional_flag = 1u << 0;
        inline constexpr std::uint32_t has_metadata_flag = 1u << 1;
        inline constexpr std::uint32_t has_path_names_flag = 1u << 2;
        inline constexpr std::uint32_t has_sample_names_flag = 1u << 3;
        inline constexpr std::uint32_t exact_simple_sds_flag = 1u << 4;
        inline constexpr std::uint32_t payload_sha256_flag = 1u << 5;
        inline constexpr std::uint32_t header_sha256_flag = 1u << 6;
        inline constexpr std::uint32_t projection_digest_flag = 1u << 7;
        inline constexpr std::uint32_t known_flags = bidirectional_flag | has_metadata_flag |
                                                     has_path_names_flag | has_sample_names_flag |
                                                     exact_simple_sds_flag | payload_sha256_flag |
                                                     header_sha256_flag | projection_digest_flag;
        inline constexpr std::uint32_t required_flags =
            bidirectional_flag | has_metadata_flag | has_path_names_flag | exact_simple_sds_flag |
            payload_sha256_flag | header_sha256_flag | projection_digest_flag;

        using Sha256Digest = std::array<std::uint8_t, 32>;

        // Saved so a later haplotype mapping section can be checked against this GBWT
        struct ProjectionDigest
        {
            Sha256Digest sha256{};
        };

        struct Counts
        {
            std::uint64_t simple_sds_elements = 0;
            std::uint64_t index_size = 0;
            std::uint64_t sequences = 0;
            std::uint64_t paths = 0;
            std::uint64_t alphabet_size = 0;
            std::uint64_t first_node = 0;
            std::uint64_t effective_records = 0;
            std::uint64_t da_samples = 0;
            std::uint64_t metadata_paths = 0;
            std::uint64_t metadata_samples = 0;
            std::uint64_t metadata_haplotypes = 0;
            std::uint64_t metadata_contigs = 0;
        };

        struct Digests
        {
            Sha256Digest header_sha256{};
            Sha256Digest payload_sha256{};
        };

        struct WriteOptions
        {
            // a private folder owned by the current user
            std::string scratch_directory;
            std::uint64_t scratch_reserve_bytes = std::uint64_t{4} * 1024u * 1024u * 1024u;
        };

        class Receipt
        {
          public:
            Receipt(const Receipt &) = delete;
            Receipt &operator=(const Receipt &) = delete;
            Receipt(Receipt &&) noexcept = default;
            Receipt &operator=(Receipt &&) noexcept = default;

            const Counts &counts() const noexcept { return counts_; }
            const Digests &digests() const noexcept { return digests_; }
            const ProjectionDigest &projection_digest() const noexcept
            {
                return projection_digest_;
            }

            // compares the pointer only and never reads the source
            void require_source(const gbwt::GBWT &source) const;

          private:
            Receipt(Counts counts, Digests digests, ProjectionDigest projection_digest,
                    const gbwt::GBWT *source_identity) noexcept;

            Counts counts_{};
            Digests digests_{};
            ProjectionDigest projection_digest_{};
            const gbwt::GBWT *source_identity_ = nullptr;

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

            const Counts &counts() const noexcept;
            const Digests &digests() const noexcept;
            const ProjectionDigest &projection_digest() const noexcept;
            std::uint64_t total_bytes() const noexcept;

            // Copies the prepared scratch data once, without hashing it again
            Receipt write(std::ostream &out) const;

          private:
            struct Impl;
            explicit Prepared(std::unique_ptr<Impl> impl);
            std::unique_ptr<Impl> impl_;

            friend Prepared prepare(const gbwt::GBWT &, const ProjectionDigest &,
                                    const WriteOptions &);
        };

        Prepared prepare(const gbwt::GBWT &source, const ProjectionDigest &projection_digest,
                         const WriteOptions &options);

        struct Header
        {
            Serialization serialization = Serialization::gbwt_simple_sds;
            std::uint32_t flags = 0;
            std::uint64_t total_bytes = 0;
            std::uint64_t payload_offset = 0;
            std::uint64_t payload_bytes = 0;
            Counts counts{};
            Digests digests{};
            ProjectionDigest projection_digest{};
        };

        struct ByteSpan
        {
            const std::uint8_t *data = nullptr;
            std::uint64_t size = 0;

            bool empty() const noexcept { return size == 0; }
        };

        class View
        {
          public:
            View() = default;

            // data must outlive this view
            static View bind(const std::uint8_t *data, std::uint64_t size);

            bool valid() const noexcept { return data_ != nullptr; }
            const Header &header() const noexcept { return header_; }
            ByteSpan serialized_gbwt() const noexcept { return payload_; }

            // Full check of the stored GBWT. bind() itself does not scan it
            void validate_integrity() const;

            // loads and hashes the data in one pass
            gbwt::GBWT load() const;

            void require_receipt(const Receipt &receipt) const;

          private:
            void require_valid() const;

            const std::uint8_t *data_ = nullptr;
            Header header_{};
            ByteSpan payload_{};
        };

        // Needs exactly one embedded GBWT section. Returns access into the mapped file, decoded only when read
        View bind_unique(const MappedOuterV4Index &outer);

    }
}

// GBWT haplotype data stored in the haplotypes section of the .spqri file