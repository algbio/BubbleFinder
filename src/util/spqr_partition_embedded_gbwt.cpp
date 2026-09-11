// Stores a GBWT inside the partition index file and reads it back, with a hash of the content.
#include "util/spqr_partition_embedded_gbwt.hpp"
#include "util/safe_files.hpp"

#include "util/spqr_partition_views.hpp"

#include <sdsl/simple_sds.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

namespace spqr_partition_index
{
    namespace embedded_gbwt
    {
        namespace
        {

            constexpr std::size_t io_chunk_bytes = 8u * 1024u * 1024u;

            constexpr std::uint64_t off_version = 8;
            constexpr std::uint64_t off_header_bytes = 12;
            constexpr std::uint64_t off_serialization = 16;
            constexpr std::uint64_t off_flags = 20;
            constexpr std::uint64_t off_total_bytes = 24;
            constexpr std::uint64_t off_payload_offset = 32;
            constexpr std::uint64_t off_payload_bytes = 40;
            constexpr std::uint64_t off_simple_sds_elements = 48;
            constexpr std::uint64_t off_index_size = 56;
            constexpr std::uint64_t off_sequences = 64;
            constexpr std::uint64_t off_paths = 72;
            constexpr std::uint64_t off_alphabet_size = 80;
            constexpr std::uint64_t off_first_node = 88;
            constexpr std::uint64_t off_effective_records = 96;
            constexpr std::uint64_t off_da_samples = 104;
            constexpr std::uint64_t off_reserved_counts = 112;
            constexpr std::uint64_t reserved_counts_bytes = 16;
            constexpr std::uint64_t off_metadata_paths = 128;
            constexpr std::uint64_t off_metadata_samples = 136;
            constexpr std::uint64_t off_metadata_haplotypes = 144;
            constexpr std::uint64_t off_metadata_contigs = 152;
            constexpr std::uint64_t off_payload_sha256 = 160;
            constexpr std::uint64_t off_header_sha256 = 192;
            constexpr std::uint64_t off_projection_sha256 = 224;

            [[noreturn]] void fail(const char *what)
            {
                throw std::runtime_error(std::string("invalid HAPGBWT: ") + what);
            }

            [[noreturn]] void build_fail(const char *what)
            {
                throw std::runtime_error(std::string("cannot build HAPGBWT: ") + what);
            }

            [[noreturn]] void system_fail(const char *what)
            {
                throw std::runtime_error(std::string("cannot build HAPGBWT: ") + what + ": " +
                                         std::strerror(errno));
            }

            [[noreturn]] void error_fail(const char *what, int error)
            {
                throw std::runtime_error(std::string("cannot build HAPGBWT: ") + what + ": " +
                                         std::strerror(error));
            }

            bool little_endian() noexcept
            {
                const std::uint16_t one = 1;
                return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
            }

            std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *what)
            {
                if (left > std::numeric_limits<std::uint64_t>::max() - right)
                {
                    build_fail(what);
                }
                return left + right;
            }

            std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char *what)
            {
                if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
                {
                    build_fail(what);
                }
                return left * right;
            }

            std::size_t as_size(std::uint64_t value, const char *what)
            {
                if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                {
                    build_fail(what);
                }
                return static_cast<std::size_t>(value);
            }

            off_t as_off(std::uint64_t value, const char *what)
            {
                if (value > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
                {
                    build_fail(what);
                }
                return static_cast<off_t>(value);
            }

            template <std::size_t Size>
            void put_u32(std::array<std::uint8_t, Size> &bytes, std::size_t offset,
                         std::uint32_t value)
            {
                for (unsigned byte = 0; byte != 4; ++byte)
                {
                    bytes[offset + byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
                }
            }

            template <std::size_t Size>
            void put_u64(std::array<std::uint8_t, Size> &bytes, std::size_t offset,
                         std::uint64_t value)
            {
                for (unsigned byte = 0; byte != 8; ++byte)
                {
                    bytes[offset + byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
                }
            }

            void require_span(std::uint64_t whole, std::uint64_t offset, std::uint64_t bytes,
                              const char *what)
            {
                if (offset > whole || bytes > whole - offset)
                    fail(what);
            }

            std::uint32_t read_u32(const std::uint8_t *data, std::uint64_t size,
                                   std::uint64_t offset, const char *what)
            {
                require_span(size, offset, 4, what);
                const std::uint8_t *p = data + static_cast<std::size_t>(offset);
                return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8u) |
                       (static_cast<std::uint32_t>(p[2]) << 16u) |
                       (static_cast<std::uint32_t>(p[3]) << 24u);
            }

            std::uint64_t read_u64(const std::uint8_t *data, std::uint64_t size,
                                   std::uint64_t offset, const char *what)
            {
                require_span(size, offset, 8, what);
                const std::uint8_t *p = data + static_cast<std::size_t>(offset);
                std::uint64_t value = 0;
                for (unsigned byte = 0; byte != 8; ++byte)
                {
                    value |= static_cast<std::uint64_t>(p[byte]) << (byte * 8u);
                }
                return value;
            }

            void require_zero(const std::uint8_t *data, std::uint64_t size, std::uint64_t offset,
                              std::uint64_t bytes, const char *what)
            {
                require_span(size, offset, bytes, what);
                for (std::uint64_t index = 0; index != bytes; ++index)
                {
                    if (data[static_cast<std::size_t>(offset + index)] != 0)
                        fail(what);
                }
            }

            std::uint8_t hex_nibble(char value)
            {
                if (value >= '0' && value <= '9')
                {
                    return static_cast<std::uint8_t>(value - '0');
                }
                if (value >= 'a' && value <= 'f')
                {
                    return static_cast<std::uint8_t>(value - 'a' + 10);
                }
                build_fail("invalid SHA-256 hex");
            }

            Sha256Digest decode_sha256(const std::string &hex)
            {
                if (hex.size() != 64)
                    build_fail("invalid SHA-256 length");
                Sha256Digest digest{};
                for (std::size_t byte = 0; byte != digest.size(); ++byte)
                {
                    digest[byte] = static_cast<std::uint8_t>((hex_nibble(hex[byte * 2u]) << 4u) |
                                                             hex_nibble(hex[byte * 2u + 1u]));
                }
                return digest;
            }

            Sha256Digest sha256(std::string_view bytes)
            {
                return decode_sha256(bfcore::sha256_hex(bytes));
            }

            bool same_counts(const Counts &left, const Counts &right) noexcept
            {
                return left.simple_sds_elements == right.simple_sds_elements &&
                       left.index_size == right.index_size && left.sequences == right.sequences &&
                       left.paths == right.paths && left.alphabet_size == right.alphabet_size &&
                       left.first_node == right.first_node &&
                       left.effective_records == right.effective_records &&
                       left.da_samples == right.da_samples &&
                       left.metadata_paths == right.metadata_paths &&
                       left.metadata_samples == right.metadata_samples &&
                       left.metadata_haplotypes == right.metadata_haplotypes &&
                       left.metadata_contigs == right.metadata_contigs;
            }

            bool same_digests(const Digests &left, const Digests &right) noexcept
            {
                return left.header_sha256 == right.header_sha256 &&
                       left.payload_sha256 == right.payload_sha256;
            }

            bool same_projection(const ProjectionDigest &left,
                                 const ProjectionDigest &right) noexcept
            {
                return left.sha256 == right.sha256;
            }

            bool is_zero_digest(const Sha256Digest &digest) noexcept
            {
                return std::all_of(digest.begin(), digest.end(),
                                   [](std::uint8_t value) { return value == 0; });
            }

            Counts collect_counts(const gbwt::GBWT &source)
            {
                if (!source.bidirectional())
                {
                    build_fail("GBWT is not bidirectional");
                }
                if (!source.hasMetadata())
                {
                    build_fail("GBWT has no metadata");
                }
                if (!source.metadata.hasPathNames())
                {
                    build_fail("GBWT metadata has no path names");
                }
                if ((source.sequences() & 1u) != 0)
                {
                    build_fail("bidirectional GBWT has an odd sequence count");
                }

                Counts counts;
                counts.simple_sds_elements = static_cast<std::uint64_t>(source.simple_sds_size());
                counts.index_size = static_cast<std::uint64_t>(source.size());
                counts.sequences = static_cast<std::uint64_t>(source.sequences());
                counts.paths = counts.sequences / 2u;
                counts.alphabet_size = static_cast<std::uint64_t>(source.sigma());
                counts.first_node = static_cast<std::uint64_t>(source.firstNode());
                counts.effective_records = static_cast<std::uint64_t>(source.effective());
                counts.da_samples = static_cast<std::uint64_t>(source.samples());
                counts.metadata_paths = static_cast<std::uint64_t>(source.metadata.paths());
                counts.metadata_samples = static_cast<std::uint64_t>(source.metadata.samples());
                counts.metadata_haplotypes =
                    static_cast<std::uint64_t>(source.metadata.haplotypes());
                counts.metadata_contigs = static_cast<std::uint64_t>(source.metadata.contigs());
                if (counts.metadata_paths != counts.paths)
                {
                    build_fail("GBWT metadata path count does not match sequences");
                }
                return counts;
            }

            std::uint32_t source_flags(const gbwt::GBWT &source) noexcept
            {
                std::uint32_t flags = required_flags;
                if (source.metadata.hasSampleNames())
                    flags |= has_sample_names_flag;
                return flags;
            }

            void validate_count_relations(const Counts &counts, std::uint64_t payload_bytes)
            {
                if ((counts.sequences & 1u) != 0 || counts.paths != counts.sequences / 2u ||
                    counts.metadata_paths != counts.paths)
                {
                    fail("path counts");
                }
                if (counts.first_node == 0 || counts.first_node - 1u > counts.alphabet_size ||
                    counts.effective_records != counts.alphabet_size - (counts.first_node - 1u))
                {
                    fail("alphabet counts");
                }
                if (counts.simple_sds_elements > std::numeric_limits<std::uint64_t>::max() /
                                                     sizeof(sdsl::simple_sds::element_type) ||
                    counts.simple_sds_elements * sizeof(sdsl::simple_sds::element_type) !=
                        payload_bytes)
                {
                    fail("simple-sds size");
                }
            }

            Sha256Digest header_digest(const std::array<std::uint8_t, disk_header_bytes> &source)
            {
                auto bytes = source;
                std::fill(bytes.begin() + off_header_sha256,
                          bytes.begin() + off_header_sha256 + Sha256Digest{}.size(), 0);
                return sha256(
                    std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
            }

            std::array<std::uint8_t, disk_header_bytes>
            make_header(std::uint32_t flags, std::uint64_t payload_bytes, const Counts &counts,
                        const Sha256Digest &payload_digest,
                        const ProjectionDigest &projection_digest, Digests &digests)
            {
                std::array<std::uint8_t, disk_header_bytes> header{};
                std::memcpy(header.data(), magic.data(), magic.size());
                put_u32(header, off_version, format_version);
                put_u32(header, off_header_bytes, disk_header_bytes);
                put_u32(header, off_serialization,
                        static_cast<std::uint32_t>(Serialization::gbwt_simple_sds));
                put_u32(header, off_flags, flags);
                put_u64(header, off_total_bytes,
                        checked_add(disk_header_bytes, payload_bytes, "section size overflow"));
                put_u64(header, off_payload_offset, disk_header_bytes);
                put_u64(header, off_payload_bytes, payload_bytes);
                put_u64(header, off_simple_sds_elements, counts.simple_sds_elements);
                put_u64(header, off_index_size, counts.index_size);
                put_u64(header, off_sequences, counts.sequences);
                put_u64(header, off_paths, counts.paths);
                put_u64(header, off_alphabet_size, counts.alphabet_size);
                put_u64(header, off_first_node, counts.first_node);
                put_u64(header, off_effective_records, counts.effective_records);
                put_u64(header, off_da_samples, counts.da_samples);
                put_u64(header, off_metadata_paths, counts.metadata_paths);
                put_u64(header, off_metadata_samples, counts.metadata_samples);
                put_u64(header, off_metadata_haplotypes, counts.metadata_haplotypes);
                put_u64(header, off_metadata_contigs, counts.metadata_contigs);
                std::memcpy(header.data() + off_payload_sha256, payload_digest.data(),
                            payload_digest.size());
                std::memcpy(header.data() + off_projection_sha256, projection_digest.sha256.data(),
                            projection_digest.sha256.size());

                digests.payload_sha256 = payload_digest;
                digests.header_sha256 = header_digest(header);
                std::memcpy(header.data() + off_header_sha256, digests.header_sha256.data(),
                            digests.header_sha256.size());
                return header;
            }

            void admit_scratch(const secure_temp::PrivateDirectory &directory,
                               std::uint64_t payload_bytes, std::uint64_t reserve_bytes)
            {
                struct statvfs status
                {
                };
                if (::fstatvfs(directory.fd(), &status) != 0)
                {
                    system_fail("inspect scratch capacity");
                }
                const std::uint64_t block_bytes = status.f_frsize != 0
                                                      ? static_cast<std::uint64_t>(status.f_frsize)
                                                      : static_cast<std::uint64_t>(status.f_bsize);
                const std::uint64_t blocks = static_cast<std::uint64_t>(status.f_bavail);
                const std::uint64_t available =
                    block_bytes != 0 &&
                            blocks > std::numeric_limits<std::uint64_t>::max() / block_bytes
                        ? std::numeric_limits<std::uint64_t>::max()
                        : block_bytes * blocks;
                const std::uint64_t required =
                    checked_add(payload_bytes, reserve_bytes, "scratch admission overflow");
                if (required > available || static_cast<std::uint64_t>(status.f_favail) < 1u)
                {
                    build_fail("insufficient scratch capacity");
                }
            }

            class ScratchFile
            {
              public:
                ScratchFile() = default;
                ScratchFile(int fd, std::uint64_t size)
                    : fd_(fd), size_(size), temporary_owner_(bfcore::temporary_space::track(size))
                {
                }

                ~ScratchFile()
                {
                    if (fd_ >= 0)
                        ::close(fd_);
                }

                ScratchFile(const ScratchFile &) = delete;
                ScratchFile &operator=(const ScratchFile &) = delete;

                ScratchFile(ScratchFile &&other) noexcept
                    : fd_(std::exchange(other.fd_, -1)), size_(std::exchange(other.size_, 0)),
                      temporary_owner_(std::move(other.temporary_owner_))
                {
                }

                ScratchFile &operator=(ScratchFile &&other) noexcept
                {
                    if (this == &other)
                        return *this;
                    if (fd_ >= 0)
                        ::close(fd_);
                    fd_ = std::exchange(other.fd_, -1);
                    temporary_owner_ = std::move(other.temporary_owner_);
                    size_ = std::exchange(other.size_, 0);
                    return *this;
                }

                int fd() const noexcept { return fd_; }
                std::uint64_t size() const noexcept { return size_; }

                void copy_to(std::ostream &out) const
                {
                    if (fd_ < 0)
                        build_fail("copy moved-from scratch");
                    std::vector<char> buffer(io_chunk_bytes);
                    std::uint64_t offset = 0;
                    while (offset != size_)
                    {
                        const std::size_t chunk = static_cast<std::size_t>(
                            std::min<std::uint64_t>(size_ - offset, buffer.size()));
                        ssize_t got = 0;
                        do
                        {
                            got = ::pread(fd_, buffer.data(), chunk,
                                          as_off(offset, "scratch read offset"));
                        } while (got < 0 && errno == EINTR);
                        if (got < 0)
                            system_fail("read scratch");
                        if (got == 0 || static_cast<std::size_t>(got) != chunk)
                        {
                            build_fail("truncated scratch");
                        }
                        out.write(buffer.data(), static_cast<std::streamsize>(chunk));
                        if (!out)
                            build_fail("write embedded GBWT");
#if defined(POSIX_FADV_DONTNEED)
                        (void)::posix_fadvise(fd_, as_off(offset, "scratch advice offset"),
                                              static_cast<off_t>(chunk), POSIX_FADV_DONTNEED);
#endif
                        offset += chunk;
                    }
                }

              private:
                int fd_ = -1;
                std::uint64_t size_ = 0;
                bfcore::temporary_space::Owner temporary_owner_;
            };

            ScratchFile allocate_scratch(const secure_temp::PrivateDirectory &directory,
                                         std::uint64_t bytes)
            {
                const secure_temp::CreatedFile created =
                    directory.create_temp("bubblefinder-hapgbwt-", ".scratch");
                if (::unlinkat(directory.fd(), created.name.c_str(), 0) != 0)
                {
                    const int saved = errno;
                    ::close(created.fd);
                    errno = saved;
                    system_fail("unlink private scratch");
                }
                int error = 0;
                do
                {
                    error =
                        ::posix_fallocate(created.fd, 0, as_off(bytes, "scratch allocation size"));
                } while (error == EINTR);
                if (error != 0)
                {
                    ::close(created.fd);
                    error_fail(error == ENOSPC ? "preallocate scratch (ENOSPC)"
                                               : "preallocate scratch",
                               error);
                }
#if defined(POSIX_FADV_SEQUENTIAL)
                (void)::posix_fadvise(created.fd, 0, as_off(bytes, "scratch advice size"),
                                      POSIX_FADV_SEQUENTIAL);
#endif
                try
                {
                    return ScratchFile(created.fd, bytes);
                }
                catch (...)
                {
                    ::close(created.fd);
                    throw;
                }
            }

            class HashingFdOutputBuffer : public std::streambuf
            {
              public:
                HashingFdOutputBuffer(int fd, std::uint64_t limit) : fd_(fd), limit_(limit) {}

                std::uint64_t size() const noexcept { return offset_; }

                Sha256Digest finish()
                {
                    if (finished_)
                        build_fail("scratch digest finalized twice");
                    if (offset_ != limit_)
                        build_fail("serialized GBWT size mismatch");
                    finished_ = true;
                    return decode_sha256(digest_.finish_hex());
                }

              protected:
                std::streamsize xsputn(const char *data, std::streamsize count) override
                {
                    if (count <= 0)
                        return 0;
                    const std::uint64_t requested = static_cast<std::uint64_t>(count);
                    if (requested > limit_ - offset_)
                    {
                        build_fail("serialized GBWT exceeds declared size");
                    }
                    std::uint64_t written = 0;
                    while (written != requested)
                    {
                        const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(
                            requested - written,
                            static_cast<std::uint64_t>(std::numeric_limits<ssize_t>::max())));
                        ssize_t result = 0;
                        do
                        {
                            result = ::pwrite(fd_, data + static_cast<std::size_t>(written), chunk,
                                              as_off(offset_, "scratch write offset"));
                        } while (result < 0 && errno == EINTR);
                        if (result < 0)
                            system_fail("write scratch");
                        if (result == 0)
                            build_fail("short scratch write");
                        const std::size_t bytes = static_cast<std::size_t>(result);
                        digest_.update(
                            std::string_view(data + static_cast<std::size_t>(written), bytes));
                        offset_ += bytes;
                        written += bytes;
                    }
                    return count;
                }

                int_type overflow(int_type value) override
                {
                    if (traits_type::eq_int_type(value, traits_type::eof()))
                    {
                        return traits_type::not_eof(value);
                    }
                    const char byte = traits_type::to_char_type(value);
                    return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
                }

                int sync() override { return 0; }

              private:
                int fd_ = -1;
                std::uint64_t limit_ = 0;
                std::uint64_t offset_ = 0;
                bool finished_ = false;
                bfcore::Sha256 digest_;
            };

            class HashingMemoryInputBuffer : public std::streambuf
            {
              public:
                HashingMemoryInputBuffer(const std::uint8_t *data, std::uint64_t size)
                    : data_(data), size_(as_size(size, "mapped GBWT is too large"))
                {
                }

                std::uint64_t position() const noexcept
                {
                    return static_cast<std::uint64_t>(position_);
                }

                Sha256Digest finish()
                {
                    if (finished_)
                        fail("payload digest finalized twice");
                    finished_ = true;
                    return decode_sha256(digest_.finish_hex());
                }

              protected:
                std::streamsize xsgetn(char *destination, std::streamsize count) override
                {
                    if (count <= 0)
                        return 0;
                    const std::size_t requested = static_cast<std::size_t>(count);
                    const std::size_t available = size_ - position_;
                    const std::size_t bytes = std::min(requested, available);
                    if (bytes != 0)
                    {
                        std::memcpy(destination, data_ + position_, bytes);
                        digest_.update(std::string_view(
                            reinterpret_cast<const char *>(data_ + position_), bytes));
                        position_ += bytes;
                    }
                    return static_cast<std::streamsize>(bytes);
                }

                int_type underflow() override
                {
                    if (position_ == size_)
                        return traits_type::eof();
                    return traits_type::to_int_type(static_cast<char>(data_[position_]));
                }

                int_type uflow() override
                {
                    const int_type value = underflow();
                    if (traits_type::eq_int_type(value, traits_type::eof()))
                        return value;
                    const char byte = static_cast<char>(data_[position_]);
                    digest_.update(std::string_view(&byte, 1));
                    ++position_;
                    return value;
                }

                std::streamsize showmanyc() override
                {
                    return static_cast<std::streamsize>(size_ - position_);
                }

              private:
                const std::uint8_t *data_ = nullptr;
                std::size_t size_ = 0;
                std::size_t position_ = 0;
                bool finished_ = false;
                bfcore::Sha256 digest_;
            };

            void validate_loaded(const gbwt::GBWT &source, const Header &header)
            {
                Counts actual = collect_counts(source);
                // Loading changes GBWT tags, so keep the saved byte count, do not recompute it
                actual.simple_sds_elements = header.counts.simple_sds_elements;
                if (!same_counts(actual, header.counts))
                {
                    fail("loaded GBWT counts");
                }
                const bool has_sample_names = source.metadata.hasSampleNames();
                if (has_sample_names != ((header.flags & has_sample_names_flag) != 0))
                {
                    fail("loaded GBWT sample-name flag");
                }
            }

        }

        Receipt::Receipt(Counts counts, Digests digests, ProjectionDigest projection_digest,
                         const gbwt::GBWT *source_identity) noexcept
            : counts_(counts), digests_(digests), projection_digest_(projection_digest),
              source_identity_(source_identity)
        {
        }

        void Receipt::require_source(const gbwt::GBWT &source) const
        {
            if (source_identity_ != &source)
            {
                throw std::runtime_error("HAPGBWT receipt source mismatch");
            }
        }

        struct Prepared::Impl
        {
            Counts counts{};
            Digests digests{};
            ProjectionDigest projection_digest{};
            std::uint64_t total_bytes = 0;
            std::array<std::uint8_t, disk_header_bytes> header{};
            ScratchFile scratch;
            const gbwt::GBWT *source_identity = nullptr;
        };

        Prepared::Prepared() = default;
        Prepared::~Prepared() = default;
        Prepared::Prepared(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
        Prepared::Prepared(Prepared &&) noexcept = default;
        Prepared &Prepared::operator=(Prepared &&) noexcept = default;

        const Counts &Prepared::counts() const noexcept
        {
            static const Counts empty{};
            return impl_ == nullptr ? empty : impl_->counts;
        }

        const Digests &Prepared::digests() const noexcept
        {
            static const Digests empty{};
            return impl_ == nullptr ? empty : impl_->digests;
        }

        const ProjectionDigest &Prepared::projection_digest() const noexcept
        {
            static const ProjectionDigest empty{};
            return impl_ == nullptr ? empty : impl_->projection_digest;
        }

        std::uint64_t Prepared::total_bytes() const noexcept
        {
            return impl_ == nullptr ? 0 : impl_->total_bytes;
        }

        Receipt Prepared::write(std::ostream &out) const
        {
            if (impl_ == nullptr)
                build_fail("write moved-from prepared section");
            out.write(reinterpret_cast<const char *>(impl_->header.data()),
                      static_cast<std::streamsize>(impl_->header.size()));
            if (!out)
                build_fail("write header");
            impl_->scratch.copy_to(out);
            if (!out)
                build_fail("finish section");
            return Receipt(impl_->counts, impl_->digests, impl_->projection_digest,
                           impl_->source_identity);
        }

        Prepared prepare(const gbwt::GBWT &source, const ProjectionDigest &projection_digest,
                         const WriteOptions &options)
        {
            if (!little_endian())
                build_fail("little-endian host required");
            if (is_zero_digest(projection_digest.sha256))
            {
                build_fail("missing projection digest");
            }
            if (options.scratch_directory.empty())
            {
                build_fail("scratch directory is empty");
            }

            auto impl = std::make_unique<Prepared::Impl>();
            impl->counts = collect_counts(source);
            impl->projection_digest = projection_digest;
            impl->source_identity = &source;
            const std::uint64_t payload_bytes = checked_mul(impl->counts.simple_sds_elements,
                                                            sizeof(sdsl::simple_sds::element_type),
                                                            "simple-sds payload size overflow");
            impl->total_bytes =
                checked_add(disk_header_bytes, payload_bytes, "section size overflow");

            const secure_temp::PrivateDirectory directory(options.scratch_directory,
                                                          "HAPGBWT scratch");
            admit_scratch(directory, payload_bytes, options.scratch_reserve_bytes);
            impl->scratch = allocate_scratch(directory, payload_bytes);

            HashingFdOutputBuffer buffer(impl->scratch.fd(), payload_bytes);
            std::ostream serialized(&buffer);
            serialized.exceptions(std::ios::badbit | std::ios::failbit);
            source.simple_sds_serialize(serialized);
            serialized.flush();
            const Sha256Digest payload_digest = buffer.finish();

            impl->header = make_header(source_flags(source), payload_bytes, impl->counts,
                                       payload_digest, projection_digest, impl->digests);
            return Prepared(std::move(impl));
        }

        void View::require_valid() const
        {
            if (!valid())
                fail("unbound view");
        }

        View View::bind(const std::uint8_t *data, std::uint64_t size)
        {
            if (!little_endian())
                fail("little-endian host required");
            if (data == nullptr || size < disk_header_bytes)
            {
                fail("truncated header");
            }
            (void)as_size(size, "mapped section is too large");
            if (std::memcmp(data, magic.data(), magic.size()) != 0 ||
                read_u32(data, size, off_version, "version") != format_version ||
                read_u32(data, size, off_header_bytes, "header size") != disk_header_bytes)
            {
                fail("unsupported header");
            }

            const std::uint32_t serialization =
                read_u32(data, size, off_serialization, "serialization");
            if (serialization != static_cast<std::uint32_t>(Serialization::gbwt_simple_sds))
            {
                fail("serialization");
            }

            View result;
            result.data_ = data;
            Header &header = result.header_;
            header.serialization = Serialization::gbwt_simple_sds;
            header.flags = read_u32(data, size, off_flags, "flags");
            if ((header.flags & ~known_flags) != 0 ||
                (header.flags & required_flags) != required_flags)
            {
                fail("flags");
            }

            header.total_bytes = read_u64(data, size, off_total_bytes, "total size");
            header.payload_offset = read_u64(data, size, off_payload_offset, "payload offset");
            header.payload_bytes = read_u64(data, size, off_payload_bytes, "payload size");
            if (header.total_bytes != size || header.payload_offset != disk_header_bytes ||
                header.payload_bytes != size - disk_header_bytes)
            {
                fail("section layout");
            }

            Counts &counts = header.counts;
            counts.simple_sds_elements =
                read_u64(data, size, off_simple_sds_elements, "simple-sds elements");
            counts.index_size = read_u64(data, size, off_index_size, "index size");
            counts.sequences = read_u64(data, size, off_sequences, "sequences");
            counts.paths = read_u64(data, size, off_paths, "paths");
            counts.alphabet_size = read_u64(data, size, off_alphabet_size, "alphabet size");
            counts.first_node = read_u64(data, size, off_first_node, "first node");
            counts.effective_records =
                read_u64(data, size, off_effective_records, "effective records");
            counts.da_samples = read_u64(data, size, off_da_samples, "DA samples");
            counts.metadata_paths = read_u64(data, size, off_metadata_paths, "metadata paths");
            counts.metadata_samples =
                read_u64(data, size, off_metadata_samples, "metadata samples");
            counts.metadata_haplotypes =
                read_u64(data, size, off_metadata_haplotypes, "metadata haplotypes");
            counts.metadata_contigs =
                read_u64(data, size, off_metadata_contigs, "metadata contigs");

            require_zero(data, size, off_reserved_counts, reserved_counts_bytes,
                         "reserved header bytes");
            std::memcpy(header.digests.payload_sha256.data(), data + off_payload_sha256,
                        header.digests.payload_sha256.size());
            std::memcpy(header.digests.header_sha256.data(), data + off_header_sha256,
                        header.digests.header_sha256.size());
            std::memcpy(header.projection_digest.sha256.data(), data + off_projection_sha256,
                        header.projection_digest.sha256.size());
            if (is_zero_digest(header.digests.payload_sha256) ||
                is_zero_digest(header.digests.header_sha256) ||
                is_zero_digest(header.projection_digest.sha256))
            {
                fail("missing digest");
            }

            std::array<std::uint8_t, disk_header_bytes> encoded_header{};
            std::memcpy(encoded_header.data(), data, encoded_header.size());
            if (header_digest(encoded_header) != header.digests.header_sha256)
            {
                fail("header digest");
            }
            validate_count_relations(counts, header.payload_bytes);

            result.payload_ = {data + static_cast<std::size_t>(header.payload_offset),
                               header.payload_bytes};
            return result;
        }

        void View::validate_integrity() const
        {
            require_valid();
            const std::string_view bytes(reinterpret_cast<const char *>(payload_.data),
                                         as_size(payload_.size, "mapped payload is too large"));
            if (sha256(bytes) != header_.digests.payload_sha256)
            {
                fail("payload digest");
            }
        }

        gbwt::GBWT View::load() const
        {
            require_valid();
            HashingMemoryInputBuffer buffer(payload_.data, payload_.size);
            std::istream serialized(&buffer);
            serialized.exceptions(std::ios::badbit | std::ios::failbit);

            gbwt::GBWT result;
            result.simple_sds_load(serialized);
            if (buffer.position() != payload_.size)
            {
                fail("simple-sds payload consumption");
            }
            if (buffer.finish() != header_.digests.payload_sha256)
            {
                fail("payload digest");
            }
            validate_loaded(result, header_);
            return result;
        }

        void View::require_receipt(const Receipt &receipt) const
        {
            require_valid();
            if (!same_counts(header_.counts, receipt.counts()) ||
                !same_digests(header_.digests, receipt.digests()) ||
                !same_projection(header_.projection_digest, receipt.projection_digest()))
            {
                fail("receipt mismatch");
            }
        }

        View bind_unique(const MappedOuterV4Index &outer)
        {
            const auto *section = outer.find_unique_section(embedded_gbwt_section_type);
            if (section == nullptr)
            {
                throw std::runtime_error("partitioned index has no HAPGBWT section");
            }
            const auto payload = outer.section_payload(*section);
            return View::bind(payload.data, payload.size);
        }

    }
}
