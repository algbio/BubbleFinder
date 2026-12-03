// Builds the haplotype postings of an index, the list of haplotypes that visit each bubble end, and reads them back.
// Big inputs build them in parts on disk to keep memory low.

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#include "util/index_haplotypes.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_partition_embedded_gbwt.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/top_view.hpp"
#include "util/spqr_partition_index.hpp"

// Builds and stores the haplotype postings, the lists that say which haplotypes visit each node.
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif

namespace spqr_partition_index
{
    namespace haplotype_postings
    {
        namespace
        {

            constexpr std::size_t io_chunk_bytes = 8u * 1024u * 1024u;
            constexpr std::uint32_t excluded_bit = std::numeric_limits<std::uint32_t>::max();

            [[noreturn]] void fail(const char *what)
            {
                throw std::runtime_error(std::string("cannot build haplotype postings: ") + what);
            }

            [[noreturn]] void system_fail(const char *what)
            {
                throw std::runtime_error(std::string("cannot build haplotype postings: ") + what +
                                         ": " + std::strerror(errno));
            }

            [[noreturn]] void error_fail(const char *what, int error)
            {
                throw std::runtime_error(std::string("cannot build haplotype postings: ") + what +
                                         ": " + std::strerror(error));
            }

            bool little_endian() noexcept
            {
                const std::uint16_t one = 1;
                return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
            }

            std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *what)
            {
                if (left > std::numeric_limits<std::uint64_t>::max() - right)
                    fail(what);
                return left + right;
            }

            std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char *what)
            {
                if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
                {
                    fail(what);
                }
                return left * right;
            }

            std::size_t as_size(std::uint64_t value, const char *what)
            {
                if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                {
                    fail(what);
                }
                return static_cast<std::size_t>(value);
            }

            std::uint64_t align64(std::uint64_t value)
            {
                return checked_add(value, section_alignment - 1, "alignment overflow") &
                       ~(section_alignment - 1);
            }

            class ScratchMapping
            {
              public:
                ScratchMapping() = default;

                ScratchMapping(int fd, std::uint64_t bytes, int advice, bool anonymous_memory,
                               bfcore::temporary_space::Owner temporary_owner,
                               std::shared_ptr<private_detail::RamDiskLease> ram_budget)
                    : bytes_(as_size(bytes, "scratch mapping is too large")),
                      anonymous_memory_(anonymous_memory),
                      temporary_owner_(std::move(temporary_owner)),
                      ram_budget_(std::move(ram_budget))
                {
                    if (bytes_ == 0)
                        return;
                    void *mapped =
                        ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    if (mapped == MAP_FAILED)
                        system_fail("mmap scratch");
                    data_ = mapped;
                    if (!anonymous_memory_ && advice != 0 && ::madvise(data_, bytes_, advice) != 0)
                    {
                        const int saved = errno;
                        ::munmap(data_, bytes_);
                        data_ = nullptr;
                        bytes_ = 0;
                        errno = saved;
                        system_fail("advise scratch mapping");
                    }
                }

                ~ScratchMapping()
                {
                    if (data_ != nullptr)
                        ::munmap(data_, bytes_);
                }

                ScratchMapping(const ScratchMapping &) = delete;
                ScratchMapping &operator=(const ScratchMapping &) = delete;

                ScratchMapping(ScratchMapping &&other) noexcept
                    : data_(std::exchange(other.data_, nullptr)),
                      bytes_(std::exchange(other.bytes_, 0)),
                      anonymous_memory_(std::exchange(other.anonymous_memory_, false)),
                      cold_cursor_(std::exchange(other.cold_cursor_, 0)),
                      temporary_owner_(std::move(other.temporary_owner_)),
                      ram_budget_(std::move(other.ram_budget_))
                {
                }

                ScratchMapping &operator=(ScratchMapping &&other) noexcept
                {
                    if (this == &other)
                        return *this;
                    if (data_ != nullptr)
                        ::munmap(data_, bytes_);
                    data_ = std::exchange(other.data_, nullptr);
                    temporary_owner_ = std::move(other.temporary_owner_);
                    ram_budget_ = std::move(other.ram_budget_);
                    bytes_ = std::exchange(other.bytes_, 0);
                    anonymous_memory_ = std::exchange(other.anonymous_memory_, false);
                    cold_cursor_ = std::exchange(other.cold_cursor_, 0);
                    return *this;
                }

                void *data() noexcept { return data_; }
                const void *data() const noexcept { return data_; }
                std::size_t size() const noexcept { return bytes_; }

                void sync(int flags = MS_SYNC) const
                {
                    if (anonymous_memory_)
                        return;
                    if (data_ != nullptr && ::msync(data_, bytes_, flags) != 0)
                    {
                        system_fail("sync scratch mapping");
                    }
                }

                void sync_range(std::uint64_t offset, std::uint64_t bytes,
                                int flags = MS_SYNC) const
                {
                    if (data_ == nullptr || bytes == 0 || anonymous_memory_)
                        return;
                    if (offset > bytes_ || bytes > bytes_ - offset)
                    {
                        fail("scratch sync bounds");
                    }
                    if (::msync(static_cast<std::uint8_t *>(data_) +
                                    as_size(offset, "scratch sync offset"),
                                as_size(bytes, "scratch sync size"), flags) != 0)
                    {
                        system_fail("sync scratch window");
                    }
                }

                void discard_clean() const
                {
                    if (anonymous_memory_)
                        return;
                    if (data_ != nullptr && ::madvise(data_, bytes_, MADV_DONTNEED) != 0)
                    {
                        system_fail("discard clean scratch mapping");
                    }
                }

                void periodic_cold_advice() const noexcept
                {
                    if (data_ == nullptr || anonymous_memory_)
                        return;
                    // Giving pages back is only a hint to the OS, so do it one 64 MiB window at a time, not for the whole mapping
                    constexpr std::size_t window = 64u * 1024u * 1024u;
                    const auto length = std::min(window, bytes_ - cold_cursor_);
                    auto *begin = static_cast<std::uint8_t *>(data_) + cold_cursor_;
#if defined(MADV_COLD)
                    (void)::madvise(begin, length, MADV_COLD);
#else
                    (void)::madvise(begin, length, MADV_RANDOM);
#endif
                    cold_cursor_ += length;
                    if (cold_cursor_ == bytes_)
                        cold_cursor_ = 0;
                }

              private:
                void *data_ = nullptr;
                std::size_t bytes_ = 0;
                bool anonymous_memory_ = false;
                mutable std::size_t cold_cursor_ = 0;
                bfcore::temporary_space::Owner temporary_owner_;
                std::shared_ptr<private_detail::RamDiskLease> ram_budget_;
            };

            class ScratchFile
            {
              public:
                ScratchFile() = default;

                static std::uint64_t anonymous_memory_threshold()
                {
                    const char *const env = std::getenv("BUBBLEFINDER_HAPPOSTS_MEMFD_MAX_BYTES");
                    if (env == nullptr || *env == '\0')
                    {
                        return std::uint64_t{4} * 1024u * 1024u * 1024u;
                    }
                    char *end = nullptr;
                    errno = 0;
                    const unsigned long long value = std::strtoull(env, &end, 10);
                    if (errno != 0 || end == env || *end != '\0')
                    {
                        fail("invalid BUBBLEFINDER_HAPPOSTS_MEMFD_MAX_BYTES");
                    }
                    return static_cast<std::uint64_t>(value);
                }

                ScratchFile(const secure_temp::PrivateDirectory &directory,
                            const std::string &label, std::uint64_t bytes, bool force_disk = false)
                {
                    const std::uint64_t memfd_limit =
                        force_disk ? 0u : anonymous_memory_threshold();
#if defined(SYS_memfd_create)
                    if (bytes != 0 && bytes <= memfd_limit)
                    {
                        const std::string name = "bubblefinder-happosts-" + label;
                        fd_ = static_cast<int>(
                            ::syscall(SYS_memfd_create, name.c_str(), MFD_CLOEXEC));
                        if (fd_ >= 0)
                        {
                            anonymous_memory_ = true;
                        }
                        else if (errno != ENOSYS && errno != EINVAL && errno != EPERM)
                        {
                            system_fail("create anonymous scratch");
                        }
                    }
#endif
                    if (fd_ < 0)
                    {
                        const auto created = directory.create_temp(
                            "bubblefinder-happosts-" + label + "-", ".scratch");
                        fd_ = created.fd;
                        if (::unlinkat(directory.fd(), created.name.c_str(), 0) != 0)
                        {
                            const int saved = errno;
                            ::close(fd_);
                            fd_ = -1;
                            errno = saved;
                            system_fail("unlink private scratch");
                        }
                    }
                    try
                    {
                        ram_backed_storage_ =
                            anonymous_memory_ || private_detail::scratch_storage_is_ram(fd_);
                        if (private_detail::ram_disk_budget_bytes())
                        {
                            private_detail::require_explicit_ram_disk(fd_);
                            ram_budget_ = std::make_shared<private_detail::RamDiskLease>();
                        }
                        resize(bytes);
                        temporary_owner_ =
                            bfcore::temporary_space::track(bytes, ram_backed_storage_);
                    }
                    catch (...)
                    {
                        const int saved = errno;
                        ::close(fd_);
                        fd_ = -1;
                        errno = saved;
                        throw;
                    }
                }

                ~ScratchFile()
                {
                    if (fd_ >= 0)
                        ::close(fd_);
                }

                ScratchFile(const ScratchFile &) = delete;
                ScratchFile &operator=(const ScratchFile &) = delete;

                ScratchFile(ScratchFile &&other) noexcept
                    : fd_(std::exchange(other.fd_, -1)), bytes_(std::exchange(other.bytes_, 0)),
                      anonymous_memory_(std::exchange(other.anonymous_memory_, false)),
                      temporary_owner_(std::move(other.temporary_owner_)),
                      ram_backed_storage_(std::exchange(other.ram_backed_storage_, false)),
                      ram_budget_(std::move(other.ram_budget_))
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
                    bytes_ = std::exchange(other.bytes_, 0);
                    anonymous_memory_ = std::exchange(other.anonymous_memory_, false);
                    ram_backed_storage_ = std::exchange(other.ram_backed_storage_, false);
                    ram_budget_ = std::move(other.ram_budget_);
                    return *this;
                }

                bool valid() const noexcept { return fd_ >= 0; }
                int fd() const noexcept { return fd_; }
                std::uint64_t size() const noexcept { return bytes_; }

                void resize(std::uint64_t bytes)
                {
                    if (fd_ < 0)
                        fail("resize moved-from scratch");
                    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
                    {
                        fail("scratch file is too large");
                    }
                    private_detail::RamDiskLease pending_ram;
                    if (ram_budget_ && bytes > bytes_)
                        pending_ram = private_detail::RamDiskLease::acquire(
                            bytes - bytes_, anonymous_memory_ ? -1 : fd_);
                    if (!anonymous_memory_ && bytes > bytes_)
                    {
                        int error = 0;
                        do
                        {
                            error = ::posix_fallocate(fd_, static_cast<off_t>(bytes_),
                                                      static_cast<off_t>(bytes - bytes_));
                        } while (error == EINTR);
                        if (error != 0)
                        {
                            error_fail(error == ENOSPC ? "preallocate scratch before mmap (ENOSPC)"
                                                       : "preallocate scratch before mmap",
                                       error);
                        }
                    }
                    if (::ftruncate(fd_, static_cast<off_t>(bytes)) != 0)
                    {
                        system_fail("resize scratch");
                    }
                    if (ram_budget_)
                    {
                        ram_budget_->absorb(std::move(pending_ram));
                        if (bytes < bytes_)
                            ram_budget_->release_to(bytes);
                    }
                    bytes_ = bytes;
                    if (temporary_owner_)
                        temporary_owner_->resize(bytes);
                }

                ScratchMapping map(int advice = 0) const
                {
                    if (fd_ < 0)
                        fail("map moved-from scratch");
                    return ScratchMapping(fd_, bytes_, advice, anonymous_memory_, temporary_owner_,
                                          ram_budget_);
                }

                void write_prefix(std::ostream &out, std::uint64_t bytes) const
                {
                    if (fd_ < 0 || bytes > bytes_)
                        fail("scratch output bounds");
                    std::vector<char> buffer(io_chunk_bytes);
                    std::uint64_t offset = 0;
                    while (offset != bytes)
                    {
                        const std::size_t chunk = static_cast<std::size_t>(
                            std::min<std::uint64_t>(bytes - offset, buffer.size()));
                        ssize_t got = 0;
                        do
                        {
                            got = ::pread(fd_, buffer.data(), chunk, static_cast<off_t>(offset));
                        } while (got < 0 && errno == EINTR);
                        if (got < 0)
                            system_fail("read scratch output");
                        if (got == 0 || static_cast<std::size_t>(got) != chunk)
                        {
                            fail("truncated scratch output");
                        }
                        out.write(buffer.data(), static_cast<std::streamsize>(chunk));
                        if (!out)
                            fail("write haplotype postings output");
#if defined(POSIX_FADV_DONTNEED)
                        (void)::posix_fadvise(fd_, static_cast<off_t>(offset),
                                              static_cast<off_t>(chunk), POSIX_FADV_DONTNEED);
#endif
                        offset += chunk;
                    }
                }

              private:
                int fd_ = -1;
                std::uint64_t bytes_ = 0;
                bool anonymous_memory_ = false;
                bfcore::temporary_space::Owner temporary_owner_;
                bool ram_backed_storage_ = false;
                std::shared_ptr<private_detail::RamDiskLease> ram_budget_;
            };

            // small inputs stay in RAM, but big GFAs can have billions of visits, so cap the heap
            std::uint64_t packed_event_ram_limit()
            {
                const char *value = std::getenv("BUBBLEFINDER_HAPPOSTS_PACKED_RAM_MAX_BYTES");
                if (value == nullptr || *value == '\0')
                    return std::uint64_t{512} << 20;
                for (const char *p = value; *p; ++p)
                    if (*p < '0' || *p > '9')
                        fail("invalid packed event RAM budget");
                errno = 0;
                char *end = nullptr;
                const auto result = std::strtoull(value, &end, 10);
                if (errno || end == value || *end)
                    fail("invalid packed event RAM budget");
                return static_cast<std::uint64_t>(result);
            }

            class PackedPresenceEventStore
            {
              public:
                PackedPresenceEventStore(const secure_temp::PrivateDirectory &directory,
                                         std::size_t count, bool disk, unsigned group_bits)
                    : count_(count), disk_(disk), first_shift_((group_bits / 8u) * 8u)
                {
                    if (disk_)
                    {
                        private_detail::require_budgeted_external_event_storage(directory.fd());
                        if (private_detail::ram_disk_budget_bytes())
                            private_detail::preflight_ram_disk_budget(
                                directory.fd(),
                                checked_add(checked_mul(count, 16u, "RAM disk event pair overflow"),
                                            external_auxiliary_ram_bytes(),
                                            "RAM disk external phase overflow"));
                        if (private_detail::ram_disk_budget_bytes())
                            std::cerr << "[haplotype postings] RAM disk budget="
                                      << private_detail::ram_disk_budget_bytes()
                                      << "; memory reserve=32GiB; disk reserve=16GiB\n";
                        std::cerr << "[happosts] external packed presence: " << count
                                  << " events; bounded radix buffers on private scratch\n";
                        const auto bytes =
                            checked_mul(count, sizeof(std::uint64_t), "packed event file overflow");
                        file_ = ScratchFile(directory, "packed-events", bytes, true);
                        auxiliary_ = ScratchFile(directory, "packed-radix", bytes, true);
                        heap_ram_budget_ = private_detail::RamDiskLease::acquire(buffer_words * 8u);
                        buffer_.resize(buffer_words);
                        if (private_detail::ram_disk_budget_bytes() &&
                            buffer_.capacity() != buffer_words)
                            fail("unexpected packed buffer capacity");
                        owner_ = bfcore::temporary_space::track(buffer_.capacity() * 8u, true);
                    }
                    else
                    {
                        heap_ram_budget_ = private_detail::RamDiskLease::acquire(
                            checked_mul(count, 8u, "packed RAM capacity overflow"));
                        values_.resize(count);
                        if (private_detail::ram_disk_budget_bytes() && values_.capacity() != count)
                            fail("unexpected packed values capacity");
                        owner_ = bfcore::temporary_space::track(values_.capacity() * 8u, true);
                    }
                }
                static constexpr std::uint64_t external_auxiliary_ram_bytes() noexcept
                {
                    return (buffer_words + 256u * bucket_words) * 8u;
                }
                std::size_t size() const noexcept { return count_; }
                bool full() const noexcept { return appended_ == count_; }
                void append(std::uint64_t value)
                {
                    if (sorted_ || appended_ == count_)
                        fail("packed presence append binding");
                    if (disk_)
                    {
                        buffer_[buffer_used_++] = value;
                        ++histogram_[(value >> first_shift_) & 255u];
                        occupied_bits_ |= value;
                        if (buffer_used_ == buffer_.size())
                            flush();
                    }
                    else
                        values_[appended_] = value;
                    ++appended_;
                }
                void sort()
                {
                    if (sorted_ || appended_ != count_)
                        fail("packed presence count binding");
                    if (disk_)
                    {
                        flush();
                        std::vector<std::uint64_t>().swap(buffer_);
                        owner_.reset();
                        heap_ram_budget_ = private_detail::RamDiskLease{};
                        {
                            auto sort_budget = private_detail::RamDiskLease::acquire(
                                external_auxiliary_ram_bytes());
                            auto sort_owner = bfcore::temporary_space::track(
                                (buffer_words + 256u * bucket_words) * 8u, true);
                            if (!private_detail::sort_external_packed_presence(
                                    file_.fd(), auxiliary_.fd(), count_, histogram_, occupied_bits_,
                                    buffer_words, bucket_words, first_shift_))
                                std::swap(file_, auxiliary_);
                        }
                        auxiliary_ = ScratchFile{};
                        heap_ram_budget_ = private_detail::RamDiskLease::acquire(buffer_words * 8u);
                        buffer_.resize(buffer_words);
                        if (private_detail::ram_disk_budget_bytes() &&
                            buffer_.capacity() != buffer_words)
                            fail("unexpected packed buffer capacity");
                        owner_ = bfcore::temporary_space::track(buffer_.capacity() * 8u, true);
                        buffer_used_ = 0;
                    }
                    else
                    {
                        bfcore::temporary_space::Owner radix_owner;
                        auto radix_budget = private_detail::RamDiskLease::acquire(
                            checked_mul(values_.size(), 8u, "packed radix RAM overflow"));
                        values_ = private_detail::sort_packed_presence(
                            std::move(values_), [&](std::uint64_t bytes)
                            { radix_owner = bfcore::temporary_space::track(bytes, true); });
                    }
                    sorted_ = true;
                }
                std::uint64_t operator[](std::size_t position)
                {
                    if (!sorted_ || position >= count_)
                        fail("packed presence read binding");
                    if (!disk_)
                        return values_[position];
                    const auto begin = position / buffer_words * buffer_words;
                    if (cached_begin_ != begin)
                    {
                        buffer_used_ = std::min<std::size_t>(buffer_words, count_ - begin);
                        private_detail::event_words_io(file_.fd(), begin, buffer_.data(),
                                                       buffer_used_, false);
                        cached_begin_ = begin;
                    }
                    return buffer_[position - cached_begin_];
                }
                void release()
                {
                    std::vector<std::uint64_t>().swap(values_);
                    std::vector<std::uint64_t>().swap(buffer_);
                    file_ = ScratchFile{};
                    auxiliary_ = ScratchFile{};
                    owner_.reset();
                    heap_ram_budget_ = private_detail::RamDiskLease{};
                }

              private:
                void flush()
                {
                    if (!buffer_used_)
                        return;
                    private_detail::event_words_io(file_.fd(), written_, buffer_.data(),
                                                   buffer_used_, true);
                    written_ += buffer_used_;
                    buffer_used_ = 0;
                }
                static constexpr std::size_t buffer_words = 131072;
                static constexpr std::size_t bucket_words = 4096;
                std::size_t count_, appended_ = 0, written_ = 0, buffer_used_ = 0;
                std::size_t cached_begin_ = std::numeric_limits<std::size_t>::max();
                bool disk_, sorted_ = false;
                // Haplotype group bits are ORed together per node, so only the node part of each entry needs sorting
                unsigned first_shift_ = 0;
                std::uint64_t occupied_bits_ = 0;
                std::array<std::uint64_t, 256> histogram_{};
                private_detail::RamDiskLease heap_ram_budget_;
                std::vector<std::uint64_t> values_, buffer_;
                ScratchFile file_, auxiliary_;
                bfcore::temporary_space::Owner owner_;
            };

            std::uint64_t checked_sum(std::initializer_list<std::uint64_t> values, const char *what)
            {
                std::uint64_t result = 0;
                for (const std::uint64_t value : values)
                {
                    result = checked_add(result, value, what);
                }
                return result;
            }

            void admit_scratch(const secure_temp::PrivateDirectory &directory,
                               std::uint64_t additional_bytes, std::uint64_t additional_files,
                               std::uint64_t reserve_bytes, const char *phase)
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
                const std::uint64_t available_bytes =
                    block_bytes != 0 &&
                            blocks > std::numeric_limits<std::uint64_t>::max() / block_bytes
                        ? std::numeric_limits<std::uint64_t>::max()
                        : blocks * block_bytes;
                private_detail::preflight_ram_disk_budget(directory.fd(), additional_bytes,
                                                          reserve_bytes);
                const std::uint64_t required = checked_add(additional_bytes, reserve_bytes,
                                                           "scratch capacity admission overflow");
                if (required > available_bytes ||
                    static_cast<std::uint64_t>(status.f_favail) < additional_files)
                {
                    throw std::runtime_error(
                        std::string("cannot build haplotype postings: scratch admission for ") +
                        phase + " needs " + std::to_string(additional_bytes) + " bytes plus " +
                        std::to_string(reserve_bytes) + " reserved, but only " +
                        std::to_string(available_bytes) + " bytes and " +
                        std::to_string(static_cast<std::uint64_t>(status.f_favail)) +
                        " inodes are available");
                }
            }

            class SequentialWindows
            {
              public:
                SequentialWindows(void *data, std::uint64_t bytes, std::uint64_t requested_window)
                    : data_(static_cast<std::uint8_t *>(data)), bytes_(bytes)
                {
                    const long page = ::sysconf(_SC_PAGESIZE);
                    page_ = page > 0 ? static_cast<std::uint64_t>(page) : 4096u;
                    window_ = std::max<std::uint64_t>(requested_window, page_);
                    window_ = checked_add(window_, page_ - 1, "window overflow") / page_ * page_;
                }

                void advance(std::uint64_t offset)
                {
                    if (data_ == nullptr || bytes_ == 0)
                        return;
                    const std::uint64_t next = std::min(offset / window_ * window_, bytes_);
                    if (next == current_)
                        return;
                    retire_current();
                    current_ = next;
                    if (current_ < bytes_)
                    {
                        const std::uint64_t next_end =
                            std::min(checked_add(current_, window_, "window end overflow"), bytes_);
                        (void)::madvise(data_ + as_size(current_, "window offset"),
                                        as_size(next_end - current_, "window size"), MADV_WILLNEED);
                    }
                }

                void finish()
                {
                    retire_current();
                    current_ = bytes_;
                }

              private:
                void retire_current()
                {
                    if (data_ == nullptr || current_ >= bytes_)
                        return;
                    const std::uint64_t end =
                        std::min(checked_add(current_, window_, "window end overflow"), bytes_);
                    void *const begin = data_ + as_size(current_, "window offset");
                    const std::size_t size = as_size(end - current_, "window size");
                    if (::msync(begin, size, MS_SYNC) != 0)
                    {
                        system_fail("sync sequential scratch window");
                    }
                    if (::madvise(begin, size, MADV_DONTNEED) != 0)
                    {
                        system_fail("discard sequential scratch window");
                    }
                }

                std::uint8_t *data_ = nullptr;
                std::uint64_t bytes_ = 0;
                std::uint64_t window_ = 0;
                std::uint64_t page_ = 4096;
                std::uint64_t current_ = std::numeric_limits<std::uint64_t>::max();
            };

            class PeriodicMappingCheckpoints
            {
              public:
                PeriodicMappingCheckpoints(const ScratchMapping &mapping, std::uint64_t interval)
                    : mapping_(&mapping), interval_(interval)
                {
                    if (interval_ == 0)
                        fail("zero scratch sync interval");
                }

                void advance()
                {
                    if (++since_checkpoint_ != interval_)
                        return;
                    mapping_->sync(MS_ASYNC);
                    mapping_->periodic_cold_advice();
                    since_checkpoint_ = 0;
                }

                void finish()
                {
                    mapping_->sync();
                    mapping_->discard_clean();
                    since_checkpoint_ = 0;
                }

              private:
                const ScratchMapping *mapping_ = nullptr;
                std::uint64_t interval_ = 0;
                std::uint64_t since_checkpoint_ = 0;
            };

            std::uint64_t hash_bytes(std::string_view bytes) noexcept
            {
                std::uint64_t hash = 1469598103934665603ull;
                for (const unsigned char byte : bytes)
                {
                    hash ^= byte;
                    hash *= 1099511628211ull;
                }
                hash ^= static_cast<std::uint64_t>(bytes.size());
                hash *= 1099511628211ull;
                return hash;
            }

            std::uint64_t hash_words(const std::uint64_t *words, std::uint64_t count) noexcept
            {
                std::uint64_t hash = 1469598103934665603ull;
                for (std::uint64_t index = 0; index != count; ++index)
                {
                    std::uint64_t word = words[static_cast<std::size_t>(index)];
                    for (unsigned byte = 0; byte != 8; ++byte)
                    {
                        hash ^= static_cast<std::uint8_t>(word);
                        hash *= 1099511628211ull;
                        word >>= 8u;
                    }
                }
                return hash;
            }

            unsigned popcount64(std::uint64_t value) noexcept
            {
#if defined(__GNUC__) || defined(__clang__)
                return static_cast<unsigned>(__builtin_popcountll(value));
#else
                unsigned count = 0;
                while (value != 0)
                {
                    value &= value - 1;
                    ++count;
                }
                return count;
#endif
            }

            std::uint64_t hash_capacity(std::uint64_t entries)
            {
                if (entries == 0)
                    return 0;
                const std::uint64_t required =
                    checked_add(entries, entries / 3u + 2u, "hash capacity overflow");
                std::uint64_t capacity = 8;
                while (capacity < required)
                {
                    if (capacity > std::numeric_limits<std::uint64_t>::max() / 2u)
                    {
                        fail("hash capacity overflow");
                    }
                    capacity *= 2u;
                }
                return capacity;
            }

            struct NameSlot
            {
                std::uint64_t hash = 0;
                std::uint64_t representative_plus_one = 0;
            };
            static_assert(sizeof(NameSlot) == 16, "unexpected name hash slot");

            Sha256Digest decode_sha256(const std::string &hex);

            struct CanonicalNamespaceColumns
            {
                std::uint64_t graph_nodes = 0;
                std::uint64_t canonical_names = 0;
                std::uint64_t aliased_ordinals = 0;
                Sha256Digest alias_certificate{};
                std::vector<std::uint32_t> canonical_rank_by_raw;
                std::vector<std::uint64_t> alias_offsets;
                // Only one of these two columns is used, u32 when N fits, else u64. Both hash as u64
                std::vector<std::uint64_t> alias_raws;
                std::vector<std::uint32_t> alias_raws_u32;
                // When deferred, node names are the numbers dense_base + 0..N-1,
                // and the name tables and their hash are built later
                bool dense_deferred = false;
                std::uint64_t dense_base = 0;

                std::uint64_t alias_raw_count() const noexcept
                {
                    return alias_raws_u32.empty() ? alias_raws.size()
                           : alias_raws.empty()   ? alias_raws_u32.size()
                                                  : std::numeric_limits<std::uint64_t>::max();
                }

                bool dense_deferred_consistent() const noexcept
                {
                    return dense_deferred && graph_nodes != 0u &&
                           graph_nodes <= dense_decimal_names::max_nodes &&
                           canonical_names == graph_nodes && aliased_ordinals == 0u &&
                           dense_base <= 1u && canonical_rank_by_raw.empty() &&
                           alias_offsets.empty() && alias_raws.empty() && alias_raws_u32.empty();
                }

                bool sealed() const noexcept
                {
                    return dense_deferred ? dense_deferred_consistent()
                                          : !is_zero_digest(alias_certificate);
                }
            };

            // The hash reads a domain tag, the three counts, then each column big endian.
            // Ranks take 4 bytes, offsets and ids 8 bytes, and 32 bit ids are widened first
            template <std::size_t Width, class At>
            void update_be_values(bfcore::Sha256 &certificate, std::uint64_t count, At &&at)
            {
                static_assert(Width == 4u || Width == 8u, "certificate column width");
                static_assert(8192u % Width == 0u, "certificate buffer alignment");
                std::array<std::uint8_t, 8192> encoded{};
                std::size_t used = 0u;
                for (std::uint64_t index = 0; index != count; ++index)
                {
                    const std::uint64_t value = static_cast<std::uint64_t>(at(index));
                    for (std::size_t byte = 0; byte != Width; ++byte)
                    {
                        const unsigned shift = static_cast<unsigned>((Width - byte - 1u) * 8u);
                        encoded[used++] = static_cast<std::uint8_t>((value >> shift) & 0xffu);
                        if (used == encoded.size())
                        {
                            certificate.update(std::string_view(
                                reinterpret_cast<const char *>(encoded.data()), used));
                            used = 0u;
                        }
                    }
                }
                if (used != 0u)
                {
                    certificate.update(
                        std::string_view(reinterpret_cast<const char *>(encoded.data()), used));
                }
            }

            template <class RankAt, class OffsetAt, class RawAt>
            Sha256Digest
            canonical_namespace_certificate(std::uint64_t nodes, std::uint64_t canonical_names,
                                            std::uint64_t aliased_ordinals, RankAt &&rank_by_raw,
                                            OffsetAt &&alias_offset, RawAt &&alias_raw)
            {
                bfcore::Sha256 certificate;
                certificate.update_framed("bubblefinder.happosts.canonical_name_namespace.v1");
                certificate.update_u64_be(nodes);
                certificate.update_u64_be(canonical_names);
                certificate.update_u64_be(aliased_ordinals);
                update_be_values<4u>(certificate, nodes, rank_by_raw);
                update_be_values<8u>(certificate, canonical_names + 1u, alias_offset);
                update_be_values<8u>(certificate, nodes, alias_raw);
                return decode_sha256(certificate.finish_hex());
            }

            class AliasLayout
            {
              public:
                bool identity() const noexcept { return identity_; }
                std::uint64_t canonical_names() const noexcept { return canonical_names_; }
                std::uint64_t aliased_ordinals() const noexcept { return aliased_ordinals_; }

                std::uint64_t representative(std::uint64_t node) const noexcept
                {
                    return identity_ ? node : representatives_[static_cast<std::size_t>(node)];
                }

                void set_identity(std::uint64_t nodes) noexcept
                {
                    identity_ = true;
                    canonical_names_ = nodes;
                    aliased_ordinals_ = 0;
                    representative_mapping_ = ScratchMapping{};
                    representative_file_ = ScratchFile{};
                    representatives_ = nullptr;
                }

                void set_mapping(ScratchFile file, ScratchMapping mapping,
                                 std::uint64_t canonical_names, std::uint64_t aliased_ordinals)
                {
                    identity_ = false;
                    representative_file_ = std::move(file);
                    representative_mapping_ = std::move(mapping);
                    representatives_ =
                        static_cast<const std::uint64_t *>(representative_mapping_.data());
                    canonical_names_ = canonical_names;
                    aliased_ordinals_ = aliased_ordinals;
                }

                void set_namespace_columns(CanonicalNamespaceColumns columns)
                {
                    if (namespace_columns_ != nullptr)
                    {
                        fail("canonical namespace columns were sealed twice");
                    }
                    namespace_columns_ =
                        std::make_unique<CanonicalNamespaceColumns>(std::move(columns));
                }

                bool has_namespace_columns() const noexcept
                {
                    return namespace_columns_ != nullptr;
                }

                CanonicalNamespaceColumns take_namespace_columns()
                {
                    if (namespace_columns_ == nullptr)
                    {
                        fail("canonical namespace was not captured or was already taken");
                    }
                    CanonicalNamespaceColumns result = std::move(*namespace_columns_);
                    namespace_columns_.reset();
                    return result;
                }

              private:
                bool identity_ = true;
                std::uint64_t canonical_names_ = 0;
                std::uint64_t aliased_ordinals_ = 0;
                ScratchFile representative_file_;
                ScratchMapping representative_mapping_;
                const std::uint64_t *representatives_ = nullptr;
                std::unique_ptr<CanonicalNamespaceColumns> namespace_columns_;
            };

            std::string_view rendered_graph_name(const gfa_wide::Graph &graph, std::uint64_t raw,
                                                 std::array<char, 20> &numeric_storage)
            {
                if (!graph.node_has_numeric_name(raw))
                    return graph.node_name(raw);
                const auto converted = std::to_chars(
                    numeric_storage.data(), numeric_storage.data() + numeric_storage.size(),
                    graph.numeric_node_name(raw));
                if (converted.ec != std::errc{})
                    fail("numeric canonical name rendering");
                return {numeric_storage.data(),
                        static_cast<std::size_t>(converted.ptr - numeric_storage.data())};
            }

            bool rendered_graph_name_less(const gfa_wide::Graph &graph, std::uint64_t left,
                                          std::uint64_t right)
            {
                std::array<char, 20> left_storage{};
                std::array<char, 20> right_storage{};
                return rendered_graph_name(graph, left, left_storage) <
                       rendered_graph_name(graph, right, right_storage);
            }

            bool rendered_graph_name_equal(const gfa_wide::Graph &graph, std::uint64_t left,
                                           std::uint64_t right)
            {
                std::array<char, 20> left_storage{};
                std::array<char, 20> right_storage{};
                return rendered_graph_name(graph, left, left_storage) ==
                       rendered_graph_name(graph, right, right_storage);
            }

            CanonicalNamespaceColumns seal_canonical_namespace_columns(const gfa_wide::Graph &graph,
                                                                       const AliasLayout &aliases)
            {
                const std::uint64_t nodes = graph.node_count();
                const std::uint64_t canonical_names = aliases.canonical_names();
                if (nodes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
                    canonical_names >
                        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
                {
                    fail("canonical namespace width");
                }

                CanonicalNamespaceColumns result;
                result.graph_nodes = nodes;
                result.canonical_names = canonical_names;
                result.aliased_ordinals = aliases.aliased_ordinals();

                const bool dense_numeric_identity_namespace =
                    aliases.identity() && graph.has_dense_numeric_names() &&
                    canonical_names == nodes &&
                    (graph.node_name_mode == gfa_wide::NodeNameMode::dense_zero_based ||
                     graph.node_name_mode == gfa_wide::NodeNameMode::dense_one_based);

                // Numeric names are checked before any big allocation, so delaying the name tables costs O(1) here
                if (dense_numeric_identity_namespace &&
                    top_view::writer::dense_namespace_deferral_enabled(nodes))
                {
                    // The name tables can be computed from (base, N), so build them later, after the memory peak
                    const std::uint64_t base = graph.numeric_name_base();
                    const dense_decimal_names::DenseDecimalNamespace dense(base, nodes);
                    if (!dense.self_test())
                    {
                        fail("canonical namespace dense closed-form self-test");
                    }
                    result.dense_deferred = true;
                    result.dense_base = base;
                    if (!result.dense_deferred_consistent())
                    {
                        fail("canonical namespace dense-deferred descriptor");
                    }
                    return result;
                }

                std::vector<std::uint64_t> representatives;
                representatives.reserve(static_cast<std::size_t>(canonical_names));

                if (dense_numeric_identity_namespace)
                {
                    // Names are consecutive numbers, so build their order directly instead of sorting N strings
                    const std::uint64_t base = graph.numeric_name_base();
                    if (nodes != 0u &&
                        base > std::numeric_limits<std::uint64_t>::max() - (nodes - 1u))
                    {
                        fail("canonical namespace dense numeric range");
                    }
                    const std::uint64_t last = nodes == 0u ? base : base + nodes - 1u;
                    if (nodes != 0u && base == 0u)
                    {
                        representatives.push_back(0u);
                    }
                    const auto emit_prefix = [&](const auto &self, std::uint64_t value) -> void
                    {
                        if (value > last)
                            return;
                        if (value >= base)
                            representatives.push_back(value - base);
                        if (value > last / 10u)
                            return;
                        for (std::uint64_t digit = 0u; digit != 10u; ++digit)
                        {
                            const std::uint64_t child = value * 10u + digit;
                            if (child > last)
                                break;
                            self(self, child);
                        }
                    };
                    for (std::uint64_t prefix = 1u; prefix != 10u; ++prefix)
                    {
                        emit_prefix(emit_prefix, prefix);
                    }
                    if (representatives.size() != static_cast<std::size_t>(canonical_names))
                    {
                        fail("canonical namespace dense numeric representative count");
                    }
                }
                else
                {
                    for (std::uint64_t raw = 0; raw != nodes; ++raw)
                    {
                        const std::uint64_t representative = aliases.representative(raw);
                        if (representative >= nodes || representative > raw ||
                            aliases.representative(representative) != representative)
                        {
                            fail("canonical namespace representative");
                        }
                        if (representative == raw)
                            representatives.push_back(raw);
                    }
                    if (representatives.size() != static_cast<std::size_t>(canonical_names))
                    {
                        fail("canonical namespace representative count");
                    }

                    std::sort(representatives.begin(), representatives.end(),
                              [&](std::uint64_t left, std::uint64_t right)
                              {
                                  if (rendered_graph_name_less(graph, left, right))
                                      return true;
                                  if (rendered_graph_name_less(graph, right, left))
                                      return false;
                                  return left < right;
                              });
                    for (std::size_t rank = 1; rank != representatives.size(); ++rank)
                    {
                        if (rendered_graph_name_equal(graph, representatives[rank - 1u],
                                                      representatives[rank]))
                        {
                            fail("canonical namespace retained duplicate names");
                        }
                    }
                }

                result.canonical_rank_by_raw.assign(static_cast<std::size_t>(nodes),
                                                    std::numeric_limits<std::uint32_t>::max());
                for (std::size_t rank = 0; rank != representatives.size(); ++rank)
                {
                    result.canonical_rank_by_raw[static_cast<std::size_t>(representatives[rank])] =
                        static_cast<std::uint32_t>(rank);
                }
                for (std::uint64_t raw = 0; raw != nodes; ++raw)
                {
                    const std::uint64_t representative = aliases.representative(raw);
                    const std::uint32_t rank =
                        result.canonical_rank_by_raw[static_cast<std::size_t>(representative)];
                    if (rank == std::numeric_limits<std::uint32_t>::max() ||
                        rank >= canonical_names)
                    {
                        fail("canonical namespace rank binding");
                    }
                    result.canonical_rank_by_raw[static_cast<std::size_t>(raw)] = rank;
                }

                result.alias_offsets.assign(static_cast<std::size_t>(canonical_names) + 1u, 0u);
                for (const std::uint32_t rank : result.canonical_rank_by_raw)
                {
                    ++result.alias_offsets[static_cast<std::size_t>(rank) + 1u];
                }
                std::partial_sum(result.alias_offsets.begin(), result.alias_offsets.end(),
                                 result.alias_offsets.begin());
                if (result.alias_offsets.back() != nodes)
                {
                    fail("canonical namespace alias prefix");
                }
                // Reuse the representatives array as a write position per name group, to save 8 bytes per group
                for (std::size_t rank = 0; rank != representatives.size(); ++rank)
                {
                    representatives[rank] = result.alias_offsets[rank];
                }
                // Node ids are < N, so use u32 when N fits (half the bytes)
                const auto fill_and_check_alias_raws = [&](auto &alias_raws)
                {
                    using Raw = typename std::decay_t<decltype(alias_raws)>::value_type;
                    alias_raws.resize(static_cast<std::size_t>(nodes));
                    for (std::uint64_t raw = 0; raw != nodes; ++raw)
                    {
                        const std::uint32_t rank =
                            result.canonical_rank_by_raw[static_cast<std::size_t>(raw)];
                        alias_raws[static_cast<std::size_t>(
                            representatives[static_cast<std::size_t>(rank)]++)] =
                            static_cast<Raw>(raw);
                    }
                    for (std::uint64_t rank = 0; rank != canonical_names; ++rank)
                    {
                        const std::uint64_t begin =
                            result.alias_offsets[static_cast<std::size_t>(rank)];
                        const std::uint64_t end =
                            result.alias_offsets[static_cast<std::size_t>(rank + 1u)];
                        if (begin >= end || end > alias_raws.size())
                        {
                            fail("canonical namespace empty alias class");
                        }
                        if (representatives[static_cast<std::size_t>(rank)] != end)
                        {
                            fail("canonical namespace alias cursor");
                        }
                        const std::uint64_t representative =
                            alias_raws[static_cast<std::size_t>(begin)];
                        if (aliases.representative(representative) != representative ||
                            result.canonical_rank_by_raw[static_cast<std::size_t>(
                                representative)] != rank)
                        {
                            fail("canonical namespace representative order");
                        }
                        for (std::uint64_t index = begin + 1u; index != end; ++index)
                        {
                            if (alias_raws[static_cast<std::size_t>(index - 1u)] >=
                                alias_raws[static_cast<std::size_t>(index)])
                            {
                                fail("canonical namespace alias order");
                            }
                        }
                    }
                };
                const bool narrow_alias_raws = top_view::writer::owned_alias_raws_are_narrow(nodes);
                if (narrow_alias_raws)
                {
                    fill_and_check_alias_raws(result.alias_raws_u32);
                }
                else
                {
                    fill_and_check_alias_raws(result.alias_raws);
                }

                if (result.alias_offsets.size() != canonical_names + 1u ||
                    result.canonical_rank_by_raw.size() != nodes ||
                    result.alias_raw_count() != nodes)
                {
                    fail("canonical namespace certificate columns");
                }
                const auto rank_at = [&](std::uint64_t index)
                { return result.canonical_rank_by_raw[static_cast<std::size_t>(index)]; };
                const auto offset_at = [&](std::uint64_t index)
                { return result.alias_offsets[static_cast<std::size_t>(index)]; };
                if (narrow_alias_raws)
                {
                    result.alias_certificate = canonical_namespace_certificate(
                        nodes, canonical_names, result.aliased_ordinals, rank_at, offset_at,
                        [&](std::uint64_t index)
                        { return result.alias_raws_u32[static_cast<std::size_t>(index)]; });
                }
                else
                {
                    result.alias_certificate = canonical_namespace_certificate(
                        nodes, canonical_names, result.aliased_ordinals, rank_at, offset_at,
                        [&](std::uint64_t index)
                        { return result.alias_raws[static_cast<std::size_t>(index)]; });
                }
                return result;
            }

            AliasLayout build_alias_layout(const gfa_wide::Graph &graph,
                                           const secure_temp::PrivateDirectory *directory,
                                           bool capture_canonical_name_namespace)
            {
                const std::uint64_t nodes = graph.node_count();
                const std::uint64_t named = graph.named_node_count();
                if (named > nodes)
                    fail("named-node count");

                AliasLayout result;
                if (nodes == 0 || (graph.has_numeric_node_names() && named == nodes))
                {
                    result.set_identity(nodes);
                    if (capture_canonical_name_namespace)
                    {
                        result.set_namespace_columns(
                            seal_canonical_namespace_columns(graph, result));
                    }
                    return result;
                }

                if (directory == nullptr)
                    fail("canonical namespace needs scratch");

                const std::uint64_t representative_bytes =
                    checked_mul(nodes, sizeof(std::uint64_t), "alias representative size overflow");
                ScratchFile representative_file(*directory, "name-representatives",
                                                representative_bytes);
                ScratchMapping representative_mapping = representative_file.map(MADV_SEQUENTIAL);
                auto *representatives = static_cast<std::uint64_t *>(representative_mapping.data());

                std::uint64_t canonical_names = 0;
                std::uint64_t aliases = 0;
                std::uint64_t stored_trash_representative =
                    std::numeric_limits<std::uint64_t>::max();
                if (graph.has_numeric_node_names())
                {
                    if (named != 0)
                    {
                        const std::uint64_t base = graph.numeric_name_base();
                        if (named - 1u > std::numeric_limits<std::uint64_t>::max() - base)
                        {
                            fail("numeric GLOBNAME overflow");
                        }
                    }
                    for (std::uint64_t node = 0; node != named; ++node)
                    {
                        representatives[static_cast<std::size_t>(node)] = node;
                    }
                    canonical_names = named;
                }
                else
                {
                    const std::uint64_t capacity = hash_capacity(named);
                    const std::uint64_t table_bytes =
                        checked_mul(capacity, sizeof(NameSlot), "name hash size overflow");
                    ScratchFile table_file(*directory, "name-hash", table_bytes);
                    ScratchMapping table_mapping = table_file.map(MADV_RANDOM);
                    auto *table = static_cast<NameSlot *>(table_mapping.data());
                    const std::uint64_t mask = capacity == 0 ? 0 : capacity - 1u;

                    for (std::uint64_t node = 0; node != named; ++node)
                    {
                        const std::string_view name = graph.node_name(node);
                        const std::uint64_t hash = hash_bytes(name);
                        std::uint64_t slot = hash & mask;
                        for (;;)
                        {
                            NameSlot &current = table[static_cast<std::size_t>(slot)];
                            if (current.representative_plus_one == 0)
                            {
                                current.hash = hash;
                                current.representative_plus_one = node + 1u;
                                representatives[static_cast<std::size_t>(node)] = node;
                                ++canonical_names;
                                if (name == "_trash")
                                {
                                    stored_trash_representative = node;
                                }
                                break;
                            }
                            const std::uint64_t representative =
                                current.representative_plus_one - 1u;
                            if (current.hash == hash && graph.node_name(representative) == name)
                            {
                                representatives[static_cast<std::size_t>(node)] = representative;
                                ++aliases;
                                break;
                            }
                            slot = (slot + 1u) & mask;
                        }
                    }
                }

                if (named < nodes)
                {
                    const bool already_named_trash =
                        capture_canonical_name_namespace &&
                        stored_trash_representative != std::numeric_limits<std::uint64_t>::max();
                    const std::uint64_t representative =
                        already_named_trash ? stored_trash_representative : named;
                    representatives[static_cast<std::size_t>(named)] = representative;
                    if (already_named_trash)
                    {
                        ++aliases;
                    }
                    else
                    {
                        ++canonical_names;
                    }
                    for (std::uint64_t node = named + 1u; node != nodes; ++node)
                    {
                        representatives[static_cast<std::size_t>(node)] = representative;
                        ++aliases;
                    }
                }

                if (aliases == 0)
                {
                    result.set_identity(nodes);
                }
                else if (canonical_names != nodes - aliases)
                {
                    fail("canonical-name accounting");
                }
                else
                {
                    result.set_mapping(std::move(representative_file),
                                       std::move(representative_mapping), canonical_names, aliases);
                }
                if (capture_canonical_name_namespace)
                {
                    result.set_namespace_columns(seal_canonical_namespace_columns(graph, result));
                }
                return result;
            }

            struct ValidatedLogicalLayout
            {
                Counts counts;
                std::vector<std::uint32_t> eligible_bit_by_logical;
            };

            ValidatedLogicalLayout validate_logical_layout_records(
                const gfa_wide::Graph &graph,
                const logical_haplotypes::LogicalHaplotypePartition &logical,
                const std::vector<gfa_wide::HaplotypePath> &paths, std::uint64_t source_steps)
            {
                logical.require_explicit_source();

                ValidatedLogicalLayout validated;
                Counts &counts = validated.counts;
                counts.graph_nodes = graph.node_count();
                counts.physical_records = paths.size();
                counts.source_steps = source_steps;
                counts.logical_groups = logical.groups.size();
                if (logical.record_to_logical.size() != paths.size() ||
                    logical.fragment_record_indices.size() != paths.size())
                {
                    fail("logical record coverage");
                }
                if (counts.physical_records == 0)
                {
                    if (counts.source_steps != 0 || counts.logical_groups != 0)
                    {
                        fail("empty logical layout");
                    }
                    counts.profile_count = 1;
                    return validated;
                }
                if (counts.logical_groups == 0)
                    fail("missing logical groups");

                std::vector<std::uint8_t> seen(paths.size(), 0);
                std::size_t expected_fragment = 0;
                std::size_t previous_first = 0;
                validated.eligible_bit_by_logical.assign(logical.groups.size(), excluded_bit);
                for (std::size_t group_id = 0; group_id != logical.groups.size(); ++group_id)
                {
                    const auto &group = logical.groups[group_id];
                    if (group.fragment_begin != expected_fragment ||
                        group.fragment_begin >= group.fragment_end ||
                        group.fragment_end > logical.fragment_record_indices.size())
                    {
                        fail("logical group fragment range");
                    }
                    const std::size_t first = logical.fragment_record_indices[group.fragment_begin];
                    if (group.first_record != first || (group_id != 0 && first <= previous_first))
                    {
                        fail("logical group ordering");
                    }
                    previous_first = first;
                    std::size_t previous_record = 0;
                    bool eligibility_and = true;
                    for (std::size_t fragment = group.fragment_begin;
                         fragment != group.fragment_end; ++fragment)
                    {
                        const std::size_t record = logical.fragment_record_indices[fragment];
                        if (record >= paths.size() || seen[record] != 0 ||
                            logical.record_to_logical[record] != group_id ||
                            (fragment != group.fragment_begin && record <= previous_record))
                        {
                            fail("logical group record mapping");
                        }
                        previous_record = record;
                        seen[record] = 1;
                        eligibility_and = eligibility_and && paths[record].eligible;
                    }
                    const bool strict_eligible = logical.strict_group_eligible(group_id);
                    if (eligibility_and != strict_eligible)
                    {
                        fail("logical eligibility AND");
                    }
                    if (strict_eligible)
                    {
                        if (counts.eligible_groups == std::numeric_limits<std::uint32_t>::max())
                        {
                            fail("too many eligible logical groups for u32 cardinality");
                        }
                        validated.eligible_bit_by_logical[group_id] =
                            static_cast<std::uint32_t>(counts.eligible_groups++);
                    }
                    expected_fragment = group.fragment_end;
                }
                if (expected_fragment != logical.fragment_record_indices.size() ||
                    std::find(seen.begin(), seen.end(), std::uint8_t{0}) != seen.end())
                {
                    fail("logical group coverage");
                }
                counts.excluded_groups = counts.logical_groups - counts.eligible_groups;

                std::uint64_t expected_step = 0;
                for (const auto &path : paths)
                {
                    if (path.sense > 2u || path.step_begin != expected_step ||
                        path.step_begin >= path.step_end || path.step_end > counts.source_steps)
                    {
                        fail("physical path step partition");
                    }
                    expected_step = path.step_end;
                }
                if (expected_step != counts.source_steps)
                {
                    fail("physical path step coverage");
                }
                return validated;
            }

            ValidatedLogicalLayout
            validate_logical_layout(const gfa_wide::Graph &graph,
                                    const logical_haplotypes::LogicalHaplotypePartition &logical)
            {
                if (graph.haplotype_steps.nodes.size() != graph.haplotype_steps.reverse.size())
                    fail("haplotype step columns");
                return validate_logical_layout_records(graph, logical, graph.haplotype_paths,
                                                       graph.haplotype_steps.size());
            }

            void validate_step(const gfa_wide::Graph &graph, std::uint64_t step)
            {
                const std::size_t index = as_size(step, "step index");
                if (graph.haplotype_steps.nodes[index] >= graph.node_count() ||
                    graph.haplotype_steps.reverse[index] > 1u)
                {
                    fail("haplotype step");
                }
            }

            struct PhysicalEdgeKey
            {
                std::uint64_t first = 0;
                std::uint64_t second = 0;
            };
            static_assert(sizeof(PhysicalEdgeKey) == 16, "unexpected physical edge key");

            bool operator<(const PhysicalEdgeKey &left, const PhysicalEdgeKey &right) noexcept
            {
                return left.first < right.first ||
                       (left.first == right.first && left.second < right.second);
            }

            bool operator==(const PhysicalEdgeKey &left, const PhysicalEdgeKey &right) noexcept
            {
                return left.first == right.first && left.second == right.second;
            }

            std::uint64_t endpoint_key(std::uint64_t node, bool right_side)
            {
                if (node > std::numeric_limits<std::uint64_t>::max() / 2u)
                {
                    fail("topology endpoint overflow");
                }
                return node * 2u + static_cast<std::uint64_t>(right_side);
            }

            PhysicalEdgeKey canonical_edge_key(std::uint64_t left, bool left_right_side,
                                               std::uint64_t right, bool right_right_side)
            {
                PhysicalEdgeKey result{endpoint_key(left, left_right_side),
                                       endpoint_key(right, right_right_side)};
                if (result.second < result.first)
                    std::swap(result.first, result.second);
                return result;
            }

            struct TopologyValidationResult
            {
                std::uint64_t graph_edges = 0;
                std::uint64_t checked_transitions = 0;
            };

            TopologyValidationResult summarize_haplotype_topology(const gfa_wide::Graph &graph)
            {
                TopologyValidationResult result;
                result.graph_edges = graph.edge_count();
                for (const auto &path : graph.haplotype_paths)
                {
                    if (path.step_end < path.step_begin)
                    {
                        fail("haplotype path interval");
                    }
                    const std::uint64_t length = path.step_end - path.step_begin;
                    if (length > 1u)
                    {
                        result.checked_transitions =
                            checked_add(result.checked_transitions, length - 1u,
                                        "topology transition count overflow");
                    }
                }
                return result;
            }

            TopologyValidationResult
            validate_haplotype_topology(const gfa_wide::Graph &graph,
                                        const secure_temp::PrivateDirectory *directory,
                                        const BuildOptions &options)
            {
                if (graph.edges.source.size() != graph.edges.target.size() ||
                    graph.edges.source.size() != graph.edges.orientation.size())
                {
                    fail("topology edge columns");
                }

                TopologyValidationResult result;
                result.graph_edges = graph.edge_count();
                for (const auto &path : graph.haplotype_paths)
                {
                    result.checked_transitions = checked_add(result.checked_transitions,
                                                             path.step_end - path.step_begin - 1u,
                                                             "topology transition count overflow");
                }

                if (result.checked_transitions == 0)
                {
                    for (std::uint64_t edge = 0; edge != result.graph_edges; ++edge)
                    {
                        const std::size_t index = as_size(edge, "topology edge index");
                        if (graph.edges.source[index] >= graph.node_count() ||
                            graph.edges.target[index] >= graph.node_count() ||
                            graph.edges.orientation[index] > 3u)
                        {
                            fail("topology graph edge");
                        }
                    }
                    for (std::uint64_t step = 0; step != graph.haplotype_steps.size(); ++step)
                    {
                        validate_step(graph, step);
                    }
                    return result;
                }
                if (directory == nullptr)
                {
                    fail("topology validation needs a scratch directory");
                }
                if (result.graph_edges == 0)
                {
                    fail("haplotype transition missing from empty topology");
                }

                const std::uint64_t key_bytes = checked_mul(
                    result.graph_edges, sizeof(PhysicalEdgeKey), "topology scratch size overflow");
                admit_scratch(*directory, key_bytes, 1, options.scratch_reserve_bytes,
                              "topology validation");
                ScratchFile key_file(*directory, "topology-edges", key_bytes);
                ScratchMapping key_mapping = key_file.map(MADV_RANDOM);
                auto *keys = static_cast<PhysicalEdgeKey *>(key_mapping.data());
                SequentialWindows fill_windows(key_mapping.data(), key_mapping.size(),
                                               options.window_bytes);
                for (std::uint64_t edge = 0; edge != result.graph_edges; ++edge)
                {
                    const std::size_t index = as_size(edge, "topology edge index");
                    const std::uint64_t source = graph.edges.source[index];
                    const std::uint64_t target = graph.edges.target[index];
                    const std::uint8_t orientation = graph.edges.orientation[index];
                    if (source >= graph.node_count() || target >= graph.node_count() ||
                        orientation > 3u)
                    {
                        fail("topology graph edge");
                    }
                    fill_windows.advance(checked_mul(edge, sizeof(PhysicalEdgeKey),
                                                     "topology edge offset overflow"));
                    keys[index] = canonical_edge_key(source, (orientation & 1u) == 0, target,
                                                     (orientation & 2u) != 0);
                }
                fill_windows.finish();

                std::sort(keys, keys + as_size(result.graph_edges, "topology edge count"));
                const auto *unique_end =
                    std::unique(keys, keys + as_size(result.graph_edges, "topology edge count"));
                const std::size_t unique_count = static_cast<std::size_t>(unique_end - keys);

                for (const auto &path : graph.haplotype_paths)
                {
                    std::uint64_t previous_step = path.step_begin;
                    validate_step(graph, previous_step);
                    for (std::uint64_t step = path.step_begin + 1u; step != path.step_end; ++step)
                    {
                        validate_step(graph, step);
                        const std::size_t previous_index =
                            as_size(previous_step, "topology step index");
                        const std::size_t index = as_size(step, "topology step index");
                        const PhysicalEdgeKey key =
                            canonical_edge_key(graph.haplotype_steps.nodes[previous_index],
                                               graph.haplotype_steps.reverse[previous_index] == 0,
                                               graph.haplotype_steps.nodes[index],
                                               graph.haplotype_steps.reverse[index] != 0);
                        if (!std::binary_search(keys, keys + unique_count, key))
                        {
                            fail("haplotype transition is absent from raw topology");
                        }
                        previous_step = step;
                    }
                }
                return result;
            }

            struct ProfileSlot
            {
                std::uint64_t hash = 0;
                std::uint32_t profile_id = 0;
                std::uint32_t occupied = 0;
            };
            static_assert(sizeof(ProfileSlot) == 16, "unexpected profile hash slot");

            std::uint32_t
            intern_profile(const std::uint64_t *row, std::uint64_t words,
                           std::uint64_t &profile_count, std::uint64_t *&profiles,
                           std::uint32_t *cardinalities, ProfileSlot *table,
                           std::uint64_t table_capacity,
                           const std::function<void(std::uint64_t)> &ensure_capacity = {})
            {
                bool nonzero = false;
                std::uint64_t cardinality = 0;
                for (std::uint64_t word = 0; word != words; ++word)
                {
                    const std::uint64_t value = row[static_cast<std::size_t>(word)];
                    nonzero = nonzero || value != 0;
                    cardinality += popcount64(value);
                }
                if (!nonzero)
                    return 0;
                if (cardinality > std::numeric_limits<std::uint32_t>::max())
                {
                    fail("profile cardinality overflow");
                }

                const std::uint64_t hash = hash_words(row, words);
                const std::uint64_t mask = table_capacity - 1u;
                std::uint64_t slot = hash & mask;
                for (;;)
                {
                    ProfileSlot &current = table[static_cast<std::size_t>(slot)];
                    if (current.occupied == 0)
                    {
                        if (profile_count > std::numeric_limits<std::uint32_t>::max())
                        {
                            fail("too many distinct profiles for u32 IDs");
                        }
                        if (ensure_capacity)
                            ensure_capacity(profile_count + 1u);
                        const std::uint32_t id = static_cast<std::uint32_t>(profile_count);
                        std::uint64_t *destination =
                            profiles +
                            as_size(checked_mul(profile_count, words, "profile offset overflow"),
                                    "profile offset");
                        std::memcpy(destination, row,
                                    as_size(checked_mul(words, sizeof(std::uint64_t),
                                                        "profile copy overflow"),
                                            "profile copy size"));
                        cardinalities[static_cast<std::size_t>(profile_count)] =
                            static_cast<std::uint32_t>(cardinality);
                        current.hash = hash;
                        current.profile_id = id;
                        current.occupied = 1;
                        ++profile_count;
                        return id;
                    }
                    if (current.hash == hash)
                    {
                        const std::uint64_t *candidate =
                            profiles + as_size(checked_mul(current.profile_id, words,
                                                           "profile lookup overflow"),
                                               "profile lookup");
                        if (std::memcmp(candidate, row,
                                        as_size(checked_mul(words, sizeof(std::uint64_t),
                                                            "profile compare overflow"),
                                                "profile compare size")) == 0)
                        {
                            return current.profile_id;
                        }
                    }
                    slot = (slot + 1u) & mask;
                }
            }

            struct ProfileOrderEntry
            {
                std::uint64_t hash = 0;
                std::uint32_t old_id = 0;
                std::uint32_t reserved = 0;
            };
            static_assert(sizeof(ProfileOrderEntry) == 16, "unexpected profile order entry");

            int compare_profile_words(const std::uint64_t *left, const std::uint64_t *right,
                                      std::uint64_t words) noexcept
            {
                for (std::uint64_t word = 0; word != words; ++word)
                {
                    const std::uint64_t a = left[static_cast<std::size_t>(word)];
                    const std::uint64_t b = right[static_cast<std::size_t>(word)];
                    if (a < b)
                        return -1;
                    if (a > b)
                        return 1;
                }
                return 0;
            }

            const std::uint64_t *profile_row(const std::uint64_t *profiles, std::uint64_t id,
                                             std::uint64_t words)
            {
                return profiles + as_size(checked_mul(id, words, "profile row offset overflow"),
                                          "profile row offset");
            }

            template <std::size_t Size>
            void put_u32(std::array<std::uint8_t, Size> &header, std::size_t offset,
                         std::uint32_t value)
            {
                for (unsigned byte = 0; byte != 4; ++byte)
                {
                    header[offset + byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
                }
            }

            template <std::size_t Size>
            void put_u64(std::array<std::uint8_t, Size> &header, std::size_t offset,
                         std::uint64_t value)
            {
                for (unsigned byte = 0; byte != 8; ++byte)
                {
                    header[offset + byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
                }
            }

            void write_zeros(std::ostream &out, std::uint64_t bytes)
            {
                std::array<char, 64> zeros{};
                while (bytes != 0)
                {
                    const std::size_t chunk =
                        static_cast<std::size_t>(std::min<std::uint64_t>(bytes, zeros.size()));
                    out.write(zeros.data(), static_cast<std::streamsize>(chunk));
                    if (!out)
                        fail("write haplotype postings padding");
                    bytes -= chunk;
                }
            }

            class HashingStreamBuffer : public std::streambuf
            {
              public:
                HashingStreamBuffer(std::ostream &destination, bfcore::Sha256 &digest)
                    : destination_(destination), digest_(digest)
                {
                }

              protected:
                std::streamsize xsputn(const char *data, std::streamsize count) override
                {
                    if (count <= 0)
                        return 0;
                    destination_.write(data, count);
                    if (!destination_)
                        return 0;
                    digest_.update(std::string_view(data, static_cast<std::size_t>(count)));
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

                int sync() override
                {
                    destination_.flush();
                    return destination_ ? 0 : -1;
                }

              private:
                std::ostream &destination_;
                bfcore::Sha256 &digest_;
            };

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
                fail("invalid SHA-256 hex");
            }

            Sha256Digest decode_sha256(const std::string &hex)
            {
                if (hex.size() != 64)
                    fail("invalid SHA-256 length");
                Sha256Digest digest{};
                for (std::size_t byte = 0; byte != digest.size(); ++byte)
                {
                    digest[byte] = static_cast<std::uint8_t>((hex_nibble(hex[byte * 2u]) << 4u) |
                                                             hex_nibble(hex[byte * 2u + 1u]));
                }
                return digest;
            }

        }

        GlobalNodeNamesReceipt::GlobalNodeNamesReceipt(
            Sha256Digest digest, std::uint64_t graph_nodes,
            const gfa_wide::Graph *source_identity) noexcept
            : digest_(digest), graph_nodes_(graph_nodes), source_identity_(source_identity)
        {
        }

        struct CanonicalNameNamespaceAuthority::Impl
        {
            const gfa_wide::Graph *source_identity = nullptr;
            CanonicalNamespaceColumns columns;
            Sha256Digest globnam_digest{};
            Sha256Digest projection_digest{};
            bool globnam_bound = false;
            bool projection_bound = false;
            // SHA256 built on first request, for tests only
            Sha256Digest deferred_certificate{};
            bool deferred_certificate_ready = false;
        };

        CanonicalNameNamespaceAuthority::CanonicalNameNamespaceAuthority() = default;
        CanonicalNameNamespaceAuthority::~CanonicalNameNamespaceAuthority() = default;
        CanonicalNameNamespaceAuthority::CanonicalNameNamespaceAuthority(
            CanonicalNameNamespaceAuthority &&) noexcept = default;
        CanonicalNameNamespaceAuthority &CanonicalNameNamespaceAuthority::operator=(
            CanonicalNameNamespaceAuthority &&) noexcept = default;

        CanonicalNameNamespaceAuthority::CanonicalNameNamespaceAuthority(std::unique_ptr<Impl> impl)
            : impl_(std::move(impl))
        {
        }

        bool CanonicalNameNamespaceAuthority::valid() const noexcept
        {
            if (impl_ != nullptr && impl_->columns.dense_deferred)
            {
                return impl_->source_identity != nullptr && impl_->globnam_bound &&
                       !is_zero_digest(impl_->globnam_digest) &&
                       impl_->columns.dense_deferred_consistent();
            }
            return impl_ != nullptr && impl_->source_identity != nullptr && impl_->globnam_bound &&
                   !is_zero_digest(impl_->globnam_digest) &&
                   !is_zero_digest(impl_->columns.alias_certificate) &&
                   impl_->columns.graph_nodes == impl_->columns.canonical_rank_by_raw.size() &&
                   impl_->columns.alias_raw_count() == impl_->columns.graph_nodes &&
                   impl_->columns.alias_offsets.size() == impl_->columns.canonical_names + 1u;
        }

        bool CanonicalNameNamespaceAuthority::has_projection_binding() const noexcept
        {
            return impl_ != nullptr && impl_->projection_bound;
        }

        std::uint64_t CanonicalNameNamespaceAuthority::graph_nodes() const noexcept
        {
            return impl_ == nullptr ? 0u : impl_->columns.graph_nodes;
        }

        std::uint64_t CanonicalNameNamespaceAuthority::canonical_names() const noexcept
        {
            return impl_ == nullptr ? 0u : impl_->columns.canonical_names;
        }

        std::uint64_t CanonicalNameNamespaceAuthority::aliased_ordinals() const noexcept
        {
            return impl_ == nullptr ? 0u : impl_->columns.aliased_ordinals;
        }

        const Sha256Digest &CanonicalNameNamespaceAuthority::globnam_digest() const noexcept
        {
            static const Sha256Digest zero{};
            return impl_ == nullptr ? zero : impl_->globnam_digest;
        }

        const Sha256Digest &CanonicalNameNamespaceAuthority::projection_digest() const noexcept
        {
            static const Sha256Digest zero{};
            return impl_ == nullptr ? zero : impl_->projection_digest;
        }

        const Sha256Digest &
        CanonicalNameNamespaceAuthority::alias_certificate_digest() const noexcept
        {
            static const Sha256Digest zero{};
            if (impl_ == nullptr)
                return zero;
            const CanonicalNamespaceColumns &columns = impl_->columns;
            if (!columns.dense_deferred)
                return columns.alias_certificate;
            if (!impl_->deferred_certificate_ready)
            {
                // Same hash input as the normal path, but streamed with O(1) memory
                try
                {
                    if (!columns.dense_deferred_consistent())
                        return zero;
                    const dense_decimal_names::DenseDecimalNamespace dense(columns.dense_base,
                                                                           columns.graph_nodes);
                    impl_->deferred_certificate = canonical_namespace_certificate(
                        columns.graph_nodes, columns.canonical_names, columns.aliased_ordinals,
                        [&](std::uint64_t raw) { return dense.rank(raw); }, [](std::uint64_t rank)
                        { return rank; }, [&](std::uint64_t rank) { return dense.unrank(rank); });
                    impl_->deferred_certificate_ready = true;
                }
                catch (...)
                {
                    return zero;
                }
            }
            return impl_->deferred_certificate;
        }

        void GlobalNodeNamesReceipt::require_source(const gfa_wide::Graph &graph) const
        {
            if (source_identity_ != &graph || graph_nodes_ != graph.node_count())
            {
                fail("GLOBNAM receipt source mismatch");
            }
        }

        GlobalHaplotypesReceipt::GlobalHaplotypesReceipt(
            Sha256Digest digest, std::uint64_t graph_nodes, std::uint64_t physical_records,
            std::uint64_t source_steps, std::uint32_t version,
            const gfa_wide::Graph *source_identity) noexcept
            : digest_(digest), graph_nodes_(graph_nodes), physical_records_(physical_records),
              source_steps_(source_steps), version_(version),
              eligibility_provenance_(logical_haplotypes::EligibilityProvenance::ExplicitSource),
              source_identity_(source_identity)
        {
        }

        GlobalHaplotypesV3Receipt::GlobalHaplotypesV3Receipt(
            Sha256Digest digest, std::uint64_t graph_nodes, EligibilityCounts counts,
            Sha256Digest grouping_eligibility_digest, std::uint32_t grouping_policy,
            std::uint32_t eligibility_policy, const gfa_wide::Graph *source_identity) noexcept
            : digest_(digest), graph_nodes_(graph_nodes), counts_(counts),
              grouping_eligibility_digest_(grouping_eligibility_digest),
              grouping_policy_(grouping_policy), eligibility_policy_(eligibility_policy),
              source_identity_(source_identity)
        {
        }

        TopologyReceipt::TopologyReceipt(const gfa_wide::Graph *source_identity,
                                         std::uint64_t graph_nodes, std::uint64_t graph_edges,
                                         std::uint64_t physical_records, std::uint64_t source_steps,
                                         std::uint64_t checked_transitions, bool validated) noexcept
            : source_identity_(source_identity), graph_nodes_(graph_nodes),
              graph_edges_(graph_edges), physical_records_(physical_records),
              source_steps_(source_steps), checked_transitions_(checked_transitions),
              validated_(validated)
        {
        }

        TopologyReceipt make_source_bound_topology_receipt(
            const gbz_presence_profiles::ForwardScanTopologyReceipt &receipt,
            const gfa_wide::Graph &graph, const gbwt::GBWT &index,
            const spqr_haplotype_projection::ProjectionCapability &projection)
        {
            receipt.require_sources(graph, index, projection);
            if (!index.bidirectional() || (index.sequences() & 1u) != 0u ||
                receipt.graph_nodes() != graph.node_count() ||
                receipt.graph_edges() != graph.edge_count() ||
                receipt.physical_records() != index.sequences() / 2u ||
                receipt.forward_path_lengths().size() != receipt.physical_records() ||
                receipt.forward_path_lengths_sha256().size() != 64u)
            {
                fail("source-bound topology receipt dimensions");
            }
            std::uint64_t summed_steps = 0;
            for (const std::uint64_t length : receipt.forward_path_lengths())
            {
                if (length == 0u)
                {
                    fail("source-bound topology receipt has an empty path");
                }
                summed_steps =
                    checked_add(summed_steps, length, "source-bound topology step count overflow");
            }
            const std::uint64_t expected_index_size =
                checked_mul(checked_add(summed_steps, receipt.physical_records(),
                                        "source-bound node-plus-endmarker count overflow"),
                            2u, "source-bound bidirectional size overflow");
            if (summed_steps != receipt.forward_steps() ||
                expected_index_size != static_cast<std::uint64_t>(index.size()))
            {
                fail("source-bound topology receipt step count");
            }
            return TopologyReceipt(&graph, receipt.graph_nodes(), receipt.graph_edges(),
                                   receipt.physical_records(), receipt.forward_steps(),
                                   receipt.checked_transitions(), true);
        }

        struct ScientificNameLayout::Impl
        {
            const gfa_wide::Graph *source_identity = nullptr;
            std::uint64_t graph_nodes = 0;
            std::uint64_t named_nodes = 0;
            Sha256Digest globnam_digest{};
            Sha256Digest projection_digest{};
            AliasLayout aliases;
        };

        ScientificNameLayout::ScientificNameLayout(std::unique_ptr<Impl> impl)
            : impl_(std::move(impl))
        {
        }

        ScientificNameLayout::ScientificNameLayout(ScientificNameLayout &&) noexcept = default;
        ScientificNameLayout &
        ScientificNameLayout::operator=(ScientificNameLayout &&) noexcept = default;
        ScientificNameLayout::~ScientificNameLayout() = default;

        std::uint64_t ScientificNameLayout::graph_nodes() const noexcept
        {
            return impl_ == nullptr ? 0 : impl_->graph_nodes;
        }

        std::uint64_t ScientificNameLayout::canonical_names() const noexcept
        {
            return impl_ == nullptr ? 0 : impl_->aliases.canonical_names();
        }

        std::uint64_t ScientificNameLayout::aliased_ordinals() const noexcept
        {
            return impl_ == nullptr ? 0 : impl_->aliases.aliased_ordinals();
        }

        const Sha256Digest &ScientificNameLayout::globnam_digest() const noexcept
        {
            static const Sha256Digest zero{};
            return impl_ == nullptr ? zero : impl_->globnam_digest;
        }

        const Sha256Digest &ScientificNameLayout::projection_digest() const noexcept
        {
            static const Sha256Digest zero{};
            return impl_ == nullptr ? zero : impl_->projection_digest;
        }

        CanonicalNameNamespaceAuthority
        ScientificNameLayout::take_canonical_name_namespace_authority(
            const GlobalNodeNamesReceipt &names,
            const spqr_haplotype_projection::ProjectionView &projection) &&
        {
            if (impl_ == nullptr || impl_->source_identity == nullptr ||
                !impl_->aliases.has_namespace_columns())
            {
                fail("scientific-name namespace was not captured or was already taken");
            }
            names.require_source(*impl_->source_identity);
            projection.require_global_source(*impl_->source_identity);
            if (names.digest() != impl_->globnam_digest ||
                projection.fingerprint() != impl_->projection_digest ||
                projection.receipt().globnam_sha256 != names.digest() ||
                projection.global_ordinal_count() != impl_->graph_nodes ||
                is_zero_digest(names.digest()) || is_zero_digest(projection.fingerprint()))
            {
                fail("scientific-name namespace receipt binding");
            }
            CanonicalNamespaceColumns columns = impl_->aliases.take_namespace_columns();
            if (columns.graph_nodes != impl_->graph_nodes ||
                columns.canonical_names != impl_->aliases.canonical_names() ||
                columns.aliased_ordinals != impl_->aliases.aliased_ordinals())
            {
                fail("scientific-name namespace count binding");
            }
            impl_->aliases.set_identity(0u);
            auto authority = std::make_unique<CanonicalNameNamespaceAuthority::Impl>();
            authority->source_identity = impl_->source_identity;
            authority->columns = std::move(columns);
            authority->globnam_digest = names.digest();
            authority->projection_digest = projection.fingerprint();
            authority->globnam_bound = true;
            authority->projection_bound = true;
            return CanonicalNameNamespaceAuthority(std::move(authority));
        }

        ScientificNameLayout
        make_scientific_name_layout(const gfa_wide::Graph &graph,
                                    const GlobalNodeNamesReceipt &names,
                                    const spqr_haplotype_projection::ProjectionView &projection,
                                    const BuildOptions &options)
        {
            names.require_source(graph);
            projection.require_global_source(graph);
            const auto &projection_receipt = projection.receipt();
            if (projection.global_ordinal_count() != graph.node_count() ||
                projection_receipt.globnam_sha256 != names.digest() ||
                is_zero_digest(names.digest()) || is_zero_digest(projection.fingerprint()))
            {
                fail("scientific-name projection binding");
            }

            auto impl = std::make_unique<ScientificNameLayout::Impl>();
            impl->source_identity = &graph;
            impl->graph_nodes = graph.node_count();
            impl->named_nodes = graph.named_node_count();
            impl->globnam_digest = names.digest();
            impl->projection_digest = projection.fingerprint();

            const std::uint64_t named_nodes = graph.named_node_count();
            const bool identity = graph.node_count() == 0 || (graph.has_numeric_node_names() &&
                                                              named_nodes == graph.node_count());
            if (identity)
            {
                impl->aliases =
                    build_alias_layout(graph, nullptr, options.capture_canonical_name_namespace);
                return ScientificNameLayout(std::move(impl));
            }
            if (options.scratch_directory.empty())
            {
                fail("scientific-name layout needs a scratch directory");
            }
            secure_temp::PrivateDirectory directory(options.scratch_directory,
                                                    "BUBBLEFINDER_HAPPOSTS_SCRATCH_DIR");
            const std::uint64_t representative_bytes = checked_mul(
                graph.node_count(), sizeof(std::uint64_t), "alias representative size overflow");
            const std::uint64_t table_bytes =
                graph.has_numeric_node_names()
                    ? 0
                    : checked_mul(hash_capacity(named_nodes), sizeof(NameSlot),
                                  "name hash size overflow");
            admit_scratch(directory,
                          checked_sum({representative_bytes, table_bytes},
                                      "alias scratch admission overflow"),
                          graph.has_numeric_node_names() ? 1u : 2u, options.scratch_reserve_bytes,
                          "scientific-name grouping");
            impl->aliases =
                build_alias_layout(graph, &directory, options.capture_canonical_name_namespace);
            return ScientificNameLayout(std::move(impl));
        }

        namespace
        {

            struct SealedEligibilityData
            {
                EligibilityCounts counts;
                Sha256Digest digest{};
                std::string fingerprint;
                std::vector<std::uint64_t> group_offsets;
                std::vector<std::uint64_t> forward_sequence_ids;
            };

            template <class EligibleAt, class SequenceAt>
            SealedEligibilityData
            seal_eligibility(const logical_haplotypes::LogicalHaplotypePartition &logical,
                             std::uint64_t physical_records, std::uint64_t source_steps,
                             EligibleAt &&eligible_at, SequenceAt &&sequence_at)
            {
                logical.require_explicit_source();
                if (logical.record_to_logical.size() != physical_records ||
                    logical.fragment_record_indices.size() != physical_records)
                {
                    fail("eligibility authority record coverage");
                }
                if (physical_records != 0 && logical.groups.empty())
                {
                    fail("eligibility authority missing groups");
                }

                SealedEligibilityData result;
                result.counts.physical_records = physical_records;
                result.counts.source_steps = source_steps;
                result.counts.logical_groups = logical.groups.size();
                result.group_offsets.push_back(0);

                std::vector<std::uint8_t> seen(
                    as_size(physical_records, "eligibility record count"), 0);
                std::size_t expected_fragment = 0;
                std::size_t previous_first = 0;
                for (std::size_t group_id = 0; group_id != logical.groups.size(); ++group_id)
                {
                    const auto &group = logical.groups[group_id];
                    if (group.fragment_begin != expected_fragment ||
                        group.fragment_begin >= group.fragment_end ||
                        group.fragment_end > logical.fragment_record_indices.size())
                    {
                        fail("eligibility group fragment range");
                    }
                    const std::size_t first = logical.fragment_record_indices[group.fragment_begin];
                    if (group.first_record != first || (group_id != 0 && first <= previous_first))
                    {
                        fail("eligibility group ordering");
                    }
                    previous_first = first;
                    std::size_t previous_record = 0;
                    bool evidence_and = true;
                    for (std::size_t fragment = group.fragment_begin;
                         fragment != group.fragment_end; ++fragment)
                    {
                        const std::size_t record = logical.fragment_record_indices[fragment];
                        if (record >= physical_records || seen[record] != 0 ||
                            logical.record_to_logical[record] != group_id ||
                            (fragment != group.fragment_begin && record <= previous_record))
                        {
                            fail("eligibility group record mapping");
                        }
                        previous_record = record;
                        seen[record] = 1;
                        evidence_and = evidence_and && eligible_at(record);
                    }
                    const bool eligible = logical.strict_group_eligible(group_id);
                    if (eligible != evidence_and || eligible != group.eligible)
                    {
                        fail("eligibility evidence rule");
                    }
                    if (eligible)
                    {
                        if (result.counts.eligible_groups ==
                            std::numeric_limits<std::uint32_t>::max())
                        {
                            fail("too many eligible groups for u32 profile bits");
                        }
                        for (std::size_t fragment = group.fragment_begin;
                             fragment != group.fragment_end; ++fragment)
                        {
                            const std::size_t record = logical.fragment_record_indices[fragment];
                            result.forward_sequence_ids.push_back(sequence_at(record));
                        }
                        ++result.counts.eligible_groups;
                        result.group_offsets.push_back(result.forward_sequence_ids.size());
                    }
                    expected_fragment = group.fragment_end;
                }
                if (expected_fragment != logical.fragment_record_indices.size() ||
                    std::find(seen.begin(), seen.end(), std::uint8_t{0}) != seen.end())
                {
                    fail("eligibility group coverage");
                }
                result.counts.excluded_groups =
                    result.counts.logical_groups - result.counts.eligible_groups;

                bfcore::Sha256 digest;
                digest.update_framed("bubblefinder.happosts.grouping_eligibility.v1");
                digest.update_u64_be(result.counts.physical_records);
                digest.update_u64_be(result.counts.source_steps);
                digest.update_u64_be(result.counts.logical_groups);
                digest.update_u64_be(result.counts.eligible_groups);
                digest.update_u64_be(result.counts.excluded_groups);
                for (const std::size_t group : logical.record_to_logical)
                {
                    digest.update_u64_be(group);
                }
                for (const auto &group : logical.groups)
                {
                    digest.update_u64_be(group.first_record);
                    const char flags[2] = {static_cast<char>(group.keyed),
                                           static_cast<char>(group.eligible)};
                    digest.update(std::string_view(flags, sizeof(flags)));
                }
                for (const std::size_t record : logical.fragment_record_indices)
                {
                    digest.update_u64_be(record);
                }
                result.fingerprint = digest.finish_hex();
                result.digest = decode_sha256(result.fingerprint);
                return result;
            }

        }

        struct ExplicitEligibilityAuthority::Impl
        {
            EvidenceKind evidence_kind = EvidenceKind::unknown;
            EligibilityCounts counts;
            Sha256Digest grouping_eligibility_digest{};
            std::string grouping_fingerprint;
            const gfa_wide::Graph *source_identity = nullptr;
            const gbwt::GBWT *gbwt_source_identity = nullptr;
            Sha256Digest evidence_digest{};
            Sha256Digest projection_digest{};
            std::uint32_t grouping_policy = grouping_sample_haplotype_first_v1;
            std::uint32_t eligibility_policy = eligibility_fragment_and_v1;
            std::vector<std::uint64_t> group_offsets;
            std::vector<std::uint64_t> forward_sequence_ids;
        };

        ExplicitEligibilityAuthority::ExplicitEligibilityAuthority(std::unique_ptr<Impl> impl)
            : impl_(std::move(impl))
        {
        }

        ExplicitEligibilityAuthority::ExplicitEligibilityAuthority(
            ExplicitEligibilityAuthority &&) noexcept = default;
        ExplicitEligibilityAuthority &
        ExplicitEligibilityAuthority::operator=(ExplicitEligibilityAuthority &&) noexcept = default;
        ExplicitEligibilityAuthority::~ExplicitEligibilityAuthority() = default;

        EvidenceKind ExplicitEligibilityAuthority::evidence_kind() const noexcept
        {
            return impl_ == nullptr ? EvidenceKind::unknown : impl_->evidence_kind;
        }

        const EligibilityCounts &ExplicitEligibilityAuthority::counts() const noexcept
        {
            static const EligibilityCounts empty{};
            return impl_ == nullptr ? empty : impl_->counts;
        }

        const Sha256Digest &
        ExplicitEligibilityAuthority::grouping_eligibility_digest() const noexcept
        {
            static const Sha256Digest zero{};
            return impl_ == nullptr ? zero : impl_->grouping_eligibility_digest;
        }

        const std::string &ExplicitEligibilityAuthority::grouping_fingerprint() const noexcept
        {
            static const std::string empty;
            return impl_ == nullptr ? empty : impl_->grouping_fingerprint;
        }

        gbz_presence_profiles::LogicalGroupingView
        ExplicitEligibilityAuthority::logical_grouping_view() const
        {
            if (impl_ == nullptr || impl_->evidence_kind == EvidenceKind::unknown)
            {
                fail("missing explicit eligibility authority");
            }
            return {&impl_->group_offsets, &impl_->forward_sequence_ids,
                    impl_->grouping_fingerprint};
        }

        ExplicitEligibilityAuthority make_inline_v2_eligibility_authority(
            const ScientificNameLayout &names, const gfa_wide::Graph &graph,
            const logical_haplotypes::LogicalHaplotypePartition &logical,
            const GlobalHaplotypesReceipt &globhaps)
        {
            if (names.impl_ == nullptr || names.impl_->source_identity != &graph ||
                globhaps.source_identity_ != &graph ||
                globhaps.graph_nodes_ != graph.node_count() ||
                globhaps.physical_records_ != graph.haplotype_paths.size() ||
                globhaps.source_steps_ != graph.haplotype_steps.size() ||
                globhaps.eligibility_provenance_ !=
                    logical_haplotypes::EligibilityProvenance::ExplicitSource ||
                is_zero_digest(globhaps.digest_))
            {
                fail("InlineV2 eligibility receipt binding");
            }
            SealedEligibilityData sealed = seal_eligibility(
                logical, globhaps.physical_records_, globhaps.source_steps_,
                [&](std::size_t record) { return graph.haplotype_paths[record].eligible; },
                [](std::size_t record) { return static_cast<std::uint64_t>(record); });
            auto impl = std::make_unique<ExplicitEligibilityAuthority::Impl>();
            impl->evidence_kind = EvidenceKind::inline_v2;
            impl->counts = sealed.counts;
            impl->grouping_eligibility_digest = sealed.digest;
            impl->grouping_fingerprint = std::move(sealed.fingerprint);
            impl->source_identity = &graph;
            impl->evidence_digest = globhaps.digest_;
            impl->grouping_policy = grouping_sample_haplotype_first_v1;
            impl->eligibility_policy = eligibility_fragment_and_v1;
            impl->group_offsets = std::move(sealed.group_offsets);
            impl->forward_sequence_ids = std::move(sealed.forward_sequence_ids);
            return ExplicitEligibilityAuthority(std::move(impl));
        }

        ExplicitEligibilityAuthority make_embedded_gbwt_v3_eligibility_authority(
            const ScientificNameLayout &names, const gbwt::GBWT &source,
            const gbwt_logical_haplotypes::Capability &logical,
            const spqr_haplotype_projection::ProjectionCapability &projection)
        {
            if (names.impl_ == nullptr || names.impl_->source_identity == nullptr)
            {
                fail("missing scientific-name authority for EmbeddedGbwtV3");
            }
            logical.require_source(source);
            projection.require_global_source(*names.impl_->source_identity);
            projection.require_gbwt_source(source);
            projection.view().require_source(spqr_haplotype_projection::ProjectionSource::Gbwt);

            const auto &mapping = logical.receipt();
            const auto &projection_receipt = projection.receipt();
            const bool derived_rule =
                mapping.rule_id ==
                gbwt_logical_haplotypes::RuleId::ExplicitDerivedFromGbwtMetadataV1;
            const bool singleton_rule =
                mapping.rule_id == gbwt_logical_haplotypes::RuleId::ExplicitPhysicalSingletonsV1;
            if (mapping.format_version != gbwt_logical_haplotypes::mapping_format_version ||
                (!derived_rule && !singleton_rule) || is_zero_digest(mapping.mapping_sha256) ||
                mapping.eligible_groups != mapping.logical_groups || mapping.excluded_groups != 0 ||
                mapping.logical_groups > std::numeric_limits<std::uint32_t>::max() ||
                logical.record_to_logical().size() != mapping.physical_records)
            {
                fail("EmbeddedGbwtV3 grouping capability receipt");
            }
            if (names.impl_->source_identity->haplotype_paths.size() != mapping.physical_records ||
                projection_receipt.global_ordinal_count != names.impl_->graph_nodes ||
                projection_receipt.globnam_sha256 != names.impl_->globnam_digest ||
                projection_receipt.mapping_sha256 != names.impl_->projection_digest)
            {
                fail("EmbeddedGbwtV3 producer/name binding");
            }
            if (mapping.physical_records > std::numeric_limits<std::uint64_t>::max() / 2u)
            {
                fail("EmbeddedGbwtV3 sequence ID overflow");
            }

            SealedEligibilityData sealed;
            sealed.counts.physical_records = mapping.physical_records;
            // source_steps is filled in later, when the paths are scanned. This code does not read GBWT paths
            sealed.counts.source_steps = 0;
            sealed.counts.logical_groups = mapping.logical_groups;
            sealed.counts.eligible_groups = mapping.eligible_groups;
            sealed.counts.excluded_groups = mapping.excluded_groups;
            const std::size_t records =
                as_size(mapping.physical_records, "EmbeddedGbwtV3 record count");
            const std::size_t groups =
                as_size(mapping.logical_groups, "EmbeddedGbwtV3 logical group count");
            const auto &record_to_logical = logical.record_to_logical();
            sealed.group_offsets.assign(groups + 1u, 0u);
            std::vector<std::uint8_t> initialized(groups, 0u);
            std::size_t next_first_occurrence_group = 0;
            for (std::size_t record = 0; record != records; ++record)
            {
                const std::uint64_t logical_id_u64 = record_to_logical[record];
                if (logical_id_u64 >= mapping.logical_groups)
                {
                    fail("EmbeddedGbwtV3 logical record ID");
                }
                const std::size_t logical_id =
                    as_size(logical_id_u64, "EmbeddedGbwtV3 logical record ID");
                if (initialized[logical_id] == 0u)
                {
                    if (logical_id != next_first_occurrence_group)
                    {
                        fail("EmbeddedGbwtV3 first-occurrence group order");
                    }
                    initialized[logical_id] = 1u;
                    ++next_first_occurrence_group;
                }
                ++sealed.group_offsets[logical_id + 1u];
            }
            if (next_first_occurrence_group != groups ||
                std::find(initialized.begin(), initialized.end(), std::uint8_t{0}) !=
                    initialized.end())
            {
                fail("EmbeddedGbwtV3 logical group coverage");
            }
            for (std::size_t group = 0; group != groups; ++group)
            {
                sealed.group_offsets[group + 1u] =
                    checked_add(sealed.group_offsets[group], sealed.group_offsets[group + 1u],
                                "EmbeddedGbwtV3 group offset overflow");
            }
            sealed.forward_sequence_ids.resize(records);
            std::vector<std::uint64_t> next = sealed.group_offsets;
            for (std::size_t record = 0; record != records; ++record)
            {
                const std::size_t group =
                    as_size(record_to_logical[record], "EmbeddedGbwtV3 logical record ID");
                sealed.forward_sequence_ids[as_size(next[group]++,
                                                    "EmbeddedGbwtV3 group member offset")] =
                    static_cast<std::uint64_t>(record) * 2u;
            }

            bfcore::Sha256 digest;
            digest.update_framed("bubblefinder.happosts.gbwt_grouping_eligibility.v1");
            digest.update_u64_be(mapping.format_version);
            digest.update_u64_be(static_cast<std::uint32_t>(mapping.rule_id));
            digest.update_u64_be(mapping.physical_records);
            digest.update_u64_be(mapping.logical_groups);
            digest.update_u64_be(mapping.eligible_groups);
            digest.update_u64_be(mapping.excluded_groups);
            digest.update(
                std::string_view(reinterpret_cast<const char *>(mapping.mapping_sha256.data()),
                                 mapping.mapping_sha256.size()));
            for (const std::uint64_t logical_id : record_to_logical)
            {
                digest.update_u64_be(logical_id);
            }
            sealed.fingerprint = digest.finish_hex();
            sealed.digest = decode_sha256(sealed.fingerprint);

            auto impl = std::make_unique<ExplicitEligibilityAuthority::Impl>();
            impl->evidence_kind = EvidenceKind::embedded_gbwt_v3;
            impl->counts = sealed.counts;
            impl->grouping_eligibility_digest = sealed.digest;
            impl->grouping_fingerprint = std::move(sealed.fingerprint);
            impl->source_identity = names.impl_->source_identity;
            impl->gbwt_source_identity = &source;
            impl->evidence_digest = mapping.mapping_sha256;
            impl->projection_digest = projection_receipt.mapping_sha256;
            impl->grouping_policy = derived_rule ? grouping_gbwt_sample_phase_first_v1
                                                 : grouping_gbwt_physical_singletons_v1;
            impl->eligibility_policy = eligibility_gbwt_all_explicit_v1;
            impl->group_offsets = std::move(sealed.group_offsets);
            impl->forward_sequence_ids = std::move(sealed.forward_sequence_ids);
            return ExplicitEligibilityAuthority(std::move(impl));
        }

        LogicalProfilePlaneSource::LogicalProfilePlaneSource(
            const gbz_presence_profiles::PresenceBitPlane &plane, std::size_t transpose_workers)
            : plane_(&plane), transpose_workers_(transpose_workers)
        {
            if (transpose_workers_ == 0)
                fail("zero plane transpose workers");
        }

        const gbz_presence_profiles::BuildStatistics &
        LogicalProfilePlaneSource::statistics() const noexcept
        {
            return plane_->statistics();
        }

        struct Prepared::Impl
        {
            Encoding encoding = Encoding::empty_implicit_zero;
            Counts counts;
            EvidenceKind evidence_kind = EvidenceKind::inline_v2;
            Sha256Digest grouping_eligibility_digest{};
            std::uint32_t grouping_policy = grouping_sample_haplotype_first_v1;
            std::uint32_t eligibility_policy = eligibility_fragment_and_v1;
            const gfa_wide::Graph *source_identity = nullptr;
            std::unique_ptr<TopologyReceipt> topology;
            std::unique_ptr<CanonicalNamespaceColumns> canonical_namespace;
            ScratchFile node_ids;
            ScratchFile cardinalities;
            ScratchFile profiles;
            std::uint32_t profile_order_policy = profile_order_hash_bitmap_lex_v1;
            // Names of the bits in each node's haplotype set (as in endpoint_haplotypes.tsv), if known
            std::shared_ptr<const std::vector<std::string>> haplotype_names;
        };

        struct PreparedProfileView::Impl
        {
            Encoding encoding = Encoding::empty_implicit_zero;
            Counts counts;
            ScratchMapping node_ids;
            ScratchMapping profiles;
            std::shared_ptr<const std::vector<std::string>> haplotype_names;
        };

        // Haplotype names for endpoint_haplotypes.tsv, in bit order, only for haplotype groups that count.
        // GFA uses "sample#haplotype" or the path name. GBZ uses "sample#phase" or the path name
        std::vector<std::string> globhaps_carrier_names(const std::uint8_t *data,
                                                        std::uint64_t size, std::uint32_t policy)
        {
            namespace spi = spqr_partition_index;
            struct
            {
                const std::uint8_t *data;
                std::uint64_t size;
            } payload{data, size};
            if (policy == grouping_gbwt_sample_phase_first_v1 ||
                policy == grouping_gbwt_physical_singletons_v1)
            {
                std::istringstream in(std::string(reinterpret_cast<const char *>(payload.data),
                                                  static_cast<std::size_t>(payload.size)));
                const auto metadata =
                    spi::haplotypes_v3::read_global_haplotypes_v3(in, payload.size);
                std::map<std::pair<std::string, std::uint64_t>, std::size_t> keyed;
                std::vector<std::string> group_names;
                std::vector<char> eligible;
                for (const auto &record : metadata.records())
                {
                    std::size_t group = group_names.size();
                    if (policy == grouping_gbwt_sample_phase_first_v1)
                    {
                        const auto found =
                            keyed.emplace(std::pair{record.sample, record.haplotype}, group).first;
                        group = found->second;
                        if (group == group_names.size())
                            group_names.push_back(
                                record.sample + "#" +
                                (record.haplotype == std::numeric_limits<std::uint64_t>::max()
                                     ? std::string("*")
                                     : std::to_string(record.haplotype)));
                    }
                    else
                    {
                        group_names.push_back(record.name);
                    }
                    if (group == eligible.size())
                        eligible.push_back(1);
                    eligible[group] = static_cast<char>(eligible[group] && record.eligible);
                }
                std::vector<std::string> names;
                for (std::size_t group = 0; group != group_names.size(); ++group)
                    if (eligible[group])
                        names.push_back(std::move(group_names[group]));
                return names;
            }
            if (policy != grouping_sample_haplotype_first_v1)
                return {};
            const std::uint8_t *at = payload.data;
            std::uint64_t left = payload.size;
            bool ok = true;
            const auto take = [&](std::uint64_t bytes) -> const std::uint8_t *
            {
                if (!ok || bytes > left)
                {
                    ok = false;
                    return nullptr;
                }
                const auto *value = at;
                at += bytes;
                left -= bytes;
                return value;
            };
            const auto number = [&](unsigned bytes)
            {
                std::uint64_t value = 0u;
                if (const auto *p = take(bytes))
                    for (unsigned i = 0; i != bytes; ++i)
                        value |= std::uint64_t{p[i]} << (8u * i);
                return value;
            };
            const auto text = [&]()
            {
                const std::uint64_t size = number(8u);
                const auto *p = take(size);
                return p ? std::string(reinterpret_cast<const char *>(p),
                                       static_cast<std::size_t>(size))
                         : std::string();
            };
            static constexpr char magic[8] = {'B', 'F', 'H', 'A', 'P', 'S', '\0', '\0'};
            const auto *file_magic = take(8u);
            if (!file_magic || std::memcmp(file_magic, magic, 8u) != 0)
                return {};
            const auto version = static_cast<std::uint32_t>(number(4u));
            if (version != 1u && version != spi::global_haplotypes_v2_version &&
                version != spi::global_haplotypes_packed_v4_version)
                return {};
            (void)take(4u);   // Skip the id width and flags fields
            (void)number(8u); // graph nodes
            const std::uint64_t paths = number(8u);
            (void)number(8u); // steps
            if (!ok || paths > left / 64u)
                return {};
            spi::GlobalHaplotypes records;
            records.source_version = version;
            records.paths.resize(static_cast<std::size_t>(paths));
            for (auto &path : records.paths)
            {
                path.name = text();
                path.sample = text();
                (void)text(); // locus
                path.haplotype = number(8u);
                (void)number(8u); // phase block
                (void)take(1u);   // skip the sense byte
                const auto flags = number(1u);
                path.eligible = version == 1u || (flags & 1u) == 0u;
                (void)take(22u); // reserved, step range
                if (!ok)
                    return {};
            }
            const auto logical = spi::logical_haplotypes::group_logical_haplotypes(records);
            return spi::logical_haplotypes::eligible_logical_group_names(records.paths, logical);
        }

        const std::vector<std::string> *PreparedProfileView::haplotype_names() const noexcept
        {
            return impl_ != nullptr ? impl_->haplotype_names.get() : nullptr;
        }

        PreparedProfileView::PreparedProfileView() = default;
        PreparedProfileView::~PreparedProfileView() = default;
        PreparedProfileView::PreparedProfileView(std::unique_ptr<Impl> impl)
            : impl_(std::move(impl))
        {
        }
        PreparedProfileView::PreparedProfileView(PreparedProfileView &&) noexcept = default;
        PreparedProfileView &
        PreparedProfileView::operator=(PreparedProfileView &&) noexcept = default;

        bool PreparedProfileView::valid() const noexcept
        {
            return impl_ != nullptr;
        }

        Encoding PreparedProfileView::encoding() const noexcept
        {
            return impl_ == nullptr ? Encoding::empty_implicit_zero : impl_->encoding;
        }

        const Counts &PreparedProfileView::counts() const noexcept
        {
            static const Counts empty{};
            return impl_ == nullptr ? empty : impl_->counts;
        }

        std::uint64_t PreparedProfileWords::at(std::uint64_t index) const
        {
            if (data == nullptr || index >= size)
            {
                throw std::out_of_range("prepared haplotype postings profile word");
            }
            return data[as_size(index, "prepared profile word index")];
        }

        std::uint32_t PreparedProfileView::profile_id(std::uint64_t graph_node) const
        {
            if (impl_ == nullptr || graph_node >= impl_->counts.graph_nodes)
            {
                throw std::out_of_range("prepared haplotype postings graph node");
            }
            if (impl_->encoding == Encoding::empty_implicit_zero)
                return 0u;
            if (impl_->encoding != Encoding::profile_dict64 || impl_->node_ids.data() == nullptr)
            {
                fail("invalid prepared profile view encoding");
            }
            const auto *ids = static_cast<const std::uint32_t *>(impl_->node_ids.data());
            const std::uint32_t id = ids[as_size(graph_node, "prepared profile node index")];
            if (id >= impl_->counts.profile_count)
            {
                fail("prepared profile ID is out of range");
            }
            return id;
        }

        PreparedProfileWords PreparedProfileView::profile_words(std::uint32_t profile_id) const
        {
            if (impl_ == nullptr || profile_id >= impl_->counts.profile_count)
            {
                throw std::out_of_range("prepared haplotype postings profile ID");
            }
            if (impl_->encoding == Encoding::empty_implicit_zero)
                return {};
            if (impl_->encoding != Encoding::profile_dict64 || impl_->profiles.data() == nullptr)
            {
                fail("invalid prepared profile view encoding");
            }
            const std::uint64_t word_offset =
                checked_mul(profile_id, impl_->counts.words_per_profile,
                            "prepared profile word offset overflow");
            const auto *words = static_cast<const std::uint64_t *>(impl_->profiles.data());
            return {words + as_size(word_offset, "prepared profile word offset"),
                    impl_->counts.words_per_profile};
        }

        Prepared::Prepared() = default;
        Prepared::~Prepared() = default;
        Prepared::Prepared(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
        Prepared::Prepared(Prepared &&) noexcept = default;
        Prepared &Prepared::operator=(Prepared &&) noexcept = default;

        Encoding Prepared::encoding() const noexcept
        {
            return impl_ == nullptr ? Encoding::empty_implicit_zero : impl_->encoding;
        }

        const Counts &Prepared::counts() const noexcept
        {
            static const Counts empty{};
            return impl_ == nullptr ? empty : impl_->counts;
        }

        bool Prepared::topology_validated() const noexcept
        {
            return impl_ != nullptr && impl_->topology != nullptr && impl_->topology->validated_;
        }

        const TopologyReceipt &Prepared::topology_receipt() const
        {
            if (!topology_validated())
            {
                throw std::logic_error("haplotype postings topology receipt is unavailable");
            }
            return *impl_->topology;
        }

        PreparedProfileView Prepared::profile_view() const
        {
            if (impl_ == nullptr)
                fail("profile view from moved-from prepared section");

            auto view = std::make_unique<PreparedProfileView::Impl>();
            view->encoding = impl_->encoding;
            view->counts = impl_->counts;
            view->haplotype_names = impl_->haplotype_names;
            if (view->encoding == Encoding::empty_implicit_zero)
            {
                if (view->counts.words_per_profile != 0u || view->counts.profile_count != 1u ||
                    impl_->node_ids.valid() || impl_->profiles.valid())
                {
                    fail("invalid empty prepared profile table");
                }
                return PreparedProfileView(std::move(view));
            }
            if (view->encoding != Encoding::profile_dict64 ||
                view->counts.words_per_profile == 0u || view->counts.profile_count == 0u ||
                !impl_->node_ids.valid() || !impl_->profiles.valid())
            {
                fail("invalid prepared profile table");
            }

            const std::uint64_t expected_node_ids =
                checked_mul(view->counts.graph_nodes, sizeof(std::uint32_t),
                            "prepared profile ID byte size overflow");
            const std::uint64_t expected_profile_words =
                checked_mul(view->counts.profile_count, view->counts.words_per_profile,
                            "prepared profile word count overflow");
            const std::uint64_t expected_profiles =
                checked_mul(expected_profile_words, sizeof(std::uint64_t),
                            "prepared profile byte size overflow");
            if (impl_->node_ids.size() != expected_node_ids ||
                impl_->profiles.size() != expected_profiles)
            {
                fail("prepared profile scratch size mismatch");
            }

            view->node_ids = impl_->node_ids.map(MADV_RANDOM);
            view->profiles = impl_->profiles.map(MADV_RANDOM);
            if ((expected_node_ids != 0u && view->node_ids.data() == nullptr) ||
                (expected_profiles != 0u && view->profiles.data() == nullptr))
            {
                fail("prepared profile mapping failed");
            }
            return PreparedProfileView(std::move(view));
        }

        CanonicalNameNamespaceAuthority
        Prepared::take_canonical_name_namespace_authority(const GlobalNodeNamesReceipt &names) &&
        {
            if (impl_ == nullptr || impl_->source_identity == nullptr ||
                impl_->canonical_namespace == nullptr)
            {
                fail("moved-from or repeated prepared namespace take");
            }
            names.require_source(*impl_->source_identity);
            if (names.graph_nodes() != impl_->counts.graph_nodes || is_zero_digest(names.digest()))
            {
                fail("prepared namespace receipt binding");
            }
            CanonicalNamespaceColumns columns = std::move(*impl_->canonical_namespace);
            impl_->canonical_namespace.reset();
            const bool empty_profiles = impl_->encoding == Encoding::empty_implicit_zero;
            if (columns.graph_nodes != impl_->counts.graph_nodes ||
                (empty_profiles &&
                 (impl_->counts.canonical_names != 0u || impl_->counts.aliased_ordinals != 0u)) ||
                (!empty_profiles && (columns.canonical_names != impl_->counts.canonical_names ||
                                     columns.aliased_ordinals != impl_->counts.aliased_ordinals)))
            {
                fail("prepared namespace count binding");
            }
            auto authority = std::make_unique<CanonicalNameNamespaceAuthority::Impl>();
            authority->source_identity = impl_->source_identity;
            authority->columns = std::move(columns);
            authority->globnam_digest = names.digest();
            authority->globnam_bound = true;
            return CanonicalNameNamespaceAuthority(std::move(authority));
        }

        struct private_detail::StreamingDensePresence::Impl
        {
            BuildOptions options;
            std::vector<gfa_wide::HaplotypePath> paths;
            logical_haplotypes::LogicalHaplotypePartition logical;
            ValidatedLogicalLayout validated;
            std::vector<std::uint32_t> bit_by_record;
            std::unique_ptr<secure_temp::PrivateDirectory> directory;
            ScratchFile matrix_file;
            ScratchMapping matrix_mapping;
            std::unique_ptr<PeriodicMappingCheckpoints> checkpoints;
            std::uint64_t *matrix = nullptr;
            std::uint64_t graph_edges = 0;
            std::uint64_t numeric_base = 0;
            gfa_wide::NodeNameMode source_name_mode = gfa_wide::NodeNameMode::stored;
            const std::uint64_t *source_name_offsets = nullptr;
            const char *source_name_bytes = nullptr;
            std::size_t source_name_offset_count = 0;
            std::size_t source_name_byte_count = 0;
            std::unique_ptr<AliasLayout> stored_aliases;
            const std::uint64_t *source_node_lengths = nullptr;
            const std::uint8_t *source_node_length_known = nullptr;
            std::uint64_t words_per_profile = 0;
            std::uint64_t source_steps_seen = 0;
            // Visits packed as (node << shift) | haplotype bit, in step order.
            // Null when the full node by haplotype bit matrix is used instead
            std::unique_ptr<PackedPresenceEventStore> events;
            unsigned packed_bit_shift = 0;
            bool consumed_packed = false;
            bool begun = false;
            bool complete = false;
            bool consumed = false;
        };

        private_detail::StreamingDensePresence::StreamingDensePresence(const BuildOptions &options)
            : impl_(std::make_unique<Impl>())
        {
            impl_->options = options;
        }
        private_detail::StreamingDensePresence::~StreamingDensePresence() = default;

        bool private_detail::StreamingDensePresence::begin(
            const gfa_wide::Graph &graph, const std::vector<gfa_wide::HaplotypePath> &paths,
            std::uint64_t source_steps)
        {
            if (impl_->begun)
                fail("streamed dense receiver reused");
            const auto &options = impl_->options;
            // P and W lines are treated alike, and only sample, haplotype and step ranges are read
            if (options.validate_haplotype_topology ||
                graph.named_node_count() != graph.node_count() ||
                options.presence_strategy == PresenceBuildStrategy::PackedEvents)
                return false;
            if (!graph.haplotype_paths.empty() || !graph.haplotype_steps.empty() ||
                !graph.haplotype_steps.reverse.empty())
                fail("stream parser topology contains physical paths");
            GlobalHaplotypes fields;
            fields.source_version = global_haplotypes_v2_version;
            fields.graph_nodes = graph.node_count();
            fields.paths.reserve(paths.size());
            for (const auto &path : paths)
            {
                auto &p = fields.paths.emplace_back();
                p.sample = path.sample;
                p.haplotype = path.haplotype;
                p.eligible = path.eligible;
            }
            auto logical = logical_haplotypes::group_logical_haplotypes(fields);
            auto validated = validate_logical_layout_records(graph, logical, paths, source_steps);
            if (validated.counts.eligible_groups == 0)
                return false;
            const auto words = validated.counts.eligible_groups / 64u +
                               (validated.counts.eligible_groups % 64u != 0u);
            const auto row_bytes =
                checked_mul(words, sizeof(std::uint64_t), "profile row size overflow");
            const auto matrix_bytes =
                checked_mul(graph.node_count(), row_bytes, "profile matrix size overflow");
            std::uint64_t eligible_steps = 0;
            for (std::size_t record = 0; record < paths.size(); ++record)
            {
                if (validated.eligible_bit_by_logical[logical.record_to_logical[record]] !=
                    excluded_bit)
                    eligible_steps = checked_add(eligible_steps,
                                                 paths[record].step_end - paths[record].step_begin,
                                                 "packed presence count overflow");
            }
            const bool packed = graph.node_count() <= std::numeric_limits<std::uint32_t>::max() &&
                                options.presence_strategy == PresenceBuildStrategy::Automatic &&
                                private_detail::prefer_packed_presence(
                                    graph.node_count(), eligible_steps, matrix_bytes);
            if (packed && options.profile_growth_bytes == 0)
                fail("zero packed profile growth interval");
            if (!little_endian())
                fail("little-endian host required");
            if (options.sync_interval_steps == 0)
                fail("zero scratch sync interval");
            if (options.scratch_directory.empty())
                fail("PROFILE_DICT64/topology needs a scratch directory");
            auto directory = std::make_unique<secure_temp::PrivateDirectory>(
                options.scratch_directory, "BUBBLEFINDER_HAPPOSTS_SCRATCH_DIR");
            std::unique_ptr<AliasLayout> stored_aliases;
            if (graph.has_stored_node_names())
            {
                // Group the node names once, before any path step arrives.
                // Streaming only works when every name is its own group
                const auto representative_bytes =
                    checked_mul(graph.node_count(), sizeof(std::uint64_t),
                                "alias representative size overflow");
                const auto table_bytes = checked_mul(hash_capacity(graph.named_node_count()),
                                                     sizeof(NameSlot), "name hash size overflow");
                admit_scratch(*directory,
                              checked_sum({representative_bytes, table_bytes},
                                          "alias scratch admission overflow"),
                              2u, options.scratch_reserve_bytes, "canonical-name grouping");
                auto aliases = build_alias_layout(graph, directory.get(), false);
                if (!aliases.identity())
                    return false;
                if (options.capture_canonical_name_namespace)
                    aliases.set_namespace_columns(seal_canonical_namespace_columns(graph, aliases));
                stored_aliases = std::make_unique<AliasLayout>(std::move(aliases));
            }
            const auto maximum_profiles =
                checked_add(graph.node_count(), 1u, "maximum profile count overflow");
            std::unique_ptr<PackedPresenceEventStore> events;
            unsigned packed_bit_shift = 0;
            if (packed)
            {
                // Same memory limit checks as the packed case in prepare_impl, in the same order
                for (std::uint64_t value = validated.counts.eligible_groups - 1u; value != 0;
                     value >>= 1u)
                    ++packed_bit_shift;
                const bool external_packed = eligible_steps > packed_event_ram_limit() / 16u;
                const std::uint64_t external_event_bytes =
                    external_packed
                        ? checked_mul(eligible_steps, 16u, "packed external scratch size overflow")
                        : 0u;
                const auto node_id_bytes =
                    checked_mul(graph.node_count(), sizeof(std::uint32_t), "node ID size overflow");
                const auto cardinality_bytes = checked_mul(maximum_profiles, sizeof(std::uint32_t),
                                                           "cardinality scratch size overflow");
                const auto profile_bytes = checked_mul(
                    checked_mul(maximum_profiles, words, "profile scratch size overflow"),
                    sizeof(std::uint64_t), "profile scratch size overflow");
                const auto table_bytes =
                    checked_mul(hash_capacity(graph.node_count()), sizeof(ProfileSlot),
                                "profile hash size overflow");
                if (external_packed && private_detail::ram_disk_budget_bytes())
                {
                    private_detail::require_budgeted_external_event_storage(directory->fd());
                    const auto first_profile_allocation =
                        std::min(profile_bytes, std::max(row_bytes, options.profile_growth_bytes));
                    private_detail::preflight_ram_disk_budget(
                        directory->fd(),
                        checked_sum({node_id_bytes, cardinality_bytes, table_bytes,
                                     external_event_bytes, first_profile_allocation,
                                     PackedPresenceEventStore::external_auxiliary_ram_bytes()},
                                    "RAM disk packed phase overflow"),
                        options.scratch_reserve_bytes);
                }
                admit_scratch(*directory,
                              checked_sum({node_id_bytes, cardinality_bytes, table_bytes,
                                           external_event_bytes},
                                          "packed interning admission overflow"),
                              external_packed ? 6u : 4u, options.scratch_reserve_bytes,
                              "packed profile interning");
                events = std::make_unique<PackedPresenceEventStore>(
                    *directory, as_size(eligible_steps, "packed presence count"), external_packed,
                    packed_bit_shift);
            }
            else
            {
                // Check the full memory needed before the first matrix, not just the matrix size
                admit_scratch(
                    *directory,
                    checked_sum(
                        {matrix_bytes,
                         checked_mul(graph.node_count(), sizeof(std::uint32_t),
                                     "node ID size overflow"),
                         checked_mul(maximum_profiles, sizeof(std::uint32_t),
                                     "cardinality scratch size overflow"),
                         checked_mul(maximum_profiles, row_bytes, "profile scratch size overflow"),
                         checked_mul(hash_capacity(graph.node_count()), sizeof(ProfileSlot),
                                     "profile hash size overflow")},
                        "profile interning scratch admission overflow"),
                    5u, options.scratch_reserve_bytes, "streamed dense profile interning");
            }
            impl_->paths = paths;
            impl_->logical = std::move(logical);
            impl_->validated = std::move(validated);
            impl_->bit_by_record.reserve(paths.size());
            for (auto group : impl_->logical.record_to_logical)
                impl_->bit_by_record.push_back(impl_->validated.eligible_bit_by_logical[group]);
            impl_->directory = std::move(directory);
            if (events)
            {
                impl_->events = std::move(events);
                impl_->packed_bit_shift = packed_bit_shift;
            }
            else
            {
                impl_->matrix_file = ScratchFile(*impl_->directory, "matrix", matrix_bytes);
                impl_->matrix_mapping = impl_->matrix_file.map(MADV_RANDOM);
                impl_->matrix = static_cast<std::uint64_t *>(impl_->matrix_mapping.data());
                impl_->checkpoints = std::make_unique<PeriodicMappingCheckpoints>(
                    impl_->matrix_mapping, options.sync_interval_steps);
            }
            impl_->graph_edges = graph.edge_count();
            impl_->source_name_mode = graph.node_name_mode;
            impl_->numeric_base = graph.has_numeric_node_names() ? graph.numeric_name_base() : 0u;
            impl_->source_name_offsets = graph.node_name_offsets.data();
            impl_->source_name_bytes = graph.node_name_bytes.data();
            impl_->source_name_offset_count = graph.node_name_offsets.size();
            impl_->source_name_byte_count = graph.node_name_bytes.size();
            impl_->stored_aliases = std::move(stored_aliases);
            if (graph.node_bp_lengths.size() != graph.node_count() ||
                graph.node_bp_length_known.size() != graph.node_count() || graph.node_count() == 0)
                fail("streamed source graph length-column binding");
            // The source graph stays alive until it is handed over, and moving a vector keeps these pointers valid
            impl_->source_node_lengths = graph.node_bp_lengths.data();
            impl_->source_node_length_known = graph.node_bp_length_known.data();
            impl_->words_per_profile = words;
            impl_->begun = true;
            return true;
        }

        void private_detail::StreamingDensePresence::step(std::uint64_t record, std::uint64_t node,
                                                          std::uint8_t reverse)
        {
            if (!impl_->begun || impl_->complete || record >= impl_->paths.size() ||
                node >= impl_->validated.counts.graph_nodes || reverse > 1u)
                fail("streamed haplotype step");
            const auto &path = impl_->paths[as_size(record, "stream record")];
            if (impl_->source_steps_seen < path.step_begin ||
                impl_->source_steps_seen >= path.step_end)
                fail("streamed physical path step partition");
            ++impl_->source_steps_seen;
            if (impl_->events)
            {
                // Same as the packed loop in prepare_impl, without checkpoints. Excluded steps are skipped
                const auto packed_bit = impl_->bit_by_record[as_size(record, "stream record")];
                if (packed_bit == excluded_bit)
                    return;
                impl_->events->append((node << impl_->packed_bit_shift) | packed_bit);
                return;
            }
            impl_->checkpoints->advance(); // counts excluded steps too
            const auto bit = impl_->bit_by_record[as_size(record, "stream record")];
            if (bit == excluded_bit)
                return;
            const auto word = checked_add(
                checked_mul(node, impl_->words_per_profile, "matrix row offset overflow"),
                bit >> 6u, "matrix word offset overflow");
            impl_->matrix[as_size(word, "matrix word offset")] |= std::uint64_t{1} << (bit & 63u);
        }

        void private_detail::StreamingDensePresence::steps(std::uint64_t record,
                                                           const std::uint64_t *nodes,
                                                           const std::uint8_t *reverse,
                                                           std::size_t count)
        {
            for (std::size_t index = 0; index < count; ++index)
                step(record, nodes[index], reverse[index]);
        }

        void private_detail::StreamingDensePresence::complete(std::uint64_t records,
                                                              std::uint64_t source_steps)
        {
            if (!impl_->begun || impl_->complete || records != impl_->paths.size() ||
                source_steps != impl_->validated.counts.source_steps ||
                source_steps != impl_->source_steps_seen)
                fail("streamed source step coverage");
            if (impl_->events)
            {
                if (!impl_->events->full())
                    fail("packed presence count binding");
            }
            else
            {
                impl_->checkpoints->finish();
            }
            impl_->complete = true;
        }

        bool private_detail::StreamingDensePresence::completed() const noexcept
        {
            return impl_->complete;
        }
        bool private_detail::StreamingDensePresence::packed_events() const noexcept
        {
            return impl_->begun && (impl_->events != nullptr || impl_->consumed_packed);
        }
        std::uint64_t private_detail::StreamingDensePresence::source_steps() const noexcept
        {
            return impl_->complete ? impl_->validated.counts.source_steps : 0u;
        }

        Prepared private_detail::StreamingDensePresence::finish(const gfa_wide::Graph &graph)
        {
            if (!impl_->complete || impl_->consumed || !graph.haplotype_paths.empty() ||
                !graph.haplotype_steps.empty() || !graph.haplotype_steps.reverse.empty() ||
                graph.node_count() != impl_->validated.counts.graph_nodes ||
                graph.edge_count() != impl_->graph_edges ||
                graph.named_node_count() != graph.node_count() ||
                graph.node_name_mode != impl_->source_name_mode ||
                (graph.has_numeric_node_names() &&
                 graph.numeric_name_base() != impl_->numeric_base) ||
                graph.node_name_offsets.data() != impl_->source_name_offsets ||
                graph.node_name_bytes.data() != impl_->source_name_bytes ||
                graph.node_name_offsets.size() != impl_->source_name_offset_count ||
                graph.node_name_bytes.size() != impl_->source_name_byte_count ||
                graph.node_bp_lengths.size() != graph.node_count() ||
                graph.node_bp_length_known.size() != graph.node_count() ||
                graph.node_bp_lengths.data() != impl_->source_node_lengths ||
                graph.node_bp_length_known.data() != impl_->source_node_length_known)
                fail("streamed presence final owner binding");
            impl_->consumed = true;
            return prepare_impl(graph, impl_->logical, impl_->options, this);
        }

        Prepared prepare(const gfa_wide::Graph &graph,
                         const logical_haplotypes::LogicalHaplotypePartition &logical,
                         const BuildOptions &options)
        {
            return private_detail::StreamingDensePresence::prepare_impl(graph, logical, options,
                                                                        nullptr);
        }

        Prepared private_detail::StreamingDensePresence::prepare_impl(
            const gfa_wide::Graph &graph,
            const logical_haplotypes::LogicalHaplotypePartition &logical,
            const BuildOptions &options, StreamingDensePresence *streamed)
        {
            if (!little_endian())
                fail("little-endian host required");
            ValidatedLogicalLayout validated =
                streamed ? streamed->impl_->validated : validate_logical_layout(graph, logical);

            const auto &paths = streamed ? streamed->impl_->paths : graph.haplotype_paths;
            const bool has_transitions =
                std::any_of(paths.begin(), paths.end(), [](const gfa_wide::HaplotypePath &path)
                            { return path.step_end - path.step_begin > 1u; });
            std::unique_ptr<secure_temp::PrivateDirectory> directory;
            if (validated.counts.eligible_groups != 0 || has_transitions)
            {
                if (options.scratch_directory.empty())
                {
                    fail("PROFILE_DICT64/topology needs a scratch directory");
                }
                directory = std::make_unique<secure_temp::PrivateDirectory>(
                    options.scratch_directory, "BUBBLEFINDER_HAPPOSTS_SCRATCH_DIR");
            }

            if (streamed && options.validate_haplotype_topology)
                fail("streamed topology-validation fallback guard");
            TopologyValidationResult topology =
                options.validate_haplotype_topology
                    ? validate_haplotype_topology(graph, directory.get(), options)
                    : summarize_haplotype_topology(graph);
            if (streamed)
            {
                topology.graph_edges = graph.edge_count();
                for (const auto &path : paths)
                    if (path.step_end - path.step_begin > 1u)
                        topology.checked_transitions = checked_add(
                            topology.checked_transitions, path.step_end - path.step_begin - 1u,
                            "topology transition count overflow");
            }
            auto impl = std::make_unique<Prepared::Impl>();
            impl->counts = validated.counts;
            impl->source_identity = &graph;
            impl->topology.reset(new TopologyReceipt(
                &graph, graph.node_count(), topology.graph_edges, impl->counts.physical_records,
                impl->counts.source_steps, topology.checked_transitions,
                options.validate_haplotype_topology));
            // take the haplotype names now, while the source paths are still alive
            {
                auto names = std::make_shared<std::vector<std::string>>(
                    logical_haplotypes::eligible_logical_group_names(paths, logical));
                if (names->size() != impl->counts.eligible_groups)
                    fail("haplotype carrier names do not match the eligible groups");
                impl->haplotype_names = std::move(names);
            }

            if (impl->counts.eligible_groups == 0)
            {
                impl->encoding = Encoding::empty_implicit_zero;
                impl->counts.words_per_profile = 0;
                impl->counts.profile_count = 1;
                impl->counts.canonical_names = 0;
                impl->counts.aliased_ordinals = 0;
                return Prepared(std::move(impl));
            }
            if (options.sync_interval_steps == 0)
                fail("zero scratch sync interval");

            impl->encoding = Encoding::profile_dict64;
            impl->counts.words_per_profile =
                impl->counts.eligible_groups / 64u + (impl->counts.eligible_groups % 64u != 0u);
            const std::uint64_t row_bytes = checked_mul(
                impl->counts.words_per_profile, sizeof(std::uint64_t), "profile row size overflow");
            const std::uint64_t matrix_bytes =
                checked_mul(impl->counts.graph_nodes, row_bytes, "profile matrix size overflow");

            std::uint64_t eligible_steps = 0;
            for (std::size_t record = 0; record != paths.size(); ++record)
            {
                if (validated.eligible_bit_by_logical[logical.record_to_logical[record]] !=
                    excluded_bit)
                {
                    const auto &path = paths[record];
                    eligible_steps = checked_add(eligible_steps, path.step_end - path.step_begin,
                                                 "packed presence count overflow");
                }
            }
            const bool packed_width =
                impl->counts.graph_nodes <= std::numeric_limits<std::uint32_t>::max();
            unsigned packed_bit_shift = 0;
            for (std::uint64_t value = impl->counts.eligible_groups - 1u; value != 0; value >>= 1u)
                ++packed_bit_shift;
            const std::uint64_t packed_bit_mask = (std::uint64_t{1} << packed_bit_shift) - 1u;
            const bool packed_cheaper = private_detail::prefer_packed_presence(
                impl->counts.graph_nodes, eligible_steps, matrix_bytes);
            const bool packed =
                packed_width &&
                (options.presence_strategy == PresenceBuildStrategy::PackedEvents ||
                 (options.presence_strategy == PresenceBuildStrategy::Automatic && packed_cheaper));
            const bool external_packed = packed && eligible_steps > packed_event_ram_limit() / 16u;
            const std::uint64_t external_event_bytes =
                external_packed
                    ? checked_mul(eligible_steps, 16u, "packed external scratch size overflow")
                    : 0u;
            if (packed && options.profile_growth_bytes == 0)
            {
                fail("zero packed profile growth interval");
            }

            const std::uint64_t named_nodes = graph.named_node_count();
            const bool alias_identity_fast =
                graph.node_count() == 0 ||
                (graph.has_numeric_node_names() && named_nodes == graph.node_count());
            const std::uint64_t alias_representative_bytes =
                alias_identity_fast ? 0u
                                    : checked_mul(graph.node_count(), sizeof(std::uint64_t),
                                                  "alias representative size overflow");
            const std::uint64_t alias_table_bytes =
                alias_identity_fast || graph.has_numeric_node_names()
                    ? 0u
                    : checked_mul(hash_capacity(named_nodes), sizeof(NameSlot),
                                  "name hash size overflow");
            AliasLayout aliases;
            if (streamed && streamed->impl_->stored_aliases)
            {
                aliases = std::move(*streamed->impl_->stored_aliases);
                streamed->impl_->stored_aliases.reset();
            }
            else
            {
                admit_scratch(*directory,
                              checked_sum({alias_representative_bytes, alias_table_bytes},
                                          "alias scratch admission overflow"),
                              alias_identity_fast ? 0u : (graph.has_numeric_node_names() ? 1u : 2u),
                              options.scratch_reserve_bytes, "canonical-name grouping");
                aliases = build_alias_layout(graph, directory.get(),
                                             options.capture_canonical_name_namespace);
            }
            impl->counts.canonical_names = aliases.canonical_names();
            impl->counts.aliased_ordinals = aliases.aliased_ordinals();
            if (options.capture_canonical_name_namespace)
            {
                impl->canonical_namespace =
                    std::make_unique<CanonicalNamespaceColumns>(aliases.take_namespace_columns());
            }

            const std::uint64_t intern_node_id_bytes = checked_mul(
                impl->counts.graph_nodes, sizeof(std::uint32_t), "node ID size overflow");
            const std::uint64_t intern_maximum_profiles =
                checked_add(impl->counts.canonical_names, 1u, "maximum profile count overflow");
            const std::uint64_t intern_cardinality_bytes =
                checked_mul(intern_maximum_profiles, sizeof(std::uint32_t),
                            "cardinality scratch size overflow");
            const std::uint64_t intern_profile_bytes =
                checked_mul(checked_mul(intern_maximum_profiles, impl->counts.words_per_profile,
                                        "profile scratch size overflow"),
                            sizeof(std::uint64_t), "profile scratch size overflow");
            const std::uint64_t intern_table_bytes =
                checked_mul(hash_capacity(impl->counts.canonical_names), sizeof(ProfileSlot),
                            "profile hash size overflow");
            // Streamed visits already have their storage, so only check the memory limit for the others
            const std::uint64_t pending_event_bytes = streamed ? 0u : external_event_bytes;
            if (external_packed && private_detail::ram_disk_budget_bytes())
            {
                private_detail::require_budgeted_external_event_storage(directory->fd());
                const auto first_profile_allocation = std::min(
                    intern_profile_bytes, std::max(row_bytes, options.profile_growth_bytes));
                private_detail::preflight_ram_disk_budget(
                    directory->fd(),
                    checked_sum({intern_node_id_bytes, intern_cardinality_bytes, intern_table_bytes,
                                 pending_event_bytes, first_profile_allocation,
                                 PackedPresenceEventStore::external_auxiliary_ram_bytes()},
                                "RAM disk packed phase overflow"),
                    options.scratch_reserve_bytes);
            }
            admit_scratch(*directory,
                          packed ? checked_sum({intern_node_id_bytes, intern_cardinality_bytes,
                                                intern_table_bytes, pending_event_bytes},
                                               "packed interning admission overflow")
                                 : checked_sum({streamed ? 0u : matrix_bytes, intern_node_id_bytes,
                                                intern_cardinality_bytes, intern_profile_bytes,
                                                intern_table_bytes},
                                               "profile interning scratch admission overflow"),
                          packed ? (external_packed ? 6u : 4u) : 5u, options.scratch_reserve_bytes,
                          packed ? "packed profile interning" : "profile interning");

            ScratchFile matrix_file;
            ScratchMapping matrix_mapping;
            std::uint64_t *matrix = nullptr;
            std::unique_ptr<PackedPresenceEventStore> events;
            if (streamed)
            {
                if (packed != (streamed->impl_->events != nullptr) ||
                    (packed && (streamed->impl_->packed_bit_shift != packed_bit_shift ||
                                streamed->impl_->events->size() != eligible_steps)))
                    fail("streamed presence strategy changed");
                if (packed)
                {
                    events = std::move(streamed->impl_->events);
                    streamed->impl_->consumed_packed = true;
                }
                else
                {
                    matrix_file = std::move(streamed->impl_->matrix_file);
                    matrix_mapping = std::move(streamed->impl_->matrix_mapping);
                    matrix = static_cast<std::uint64_t *>(matrix_mapping.data());
                }
            }
            else if (packed)
            {
                events = std::make_unique<PackedPresenceEventStore>(
                    *directory, as_size(eligible_steps, "packed presence count"), external_packed,
                    packed_bit_shift);
            }
            else
            {
                matrix_file = ScratchFile(*directory, "matrix", matrix_bytes);
                matrix_mapping = matrix_file.map(MADV_RANDOM);
                matrix = static_cast<std::uint64_t *>(matrix_mapping.data());
            }
            PeriodicMappingCheckpoints matrix_checkpoints(matrix_mapping,
                                                          options.sync_interval_steps);
            std::size_t event_position = streamed && packed ? events->size() : 0u;
            if (!streamed)
                for (std::size_t record = 0; record != paths.size(); ++record)
                {
                    const std::size_t logical_id = logical.record_to_logical[record];
                    if (logical_id >= validated.eligible_bit_by_logical.size())
                    {
                        fail("logical record ID");
                    }
                    const std::uint32_t bit = validated.eligible_bit_by_logical[logical_id];
                    const auto &path = paths[record];
                    for (std::uint64_t step = path.step_begin; step != path.step_end; ++step)
                    {
                        validate_step(graph, step);
                        if (!packed)
                            matrix_checkpoints.advance();
                        if (bit == excluded_bit)
                            continue;
                        const std::uint64_t node =
                            graph.haplotype_steps.nodes[as_size(step, "step index")];
                        if (node >= graph.named_node_count())
                        {
                            fail("eligible evidence references generated GLOBNAME");
                        }
                        const std::uint64_t representative = aliases.representative(node);
                        if (packed)
                        {
                            if (event_position == events->size())
                                fail("packed presence count binding");
                            events->append((representative << packed_bit_shift) | bit);
                            ++event_position;
                        }
                        else
                        {
                            const std::uint64_t word_offset = checked_add(
                                checked_mul(representative, impl->counts.words_per_profile,
                                            "matrix row offset overflow"),
                                bit >> 6u, "matrix word offset overflow");
                            matrix[as_size(word_offset, "matrix word offset")] |= std::uint64_t{1}
                                                                                  << (bit & 63u);
                        }
                    }
                }
            if (packed)
            {
                if (event_position != events->size())
                    fail("packed presence count binding");
                events->sort();
            }
            else if (!streamed)
            {
                matrix_checkpoints.finish();
            }

            const std::uint64_t node_id_bytes = checked_mul(
                impl->counts.graph_nodes, sizeof(std::uint32_t), "node ID size overflow");
            const std::uint64_t maximum_profiles =
                checked_add(impl->counts.canonical_names, 1u, "maximum profile count overflow");
            const std::uint64_t maximum_cardinality_bytes = checked_mul(
                maximum_profiles, sizeof(std::uint32_t), "cardinality scratch size overflow");
            const std::uint64_t maximum_profile_bytes =
                checked_mul(checked_mul(maximum_profiles, impl->counts.words_per_profile,
                                        "profile scratch size overflow"),
                            sizeof(std::uint64_t), "profile scratch size overflow");
            const std::uint64_t table_capacity = hash_capacity(impl->counts.canonical_names);
            const std::uint64_t table_bytes =
                checked_mul(table_capacity, sizeof(ProfileSlot), "profile hash size overflow");

            impl->node_ids = ScratchFile(*directory, "node-ids", node_id_bytes);
            impl->cardinalities =
                ScratchFile(*directory, "cardinalities", maximum_cardinality_bytes);
            // size 0 forces a disk file even with memfd on, so it never grows into RAM
            impl->profiles =
                ScratchFile(*directory, "profiles", packed ? 0u : maximum_profile_bytes);
            ScratchFile table_file(*directory, "profile-hash", table_bytes);

            ScratchMapping id_mapping = impl->node_ids.map(MADV_SEQUENTIAL);
            ScratchMapping cardinality_mapping = impl->cardinalities.map(MADV_RANDOM);
            ScratchMapping profile_mapping = impl->profiles.map(MADV_RANDOM);
            ScratchMapping table_mapping = table_file.map(MADV_RANDOM);
            auto *node_ids = static_cast<std::uint32_t *>(id_mapping.data());
            auto *cardinalities = static_cast<std::uint32_t *>(cardinality_mapping.data());
            auto *profiles = static_cast<std::uint64_t *>(profile_mapping.data());
            auto *table = static_cast<ProfileSlot *>(table_mapping.data());

            std::function<void(std::uint64_t)> ensure_profile_capacity;
            if (packed)
            {
                ensure_profile_capacity = [&](std::uint64_t required_profiles)
                {
                    const std::uint64_t required_bytes =
                        checked_mul(required_profiles, row_bytes, "packed profile growth overflow");
                    if (required_bytes <= impl->profiles.size())
                        return;
                    const std::uint64_t rows_per_chunk =
                        std::max<std::uint64_t>(1u, options.profile_growth_bytes / row_bytes);
                    const std::uint64_t chunks = required_profiles / rows_per_chunk +
                                                 (required_profiles % rows_per_chunk != 0u);
                    const std::uint64_t next_rows =
                        std::min(maximum_profiles, checked_mul(chunks, rows_per_chunk,
                                                               "packed profile rows overflow"));
                    const std::uint64_t next_bytes =
                        checked_mul(next_rows, row_bytes, "packed profile capacity overflow");
                    if (next_bytes < required_bytes)
                        fail("packed profile capacity exhausted");
                    admit_scratch(*directory, next_bytes - impl->profiles.size(), 0,
                                  options.scratch_reserve_bytes, "packed profile growth");
                    // All maps use one file descriptor so they stay in sync. Refresh the pointer after a remap
                    profile_mapping = ScratchMapping{};
                    impl->profiles.resize(next_bytes);
                    profile_mapping = impl->profiles.map(MADV_RANDOM);
                    profiles = static_cast<std::uint64_t *>(profile_mapping.data());
                };
                ensure_profile_capacity(1u); // room for profile 0, the empty haplotype set
            }

            std::uint64_t profile_count = 1;
            if (packed)
            {
                std::vector<std::uint64_t> row(
                    as_size(impl->counts.words_per_profile, "packed row words"), 0u);
                std::size_t cursor = 0;
                for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
                {
                    if (aliases.representative(node) != node)
                        continue;
                    std::fill(row.begin(), row.end(), 0u);
                    while (cursor != events->size() &&
                           ((*events)[cursor] >> packed_bit_shift) == node)
                    {
                        const std::uint32_t bit =
                            static_cast<std::uint32_t>((*events)[cursor++] & packed_bit_mask);
                        if (bit >= impl->counts.eligible_groups)
                            fail("packed presence bit binding");
                        row[bit >> 6u] |= std::uint64_t{1} << (bit & 63u);
                    }
                    node_ids[as_size(node, "node ID offset")] = intern_profile(
                        row.data(), impl->counts.words_per_profile, profile_count, profiles,
                        cardinalities, table, table_capacity, ensure_profile_capacity);
                }
                if (cursor != events->size())
                    fail("packed representative order binding");
                events->release();
            }
            else
            {
                SequentialWindows windows(matrix_mapping.data(), matrix_mapping.size(),
                                          options.window_bytes);
                for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
                {
                    if (aliases.representative(node) != node)
                        continue;
                    const std::uint64_t row_word = checked_mul(node, impl->counts.words_per_profile,
                                                               "matrix row offset overflow");
                    windows.advance(
                        checked_mul(row_word, sizeof(std::uint64_t), "matrix row byte overflow"));
                    node_ids[as_size(node, "node ID offset")] =
                        intern_profile(matrix + as_size(row_word, "matrix row offset"),
                                       impl->counts.words_per_profile, profile_count, profiles,
                                       cardinalities, table, table_capacity);
                }
                windows.finish();
            }
            for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
            {
                const std::uint64_t representative = aliases.representative(node);
                if (representative != node)
                {
                    node_ids[as_size(node, "node ID offset")] =
                        node_ids[as_size(representative, "representative ID offset")];
                }
            }
            impl->counts.profile_count = profile_count;
            id_mapping.sync();
            cardinality_mapping.sync();
            profile_mapping.sync();
            if (!options.canonicalize_profile_order)
            {
                id_mapping = ScratchMapping{};
                cardinality_mapping = ScratchMapping{};
                profile_mapping = ScratchMapping{};
                table_mapping = ScratchMapping{};
                matrix_mapping = ScratchMapping{};
                table_file = ScratchFile{};
                matrix_file = ScratchFile{};
                impl->cardinalities.resize(checked_mul(profile_count, sizeof(std::uint32_t),
                                                       "interned cardinality final size overflow"));
                impl->profiles.resize(
                    checked_mul(checked_mul(profile_count, impl->counts.words_per_profile,
                                            "interned profile final size overflow"),
                                sizeof(std::uint64_t), "interned profile final size overflow"));
                aliases.set_identity(0);
                impl->profile_order_policy = profile_order_interned_v1;
                return Prepared(std::move(impl));
            }
            table_mapping = ScratchMapping{};
            matrix_mapping = ScratchMapping{};
            table_file = ScratchFile{};
            matrix_file = ScratchFile{};
            aliases.set_identity(0);

            const std::uint64_t nonzero_profiles = profile_count - 1u;
            const std::uint64_t order_bytes = checked_mul(
                nonzero_profiles, sizeof(ProfileOrderEntry), "profile order size overflow");
            const std::uint64_t remap_bytes =
                checked_mul(profile_count, sizeof(std::uint32_t), "profile ID remap size overflow");
            const std::uint64_t canonical_cardinality_bytes = checked_mul(
                profile_count, sizeof(std::uint32_t), "canonical cardinality size overflow");
            const std::uint64_t canonical_profile_bytes =
                checked_mul(profile_count, row_bytes, "canonical profile size overflow");
            admit_scratch(*directory,
                          checked_sum({order_bytes, remap_bytes, canonical_cardinality_bytes,
                                       canonical_profile_bytes},
                                      "profile canonicalization admission overflow"),
                          4, options.scratch_reserve_bytes, "profile canonicalization");

            ScratchFile order_file(*directory, "profile-order", order_bytes);
            ScratchFile remap_file(*directory, "profile-remap", remap_bytes);
            ScratchFile canonical_cardinality_file(*directory, "canonical-cardinalities",
                                                   canonical_cardinality_bytes);
            ScratchFile canonical_profile_file(*directory, "canonical-profiles",
                                               canonical_profile_bytes);
            ScratchMapping order_mapping = order_file.map(MADV_RANDOM);
            ScratchMapping remap_mapping = remap_file.map(MADV_RANDOM);
            ScratchMapping canonical_cardinality_mapping =
                canonical_cardinality_file.map(MADV_SEQUENTIAL);
            ScratchMapping canonical_profile_mapping = canonical_profile_file.map(MADV_SEQUENTIAL);
            auto *order = static_cast<ProfileOrderEntry *>(order_mapping.data());
            auto *old_to_new = static_cast<std::uint32_t *>(remap_mapping.data());
            auto *canonical_cardinalities =
                static_cast<std::uint32_t *>(canonical_cardinality_mapping.data());
            auto *canonical_profiles =
                static_cast<std::uint64_t *>(canonical_profile_mapping.data());

            SequentialWindows order_windows(order_mapping.data(), order_mapping.size(),
                                            options.window_bytes);
            for (std::uint64_t old_id = 1; old_id != profile_count; ++old_id)
            {
                const std::uint64_t order_index = old_id - 1u;
                order_windows.advance(checked_mul(order_index, sizeof(ProfileOrderEntry),
                                                  "profile order offset overflow"));
                order[as_size(order_index, "profile order index")] = {
                    hash_words(profile_row(profiles, old_id, impl->counts.words_per_profile),
                               impl->counts.words_per_profile),
                    static_cast<std::uint32_t>(old_id), 0};
            }
            order_windows.finish();

            const auto profile_less =
                [profiles, words = impl->counts.words_per_profile](const ProfileOrderEntry &left,
                                                                   const ProfileOrderEntry &right)
            {
                if (left.hash != right.hash)
                    return left.hash < right.hash;
                const int compared =
                    compare_profile_words(profile_row(profiles, left.old_id, words),
                                          profile_row(profiles, right.old_id, words), words);
                return compared < 0 || (compared == 0 && left.old_id < right.old_id);
            };
            std::sort(order, order + as_size(nonzero_profiles, "profile order count"),
                      profile_less);
            for (std::uint64_t index = 1; index != nonzero_profiles; ++index)
            {
                const ProfileOrderEntry &previous =
                    order[as_size(index - 1u, "profile order index")];
                const ProfileOrderEntry &current = order[as_size(index, "profile order index")];
                if (previous.hash == current.hash &&
                    compare_profile_words(
                        profile_row(profiles, previous.old_id, impl->counts.words_per_profile),
                        profile_row(profiles, current.old_id, impl->counts.words_per_profile),
                        impl->counts.words_per_profile) == 0)
                {
                    fail("duplicate profile survived interning");
                }
            }

            old_to_new[0] = 0;
            canonical_cardinalities[0] = 0;
            std::memset(canonical_profiles, 0, as_size(row_bytes, "profile zero size"));
            SequentialWindows canonical_cardinality_windows(canonical_cardinality_mapping.data(),
                                                            canonical_cardinality_mapping.size(),
                                                            options.window_bytes);
            SequentialWindows canonical_profile_windows(canonical_profile_mapping.data(),
                                                        canonical_profile_mapping.size(),
                                                        options.window_bytes);
            for (std::uint64_t new_id = 1; new_id != profile_count; ++new_id)
            {
                const std::uint32_t old_id =
                    order[as_size(new_id - 1u, "profile order index")].old_id;
                old_to_new[old_id] = static_cast<std::uint32_t>(new_id);
                canonical_cardinality_windows.advance(checked_mul(
                    new_id, sizeof(std::uint32_t), "canonical cardinality offset overflow"));
                canonical_cardinalities[as_size(new_id, "canonical cardinality index")] =
                    cardinalities[old_id];
                canonical_profile_windows.advance(
                    checked_mul(new_id, row_bytes, "canonical profile offset overflow"));
                std::memcpy(canonical_profiles +
                                as_size(checked_mul(new_id, impl->counts.words_per_profile,
                                                    "canonical profile word offset overflow"),
                                        "canonical profile word offset"),
                            profile_row(profiles, old_id, impl->counts.words_per_profile),
                            as_size(row_bytes, "canonical profile row size"));
            }
            canonical_cardinality_windows.finish();
            canonical_profile_windows.finish();
            remap_mapping.sync();
            remap_mapping.discard_clean();

            SequentialWindows id_windows(id_mapping.data(), id_mapping.size(),
                                         options.window_bytes);
            for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
            {
                id_windows.advance(
                    checked_mul(node, sizeof(std::uint32_t), "node ID offset overflow"));
                const std::uint32_t old_id = node_ids[as_size(node, "node ID index")];
                if (static_cast<std::uint64_t>(old_id) >= profile_count)
                {
                    fail("temporary node profile ID");
                }
                node_ids[as_size(node, "node ID index")] = old_to_new[old_id];
            }
            id_windows.finish();

            id_mapping = ScratchMapping{};
            cardinality_mapping = ScratchMapping{};
            profile_mapping = ScratchMapping{};
            order_mapping = ScratchMapping{};
            remap_mapping = ScratchMapping{};
            canonical_cardinality_mapping = ScratchMapping{};
            canonical_profile_mapping = ScratchMapping{};
            impl->cardinalities = std::move(canonical_cardinality_file);
            impl->profiles = std::move(canonical_profile_file);

            return Prepared(std::move(impl));
        }

        namespace
        {

            class PlaneMatrixSink final : public gbz_presence_profiles::ProfileSink
            {
              public:
                PlaneMatrixSink(std::uint64_t nodes, std::uint64_t named_nodes,
                                std::uint64_t eligible_groups, std::uint64_t words_per_profile,
                                std::uint64_t *matrix, const AliasLayout &aliases,
                                PeriodicMappingCheckpoints &checkpoints)
                    : nodes_(nodes), named_nodes_(named_nodes), eligible_groups_(eligible_groups),
                      words_per_profile_(words_per_profile), matrix_(matrix), aliases_(&aliases),
                      checkpoints_(&checkpoints)
                {
                }

                void consume(std::uint64_t raw_ordinal, const std::uint64_t *words,
                             std::size_t word_count, std::uint64_t cardinality) override
                {
                    if (raw_ordinal != expected_ || raw_ordinal >= nodes_)
                    {
                        fail("profile plane commit order");
                    }
                    if (word_count != words_per_profile_ || (word_count != 0 && words == nullptr))
                    {
                        fail("profile plane row width");
                    }
                    std::uint64_t observed_cardinality = 0;
                    bool nonempty = false;
                    for (std::size_t word = 0; word != word_count; ++word)
                    {
                        observed_cardinality =
                            checked_add(observed_cardinality, popcount64(words[word]),
                                        "profile plane cardinality overflow");
                        nonempty = nonempty || words[word] != 0;
                    }
                    if (observed_cardinality != cardinality || cardinality > eligible_groups_)
                    {
                        fail("profile plane cardinality");
                    }
                    const unsigned tail_bits = static_cast<unsigned>(eligible_groups_ & 63u);
                    if (tail_bits != 0 && word_count != 0)
                    {
                        const std::uint64_t tail_mask = (std::uint64_t{1} << tail_bits) - 1u;
                        if ((words[word_count - 1u] & ~tail_mask) != 0)
                        {
                            fail("profile plane high bits");
                        }
                    }
                    if (nonempty && raw_ordinal >= named_nodes_)
                    {
                        fail("eligible plane evidence references generated GLOBNAME");
                    }

                    const std::uint64_t representative = aliases_->representative(raw_ordinal);
                    const std::uint64_t destination_word = checked_mul(
                        representative, words_per_profile_, "plane matrix row offset overflow");
                    for (std::size_t word = 0; word != word_count; ++word)
                    {
                        matrix_[as_size(checked_add(destination_word, word,
                                                    "plane matrix word offset overflow"),
                                        "plane matrix word offset")] |= words[word];
                    }
                    total_bits_ =
                        checked_add(total_bits_, cardinality, "profile plane bit count overflow");
                    nonempty_profiles_ += static_cast<std::uint64_t>(nonempty);
                    ++expected_;
                    checkpoints_->advance();
                }

                void finish()
                {
                    if (expected_ != nodes_)
                        fail("truncated profile plane commits");
                    checkpoints_->finish();
                }

                std::uint64_t total_bits() const noexcept { return total_bits_; }
                std::uint64_t nonempty_profiles() const noexcept { return nonempty_profiles_; }

              private:
                std::uint64_t nodes_ = 0;
                std::uint64_t named_nodes_ = 0;
                std::uint64_t eligible_groups_ = 0;
                std::uint64_t words_per_profile_ = 0;
                std::uint64_t *matrix_ = nullptr;
                const AliasLayout *aliases_ = nullptr;
                PeriodicMappingCheckpoints *checkpoints_ = nullptr;
                std::uint64_t expected_ = 0;
                std::uint64_t total_bits_ = 0;
                std::uint64_t nonempty_profiles_ = 0;
            };

        }

        Prepared prepare_from_profile_planes(const LogicalProfilePlaneSource &source,
                                             const ScientificNameLayout &names,
                                             const ExplicitEligibilityAuthority &eligibility,
                                             const TopologyReceipt &topology,
                                             const BuildOptions &options)
        {
            if (!little_endian())
                fail("little-endian host required");
            if (source.plane_ == nullptr || names.impl_ == nullptr ||
                eligibility.impl_ == nullptr ||
                eligibility.impl_->evidence_kind == EvidenceKind::unknown)
            {
                fail("missing profile-plane capability");
            }
            const EligibilityCounts &authority = eligibility.impl_->counts;
            if (authority.excluded_groups > authority.logical_groups ||
                authority.eligible_groups > authority.logical_groups ||
                authority.eligible_groups + authority.excluded_groups != authority.logical_groups ||
                eligibility.impl_->source_identity != names.impl_->source_identity ||
                topology.source_identity_ != names.impl_->source_identity ||
                topology.graph_nodes_ != names.impl_->graph_nodes ||
                topology.physical_records_ != authority.physical_records ||
                (eligibility.impl_->evidence_kind == EvidenceKind::inline_v2 &&
                 topology.source_steps_ != authority.source_steps) ||
                is_zero_digest(eligibility.impl_->grouping_eligibility_digest))
            {
                fail("profile-plane receipt binding");
            }

            const auto &build = source.plane_->statistics();
            const std::uint64_t plane_row_words =
                build.raw_nodes / 64u + (build.raw_nodes % 64u != 0u);
            const std::uint64_t words_per_profile =
                authority.eligible_groups / 64u + (authority.eligible_groups % 64u != 0u);
            if (build.raw_nodes != names.impl_->graph_nodes ||
                build.logical_groups != authority.eligible_groups ||
                build.row_words != plane_row_words ||
                build.projection_fingerprint != names.impl_->projection_digest ||
                build.grouping_fingerprint != eligibility.impl_->grouping_fingerprint ||
                build.source_fingerprint.empty())
            {
                fail("profile-plane build statistics binding");
            }

            auto impl = std::make_unique<Prepared::Impl>();
            impl->counts.graph_nodes = names.impl_->graph_nodes;
            impl->counts.physical_records = authority.physical_records;
            impl->counts.source_steps = topology.source_steps_;
            impl->evidence_kind = eligibility.impl_->evidence_kind;
            impl->grouping_eligibility_digest = eligibility.impl_->grouping_eligibility_digest;
            impl->grouping_policy = eligibility.impl_->grouping_policy;
            impl->eligibility_policy = eligibility.impl_->eligibility_policy;
            impl->counts.logical_groups = authority.logical_groups;
            impl->counts.eligible_groups = authority.eligible_groups;
            impl->counts.excluded_groups = authority.excluded_groups;
            impl->source_identity = names.impl_->source_identity;
            impl->topology.reset(new TopologyReceipt(
                topology.source_identity_, topology.graph_nodes_, topology.graph_edges_,
                topology.physical_records_, topology.source_steps_, topology.checked_transitions_,
                topology.validated()));

            if (authority.eligible_groups == 0)
            {
                impl->encoding = Encoding::empty_implicit_zero;
                impl->counts.words_per_profile = 0;
                impl->counts.profile_count = 1;
                impl->counts.canonical_names = 0;
                impl->counts.aliased_ordinals = 0;
                return Prepared(std::move(impl));
            }
            if (options.scratch_directory.empty())
            {
                fail("PROFILE_DICT64 planes need a scratch directory");
            }
            if (options.sync_interval_steps == 0)
                fail("zero scratch sync interval");
            secure_temp::PrivateDirectory directory(options.scratch_directory,
                                                    "BUBBLEFINDER_HAPPOSTS_SCRATCH_DIR");

            impl->encoding = Encoding::profile_dict64;
            impl->counts.words_per_profile = words_per_profile;
            impl->counts.canonical_names = names.impl_->aliases.canonical_names();
            impl->counts.aliased_ordinals = names.impl_->aliases.aliased_ordinals();
            const std::uint64_t row_bytes =
                checked_mul(words_per_profile, sizeof(std::uint64_t), "profile row size overflow");
            const std::uint64_t matrix_bytes =
                checked_mul(impl->counts.graph_nodes, row_bytes, "profile matrix size overflow");
            const std::uint64_t maximum_profiles =
                checked_add(impl->counts.canonical_names, 1u, "maximum profile count overflow");
            const std::uint64_t node_id_bytes = checked_mul(
                impl->counts.graph_nodes, sizeof(std::uint32_t), "node ID size overflow");
            const std::uint64_t maximum_cardinality_bytes = checked_mul(
                maximum_profiles, sizeof(std::uint32_t), "cardinality scratch size overflow");
            const std::uint64_t maximum_profile_bytes = checked_mul(
                checked_mul(maximum_profiles, words_per_profile, "profile scratch size overflow"),
                sizeof(std::uint64_t), "profile scratch size overflow");
            const std::uint64_t table_capacity = hash_capacity(impl->counts.canonical_names);
            const std::uint64_t table_bytes =
                checked_mul(table_capacity, sizeof(ProfileSlot), "profile hash size overflow");
            admit_scratch(directory,
                          checked_sum({matrix_bytes, node_id_bytes, maximum_cardinality_bytes,
                                       maximum_profile_bytes, table_bytes},
                                      "plane profile interning admission overflow"),
                          5, options.scratch_reserve_bytes, "plane profile interning");

            ScratchFile matrix_file(directory, "plane-matrix", matrix_bytes);
            ScratchMapping matrix_mapping = matrix_file.map(MADV_RANDOM);
            auto *matrix = static_cast<std::uint64_t *>(matrix_mapping.data());
            PeriodicMappingCheckpoints matrix_checkpoints(matrix_mapping,
                                                          options.sync_interval_steps);
            PlaneMatrixSink sink(impl->counts.graph_nodes, names.impl_->named_nodes,
                                 authority.eligible_groups, words_per_profile, matrix,
                                 names.impl_->aliases, matrix_checkpoints);
            const auto transpose = source.plane_->transpose(sink, source.transpose_workers_);
            sink.finish();
            const std::uint64_t expected_tiles =
                impl->counts.graph_nodes / gbz_presence_profiles::raw_nodes_per_transpose_tile +
                (impl->counts.graph_nodes % gbz_presence_profiles::raw_nodes_per_transpose_tile !=
                 0u);
            if (transpose.raw_profiles != impl->counts.graph_nodes ||
                transpose.tiles != expected_tiles ||
                transpose.nonempty_profiles != sink.nonempty_profiles() ||
                transpose.profile_bits != sink.total_bits() ||
                transpose.profile_bits != build.unique_group_node_bits ||
                transpose.workers_requested != source.transpose_workers_ ||
                transpose.workers_used == 0 || transpose.workers_used > source.transpose_workers_ ||
                transpose.projection_receipt_sha256 != names.impl_->projection_digest ||
                transpose.profile_content_sha256.size() != 64u)
            {
                fail("profile-plane transpose receipt");
            }
            (void)decode_sha256(transpose.profile_content_sha256);

            impl->node_ids = ScratchFile(directory, "node-ids", node_id_bytes);
            impl->cardinalities =
                ScratchFile(directory, "cardinalities", maximum_cardinality_bytes);
            impl->profiles = ScratchFile(directory, "profiles", maximum_profile_bytes);
            ScratchFile table_file(directory, "profile-hash", table_bytes);
            ScratchMapping id_mapping = impl->node_ids.map(MADV_SEQUENTIAL);
            ScratchMapping cardinality_mapping = impl->cardinalities.map(MADV_RANDOM);
            ScratchMapping profile_mapping = impl->profiles.map(MADV_RANDOM);
            ScratchMapping table_mapping = table_file.map(MADV_RANDOM);
            auto *node_ids = static_cast<std::uint32_t *>(id_mapping.data());
            auto *cardinalities = static_cast<std::uint32_t *>(cardinality_mapping.data());
            auto *profiles = static_cast<std::uint64_t *>(profile_mapping.data());
            auto *table = static_cast<ProfileSlot *>(table_mapping.data());

            std::uint64_t profile_count = 1;
            SequentialWindows windows(matrix_mapping.data(), matrix_mapping.size(),
                                      options.window_bytes);
            for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
            {
                if (names.impl_->aliases.representative(node) != node)
                    continue;
                const std::uint64_t row_word =
                    checked_mul(node, words_per_profile, "matrix row offset overflow");
                windows.advance(
                    checked_mul(row_word, sizeof(std::uint64_t), "matrix row byte overflow"));
                node_ids[as_size(node, "node ID offset")] = intern_profile(
                    matrix + as_size(row_word, "matrix row offset"), words_per_profile,
                    profile_count, profiles, cardinalities, table, table_capacity);
            }
            for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
            {
                const std::uint64_t representative = names.impl_->aliases.representative(node);
                if (representative != node)
                {
                    node_ids[as_size(node, "node ID offset")] =
                        node_ids[as_size(representative, "representative ID offset")];
                }
            }
            windows.finish();
            impl->counts.profile_count = profile_count;
            id_mapping.sync();
            cardinality_mapping.sync();
            profile_mapping.sync();
            if (!options.canonicalize_profile_order)
            {
                id_mapping = ScratchMapping{};
                cardinality_mapping = ScratchMapping{};
                profile_mapping = ScratchMapping{};
                table_mapping = ScratchMapping{};
                matrix_mapping = ScratchMapping{};
                table_file = ScratchFile{};
                matrix_file = ScratchFile{};
                impl->cardinalities.resize(checked_mul(profile_count, sizeof(std::uint32_t),
                                                       "interned cardinality final size overflow"));
                impl->profiles.resize(
                    checked_mul(checked_mul(profile_count, impl->counts.words_per_profile,
                                            "interned profile final size overflow"),
                                sizeof(std::uint64_t), "interned profile final size overflow"));
                impl->profile_order_policy = profile_order_interned_v1;
                return Prepared(std::move(impl));
            }
            table_mapping = ScratchMapping{};
            matrix_mapping = ScratchMapping{};
            table_file = ScratchFile{};
            matrix_file = ScratchFile{};

            const std::uint64_t nonzero_profiles = profile_count - 1u;
            const std::uint64_t order_bytes = checked_mul(
                nonzero_profiles, sizeof(ProfileOrderEntry), "profile order size overflow");
            const std::uint64_t remap_bytes =
                checked_mul(profile_count, sizeof(std::uint32_t), "profile ID remap size overflow");
            const std::uint64_t canonical_cardinality_bytes = checked_mul(
                profile_count, sizeof(std::uint32_t), "canonical cardinality size overflow");
            const std::uint64_t canonical_profile_bytes =
                checked_mul(profile_count, row_bytes, "canonical profile size overflow");
            admit_scratch(directory,
                          checked_sum({order_bytes, remap_bytes, canonical_cardinality_bytes,
                                       canonical_profile_bytes},
                                      "profile canonicalization admission overflow"),
                          4, options.scratch_reserve_bytes, "profile canonicalization");
            ScratchFile order_file(directory, "profile-order", order_bytes);
            ScratchFile remap_file(directory, "profile-remap", remap_bytes);
            ScratchFile canonical_cardinality_file(directory, "canonical-cardinalities",
                                                   canonical_cardinality_bytes);
            ScratchFile canonical_profile_file(directory, "canonical-profiles",
                                               canonical_profile_bytes);
            ScratchMapping order_mapping = order_file.map(MADV_RANDOM);
            ScratchMapping remap_mapping = remap_file.map(MADV_RANDOM);
            ScratchMapping canonical_cardinality_mapping =
                canonical_cardinality_file.map(MADV_SEQUENTIAL);
            ScratchMapping canonical_profile_mapping = canonical_profile_file.map(MADV_SEQUENTIAL);
            auto *order = static_cast<ProfileOrderEntry *>(order_mapping.data());
            auto *old_to_new = static_cast<std::uint32_t *>(remap_mapping.data());
            auto *canonical_cardinalities =
                static_cast<std::uint32_t *>(canonical_cardinality_mapping.data());
            auto *canonical_profiles =
                static_cast<std::uint64_t *>(canonical_profile_mapping.data());

            SequentialWindows order_windows(order_mapping.data(), order_mapping.size(),
                                            options.window_bytes);
            for (std::uint64_t old_id = 1; old_id != profile_count; ++old_id)
            {
                const std::uint64_t order_index = old_id - 1u;
                order_windows.advance(checked_mul(order_index, sizeof(ProfileOrderEntry),
                                                  "profile order offset overflow"));
                order[as_size(order_index, "profile order index")] = {
                    hash_words(profile_row(profiles, old_id, words_per_profile), words_per_profile),
                    static_cast<std::uint32_t>(old_id), 0};
            }
            order_windows.finish();
            std::sort(order, order + as_size(nonzero_profiles, "profile order count"),
                      [profiles, words_per_profile](const ProfileOrderEntry &left,
                                                    const ProfileOrderEntry &right)
                      {
                          if (left.hash != right.hash)
                              return left.hash < right.hash;
                          const int compared = compare_profile_words(
                              profile_row(profiles, left.old_id, words_per_profile),
                              profile_row(profiles, right.old_id, words_per_profile),
                              words_per_profile);
                          return compared < 0 || (compared == 0 && left.old_id < right.old_id);
                      });
            for (std::uint64_t index = 1; index != nonzero_profiles; ++index)
            {
                const auto &previous = order[as_size(index - 1u, "profile order index")];
                const auto &current = order[as_size(index, "profile order index")];
                if (previous.hash == current.hash &&
                    compare_profile_words(profile_row(profiles, previous.old_id, words_per_profile),
                                          profile_row(profiles, current.old_id, words_per_profile),
                                          words_per_profile) == 0)
                {
                    fail("duplicate profile survived interning");
                }
            }

            old_to_new[0] = 0;
            canonical_cardinalities[0] = 0;
            std::memset(canonical_profiles, 0, as_size(row_bytes, "profile zero size"));
            SequentialWindows canonical_cardinality_windows(canonical_cardinality_mapping.data(),
                                                            canonical_cardinality_mapping.size(),
                                                            options.window_bytes);
            SequentialWindows canonical_profile_windows(canonical_profile_mapping.data(),
                                                        canonical_profile_mapping.size(),
                                                        options.window_bytes);
            for (std::uint64_t new_id = 1; new_id != profile_count; ++new_id)
            {
                const std::uint32_t old_id =
                    order[as_size(new_id - 1u, "profile order index")].old_id;
                old_to_new[old_id] = static_cast<std::uint32_t>(new_id);
                canonical_cardinality_windows.advance(checked_mul(
                    new_id, sizeof(std::uint32_t), "canonical cardinality offset overflow"));
                canonical_cardinalities[as_size(new_id, "canonical cardinality index")] =
                    cardinalities[old_id];
                canonical_profile_windows.advance(
                    checked_mul(new_id, row_bytes, "canonical profile offset overflow"));
                std::memcpy(canonical_profiles +
                                as_size(checked_mul(new_id, words_per_profile,
                                                    "canonical profile word offset overflow"),
                                        "canonical profile word offset"),
                            profile_row(profiles, old_id, words_per_profile),
                            as_size(row_bytes, "canonical profile row size"));
            }
            canonical_cardinality_windows.finish();
            canonical_profile_windows.finish();
            remap_mapping.sync();
            remap_mapping.discard_clean();
            SequentialWindows id_windows(id_mapping.data(), id_mapping.size(),
                                         options.window_bytes);
            for (std::uint64_t node = 0; node != impl->counts.graph_nodes; ++node)
            {
                id_windows.advance(
                    checked_mul(node, sizeof(std::uint32_t), "node ID offset overflow"));
                const std::uint32_t old_id = node_ids[as_size(node, "node ID index")];
                if (static_cast<std::uint64_t>(old_id) >= profile_count)
                {
                    fail("temporary node profile ID");
                }
                node_ids[as_size(node, "node ID index")] = old_to_new[old_id];
            }
            id_windows.finish();
            id_mapping = ScratchMapping{};
            cardinality_mapping = ScratchMapping{};
            profile_mapping = ScratchMapping{};
            order_mapping = ScratchMapping{};
            remap_mapping = ScratchMapping{};
            canonical_cardinality_mapping = ScratchMapping{};
            canonical_profile_mapping = ScratchMapping{};
            impl->cardinalities = std::move(canonical_cardinality_file);
            impl->profiles = std::move(canonical_profile_file);
            return Prepared(std::move(impl));
        }

        CanonicalNameNamespaceAuthority
        make_canonical_name_namespace_authority(const gfa_wide::Graph &graph,
                                                const BuildOptions &options)
        {
            const std::uint64_t named_nodes = graph.named_node_count();
            const bool identity = graph.node_count() == 0u || (graph.has_numeric_node_names() &&
                                                               named_nodes == graph.node_count());
            std::unique_ptr<secure_temp::PrivateDirectory> directory;
            if (!identity)
            {
                if (options.scratch_directory.empty())
                {
                    fail("standalone canonical namespace needs scratch");
                }
                directory = std::make_unique<secure_temp::PrivateDirectory>(
                    options.scratch_directory, "BUBBLEFINDER_HAPPOSTS_SCRATCH_DIR");
                const std::uint64_t representative_bytes =
                    checked_mul(graph.node_count(), sizeof(std::uint64_t),
                                "standalone alias representative size overflow");
                const std::uint64_t table_bytes =
                    graph.has_numeric_node_names()
                        ? 0u
                        : checked_mul(hash_capacity(named_nodes), sizeof(NameSlot),
                                      "standalone name hash size overflow");
                admit_scratch(*directory,
                              checked_sum({representative_bytes, table_bytes},
                                          "standalone alias scratch admission overflow"),
                              graph.has_numeric_node_names() ? 1u : 2u,
                              options.scratch_reserve_bytes, "standalone canonical-name grouping");
            }
            AliasLayout aliases = build_alias_layout(graph, directory.get(), true);
            CanonicalNamespaceColumns columns = aliases.take_namespace_columns();
            aliases.set_identity(0u);
            auto impl = std::make_unique<CanonicalNameNamespaceAuthority::Impl>();
            impl->source_identity = &graph;
            impl->columns = std::move(columns);
            return CanonicalNameNamespaceAuthority(std::move(impl));
        }

        struct Prepared::SiblingBinding
        {
            Sha256Digest digest_{};
            Sha256Digest grouping_eligibility_digest_{};
            const gfa_wide::Graph *source_identity_ = nullptr;
            std::uint64_t graph_nodes_ = 0;
            std::uint64_t physical_records_ = 0;
            std::uint64_t source_steps_ = 0;
            std::uint64_t logical_groups_ = 0;
            std::uint64_t eligible_groups_ = 0;
            std::uint64_t excluded_groups_ = 0;
            std::uint32_t version_ = 0;
            std::uint32_t grouping_policy_ = 0;
            std::uint32_t eligibility_policy_ = 0;
            logical_haplotypes::EligibilityProvenance eligibility_provenance_ =
                logical_haplotypes::EligibilityProvenance::Unknown;
        };

        void Prepared::write(std::ostream &out, const GlobalNodeNamesReceipt &names,
                             const GlobalHaplotypesReceipt *haplotypes) const
        {
            if (haplotypes == nullptr)
            {
                write_bound(out, names, nullptr);
                return;
            }
            SiblingBinding binding;
            binding.digest_ = haplotypes->digest_;
            binding.source_identity_ = haplotypes->source_identity_;
            binding.graph_nodes_ = haplotypes->graph_nodes_;
            binding.physical_records_ = haplotypes->physical_records_;
            binding.source_steps_ = haplotypes->source_steps_;
            binding.version_ = haplotypes->version_;
            binding.grouping_policy_ = grouping_sample_haplotype_first_v1;
            binding.eligibility_policy_ = eligibility_fragment_and_v1;
            binding.eligibility_provenance_ = haplotypes->eligibility_provenance_;
            write_bound(out, names, &binding);
        }

        void Prepared::write(std::ostream &out, const GlobalNodeNamesReceipt &names,
                             const GlobalHaplotypesV3Receipt &haplotypes) const
        {
            SiblingBinding binding;
            binding.digest_ = haplotypes.digest_;
            binding.grouping_eligibility_digest_ = haplotypes.grouping_eligibility_digest_;
            binding.source_identity_ = haplotypes.source_identity_;
            binding.graph_nodes_ = haplotypes.graph_nodes_;
            binding.physical_records_ = haplotypes.counts_.physical_records;
            binding.source_steps_ = haplotypes.counts_.source_steps;
            binding.logical_groups_ = haplotypes.counts_.logical_groups;
            binding.eligible_groups_ = haplotypes.counts_.eligible_groups;
            binding.excluded_groups_ = haplotypes.counts_.excluded_groups;
            binding.version_ = embedded_globhaps_v3_version;
            binding.grouping_policy_ = haplotypes.grouping_policy_;
            binding.eligibility_policy_ = haplotypes.eligibility_policy_;
            write_bound(out, names, &binding);
        }

        void Prepared::write_bound(std::ostream &out, const GlobalNodeNamesReceipt &names,
                                   const SiblingBinding *haplotypes) const
        {
            if (impl_ == nullptr)
                fail("write moved-from prepared section");
            const bool expected_globhaps = impl_->counts.physical_records != 0;
            if (impl_->topology == nullptr ||
                impl_->topology->source_identity_ != impl_->source_identity ||
                impl_->topology->graph_nodes_ != impl_->counts.graph_nodes ||
                impl_->topology->physical_records_ != impl_->counts.physical_records ||
                impl_->topology->source_steps_ != impl_->counts.source_steps)
            {
                fail("topology receipt binding");
            }
            if (names.source_identity_ != impl_->source_identity ||
                names.graph_nodes_ != impl_->counts.graph_nodes)
            {
                fail("GLOBNAM receipt binding");
            }
            if ((haplotypes != nullptr) != expected_globhaps)
            {
                fail("GLOBHAPS receipt presence");
            }
            if (haplotypes != nullptr)
            {
                const bool inline_gfa = haplotypes->version_ == explicit_globhaps_v2_version ||
                                        haplotypes->version_ == explicit_globhaps_v4_version;
                const bool embedded_v3 = haplotypes->version_ == embedded_globhaps_v3_version;
                if ((!inline_gfa && !embedded_v3) ||
                    haplotypes->source_identity_ != impl_->source_identity ||
                    haplotypes->graph_nodes_ != impl_->counts.graph_nodes ||
                    haplotypes->physical_records_ != impl_->counts.physical_records ||
                    haplotypes->source_steps_ != impl_->counts.source_steps ||
                    haplotypes->grouping_policy_ != impl_->grouping_policy ||
                    haplotypes->eligibility_policy_ != impl_->eligibility_policy ||
                    (inline_gfa &&
                     (impl_->evidence_kind != EvidenceKind::inline_v2 ||
                      haplotypes->eligibility_provenance_ !=
                          logical_haplotypes::EligibilityProvenance::ExplicitSource)) ||
                    (embedded_v3 &&
                     (impl_->evidence_kind != EvidenceKind::embedded_gbwt_v3 ||
                      haplotypes->logical_groups_ != impl_->counts.logical_groups ||
                      haplotypes->eligible_groups_ != impl_->counts.eligible_groups ||
                      haplotypes->excluded_groups_ != impl_->counts.excluded_groups ||
                      haplotypes->grouping_eligibility_digest_ !=
                          impl_->grouping_eligibility_digest)))
                {
                    fail("GLOBHAPS receipt binding or provenance");
                }
            }
            if (impl_->encoding == Encoding::profile_dict64 &&
                (haplotypes == nullptr || is_zero_digest(names.digest_) ||
                 is_zero_digest(haplotypes->digest_)))
            {
                fail("PROFILE_DICT64 requires nonzero sibling fingerprints");
            }
            const std::streampos start = out.tellp();
            if (start == std::streampos(-1))
                fail("seekable output is required");
            const std::streamoff start_offset = start;
            if (start_offset < 0)
                fail("negative output position");
            const std::uint64_t absolute_start = static_cast<std::uint64_t>(start_offset);
            const std::uint64_t absolute_header =
                align64(checked_add(absolute_start, preamble_bytes, "header position overflow"));
            const std::uint64_t header_offset = absolute_header - absolute_start;

            std::uint64_t node_ids_offset = 0;
            std::uint64_t node_ids_bytes = 0;
            std::uint64_t cardinalities_offset = 0;
            std::uint64_t cardinalities_bytes = 0;
            std::uint64_t profile_words_offset = 0;
            std::uint64_t profile_words_bytes = 0;
            std::uint64_t total_bytes =
                checked_add(header_offset, disk_header_bytes, "EMPTY output size overflow");
            if (impl_->encoding == Encoding::profile_dict64)
            {
                node_ids_offset = total_bytes;
                node_ids_bytes = impl_->node_ids.size();
                const std::uint64_t cardinality_from_header = align64(
                    checked_add(disk_header_bytes, node_ids_bytes, "node ID output end overflow"));
                cardinalities_offset = checked_add(header_offset, cardinality_from_header,
                                                   "cardinality output offset overflow");
                cardinalities_bytes = impl_->cardinalities.size();
                const std::uint64_t profile_from_header =
                    align64(checked_add(cardinality_from_header, cardinalities_bytes,
                                        "cardinality output end overflow"));
                profile_words_offset = checked_add(header_offset, profile_from_header,
                                                   "profile output offset overflow");
                profile_words_bytes = impl_->profiles.size();
                total_bytes = checked_add(profile_words_offset, profile_words_bytes,
                                          "profile output end overflow");
            }

            std::array<std::uint8_t, preamble_bytes> preamble{};
            std::memcpy(preamble.data(), magic.data(), magic.size());
            put_u32(preamble, 8, format_version);
            put_u32(preamble, 12, preamble_bytes);
            put_u64(preamble, 16, header_offset);
            put_u64(preamble, 24, total_bytes);

            std::array<std::uint8_t, disk_header_bytes> header{};
            std::memcpy(header.data(), magic.data(), magic.size());
            put_u32(header, 8, format_version);
            put_u32(header, 12, disk_header_bytes);
            put_u32(header, 16, static_cast<std::uint32_t>(impl_->encoding));
            // Only set once names and haplotypes are known to come from the same graph
            // Readers that map the file trust this flag and skip the slow edge and path check
            std::uint32_t flags = exact_payload_fingerprints_flag | canonical_name_union_flag |
                                  topology_validated_flag;
            if (haplotypes != nullptr)
                flags |= has_globhaps_flag;
            put_u32(header, 20, flags);
            put_u64(header, 24, total_bytes);
            put_u64(header, 32, impl_->counts.graph_nodes);
            put_u64(header, 40, impl_->counts.physical_records);
            put_u64(header, 48, impl_->counts.source_steps);
            put_u64(header, 56, impl_->counts.logical_groups);
            put_u64(header, 64, impl_->counts.eligible_groups);
            put_u64(header, 72, impl_->counts.excluded_groups);
            put_u64(header, 80, impl_->counts.words_per_profile);
            put_u64(header, 88, impl_->counts.profile_count);
            put_u64(header, 96, impl_->counts.canonical_names);
            put_u64(header, 104, impl_->counts.aliased_ordinals);
            put_u64(header, 112, node_ids_offset);
            put_u64(header, 120, node_ids_bytes);
            put_u64(header, 128, cardinalities_offset);
            put_u64(header, 136, cardinalities_bytes);
            put_u64(header, 144, profile_words_offset);
            put_u64(header, 152, profile_words_bytes);
            put_u32(header, 160, impl_->grouping_policy);
            put_u32(header, 164, impl_->eligibility_policy);
            put_u32(header, 168, name_exact_globname_union_v1);
            put_u32(header, 172, haplotypes != nullptr ? haplotypes->version_ : 0u);
            put_u32(header, 176, 4);
            put_u32(header, 180, 4);
            put_u32(header, 184, 8);
            put_u32(header, 188, impl_->profile_order_policy);
            Sha256Digest globhaps_digest{};
            if (haplotypes != nullptr)
                globhaps_digest = haplotypes->digest_;
            std::memcpy(header.data() + 192, globhaps_digest.data(), globhaps_digest.size());
            std::memcpy(header.data() + 224, names.digest_.data(), names.digest_.size());

            out.write(reinterpret_cast<const char *>(preamble.data()),
                      static_cast<std::streamsize>(preamble.size()));
            if (!out)
                fail("write haplotype postings preamble");
            write_zeros(out, header_offset - preamble_bytes);

            out.write(reinterpret_cast<const char *>(header.data()),
                      static_cast<std::streamsize>(header.size()));
            if (!out)
                fail("write haplotype postings header");
            if (impl_->encoding == Encoding::empty_implicit_zero)
                return;

            impl_->node_ids.write_prefix(out, node_ids_bytes);
            write_zeros(out, cardinalities_offset - checked_add(node_ids_offset, node_ids_bytes,
                                                                "node ID padding overflow"));
            impl_->cardinalities.write_prefix(out, cardinalities_bytes);
            write_zeros(out, profile_words_offset - checked_add(cardinalities_offset,
                                                                cardinalities_bytes,
                                                                "cardinality padding overflow"));
            impl_->profiles.write_prefix(out, profile_words_bytes);
            if (!out)
                fail("finish haplotype postings output");
        }

        namespace
        {

            template <class Writer>
            Sha256Digest write_and_sha256_impl(std::ostream &destination, Writer &&write_payload)
            {
                bfcore::Sha256 digest;
                HashingStreamBuffer buffer(destination, digest);
                std::ostream forwarding(&buffer);
                std::forward<Writer>(write_payload)(forwarding);
                forwarding.flush();
                if (!forwarding || !destination)
                {
                    fail("fingerprinted payload write");
                }
                return decode_sha256(digest.finish_hex());
            }

        }

        GlobalNodeNamesReceipt write_global_node_names_with_receipt(std::ostream &destination,
                                                                    const gfa_wide::Graph &graph)
        {
            const Sha256Digest digest = write_and_sha256_impl(
                destination, [&](std::ostream &out)
                { spqr_partition_index::write_global_node_names(out, graph); });
            if (is_zero_digest(digest))
                fail("zero GLOBNAM serializer digest");
            return GlobalNodeNamesReceipt(digest, graph.node_count(), &graph);
        }

        GlobalNodeNamesReceipt write_global_node_names_with_receipt(std::ostream &destination,
                                                                    const gfa_wide::Graph &graph,
                                                                    const Prepared &prepared)
        {
            if (prepared.impl_ == nullptr || prepared.impl_->source_identity != &graph ||
                prepared.impl_->counts.graph_nodes != graph.node_count() ||
                prepared.impl_->topology == nullptr)
            {
                fail("GLOBNAM serializer source binding");
            }
            return write_global_node_names_with_receipt(destination, graph);
        }

        GlobalNodeNamesReceipt
        write_global_node_names_with_receipt(std::ostream &destination,
                                             const gfa_wide::Graph &graph,
                                             CanonicalNameNamespaceAuthority &authority)
        {
            if (authority.impl_ == nullptr || authority.impl_->source_identity != &graph ||
                authority.impl_->globnam_bound ||
                authority.impl_->columns.graph_nodes != graph.node_count() ||
                !authority.impl_->columns.sealed())
            {
                fail("standalone GLOBNAM namespace authority binding");
            }
            GlobalNodeNamesReceipt receipt =
                write_global_node_names_with_receipt(destination, graph);
            if (receipt.graph_nodes() != authority.impl_->columns.graph_nodes ||
                is_zero_digest(receipt.digest()))
            {
                fail("standalone GLOBNAM namespace receipt");
            }
            authority.impl_->globnam_digest = receipt.digest();
            authority.impl_->globnam_bound = true;
            return receipt;
        }

        GlobalHaplotypesReceipt
        write_global_haplotypes_v2_with_receipt(std::ostream &destination,
                                                const gfa_wide::Graph &graph,
                                                const Prepared &prepared, std::uint32_t workers)
        {
            if (prepared.impl_ == nullptr || prepared.impl_->source_identity != &graph ||
                prepared.impl_->topology == nullptr ||
                prepared.impl_->counts.graph_nodes != graph.node_count() ||
                prepared.impl_->counts.physical_records != graph.haplotype_paths.size() ||
                prepared.impl_->counts.source_steps != graph.haplotype_steps.size() ||
                prepared.impl_->counts.physical_records == 0)
            {
                fail("GLOBHAPS v2 serializer source binding");
            }
            if (workers == 0u)
                fail("GLOBHAPS v2 serializer workers");
            (void)workers;
            const Sha256Digest digest = write_and_sha256_impl(
                destination, [&](std::ostream &out)
                { spqr_partition_index::write_global_haplotypes(out, graph); });
            return GlobalHaplotypesReceipt(digest, graph.node_count(), graph.haplotype_paths.size(),
                                           graph.haplotype_steps.size(),
                                           explicit_globhaps_v2_version, &graph);
        }

        GlobalHaplotypesReceipt write_global_haplotypes_with_receipt(std::ostream &destination,
                                                                     const gfa_wide::Graph &graph,
                                                                     const Prepared &prepared,
                                                                     std::uint32_t workers)
        {
            if (prepared.impl_ == nullptr || prepared.impl_->source_identity != &graph ||
                prepared.impl_->topology == nullptr ||
                prepared.impl_->counts.graph_nodes != graph.node_count() ||
                prepared.impl_->counts.physical_records != graph.haplotype_paths.size() ||
                prepared.impl_->counts.source_steps != graph.haplotype_steps.size() ||
                prepared.impl_->counts.physical_records == 0)
            {
                fail("GLOBHAPS serializer source binding");
            }
            if (workers == 0u)
                fail("GLOBHAPS serializer workers");
            const bool packed = spqr_partition_index::can_write_global_haplotypes_v4(graph);
            const Sha256Digest digest = write_and_sha256_impl(
                destination,
                [&](std::ostream &out)
                {
                    if (packed)
                    {
                        spqr_partition_index::write_global_haplotypes_v4(out, graph, workers);
                    }
                    else
                    {
                        spqr_partition_index::write_global_haplotypes(out, graph, workers);
                    }
                });
            return GlobalHaplotypesReceipt(
                digest, graph.node_count(), graph.haplotype_paths.size(),
                graph.haplotype_steps.size(),
                packed ? explicit_globhaps_v4_version : explicit_globhaps_v2_version, &graph);
        }

        struct private_detail::StreamingGlobalHaplotypesV4::Impl
        {
            std::ostream &destination;
            bfcore::Sha256 hash;
            HashingStreamBuffer hash_buffer;
            std::ostream forwarding;
            GlobalHaplotypesV4StreamEncoder encoder;
            Sha256Digest digest{};
            std::uint64_t nodes = 0, edges = 0, records = 0, steps = 0, numeric_base = 0;
            gfa_wide::NodeNameMode name_mode = gfa_wide::NodeNameMode::stored;
            const std::uint64_t *name_offsets = nullptr;
            const char *name_bytes = nullptr;
            std::size_t name_offset_count = 0, name_byte_count = 0;
            const std::uint64_t *lengths = nullptr;
            const std::uint8_t *length_known = nullptr;
            bool begun = false, done = false, failed = false;
            Impl(std::ostream &out, std::uint32_t workers)
                : destination(out), hash_buffer(out, hash), forwarding(&hash_buffer),
                  encoder(forwarding, workers)
            {
            }
        };

        private_detail::StreamingGlobalHaplotypesV4::StreamingGlobalHaplotypesV4(
            std::ostream &out, std::uint32_t workers)
            : impl_(std::make_unique<Impl>(out, workers))
        {
        }
        private_detail::StreamingGlobalHaplotypesV4::~StreamingGlobalHaplotypesV4() = default;

        bool private_detail::StreamingGlobalHaplotypesV4::can_write(
            const gfa_wide::Graph &graph) noexcept
        {
            return can_write_global_haplotypes_v4(graph);
        }

        bool private_detail::StreamingGlobalHaplotypesV4::begin(
            const gfa_wide::Graph &graph, const std::vector<gfa_wide::HaplotypePath> &paths,
            std::uint64_t source_steps)
        {
            auto &s = *impl_;
            if (s.begun || s.failed)
            {
                s.failed = true;
                fail("GLOBHAPS stream reused");
            }
            if (!can_write(graph))
                return false; // nothing written yet
            if (graph.node_count() == 0 || graph.node_bp_lengths.size() != graph.node_count() ||
                graph.node_bp_length_known.size() != graph.node_count())
                fail("GLOBHAPS stream graph identity columns");
            s.nodes = graph.node_count();
            s.edges = graph.edge_count();
            s.records = paths.size();
            s.steps = source_steps;
            s.name_mode = graph.node_name_mode;
            s.numeric_base = graph.dense_name_base;
            s.name_offsets = graph.node_name_offsets.data();
            s.name_bytes = graph.node_name_bytes.data();
            s.name_offset_count = graph.node_name_offsets.size();
            s.name_byte_count = graph.node_name_bytes.size();
            s.lengths = graph.node_bp_lengths.data();
            s.length_known = graph.node_bp_length_known.data();
            s.begun = true;
            try
            {
                s.encoder.begin(s.nodes, paths, source_steps);
            }
            catch (...)
            {
                s.failed = true;
                throw;
            }
            return true;
        }

        void private_detail::StreamingGlobalHaplotypesV4::step(std::uint64_t record,
                                                               std::uint64_t node,
                                                               std::uint8_t reverse)
        {
            auto &s = *impl_;
            if (!s.begun || s.done || s.failed)
            {
                s.failed = true;
                fail("GLOBHAPS stream step lifecycle");
            }
            try
            {
                s.encoder.step(record, node, reverse);
            }
            catch (...)
            {
                s.failed = true;
                throw;
            }
        }

        void private_detail::StreamingGlobalHaplotypesV4::steps(std::uint64_t record,
                                                                const std::uint64_t *nodes,
                                                                const std::uint8_t *reverse,
                                                                std::size_t count)
        {
            if (count == 0)
                return;
            auto &s = *impl_;
            if (!s.begun || s.done || s.failed)
            {
                s.failed = true;
                fail("GLOBHAPS stream step lifecycle");
            }
            try
            {
                s.encoder.steps(record, nodes, reverse, count);
            }
            catch (...)
            {
                s.failed = true;
                throw;
            }
        }

        void private_detail::StreamingGlobalHaplotypesV4::complete(std::uint64_t records,
                                                                   std::uint64_t source_steps)
        {
            auto &s = *impl_;
            if (!s.begun || s.done || s.failed)
            {
                s.failed = true;
                fail("GLOBHAPS stream completion lifecycle");
            }
            try
            {
                s.encoder.complete(records, source_steps);
                s.forwarding.flush();
                if (!s.forwarding || !s.destination)
                    fail("GLOBHAPS stream output");
                s.digest = decode_sha256(s.hash.finish_hex());
                s.done = true;
            }
            catch (...)
            {
                s.failed = true;
                throw;
            }
        }
        bool private_detail::StreamingGlobalHaplotypesV4::completed() const noexcept
        {
            return impl_->done && !impl_->failed && impl_->encoder.completed();
        }
        std::uint64_t private_detail::StreamingGlobalHaplotypesV4::source_steps() const noexcept
        {
            return completed() ? impl_->steps : 0u;
        }

        GlobalHaplotypesReceipt
        private_detail::StreamingGlobalHaplotypesV4::receipt(const gfa_wide::Graph &graph,
                                                             const Prepared &prepared) const
        {
            const auto &s = *impl_;
            if (!completed() || prepared.impl_ == nullptr ||
                prepared.impl_->source_identity != &graph || prepared.impl_->topology == nullptr ||
                prepared.impl_->counts.graph_nodes != s.nodes ||
                prepared.impl_->counts.physical_records != s.records ||
                prepared.impl_->counts.source_steps != s.steps || s.records == 0 ||
                graph.node_count() != s.nodes || graph.edge_count() != s.edges ||
                graph.node_name_mode != s.name_mode || graph.dense_name_base != s.numeric_base ||
                graph.node_name_offsets.data() != s.name_offsets ||
                graph.node_name_bytes.data() != s.name_bytes ||
                graph.node_name_offsets.size() != s.name_offset_count ||
                graph.node_name_bytes.size() != s.name_byte_count ||
                graph.node_bp_lengths.size() != s.nodes ||
                graph.node_bp_length_known.size() != s.nodes ||
                graph.node_bp_lengths.data() != s.lengths ||
                graph.node_bp_length_known.data() != s.length_known || is_zero_digest(s.digest))
                fail("GLOBHAPS stream final source binding");
            return GlobalHaplotypesReceipt(s.digest, s.nodes, s.records, s.steps,
                                           explicit_globhaps_v4_version, &graph);
        }

        GlobalHaplotypesV3Receipt write_global_haplotypes_v3_with_receipt(
            std::ostream &destination, const gfa_wide::Graph &graph, const gbwt::GBWT &source,
            const std::vector<haplotypes_v3::Record> &records,
            const embedded_gbwt::Receipt &hapgbwt,
            const spqr_haplotype_projection::ProjectionCapability &projection,
            const ExplicitEligibilityAuthority &eligibility)
        {
            projection.require_global_source(graph);
            projection.require_gbwt_source(source);
            hapgbwt.require_source(source);
            if (eligibility.impl_ == nullptr ||
                eligibility.impl_->evidence_kind != EvidenceKind::embedded_gbwt_v3 ||
                eligibility.impl_->source_identity != &graph ||
                eligibility.impl_->gbwt_source_identity != &source ||
                eligibility.impl_->counts.source_steps != 0 ||
                eligibility.impl_->projection_digest != projection.receipt().mapping_sha256 ||
                is_zero_digest(eligibility.impl_->grouping_eligibility_digest))
            {
                fail("GLOBHAPS v3 eligibility authority binding");
            }

            const auto &producer = hapgbwt.counts();
            const EligibilityCounts &authority = eligibility.impl_->counts;
            if ((producer.index_size & 1u) != 0u || producer.paths != authority.physical_records ||
                producer.metadata_paths != authority.physical_records ||
                authority.physical_records > std::numeric_limits<std::uint64_t>::max() / 2u ||
                producer.sequences != authority.physical_records * 2u ||
                source.size() != producer.index_size || source.sequences() != producer.sequences ||
                graph.node_count() != projection.receipt().global_ordinal_count ||
                graph.haplotype_steps.size() != 0u ||
                graph.haplotype_paths.size() != authority.physical_records ||
                records.size() != authority.physical_records ||
                hapgbwt.projection_digest().sha256 != projection.receipt().mapping_sha256 ||
                is_zero_digest(hapgbwt.digests().header_sha256) ||
                is_zero_digest(hapgbwt.digests().payload_sha256))
            {
                fail("GLOBHAPS v3 producer/count binding");
            }

            EligibilityCounts counts = authority;
            counts.source_steps = producer.index_size / 2u - authority.physical_records;
            const Sha256Digest digest = write_and_sha256_impl(
                destination,
                [&](std::ostream &out)
                {
                    haplotypes_v3::write_global_haplotypes_v3(out, graph.node_count(), records,
                                                              hapgbwt, projection);
                });
            if (is_zero_digest(digest))
            {
                fail("zero GLOBHAPS v3 serializer digest");
            }
            return GlobalHaplotypesV3Receipt(
                digest, graph.node_count(), counts, eligibility.impl_->grouping_eligibility_digest,
                eligibility.impl_->grouping_policy, eligibility.impl_->eligibility_policy, &graph);
        }

        bool is_zero_digest(const Sha256Digest &digest) noexcept
        {
            return std::all_of(digest.begin(), digest.end(),
                               [](std::uint8_t value) { return value == 0; });
        }

    }
}

namespace spqr_partition_index::top_view::writer
{

    CanonicalNameNamespaceStorage::CanonicalNameNamespaceStorage(
        haplotype_postings::CanonicalNameNamespaceAuthority &&authority)
    {
        if (!authority.valid() || authority.impl_ == nullptr)
        {
            throw std::runtime_error("cannot build TOPVIEW: invalid canonical namespace authority");
        }
        auto &source = *authority.impl_;
        global_node_count_ = source.columns.graph_nodes;
        canonical_name_count_ = source.columns.canonical_names;
        node_namespace_fingerprint_ = source.globnam_digest;
        if (source.columns.dense_deferred)
        {
            // Keep only the base and N. Readers compute names from them until materialize() builds the full arrays
            const std::uint64_t base = source.columns.dense_base;
            authority.impl_.reset();
            dense_ = dense_decimal_names::DenseDecimalNamespace(base, global_node_count_);
            if (canonical_name_count_ != global_node_count_ ||
                haplotype_postings::is_zero_digest(node_namespace_fingerprint_) ||
                !dense_.self_test())
            {
                throw std::runtime_error(
                    "cannot build TOPVIEW: dense-deferred namespace self-test");
            }
            mapped_singletons_ = true;
            std::cerr << "[spqri-names] dense_deferred_namespace=1 nodes=" << global_node_count_
                      << " base=" << base << " deferred_column_bytes=" << 8u * global_node_count_
                      << '\n';
            return;
        }
        alias_certificate_ = source.columns.alias_certificate;
        canonical_rank_by_global_raw_ = std::move(source.columns.canonical_rank_by_raw);
        alias_offsets_ = std::move(source.columns.alias_offsets);
        alias_raws_ = std::move(source.columns.alias_raws);
        alias_raws_u32_ = std::move(source.columns.alias_raws_u32);
        authority.impl_.reset();
        rank_column_.store(
            reinterpret_cast<const std::uint8_t *>(canonical_rank_by_global_raw_.data()),
            std::memory_order_relaxed);
        bind_owned_alias_raws();
        validate_full();
        // When there are as many names as nodes, each name has one node,
        // so the offsets are just 0..N and can be freed
        mapped_singletons_ = global_node_count_ == canonical_name_count_;
        if (mapped_singletons_)
            std::vector<std::uint64_t>().swap(alias_offsets_);
    }

    void CanonicalNameNamespaceStorage::materialize_dense_columns() const
    {
        // Runs once. Readers use the formulas until the tables are published
        // with a release store
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        const auto seconds_since = [](Clock::time_point point)
        { return std::chrono::duration<double>(Clock::now() - point).count(); };
        const std::uint64_t nodes = global_node_count_;
        if (!dense_.bound() || dense_.nodes() != nodes || canonical_name_count_ != nodes ||
            !mapped_singletons_ || !canonical_rank_by_global_raw_.empty() ||
            !alias_raws_u32_.empty() || !alias_raws_.empty() || !alias_offsets_.empty() ||
            rank_column_.load(std::memory_order_relaxed) != nullptr ||
            packed_raws_.load(std::memory_order_relaxed) != nullptr)
        {
            throw std::runtime_error("cannot build TOPVIEW: dense namespace materialization state");
        }
        const auto size = static_cast<std::size_t>(nodes);
        // Fill node ids in the sort order of their decimal names, then build the inverse map
        std::vector<std::uint32_t> raws(size);
        std::size_t next = 0u;
        bool overflow = false;
        dense_.for_each_raw_in_rank_order(
            [&](std::uint64_t raw)
            {
                if (next == size)
                {
                    overflow = true;
                    return;
                }
                raws[next++] = static_cast<std::uint32_t>(raw);
            });
        if (overflow || next != size)
        {
            throw std::runtime_error("cannot build TOPVIEW: dense namespace preorder count");
        }
        std::vector<std::uint32_t> ranks(size, std::numeric_limits<std::uint32_t>::max());
        for (std::size_t rank = 0u; rank != size; ++rank)
        {
            const std::uint32_t raw = raws[rank];
            if (raw >= nodes)
            {
                throw std::runtime_error("cannot build TOPVIEW: dense namespace preorder raw");
            }
            ranks[raw] = static_cast<std::uint32_t>(rank);
        }
        const double tables_seconds = seconds_since(started);
        const auto certificate_started = Clock::now();
        const haplotype_postings::Sha256Digest certificate =
            haplotype_postings::canonical_namespace_certificate(
                nodes, nodes, 0u,
                [&](std::uint64_t raw) { return ranks[static_cast<std::size_t>(raw)]; },
                [](std::uint64_t rank) { return rank; },
                [&](std::uint64_t rank) { return raws[static_cast<std::size_t>(rank)]; });
        if (haplotype_postings::is_zero_digest(certificate))
        {
            throw std::runtime_error("cannot build TOPVIEW: zero dense namespace certificate");
        }
        const double certificate_seconds = seconds_since(certificate_started);
        const auto validation_started = Clock::now();
        canonical_rank_by_global_raw_ = std::move(ranks);
        alias_raws_u32_ = std::move(raws);
        alias_certificate_ = certificate;
        validate_full();
        // Spot check the built tables against the formulas
        constexpr std::uint64_t samples = 65536u;
        for (std::uint64_t i = 0u; i <= samples; ++i)
        {
            const std::uint64_t index = i == samples ? nodes - 1u : i * (nodes - 1u) / samples;
            const std::uint64_t raw_at_rank = alias_raws_u32_[static_cast<std::size_t>(index)];
            if (dense_.unrank(index) != raw_at_rank || dense_.rank(raw_at_rank) != index ||
                canonical_rank_by_global_raw_[static_cast<std::size_t>(index)] !=
                    dense_.rank(index))
            {
                throw std::runtime_error(
                    "cannot build TOPVIEW: dense closed forms differ from tables");
            }
        }
        const double validation_seconds = seconds_since(validation_started);
        packed_raws_.store(reinterpret_cast<const std::uint8_t *>(alias_raws_u32_.data()),
                           std::memory_order_release);
        rank_column_.store(
            reinterpret_cast<const std::uint8_t *>(canonical_rank_by_global_raw_.data()),
            std::memory_order_release);
        std::cerr << "[spqri-names] dense_deferred_namespace_materialized=1 nodes=" << nodes
                  << " column_bytes=" << 8u * nodes << " in " << seconds_since(started)
                  << " s (tables " << tables_seconds << " s, certificate " << certificate_seconds
                  << " s, validation " << validation_seconds << " s)\n";
    }

}

// Reads the lists of haplotypes that visit each node from a mapped file and checks them.
namespace spqr_partition_index
{
    namespace haplotype_postings
    {
        namespace
        {

            constexpr std::uint64_t pre_off_version = 8;
            constexpr std::uint64_t pre_off_size = 12;
            constexpr std::uint64_t pre_off_header_offset = 16;
            constexpr std::uint64_t pre_off_total_bytes = 24;

            constexpr std::uint64_t off_version = 8;
            constexpr std::uint64_t off_header_bytes = 12;
            constexpr std::uint64_t off_encoding = 16;
            constexpr std::uint64_t off_flags = 20;
            constexpr std::uint64_t off_total_bytes = 24;
            constexpr std::uint64_t off_graph_nodes = 32;
            constexpr std::uint64_t off_physical_records = 40;
            constexpr std::uint64_t off_source_steps = 48;
            constexpr std::uint64_t off_logical_groups = 56;
            constexpr std::uint64_t off_eligible_groups = 64;
            constexpr std::uint64_t off_excluded_groups = 72;
            constexpr std::uint64_t off_words_per_profile = 80;
            constexpr std::uint64_t off_profile_count = 88;
            constexpr std::uint64_t off_canonical_names = 96;
            constexpr std::uint64_t off_aliased_ordinals = 104;
            constexpr std::uint64_t off_node_ids_offset = 112;
            constexpr std::uint64_t off_node_ids_bytes = 120;
            constexpr std::uint64_t off_cardinalities_offset = 128;
            constexpr std::uint64_t off_cardinalities_bytes = 136;
            constexpr std::uint64_t off_profile_words_offset = 144;
            constexpr std::uint64_t off_profile_words_bytes = 152;
            constexpr std::uint64_t off_grouping_policy = 160;
            constexpr std::uint64_t off_eligibility_policy = 164;
            constexpr std::uint64_t off_name_policy = 168;
            constexpr std::uint64_t off_globhaps_version = 172;
            constexpr std::uint64_t off_id_width = 176;
            constexpr std::uint64_t off_cardinality_width = 180;
            constexpr std::uint64_t off_word_width = 184;
            constexpr std::uint64_t off_profile_order_policy = 188;
            constexpr std::uint64_t off_globhaps_fingerprint = 192;
            constexpr std::uint64_t off_globname_fingerprint = 224;

            [[noreturn]] void view_fail(const char *what)
            {
                throw std::runtime_error(std::string("invalid haplotype postings: ") + what);
            }

            void require_span(std::uint64_t whole, std::uint64_t offset, std::uint64_t bytes,
                              const char *what)
            {
                if (offset > whole || bytes > whole - offset)
                    view_fail(what);
            }

            void require_zero_bytes(const std::uint8_t *data, std::uint64_t size,
                                    std::uint64_t offset, std::uint64_t bytes, const char *what)
            {
                require_span(size, offset, bytes, what);
                for (std::uint64_t index = 0; index != bytes; ++index)
                {
                    if (data[static_cast<std::size_t>(offset + index)] != 0)
                    {
                        view_fail(what);
                    }
                }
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

            std::uint32_t load_u32(const std::uint32_t *values, std::uint64_t index) noexcept
            {
                std::uint32_t value = 0;
                std::memcpy(&value, values + static_cast<std::size_t>(index), sizeof(value));
                return value;
            }

            std::uint64_t profile_hash(const std::uint64_t *words, std::uint64_t count) noexcept
            {
                std::uint64_t hash = 1469598103934665603ull;
                for (std::uint64_t word = 0; word != count; ++word)
                {
                    std::uint64_t value = words[static_cast<std::size_t>(word)];
                    for (unsigned byte = 0; byte != 8; ++byte)
                    {
                        hash ^= static_cast<std::uint8_t>(value);
                        hash *= 1099511628211ull;
                        value >>= 8u;
                    }
                }
                return hash;
            }

            unsigned trailing_zeroes64(std::uint64_t value) noexcept
            {
#if defined(__GNUC__) || defined(__clang__)
                return static_cast<unsigned>(__builtin_ctzll(value));
#else
                unsigned count = 0;
                while ((value & 1u) == 0u)
                {
                    value >>= 1u;
                    ++count;
                }
                return count;
#endif
            }

        }

        std::uint64_t ProfileWords::at(std::uint64_t index) const
        {
            if (data == nullptr || index >= size)
            {
                throw std::out_of_range("haplotype postings profile word index");
            }
            return data[static_cast<std::size_t>(index)];
        }

        std::uint64_t PostingIdSpan::word_at(std::uint64_t index) const
        {
            if (words == nullptr || index >= word_count)
            {
                throw std::out_of_range("haplotype postings presence word index");
            }
            return words[static_cast<std::size_t>(index)];
        }

        std::uint64_t PostingIdSpan::at(std::uint64_t index) const
        {
            if (index >= size)
            {
                throw std::out_of_range("haplotype postings presence ordinal index");
            }
            std::uint64_t remaining = index;
            for (std::uint64_t word_index = 0u; word_index != word_count; ++word_index)
            {
                std::uint64_t word = word_at(word_index);
                const std::uint64_t count = popcount64(word);
                if (remaining >= count)
                {
                    remaining -= count;
                    continue;
                }
                while (remaining != 0u)
                {
                    word &= word - 1u;
                    --remaining;
                }
                const std::uint64_t ordinal = word_index * 64u + trailing_zeroes64(word);
                if (ordinal >= path_count)
                    view_fail("presence ordinal high bit");
                return ordinal;
            }
            view_fail("presence cardinality");
        }

        View View::bind(const std::uint8_t *data, std::uint64_t size,
                        std::uint64_t expected_graph_nodes)
        {
            if (!little_endian())
                view_fail("little-endian host required");
            if (data == nullptr ||
                size < static_cast<std::uint64_t>(preamble_bytes) + disk_header_bytes)
            {
                view_fail("truncated preamble/header");
            }
            if (std::memcmp(data, magic.data(), magic.size()) != 0 ||
                read_u32(data, size, pre_off_version, "preamble version") != format_version ||
                read_u32(data, size, pre_off_size, "preamble size") != preamble_bytes)
            {
                view_fail("unsupported preamble");
            }
            const std::uint8_t *const payload_data = data;
            const std::uint64_t payload_size = size;
            const std::uint64_t header_offset =
                read_u64(data, size, pre_off_header_offset, "header offset");
            if (read_u64(data, size, pre_off_total_bytes, "preamble total bytes") != payload_size ||
                header_offset < preamble_bytes ||
                header_offset >= preamble_bytes + section_alignment ||
                header_offset > payload_size - disk_header_bytes)
            {
                view_fail("preamble layout");
            }
            require_zero_bytes(payload_data, payload_size, preamble_bytes,
                               header_offset - preamble_bytes, "nonzero preamble padding");
            data = payload_data + static_cast<std::size_t>(header_offset);
            size = disk_header_bytes;
            if (reinterpret_cast<std::uintptr_t>(data) % section_alignment != 0)
            {
                view_fail("internal header is not 64-byte aligned");
            }
            if (std::memcmp(data, magic.data(), magic.size()) != 0 ||
                read_u32(data, size, off_version, "version") != format_version ||
                read_u32(data, size, off_header_bytes, "header size") != disk_header_bytes)
            {
                view_fail("unsupported header");
            }

            View view;
            view.data_ = payload_data;
            Header &header = view.header_;
            header.preamble_size = preamble_bytes;
            header.header_offset = header_offset;
            const std::uint32_t encoding = read_u32(data, size, off_encoding, "encoding");
            if (encoding > static_cast<std::uint32_t>(Encoding::profile_dict64))
            {
                view_fail("encoding");
            }
            header.encoding = static_cast<Encoding>(encoding);
            header.flags = read_u32(data, size, off_flags, "flags");
            if ((header.flags & ~known_flags) != 0 ||
                (header.flags & exact_payload_fingerprints_flag) == 0 ||
                (header.flags & canonical_name_union_flag) == 0 ||
                (header.flags & topology_validated_flag) == 0)
            {
                view_fail("flags");
            }
            header.total_bytes = read_u64(data, size, off_total_bytes, "total bytes");
            if (header.total_bytes != payload_size)
                view_fail("total bytes");

            Counts &counts = header.counts;
            counts.graph_nodes = read_u64(data, size, off_graph_nodes, "node count");
            counts.physical_records =
                read_u64(data, size, off_physical_records, "physical record count");
            counts.source_steps = read_u64(data, size, off_source_steps, "source step count");
            counts.logical_groups = read_u64(data, size, off_logical_groups, "logical group count");
            counts.eligible_groups =
                read_u64(data, size, off_eligible_groups, "eligible group count");
            counts.excluded_groups =
                read_u64(data, size, off_excluded_groups, "excluded group count");
            counts.words_per_profile =
                read_u64(data, size, off_words_per_profile, "profile word count");
            counts.profile_count = read_u64(data, size, off_profile_count, "profile count");
            counts.canonical_names =
                read_u64(data, size, off_canonical_names, "canonical name count");
            counts.aliased_ordinals =
                read_u64(data, size, off_aliased_ordinals, "aliased ordinal count");

            if (counts.graph_nodes != expected_graph_nodes ||
                counts.eligible_groups > counts.logical_groups ||
                counts.logical_groups > counts.physical_records ||
                counts.excluded_groups != counts.logical_groups - counts.eligible_groups ||
                counts.eligible_groups >
                    static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                view_fail("counts");
            }

            const bool has_globhaps = (header.flags & has_globhaps_flag) != 0;
            if (has_globhaps)
            {
                if (counts.physical_records == 0 || counts.logical_groups == 0 ||
                    counts.source_steps < counts.physical_records)
                {
                    view_fail("GLOBHAPS counts");
                }
            }
            else if (counts.physical_records != 0 || counts.source_steps != 0 ||
                     counts.logical_groups != 0 || counts.eligible_groups != 0 ||
                     counts.excluded_groups != 0)
            {
                view_fail("missing GLOBHAPS binding");
            }

            header.node_profile_ids_offset =
                read_u64(data, size, off_node_ids_offset, "node ID offset");
            header.node_profile_ids_bytes =
                read_u64(data, size, off_node_ids_bytes, "node ID bytes");
            header.cardinalities_offset =
                read_u64(data, size, off_cardinalities_offset, "cardinality offset");
            header.cardinalities_bytes =
                read_u64(data, size, off_cardinalities_bytes, "cardinality bytes");
            header.profile_words_offset =
                read_u64(data, size, off_profile_words_offset, "profile offset");
            header.profile_words_bytes =
                read_u64(data, size, off_profile_words_bytes, "profile bytes");

            header.grouping_policy = read_u32(data, size, off_grouping_policy, "grouping policy");
            header.eligibility_policy =
                read_u32(data, size, off_eligibility_policy, "eligibility policy");
            header.name_policy = read_u32(data, size, off_name_policy, "name policy");
            header.globhaps_version =
                read_u32(data, size, off_globhaps_version, "GLOBHAPS version");
            header.id_width = read_u32(data, size, off_id_width, "ID width");
            header.cardinality_width =
                read_u32(data, size, off_cardinality_width, "cardinality width");
            header.word_width = read_u32(data, size, off_word_width, "word width");
            header.profile_order_policy =
                read_u32(data, size, off_profile_order_policy, "profile order policy");
            const bool absent_policies =
                !has_globhaps && header.globhaps_version == 0u &&
                header.grouping_policy == grouping_sample_haplotype_first_v1 &&
                header.eligibility_policy == eligibility_fragment_and_v1;
            const bool inline_v2_policies =
                has_globhaps &&
                (header.globhaps_version == explicit_globhaps_v2_version ||
                 header.globhaps_version == explicit_globhaps_v4_version) &&
                header.grouping_policy == grouping_sample_haplotype_first_v1 &&
                header.eligibility_policy == eligibility_fragment_and_v1;
            const bool embedded_v3_policies =
                has_globhaps && header.globhaps_version == embedded_globhaps_v3_version &&
                (header.grouping_policy == grouping_gbwt_sample_phase_first_v1 ||
                 header.grouping_policy == grouping_gbwt_physical_singletons_v1) &&
                header.eligibility_policy == eligibility_gbwt_all_explicit_v1;
            if ((!absent_policies && !inline_v2_policies && !embedded_v3_policies) ||
                header.name_policy != name_exact_globname_union_v1 || header.id_width != 4 ||
                header.cardinality_width != 4 || header.word_width != 8 ||
                (header.profile_order_policy != profile_order_hash_bitmap_lex_v1 &&
                 header.profile_order_policy != profile_order_interned_v1))
            {
                view_fail("policies");
            }
            std::memcpy(header.globhaps_fingerprint.data(), data + off_globhaps_fingerprint,
                        header.globhaps_fingerprint.size());
            std::memcpy(header.globname_fingerprint.data(), data + off_globname_fingerprint,
                        header.globname_fingerprint.size());
            if (!has_globhaps && !is_zero_digest(header.globhaps_fingerprint))
            {
                view_fail("absent GLOBHAPS fingerprint");
            }

            if (header.encoding == Encoding::profile_dict64 &&
                (!has_globhaps || is_zero_digest(header.globhaps_fingerprint) ||
                 is_zero_digest(header.globname_fingerprint)))
            {
                view_fail("PROFILE_DICT64 sibling fingerprints");
            }

            if (header.encoding == Encoding::empty_implicit_zero)
            {
                if (counts.eligible_groups != 0 || counts.words_per_profile != 0 ||
                    counts.profile_count != 1 || counts.canonical_names != 0 ||
                    counts.aliased_ordinals != 0 || header.node_profile_ids_offset != 0 ||
                    header.node_profile_ids_bytes != 0 || header.cardinalities_offset != 0 ||
                    header.cardinalities_bytes != 0 || header.profile_words_offset != 0 ||
                    header.profile_words_bytes != 0 ||
                    payload_size != header_offset + disk_header_bytes)
                {
                    view_fail("EMPTY_IMPLICIT_ZERO layout");
                }
                return view;
            }

            if (counts.eligible_groups == 0 || counts.graph_nodes == 0 ||
                counts.words_per_profile !=
                    counts.eligible_groups / 64u + (counts.eligible_groups % 64u != 0u) ||
                counts.profile_count == 0 ||
                counts.profile_count >
                    static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1u ||
                counts.canonical_names == 0 || counts.canonical_names > counts.graph_nodes ||
                counts.profile_count >
                    checked_add(counts.canonical_names, 1u, "profile count bound") ||
                counts.aliased_ordinals != counts.graph_nodes - counts.canonical_names)
            {
                view_fail("PROFILE_DICT64 counts");
            }

            const std::uint64_t expected_ids_bytes =
                checked_mul(counts.graph_nodes, 4, "node ID size overflow");
            const std::uint64_t expected_cardinality_bytes =
                checked_mul(counts.profile_count, 4, "cardinality size overflow");
            const std::uint64_t expected_profile_bytes =
                checked_mul(checked_mul(counts.profile_count, counts.words_per_profile,
                                        "profile size overflow"),
                            8, "profile size overflow");
            const std::uint64_t expected_ids_offset =
                checked_add(header_offset, disk_header_bytes, "node ID offset overflow");
            const std::uint64_t cardinality_from_header =
                align64(checked_add(disk_header_bytes, expected_ids_bytes, "node ID end overflow"));
            const std::uint64_t expected_cardinality_offset =
                checked_add(header_offset, cardinality_from_header, "cardinality offset overflow");
            const std::uint64_t profile_from_header = align64(checked_add(
                cardinality_from_header, expected_cardinality_bytes, "cardinality end overflow"));
            const std::uint64_t expected_profile_offset =
                checked_add(header_offset, profile_from_header, "profile offset overflow");
            const std::uint64_t expected_total = checked_add(
                expected_profile_offset, expected_profile_bytes, "profile end overflow");
            if (header.node_profile_ids_offset != expected_ids_offset ||
                header.node_profile_ids_bytes != expected_ids_bytes ||
                header.cardinalities_offset != expected_cardinality_offset ||
                header.cardinalities_bytes != expected_cardinality_bytes ||
                header.profile_words_offset != expected_profile_offset ||
                header.profile_words_bytes != expected_profile_bytes ||
                expected_total != payload_size)
            {
                view_fail("PROFILE_DICT64 layout");
            }

            require_span(payload_size, header.node_profile_ids_offset,
                         header.node_profile_ids_bytes, "node ID span");
            require_span(payload_size, header.cardinalities_offset, header.cardinalities_bytes,
                         "cardinality span");
            require_span(payload_size, header.profile_words_offset, header.profile_words_bytes,
                         "profile span");
            require_zero_bytes(payload_data, payload_size, expected_ids_offset + expected_ids_bytes,
                               expected_cardinality_offset - expected_ids_offset -
                                   expected_ids_bytes,
                               "nonzero node ID padding");
            require_zero_bytes(payload_data, payload_size,
                               expected_cardinality_offset + expected_cardinality_bytes,
                               expected_profile_offset - expected_cardinality_offset -
                                   expected_cardinality_bytes,
                               "nonzero cardinality padding");
            const std::uint8_t *ids = payload_data + header.node_profile_ids_offset;
            const std::uint8_t *cardinalities = payload_data + header.cardinalities_offset;
            const std::uint8_t *words = payload_data + header.profile_words_offset;
            if (reinterpret_cast<std::uintptr_t>(ids) % section_alignment != 0 ||
                reinterpret_cast<std::uintptr_t>(cardinalities) % section_alignment != 0 ||
                reinterpret_cast<std::uintptr_t>(words) % section_alignment != 0)
            {
                view_fail("array alignment");
            }
            view.node_profile_ids_ = reinterpret_cast<const std::uint32_t *>(ids);
            view.cardinalities_ = reinterpret_cast<const std::uint32_t *>(cardinalities);
            view.profile_words_ = reinterpret_cast<const std::uint64_t *>(words);
            if (view.profile_cardinality_by_id(0) != 0)
            {
                view_fail("profile zero cardinality");
            }
            return view;
        }

        bool View::has_globhaps() const noexcept
        {
            return (header_.flags & has_globhaps_flag) != 0;
        }

        bool View::has_exact_payload_fingerprints() const noexcept
        {
            return (header_.flags & exact_payload_fingerprints_flag) != 0;
        }

        bool View::has_canonical_name_union() const noexcept
        {
            return (header_.flags & canonical_name_union_flag) != 0;
        }

        bool View::topology_validated() const noexcept
        {
            return (header_.flags & topology_validated_flag) != 0;
        }

        void View::require_valid() const
        {
            if (!valid())
                throw std::logic_error("haplotype postings view is not bound");
        }

        std::uint32_t View::profile_id(std::uint64_t graph_node) const
        {
            require_valid();
            if (graph_node >= header_.counts.graph_nodes)
            {
                throw std::out_of_range("haplotype postings graph node");
            }
            if (header_.encoding == Encoding::empty_implicit_zero)
                return 0;
            const std::uint32_t id = load_u32(node_profile_ids_, graph_node);
            if (static_cast<std::uint64_t>(id) >= header_.counts.profile_count)
            {
                view_fail("node profile ID");
            }
            return id;
        }

        std::uint32_t View::profile_cardinality_by_id(std::uint32_t profile_id) const
        {
            require_valid();
            if (static_cast<std::uint64_t>(profile_id) >= header_.counts.profile_count)
            {
                throw std::out_of_range("haplotype postings profile ID");
            }
            if (header_.encoding == Encoding::empty_implicit_zero)
                return 0;
            return load_u32(cardinalities_, profile_id);
        }

        std::uint32_t View::profile_cardinality(std::uint64_t graph_node) const
        {
            return profile_cardinality_by_id(profile_id(graph_node));
        }

        ProfileWords View::profile_words(std::uint32_t profile_id) const
        {
            require_valid();
            if (static_cast<std::uint64_t>(profile_id) >= header_.counts.profile_count)
            {
                throw std::out_of_range("haplotype postings profile ID");
            }
            if (header_.encoding == Encoding::empty_implicit_zero)
                return {};
            const std::uint64_t first =
                static_cast<std::uint64_t>(profile_id) * header_.counts.words_per_profile;
            return {profile_words_ + static_cast<std::size_t>(first),
                    header_.counts.words_per_profile};
        }

        ProfilePresenceView View::profile_presence(std::uint32_t profile_id) const
        {
            require_valid();
            if (static_cast<std::uint64_t>(profile_id) >= header_.counts.profile_count)
            {
                throw std::out_of_range("haplotype postings profile ID");
            }
            const std::uint64_t path_count = header_.counts.eligible_groups;
            if (header_.encoding == Encoding::empty_implicit_zero)
            {
                return {{nullptr, 0u, path_count, 0u}};
            }

            const ProfileWords profile = profile_words(profile_id);
            std::uint64_t observed = 0u;
            for (std::uint64_t word = 0u; word != profile.size; ++word)
            {
                observed += popcount64(profile.at(word));
            }
            const unsigned valid_last_bits = static_cast<unsigned>(path_count & 63u);
            if (profile.size != header_.counts.words_per_profile ||
                (valid_last_bits != 0u && profile.size != 0u &&
                 (profile.at(profile.size - 1u) >> valid_last_bits) != 0u) ||
                observed != profile_cardinality_by_id(profile_id) ||
                (profile_id == 0u && observed != 0u) || (profile_id != 0u && observed == 0u))
            {
                view_fail("profile presence validation");
            }
            return {{profile.data, profile.size, path_count, observed}};
        }

        Relation View::classify(std::uint64_t left, std::uint64_t right) const
        {
            const std::uint32_t left_id = profile_id(left);
            const std::uint32_t right_id = profile_id(right);
            if (left_id == 0 || right_id == 0)
                return Relation::unknown;
            return left_id == right_id ? Relation::iso : Relation::allo;
        }

        void View::validate_deep() const
        {
            require_valid();
            if (header_.encoding == Encoding::empty_implicit_zero)
                return;

            const std::uint64_t profile_count = header_.counts.profile_count;
            if (profile_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                view_fail("profile count does not fit preflight");
            }
            std::vector<std::uint8_t> referenced(static_cast<std::size_t>(profile_count), 0);
            referenced[0] = 1;
            for (std::uint64_t node = 0; node != header_.counts.graph_nodes; ++node)
            {
                const std::uint32_t id = profile_id(node);
                referenced[static_cast<std::size_t>(id)] = 1;
            }

            bool have_previous = false;
            std::uint64_t previous_hash = 0;
            std::uint32_t previous_id = 0;
            const unsigned valid_last_bits =
                static_cast<unsigned>(header_.counts.eligible_groups & 63u);
            const std::uint64_t high_mask =
                valid_last_bits == 0 ? 0 : ~((std::uint64_t{1} << valid_last_bits) - 1u);

            for (std::uint64_t id64 = 0; id64 != profile_count; ++id64)
            {
                const std::uint32_t id = static_cast<std::uint32_t>(id64);
                const ProfileWords words = profile_words(id);
                std::uint64_t cardinality = 0;
                for (std::uint64_t word = 0; word != words.size; ++word)
                {
                    const std::uint64_t value = words.data[static_cast<std::size_t>(word)];
                    if (word + 1 == words.size && (value & high_mask) != 0)
                    {
                        view_fail("profile high bits");
                    }
                    cardinality += popcount64(value);
                }
                if (cardinality != profile_cardinality_by_id(id) || (id == 0 && cardinality != 0) ||
                    (id != 0 && cardinality == 0) ||
                    (id != 0 && referenced[static_cast<std::size_t>(id)] == 0))
                {
                    view_fail("profile cardinality or reachability");
                }
                if (id != 0 && header_.profile_order_policy == profile_order_hash_bitmap_lex_v1)
                {
                    const std::uint64_t hash = profile_hash(words.data, words.size);
                    if (have_previous)
                    {
                        const ProfileWords previous = profile_words(previous_id);
                        const bool lex_less = std::lexicographical_compare(
                            previous.data, previous.data + static_cast<std::size_t>(previous.size),
                            words.data, words.data + static_cast<std::size_t>(words.size));
                        if (hash < previous_hash || (hash == previous_hash && !lex_less))
                        {
                            view_fail("noncanonical profile dictionary order");
                        }
                    }
                    have_previous = true;
                    previous_hash = hash;
                    previous_id = id;
                }
            }
        }

        void View::require_receipts(const GlobalNodeNamesReceipt &names,
                                    const GlobalHaplotypesReceipt *haplotypes) const
        {
            require_valid();
            if (names.graph_nodes() != header_.counts.graph_nodes ||
                names.digest() != header_.globname_fingerprint ||
                (haplotypes != nullptr) != has_globhaps())
            {
                view_fail("sibling payload receipt mismatch");
            }
            if (haplotypes != nullptr &&
                ((header_.globhaps_version != explicit_globhaps_v2_version &&
                  header_.globhaps_version != explicit_globhaps_v4_version) ||
                 header_.globhaps_version != haplotypes->version() ||
                 haplotypes->graph_nodes() != header_.counts.graph_nodes ||
                 haplotypes->physical_records() != header_.counts.physical_records ||
                 haplotypes->source_steps() != header_.counts.source_steps ||
                 haplotypes->eligibility_provenance() !=
                     logical_haplotypes::EligibilityProvenance::ExplicitSource ||
                 haplotypes->digest() != header_.globhaps_fingerprint))
            {
                view_fail("GLOBHAPS payload receipt mismatch");
            }
        }

        void View::require_receipts(const GlobalNodeNamesReceipt &names,
                                    const GlobalHaplotypesV3Receipt &haplotypes) const
        {
            require_valid();
            const EligibilityCounts &sibling = haplotypes.counts();
            if (!has_globhaps() || header_.globhaps_version != embedded_globhaps_v3_version ||
                names.graph_nodes() != header_.counts.graph_nodes ||
                names.digest() != header_.globname_fingerprint ||
                haplotypes.graph_nodes() != header_.counts.graph_nodes ||
                sibling.physical_records != header_.counts.physical_records ||
                sibling.source_steps != header_.counts.source_steps ||
                sibling.logical_groups != header_.counts.logical_groups ||
                sibling.eligible_groups != header_.counts.eligible_groups ||
                sibling.excluded_groups != header_.counts.excluded_groups ||
                haplotypes.digest() != header_.globhaps_fingerprint)
            {
                view_fail("GLOBHAPS v3 payload receipt mismatch");
            }
        }

        View bind_unique(const MappedOuterV4Index &outer)
        {
            const auto *section = outer.find_unique_section(haplotype_postings_section_type);
            if (section == nullptr)
            {
                throw std::runtime_error("partitioned index has no haplotype postings section");
            }
            const auto payload = outer.section_payload(*section);
            return View::bind(payload.data, payload.size, outer.global_counts().nodes);
        }

    }
}
