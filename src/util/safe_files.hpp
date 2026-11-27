// Safe file writing. Output goes to a private temporary file and is renamed only when complete, so a crash or a full
// disk never leaves a half written file. Reads refuse files bigger than expected, so a broken file cannot make the
// program allocate too much.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iosfwd>
#include <istream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

// Writes a file safely so a half written file never replaces the old one.
namespace atomic_output
{

    using StreamWriter = std::function<void(std::ostream &)>;
    using FileWriter = std::function<void(std::FILE *)>;

    // Write to a temp file in the same dir, then replace the target only when complete
    void write_stream(const std::string &path, const std::string &description,
                      const StreamWriter &writer);

    void write_file(const std::string &path, const std::string &description,
                    const FileWriter &writer);

}

// Publishes a file to its final name and never replaces an existing file.
#ifdef __linux__
#include <sys/syscall.h>
#endif

namespace bfcore
{
    namespace atomic_file_detail
    {

        // Without renameat2 flags, a hard link is just as atomic and never overwrites
        // Do not replace this with an exists check and a plain rename, because that races
        template <class RenameNoReplace>
        int publish_noreplace(const char *temporary, const char *target,
                              RenameNoReplace rename_noreplace) noexcept
        {
            if (rename_noreplace(temporary, target) == 0)
                return 0;
            const int error = errno;
            if (error != ENOSYS && error != EINVAL && error != EOPNOTSUPP)
                return -1;
            if (::link(temporary, target) != 0)
                return -1;
            // The file is already in place, so a failed cleanup must not undo it or let a retry overwrite it
            (void)::unlink(temporary);
            return 0;
        }

    }

    inline int publish_regular_file_noreplace(const char *temporary, const char *target) noexcept
    {
        return atomic_file_detail::publish_noreplace(
            temporary, target,
            [](const char *source, const char *destination) noexcept
            {
#if defined(__linux__) && defined(SYS_renameat2)
                return static_cast<int>(
                    ::syscall(SYS_renameat2, AT_FDCWD, source, AT_FDCWD, destination, 1u));
#else
                (void)source;
                (void)destination;
                errno = ENOSYS;
                return -1;
#endif
            });
    }

}

// Makes private temp directories and files that others cannot read.
namespace secure_temp
{

    struct CreatedFile
    {
        std::string name;
        std::string path;
        int fd = -1;
    };

    // All paths are relative to the final folder, and only that folder must be private
    // Rejects a symlink or a replaced folder. New files are created through its fd and never overwrite
    class PrivateDirectory
    {
      public:
        PrivateDirectory(const std::string &directory, const std::string &purpose)
            : purpose_(purpose)
        {
            std::string direct = directory.empty() ? "." : directory;
            while (direct.size() > 1 && direct.back() == '/')
                direct.pop_back();

            struct stat named
            {
            };
            if (::lstat(direct.c_str(), &named) != 0)
            {
                const int error = errno;
                throw std::runtime_error("cannot inspect " + purpose_ + " directory '" + direct +
                                         "': " + std::strerror(error));
            }
            if (S_ISLNK(named.st_mode))
            {
                throw std::runtime_error("unsafe " + purpose_ + " directory '" + direct +
                                         "': the direct directory is a symbolic link");
            }

            int flags = O_RDONLY;
#ifdef O_DIRECTORY
            flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
            flags |= O_NOFOLLOW;
#endif
            const int opened_fd = ::open(direct.c_str(), flags);
            if (opened_fd < 0)
            {
                const int error = errno;
                throw std::runtime_error("cannot open " + purpose_ + " directory '" + direct +
                                         "' without following links: " + std::strerror(error));
            }

            struct CloseOnFailure
            {
                int fd;
                ~CloseOnFailure()
                {
                    if (fd >= 0)
                        ::close(fd);
                }
            } close_on_failure{opened_fd};

            struct stat opened
            {
            };
            if (::fstat(opened_fd, &opened) != 0)
            {
                const int error = errno;
                throw std::runtime_error("cannot inspect opened " + purpose_ + " directory '" +
                                         direct + "': " + std::strerror(error));
            }
            if (!S_ISDIR(opened.st_mode) || opened.st_dev != named.st_dev ||
                opened.st_ino != named.st_ino)
            {
                throw std::runtime_error("unsafe " + purpose_ + " directory '" + direct +
                                         "': the direct directory changed while it was opened");
            }
            if (opened.st_uid != ::geteuid())
            {
                throw std::runtime_error(
                    "unsafe " + purpose_ + " directory '" + direct +
                    "': the direct directory is not owned by the effective user");
            }
            if ((opened.st_mode & (S_IWGRP | S_IWOTH)) != 0)
            {
                throw std::runtime_error("unsafe " + purpose_ + " directory '" + direct +
                                         "': the direct directory is writable by another uid");
            }

            using ResolvedPath = std::unique_ptr<char, decltype(&std::free)>;
            ResolvedPath resolved(::realpath(direct.c_str(), nullptr), &std::free);
            if (!resolved)
            {
                const int error = errno;
                throw std::runtime_error("cannot resolve opened " + purpose_ + " directory '" +
                                         direct + "': " + std::strerror(error));
            }
            struct stat canonical
            {
            };
            if (::lstat(resolved.get(), &canonical) != 0 || !S_ISDIR(canonical.st_mode) ||
                canonical.st_dev != opened.st_dev || canonical.st_ino != opened.st_ino)
            {
                throw std::runtime_error("unsafe " + purpose_ + " directory '" + direct +
                                         "': its canonical identity changed while it was opened");
            }

            path_.assign(resolved.get());
            fd_ = opened_fd;
            close_on_failure.fd = -1;
        }

        ~PrivateDirectory()
        {
            if (fd_ >= 0)
                ::close(fd_);
        }

        PrivateDirectory(const PrivateDirectory &) = delete;
        PrivateDirectory &operator=(const PrivateDirectory &) = delete;

        PrivateDirectory(PrivateDirectory &&other) noexcept
            : path_(std::move(other.path_)), purpose_(std::move(other.purpose_)), fd_(other.fd_)
        {
            other.fd_ = -1;
        }

        PrivateDirectory &operator=(PrivateDirectory &&other) noexcept
        {
            if (this == &other)
                return *this;
            if (fd_ >= 0)
                ::close(fd_);
            path_ = std::move(other.path_);
            purpose_ = std::move(other.purpose_);
            fd_ = other.fd_;
            other.fd_ = -1;
            return *this;
        }

        const std::string &path() const { return path_; }
        int fd() const { return fd_; }

        std::string child_path(const std::string &name) const
        {
            return path_ + (path_ == "/" ? "" : "/") + name;
        }

        int open_named_exclusive(const std::string &name, mode_t mode = 0600) const
        {
            if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos)
            {
                throw std::runtime_error("invalid descriptor-relative file name for " + purpose_);
            }
            int flags = O_RDWR | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
            flags |= O_NOFOLLOW;
#endif
            return ::openat(fd_, name.c_str(), flags, mode);
        }

        CreatedFile create_temp(const std::string &prefix, const std::string &suffix) const
        {
            static std::atomic<std::uint64_t> sequence{0};
            const auto tick = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            for (std::uint64_t attempt = 0; attempt < 256; ++attempt)
            {
                const std::uint64_t ticket = sequence.fetch_add(1, std::memory_order_relaxed);
                char token[96];
                std::snprintf(token, sizeof(token), "%llx-%llx-%llx-%llx",
                              static_cast<unsigned long long>(::getpid()),
                              static_cast<unsigned long long>(tick),
                              static_cast<unsigned long long>(ticket),
                              static_cast<unsigned long long>(attempt));
                const std::string name = prefix + token + suffix;
                const int created = open_named_exclusive(name);
                if (created >= 0)
                    return CreatedFile{name, child_path(name), created};
                const int error = errno;
                if (error == EEXIST)
                    continue;
                throw std::runtime_error("cannot create private file for " + purpose_ + " in '" +
                                         path_ + "': " + std::strerror(error));
            }
            throw std::runtime_error("cannot allocate a unique private file for " + purpose_ +
                                     " in '" + path_ + "'");
        }

      private:
        std::string path_;
        std::string purpose_;
        int fd_ = -1;
    };

    // Accepts only dirs other users cannot change. Sticky dirs are fine, other shared dirs fail.
    // A process of the same user can still change files here
    inline std::string trusted_directory(const std::string &directory, const std::string &purpose)
    {
        // Parent folders are often shared and group writable, so checking them would reject a good TMPDIR
        // Only the last folder must belong to us and not be shared
        PrivateDirectory direct(directory, purpose);
        if (::access(direct.path().c_str(), W_OK | X_OK) != 0)
        {
            const int error = errno;
            throw std::runtime_error("cannot use " + purpose + " directory '" + direct.path() +
                                     "': " + std::strerror(error));
        }
        return direct.path();
    }

    inline std::string temporary_directory()
    {
        const char *configured = std::getenv("TMPDIR");
        if (configured != nullptr && *configured != '\0')
        {
            return trusted_directory(configured, "TMPDIR");
        }
        return trusted_directory("/tmp", "default temporary");
    }

    inline std::string path_pattern(const std::string &directory, const char *prefix)
    {
        std::string pattern = directory;
        if (!pattern.empty() && pattern.back() != '/')
            pattern.push_back('/');
        pattern += prefix;
        pattern += "XXXXXX";
        return pattern;
    }

}

// Checks that a path is a regular file before it is published.
namespace bfcore
{
    namespace regular_publication_detail
    {

        // Try a link and a sync in the real output folder before the long solve
        template <class Link, class Sync>
        void verify(const secure_temp::PrivateDirectory &directory, Link link, Sync sync)
        {
            struct Probe
            {
                const secure_temp::PrivateDirectory &directory;
                secure_temp::CreatedFile file;
                ~Probe()
                {
                    if (file.fd >= 0)
                        ::close(file.fd);
                    if (!file.name.empty())
                        ::unlinkat(directory.fd(), file.name.c_str(), 0);
                }
            } source{directory, directory.create_temp(".bf-publication-probe-", ".source")},
                target{directory, directory.create_temp(".bf-publication-probe-", ".target")};
            const auto fail = [](const char *operation)
            {
                const int error = errno;
                throw std::runtime_error(
                    std::string("regular-file publication capability check: ") + operation + ": " +
                    std::strerror(error));
            };
            constexpr char payload[] = "bubblefinder publication probe\n";
            std::size_t offset = 0;
            while (offset < sizeof(payload) - 1)
            {
                const auto count =
                    ::write(source.file.fd, payload + offset, sizeof(payload) - 1 - offset);
                if (count < 0 && errno == EINTR)
                    continue;
                if (count <= 0)
                    fail("write private file");
                offset += static_cast<std::size_t>(count);
            }
            if (sync(source.file.fd) != 0)
                fail("fsync private file");
            struct stat original
            {
            }, existing{}, after{};
            if (::fstat(source.file.fd, &original) != 0 || ::fstat(target.file.fd, &existing) != 0)
                fail("inspect private files");
            const auto same_inode = [](const struct stat &first, const struct stat &second)
            {
                return S_ISREG(second.st_mode) && first.st_dev == second.st_dev &&
                       first.st_ino == second.st_ino && first.st_size == second.st_size;
            };
            if (link(directory.fd(), source.file.name.c_str(), directory.fd(),
                     target.file.name.c_str(), 0) == 0 ||
                errno != EEXIST)
                throw std::runtime_error(
                    "regular-file publication capability check: existing target not rejected");
            if (::fstatat(directory.fd(), target.file.name.c_str(), &after, AT_SYMLINK_NOFOLLOW) !=
                    0 ||
                !same_inode(existing, after))
                throw std::runtime_error(
                    "regular-file publication capability check: existing target changed");
            if (::unlinkat(directory.fd(), target.file.name.c_str(), 0) != 0)
                fail("remove private placeholder");
            if (link(directory.fd(), source.file.name.c_str(), directory.fd(),
                     target.file.name.c_str(), 0) != 0)
                fail("link complete file without replacement");
            if (::fstatat(directory.fd(), target.file.name.c_str(), &after, AT_SYMLINK_NOFOLLOW) !=
                    0 ||
                !same_inode(original, after))
                throw std::runtime_error(
                    "regular-file publication capability check: published inode differs");
            if (link(directory.fd(), source.file.name.c_str(), directory.fd(),
                     target.file.name.c_str(), 0) == 0 ||
                errno != EEXIST)
                throw std::runtime_error(
                    "regular-file publication capability check: repeated link not rejected");
            if (sync(directory.fd()) != 0)
                fail("fsync publication directory");
            if (::unlinkat(directory.fd(), target.file.name.c_str(), 0) != 0)
                fail("remove private link");
            target.file.name.clear();
            if (::unlinkat(directory.fd(), source.file.name.c_str(), 0) != 0)
                fail("remove private source");
            source.file.name.clear();
            if (sync(directory.fd()) != 0)
                fail("fsync probe cleanup");
        }

    }

    inline void require_regular_file_publication(const secure_temp::PrivateDirectory &directory)
    {
        regular_publication_detail::verify(directory, ::linkat, ::fsync);
    }

}

// Temp space counters for one request. Counts logical file sizes, not disk blocks
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

namespace bfcore::temporary_space
{
    struct Snapshot
    {
        std::uint64_t disk = 0, disk_peak = 0, ram = 0, ram_peak = 0, sequence = 0;
        bool valid = true;
    };
    struct Entry
    {
        std::uint64_t bytes;
        int fd;
        bool ram;
    };
    struct State
    {
        std::mutex mutex;
        std::map<std::uint64_t, Entry> entries;
        std::uint64_t next = 0;
        Snapshot sample;

        void refresh() noexcept
        {
            std::uint64_t disk = 0, ram = 0;
            for (auto &item : entries)
            {
                auto &entry = item.second;
                if (entry.fd >= 0)
                {
                    struct stat info
                    {
                    };
                    if (::fstat(entry.fd, &info) != 0 || info.st_size < 0)
                    {
                        sample.valid = false;
                    }
                    else
                    {
                        // The given size also counts stdio bytes not flushed yet
                        entry.bytes =
                            std::max(entry.bytes, static_cast<std::uint64_t>(info.st_size));
                    }
                }
                auto &sum = entry.ram ? ram : disk;
                if (entry.bytes > std::numeric_limits<std::uint64_t>::max() - sum)
                {
                    sample.valid = false;
                }
                else
                {
                    sum += entry.bytes;
                }
            }
            if (disk != sample.disk || ram != sample.ram)
                ++sample.sequence;
            sample.disk = disk;
            sample.ram = ram;
            sample.disk_peak = std::max(sample.disk_peak, disk);
            sample.ram_peak = std::max(sample.ram_peak, ram);
        }
    };
    inline std::atomic<bool> enabled{false};
    inline State &state()
    {
        static State value;
        return value;
    }
    inline void begin()
    {
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.entries.empty())
            throw std::logic_error("temporary telemetry started with live owners");
        s.sample = {};
        enabled.store(true, std::memory_order_relaxed);
    }
    inline Snapshot snapshot()
    {
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.refresh();
        return s.sample;
    }
    class Allocation
    {
      public:
        Allocation(std::uint64_t bytes, bool ram, int fd)
        {
            auto &s = state();
            std::lock_guard<std::mutex> lock(s.mutex);
            id_ = ++s.next;
            s.entries.emplace(id_, Entry{bytes, fd, ram});
            s.refresh();
        }
        ~Allocation()
        {
            auto &s = state();
            std::lock_guard<std::mutex> lock(s.mutex);
            s.refresh();
            s.entries.erase(id_);
            s.refresh();
        }
        Allocation(const Allocation &) = delete;
        Allocation &operator=(const Allocation &) = delete;
        void resize(std::uint64_t bytes)
        {
            auto &s = state();
            std::lock_guard<std::mutex> lock(s.mutex);
            s.entries.at(id_).bytes = bytes;
            s.refresh();
        }

      private:
        std::uint64_t id_;
    };
    using Owner = std::shared_ptr<Allocation>;
    inline Owner track(std::uint64_t bytes, bool ram = false, int fd = -1)
    {
        if (!enabled.load(std::memory_order_relaxed))
            return {};
        return std::make_shared<Allocation>(bytes, ram, fd);
    }
}

// Seekable input from a part of a file. Positions are relative to its start
namespace bounded_io
{

    class FileInputBuffer final : public std::streambuf
    {
      public:
        FileInputBuffer(const std::string &path, std::uint64_t offset, std::uint64_t size)
        {
            const auto maximum = static_cast<std::uint64_t>(std::numeric_limits<off_type>::max());
            if (offset > maximum || size > maximum - offset)
            {
                throw std::runtime_error("file input range is too large: " + path);
            }
            begin_ = static_cast<off_type>(offset);
            size_ = static_cast<off_type>(size);
            // Turn off the file buffer. Our range buffer does the read ahead
            file_.pubsetbuf(nullptr, 0);
            if (file_.open(path, std::ios::in | std::ios::binary) == nullptr)
            {
                throw std::runtime_error("cannot open file input range: " + path);
            }
            const auto end = file_.pubseekoff(0, std::ios::end, std::ios::in);
            if (end == pos_type(off_type(-1)) || static_cast<off_type>(end) < begin_ + size_)
            {
                throw std::runtime_error("file input range is outside the file: " + path);
            }
            setg(buffer_.data(), buffer_.data(), buffer_.data());
        }

      protected:
        int_type underflow() override
        {
            if (saved_current_ != nullptr)
                return traits_type::eof();
            if (gptr() != egptr())
                return traits_type::to_int_type(*gptr());
            const auto count = static_cast<std::streamsize>(
                std::min<off_type>(size_ - next_, static_cast<off_type>(buffer_.size())));
            const auto read = read_file(buffer_.data(), count);
            setg(buffer_.data(), buffer_.data(), buffer_.data() + read);
            return read == 0 ? traits_type::eof() : traits_type::to_int_type(*gptr());
        }

        std::streamsize xsgetn(char *output, std::streamsize count) override
        {
            if (count <= 0 || saved_current_ != nullptr)
                return 0;
            const auto buffered = std::min<std::streamsize>(count, egptr() - gptr());
            if (buffered != 0)
            {
                std::memcpy(output, gptr(), static_cast<std::size_t>(buffered));
                gbump(static_cast<int>(buffered));
            }
            const auto remaining = count - buffered;
            if (remaining == 0)
                return buffered;
            if (remaining >= static_cast<std::streamsize>(buffer_.size()))
            {
                // Big reads go straight into the destination
                setg(buffer_.data(), buffer_.data(), buffer_.data());
                return buffered + read_file(output + buffered, remaining);
            }
            if (traits_type::eq_int_type(underflow(), traits_type::eof()))
                return buffered;
            const auto tail = std::min<std::streamsize>(remaining, egptr() - gptr());
            std::memcpy(output + buffered, gptr(), static_cast<std::size_t>(tail));
            gbump(static_cast<int>(tail));
            return buffered + tail;
        }

        pos_type seekoff(off_type offset, std::ios_base::seekdir direction,
                         std::ios_base::openmode mode) override
        {
            if ((mode & std::ios_base::in) == 0 || (mode & std::ios_base::out) != 0)
            {
                return pos_type(off_type(-1));
            }
            // Keep the cached bytes when column readers only ask for the size.
            // While they are saved, an empty buffer means end of file
            const auto position_before =
                saved_current_ == nullptr ? next_ - (egptr() - gptr()) : size_;
            off_type base = 0;
            if (direction == std::ios_base::cur)
                base = position_before;
            else if (direction == std::ios_base::end)
                base = size_;
            else if (direction != std::ios_base::beg)
                return pos_type(off_type(-1));
            if (offset < -base || offset > size_ - base)
                return pos_type(off_type(-1));
            const off_type position = base + offset;
            if (position == size_ && position != next_)
            {
                if (saved_current_ == nullptr)
                {
                    saved_current_ = gptr();
                    saved_end_ = egptr();
                    setg(buffer_.data(), buffer_.data(), buffer_.data());
                }
                return pos_type(position);
            }
            if (saved_current_ != nullptr)
            {
                setg(buffer_.data(), saved_current_, saved_end_);
                saved_current_ = nullptr;
            }
            const off_type buffer_begin = next_ - (egptr() - eback());
            if (position < buffer_begin || position > next_)
            {
                next_ = position;
                setg(buffer_.data(), buffer_.data(), buffer_.data());
            }
            else
            {
                setg(eback(), eback() + (position - buffer_begin), egptr());
            }
            return pos_type(position);
        }

        pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
        {
            return seekoff(static_cast<off_type>(position), std::ios_base::beg, mode);
        }

      private:
        std::streamsize read_file(char *output, std::streamsize count)
        {
            if (count == 0 || next_ == size_)
                return 0;
            if (next_ != file_position_)
            {
                if (file_.pubseekpos(pos_type(begin_ + next_), std::ios::in) ==
                    pos_type(off_type(-1)))
                {
                    throw std::runtime_error("cannot seek file input range");
                }
            }
            const auto requested =
                static_cast<std::streamsize>(std::min<off_type>(count, size_ - next_));
            const auto read = file_.sgetn(output, requested);
            next_ += read;
            file_position_ = next_;
            if (read != requested)
                throw std::runtime_error("truncated file input range");
            return read;
        }

        std::filebuf file_;
        std::array<char, 8u * 1024u> buffer_;
        off_type begin_ = 0;
        off_type size_ = 0;
        off_type next_ = 0;
        off_type file_position_ = -1;
        char *saved_current_ = nullptr;
        char *saved_end_ = nullptr;
    };

    class FileInput final : public std::istream
    {
      public:
        FileInput(const std::string &path, std::uint64_t offset, std::uint64_t size)
            : std::istream(nullptr), buffer_(path, offset, size)
        {
            rdbuf(&buffer_);
        }

      private:
        FileInputBuffer buffer_;
    };

}

// A small group of threads that is joined when it is destroyed.
namespace util
{

    class thread_group
    {
      public:
        thread_group() = default;
        thread_group(const thread_group &) = delete;
        thread_group &operator=(const thread_group &) = delete;
        thread_group(thread_group &&) = delete;
        thread_group &operator=(thread_group &&) = delete;

        ~thread_group() { clear(); }

        void clear()
        {
            for (auto &thread : threads_)
            {
                if (thread.joinable())
                    thread.join();
            }
            threads_.clear();
        }

        void reserve(std::size_t count) { threads_.reserve(count); }

        template <class Function, class... Args>
        std::thread &emplace_back(Function &&function, Args &&...args)
        {
            threads_.emplace_back(std::forward<Function>(function), std::forward<Args>(args)...);
            return threads_.back();
        }

        auto begin() noexcept { return threads_.begin(); }
        auto end() noexcept { return threads_.end(); }

      private:
        std::vector<std::thread> threads_;
    };

}

// Small SHA 256 hash class and helpers for strings and files.
typedef struct evp_md_ctx_st EVP_MD_CTX;

namespace bfcore
{

    using Sha256Digest = std::array<unsigned char, 32>;
    std::array<char, 64> sha256_hex_chars(const Sha256Digest &digest);

    class Sha256
    {
      public:
        Sha256();
        ~Sha256();
        Sha256(const Sha256 &) = delete;
        Sha256 &operator=(const Sha256 &) = delete;
        Sha256(Sha256 &&other) noexcept;
        Sha256 &operator=(Sha256 &&other) noexcept;

        void update(std::string_view bytes);
        void update_u64_be(std::uint64_t value);
        void update_framed(std::string_view value);
        Sha256Digest finish_bytes();
        std::string finish_hex();

      private:
        EVP_MD_CTX *context_ = nullptr;
        bool finished_ = false;
    };

    Sha256Digest sha256_bytes(std::string_view bytes);
    std::string sha256_hex(std::string_view bytes);
    std::string sha256_file_hex(const std::filesystem::path &path);
    void append_framed(std::string &destination, std::string_view value);

}
