// Safe file writing. Output goes to a private temporary file and is renamed only when complete, so a crash or a full
// disk never leaves a half written file. Reads refuse files bigger than expected, so a broken file cannot make the
// program allocate too much.
#pragma once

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
#include <functional>
#include <iosfwd>
#include <memory>
#include <stdexcept>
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
        using ResolvedPath = std::unique_ptr<char, decltype(&std::free)>;
        ResolvedPath resolved(::realpath(directory.c_str(), nullptr), &std::free);
        if (!resolved)
        {
            const int error = errno;
            throw std::runtime_error("cannot resolve " + purpose + " directory '" + directory +
                                     "': " + std::strerror(error));
        }

        const std::string canonical(resolved.get());
        const uid_t uid = ::geteuid();
        const mode_t writable_by_others = S_IWGRP | S_IWOTH;
        std::string component = canonical;
        while (true)
        {
            struct stat status
            {
            };
            if (::lstat(component.c_str(), &status) != 0)
            {
                const int error = errno;
                throw std::runtime_error("cannot inspect " + purpose + " directory '" + component +
                                         "': " + std::strerror(error));
            }
            if (!S_ISDIR(status.st_mode))
            {
                throw std::runtime_error("unsafe " + purpose + " directory '" + component +
                                         "': not a directory");
            }
            if (status.st_uid != uid && status.st_uid != 0)
            {
                throw std::runtime_error("unsafe " + purpose + " directory '" + component +
                                         "': it is not owned by this user or root");
            }
            if ((status.st_mode & writable_by_others) != 0 && (status.st_mode & S_ISVTX) == 0)
            {
                throw std::runtime_error("unsafe " + purpose + " directory '" + component +
                                         "': a non-sticky group- or world-writable directory");
            }
            if (component == "/")
                break;
            const std::size_t slash = component.find_last_of('/');
            component.resize(slash == 0 ? 1 : slash);
        }
        if (::access(canonical.c_str(), W_OK | X_OK) != 0)
        {
            const int error = errno;
            throw std::runtime_error("cannot use " + purpose + " directory '" + canonical +
                                     "': " + std::strerror(error));
        }
        return canonical;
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
        std::string finish_hex();

      private:
        EVP_MD_CTX *context_ = nullptr;
        bool finished_ = false;
    };

    std::string sha256_hex(std::string_view bytes);
    std::string sha256_file_hex(const std::filesystem::path &path);
    void append_framed(std::string &destination, std::string_view value);

}
