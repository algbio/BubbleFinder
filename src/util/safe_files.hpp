// Safe file writing. Output goes to a private temporary file and is renamed only when complete, so a crash or a full
// disk never leaves a half written file. Reads refuse files bigger than expected, so a broken file cannot make the
// program allocate too much.
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iosfwd>
#include <memory>
#include <stdexcept>
#include <string>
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
