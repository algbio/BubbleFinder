// Safe file writing. Output goes to a private temporary file in the same folder and is renamed only when it is
// complete, so a crash or a full disk never leaves a half written file.

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "util/safe_files.hpp"

// Writes an output file safely, so it appears only when it is complete.
namespace atomic_output
{
    namespace
    {

        // Read the umask once at startup, before threads exist. Later calls could race
        const mode_t default_output_mode = []
        {
            const mode_t mask = ::umask(0);
            ::umask(mask);
            return static_cast<mode_t>(0666 & ~mask);
        }();

        std::runtime_error system_error(const std::string &action, const std::string &description,
                                        const std::string &path, int error)
        {
            return std::runtime_error(action + " " + description + " '" + path +
                                      "': " + std::strerror(error));
        }

        std::string parent_directory(const std::string &path)
        {
            const std::size_t slash = path.find_last_of('/');
            if (slash == std::string::npos)
                return ".";
            if (slash == 0)
                return "/";
            return path.substr(0, slash);
        }

        class ScopedFd
        {
          public:
            explicit ScopedFd(int fd = -1) : fd_(fd) {}
            ~ScopedFd()
            {
                if (fd_ >= 0)
                    ::close(fd_);
            }

            ScopedFd(const ScopedFd &) = delete;
            ScopedFd &operator=(const ScopedFd &) = delete;

            int get() const { return fd_; }
            void reset(int fd) noexcept
            {
                if (fd_ >= 0)
                    ::close(fd_);
                fd_ = fd;
            }
            int release() { return std::exchange(fd_, -1); }

          private:
            int fd_;
        };

        void close_checked(ScopedFd &fd, const std::string &description, const std::string &path)
        {
            if (const int raw = fd.release(); raw >= 0 && ::close(raw) != 0)
            {
                throw system_error("cannot close", description, path, errno);
            }
        }

        struct TargetSnapshot
        {
            bool exists = false;
            dev_t device = 0;
            ino_t inode = 0;
            nlink_t nlink = 0;
            mode_t mode = default_output_mode;
        };

        TargetSnapshot inspect_target(const std::string &path, const std::string &description)
        {
            struct stat status
            {
            };
            if (::lstat(path.c_str(), &status) != 0)
            {
                const int error = errno;
                if (error == ENOENT)
                    return {};
                throw system_error("cannot inspect", description, path, error);
            }
            if (!S_ISREG(status.st_mode))
            {
                throw std::runtime_error(description + " '" + path +
                                         "' exists but is not a regular file");
            }
            if (status.st_nlink > 1)
            {
                throw std::runtime_error(
                    description + " '" + path +
                    "' has multiple hard links; atomic replacement would leave aliases unchanged");
            }

            int flags = O_WRONLY;
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
            flags |= O_NOFOLLOW;
#endif
            ScopedFd probe(::open(path.c_str(), flags));
            if (probe.get() < 0)
            {
                throw system_error("cannot open existing", description, path, errno);
            }
            struct stat opened
            {
            };
            if (::fstat(probe.get(), &opened) != 0)
            {
                throw system_error("cannot inspect opened", description, path, errno);
            }
            if (!S_ISREG(opened.st_mode) || opened.st_dev != status.st_dev ||
                opened.st_ino != status.st_ino || opened.st_nlink != status.st_nlink)
            {
                throw std::runtime_error(description + " '" + path +
                                         "' changed while it was being inspected");
            }
            close_checked(probe, description, path);

            TargetSnapshot result;
            result.exists = true;
            result.device = status.st_dev;
            result.inode = status.st_ino;
            result.nlink = status.st_nlink;
            result.mode = static_cast<mode_t>(status.st_mode & 0777);
            return result;
        }

        void verify_target(const std::string &path, const std::string &description,
                           const TargetSnapshot &expected)
        {
            struct stat status
            {
            };
            if (::lstat(path.c_str(), &status) != 0)
            {
                const int error = errno;
                if (!expected.exists && error == ENOENT)
                    return;
                if (expected.exists && error == ENOENT)
                {
                    throw std::runtime_error(description + " '" + path +
                                             "' was removed before publication");
                }
                throw system_error("cannot recheck", description, path, error);
            }
            if (!expected.exists)
            {
                throw std::runtime_error(description + " '" + path +
                                         "' appeared before publication");
            }
            if (!S_ISREG(status.st_mode) || status.st_dev != expected.device ||
                status.st_ino != expected.inode)
            {
                throw std::runtime_error(description + " '" + path +
                                         "' was replaced before publication");
            }
            if (expected.nlink > 1 || status.st_nlink > 1)
            {
                throw std::runtime_error(
                    description + " '" + path +
                    "' has multiple hard links; atomic replacement would leave aliases unchanged");
            }
            if (status.st_nlink != expected.nlink)
            {
                throw std::runtime_error(description + " '" + path +
                                         "' hard-link count changed before publication");
            }
        }

        class FdOutputBuffer final : public std::streambuf
        {
          public:
            explicit FdOutputBuffer(int fd) : fd_(fd), buffer_(1024u * 1024u)
            {
                setp(buffer_.data(), buffer_.data() + buffer_.size());
            }

          protected:
            int sync() override { return flush_buffer() ? 0 : -1; }

            int_type overflow(int_type value = traits_type::eof()) override
            {
                if (!flush_buffer())
                    return traits_type::eof();
                if (!traits_type::eq_int_type(value, traits_type::eof()))
                {
                    *pptr() = traits_type::to_char_type(value);
                    pbump(1);
                }
                return traits_type::not_eof(value);
            }

            std::streamsize xsputn(const char *data, std::streamsize size) override
            {
                if (size <= 0)
                    return 0;
                std::streamsize consumed = 0;
                while (consumed < size)
                {
                    if (pptr() != pbase())
                    {
                        const std::size_t available = static_cast<std::size_t>(epptr() - pptr());
                        const std::size_t remaining = static_cast<std::size_t>(size - consumed);
                        const std::size_t copied = std::min(available, remaining);
                        std::memcpy(pptr(), data + consumed, copied);
                        pbump(static_cast<int>(copied));
                        consumed += static_cast<std::streamsize>(copied);
                        if (pptr() == epptr() && !flush_buffer())
                            break;
                        continue;
                    }

                    const std::size_t remaining = static_cast<std::size_t>(size - consumed);
                    if (remaining < buffer_.size())
                    {
                        std::memcpy(pptr(), data + consumed, remaining);
                        pbump(static_cast<int>(remaining));
                        consumed = size;
                        continue;
                    }
                    const std::size_t written = write_all(data + consumed, remaining);
                    consumed += static_cast<std::streamsize>(written);
                    if (written != remaining)
                        break;
                }
                return consumed;
            }

          private:
            std::size_t write_all(const char *data, std::size_t size)
            {
                std::size_t written = 0;
                while (written < size)
                {
                    const std::size_t request = std::min<std::size_t>(
                        size - written,
                        static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
                    const ssize_t result = ::write(fd_, data + written, request);
                    if (result > 0)
                    {
                        written += static_cast<std::size_t>(result);
                        continue;
                    }
                    if (result < 0 && errno == EINTR)
                        continue;
                    return written;
                }
                return written;
            }

            bool flush_buffer()
            {
                const std::size_t size = static_cast<std::size_t>(pptr() - pbase());
                if (size == 0)
                    return true;
                const std::size_t written = write_all(pbase(), size);
                if (written != size)
                {
                    const std::size_t remaining = size - written;
                    std::memmove(pbase(), pbase() + written, remaining);
                    setp(buffer_.data(), buffer_.data() + buffer_.size());
                    pbump(static_cast<int>(remaining));
                    return false;
                }
                setp(buffer_.data(), buffer_.data() + buffer_.size());
                return true;
            }

            int fd_;
            std::vector<char> buffer_;
        };

        class Publication
        {
          public:
            Publication(std::string path, std::string description)
                : path_(std::move(path)), description_(std::move(description)),
                  target_(inspect_target(path_, description_))
            {
                if (path_.empty() || path_.back() == '/')
                {
                    throw std::runtime_error(description_ + " path is empty or names a directory");
                }
                const std::string parent = parent_directory(path_);
                std::string pattern =
                    parent + (parent == "/" ? "" : "/") + ".bubblefinder-output.XXXXXX";
                std::vector<char> writable(pattern.begin(), pattern.end());
                writable.push_back('\0');
                const int raw = ::mkstemp(writable.data());
                if (raw < 0)
                {
                    throw system_error("cannot create temporary", description_, path_, errno);
                }
                ScopedFd temporary_fd(raw);
                struct RemoveTemporary
                {
                    const char *path;
                    bool active = true;
                    ~RemoveTemporary()
                    {
                        if (active)
                            ::unlink(path);
                    }
                } remove_temporary{writable.data()};
                temporary_path_.assign(writable.data());
                fd_.reset(temporary_fd.release());
                remove_temporary.active = false;

#ifdef FD_CLOEXEC
                const int descriptor_flags = ::fcntl(fd_.get(), F_GETFD);
                if (descriptor_flags < 0 ||
                    ::fcntl(fd_.get(), F_SETFD, descriptor_flags | FD_CLOEXEC) != 0)
                {
                    const int error = errno;
                    close_and_remove();
                    throw system_error("cannot protect temporary", description_, path_, error);
                }
#endif
            }

            ~Publication() { close_and_remove(); }

            Publication(const Publication &) = delete;
            Publication &operator=(const Publication &) = delete;

            int fd() const { return fd_.get(); }
            int release_fd() { return fd_.release(); }

            void prepare_for_publication(int fd)
            {
                if (::fchmod(fd, target_.mode) != 0)
                {
                    throw system_error("cannot set permissions on temporary", description_, path_,
                                       errno);
                }
                struct stat opened
                {
                };
                struct stat named
                {
                };
                if (::fstat(fd, &opened) != 0 || ::lstat(temporary_path_.c_str(), &named) != 0)
                {
                    throw system_error("cannot verify temporary", description_, path_, errno);
                }
                if (!S_ISREG(named.st_mode) || opened.st_dev != named.st_dev ||
                    opened.st_ino != named.st_ino)
                {
                    throw std::runtime_error("temporary " + description_ + " for '" + path_ +
                                             "' was replaced before publication");
                }
            }

            void close_owned() { close_checked(fd_, "temporary " + description_, path_); }

            void publish()
            {
                verify_target(path_, description_, target_);
                if (::rename(temporary_path_.c_str(), path_.c_str()) != 0)
                {
                    throw system_error("cannot publish", description_, path_, errno);
                }
                temporary_path_.clear();
            }

          private:
            void close_and_remove() noexcept
            {
                if (fd_.get() >= 0)
                {
                    ::close(fd_.release());
                }
                if (!temporary_path_.empty())
                {
                    ::unlink(temporary_path_.c_str());
                    temporary_path_.clear();
                }
            }

            std::string path_;
            std::string description_;
            TargetSnapshot target_;
            ScopedFd fd_;
            std::string temporary_path_;
        };

        class ScopedFile
        {
          public:
            explicit ScopedFile(std::FILE *file) : file_(file) {}
            ~ScopedFile()
            {
                if (file_ != nullptr)
                    std::fclose(file_);
            }
            std::FILE *get() const { return file_; }
            std::FILE *release() { return std::exchange(file_, nullptr); }

          private:
            std::FILE *file_;
        };

    }

    void write_stream(const std::string &path, const std::string &description,
                      const StreamWriter &writer)
    {
        Publication publication(path, description);
        {
            FdOutputBuffer buffer(publication.fd());
            std::ostream output(&buffer);
            writer(output);
            output.flush();
            if (!output)
            {
                throw std::runtime_error("cannot finish " + description + " '" + path + "'");
            }
        }
        publication.prepare_for_publication(publication.fd());
        publication.close_owned();
        publication.publish();
    }

    void write_file(const std::string &path, const std::string &description,
                    const FileWriter &writer)
    {
        Publication publication(path, description);
        const int raw = publication.release_fd();
        ScopedFile output(::fdopen(raw, "wb"));
        if (output.get() == nullptr)
        {
            const int error = errno;
            ::close(raw);
            throw system_error("cannot open temporary", description, path, error);
        }
        writer(output.get());
        if (std::fflush(output.get()) != 0)
        {
            throw system_error("cannot finish temporary", description, path, errno);
        }
        if (std::ferror(output.get()) != 0)
        {
            throw system_error("cannot finish temporary", description, path, EIO);
        }
        publication.prepare_for_publication(::fileno(output.get()));
        if (std::fclose(output.release()) != 0)
        {
            throw system_error("cannot close temporary", description, path, errno);
        }
        publication.publish();
    }

}
