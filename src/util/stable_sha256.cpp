// Computes SHA 256 checksums of bytes and files.
#include "util/safe_files.hpp"

#include <openssl/evp.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace bfcore
{
    namespace
    {

        void append_u64_be(std::string &output, std::uint64_t value)
        {
            for (int shift = 56; shift >= 0; shift -= 8)
            {
                output.push_back(
                    static_cast<char>((value >> static_cast<unsigned>(shift)) & 0xffU));
            }
        }

        std::string digest_hex(EVP_MD_CTX *context)
        {
            std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
            unsigned int digest_size = 0;
            if (EVP_DigestFinal_ex(context, digest.data(), &digest_size) != 1 || digest_size != 32U)
            {
                throw std::runtime_error("SHA-256 finalization failed");
            }

            std::ostringstream output;
            output << std::hex << std::setfill('0');
            for (unsigned int index = 0; index < digest_size; ++index)
            {
                output << std::setw(2) << static_cast<unsigned int>(digest[index]);
            }
            return output.str();
        }

    }

    Sha256::Sha256() : context_(EVP_MD_CTX_new())
    {
        if (context_ == nullptr)
        {
            throw std::runtime_error("EVP_MD_CTX_new failed");
        }
        if (EVP_DigestInit_ex(context_, EVP_sha256(), nullptr) != 1)
        {
            EVP_MD_CTX_free(context_);
            context_ = nullptr;
            throw std::runtime_error("SHA-256 initialization failed");
        }
    }

    Sha256::~Sha256()
    {
        EVP_MD_CTX_free(context_);
    }

    Sha256::Sha256(Sha256 &&other) noexcept
        : context_(std::exchange(other.context_, nullptr)), finished_(other.finished_)
    {
    }

    Sha256 &Sha256::operator=(Sha256 &&other) noexcept
    {
        if (this != &other)
        {
            EVP_MD_CTX_free(context_);
            context_ = std::exchange(other.context_, nullptr);
            finished_ = other.finished_;
        }
        return *this;
    }

    void Sha256::update(std::string_view bytes)
    {
        if (context_ == nullptr || finished_)
        {
            throw std::runtime_error("SHA-256 context is not writable");
        }
        if (!bytes.empty() && EVP_DigestUpdate(context_, bytes.data(), bytes.size()) != 1)
        {
            throw std::runtime_error("SHA-256 update failed");
        }
    }

    void Sha256::update_u64_be(std::uint64_t value)
    {
        std::array<char, 8> bytes{};
        for (std::size_t index = 0; index < bytes.size(); ++index)
        {
            const unsigned shift = static_cast<unsigned>(56u - index * 8u);
            bytes[index] = static_cast<char>((value >> shift) & 0xffu);
        }
        update(std::string_view(bytes.data(), bytes.size()));
    }

    void Sha256::update_framed(std::string_view value)
    {
        update_u64_be(static_cast<std::uint64_t>(value.size()));
        update(value);
    }

    std::string Sha256::finish_hex()
    {
        if (context_ == nullptr || finished_)
        {
            throw std::runtime_error("SHA-256 context was already finalized");
        }
        finished_ = true;
        return digest_hex(context_);
    }

    std::string sha256_hex(std::string_view bytes)
    {
        Sha256 digest;
        digest.update(bytes);
        return digest.finish_hex();
    }

    std::string sha256_file_hex(const std::filesystem::path &path)
    {
        std::ifstream input(path, std::ios::in | std::ios::binary);
        if (!input)
        {
            throw std::runtime_error("cannot open file for SHA-256: " + path.string());
        }
        Sha256 digest;
        std::array<char, 4u * 1024u * 1024u> buffer{};
        while (input)
        {
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize count = input.gcount();
            if (count > 0)
            {
                digest.update(std::string_view(buffer.data(), static_cast<std::size_t>(count)));
            }
        }
        if (!input.eof())
        {
            throw std::runtime_error("failed while hashing file: " + path.string());
        }
        return digest.finish_hex();
    }

    void append_framed(std::string &destination, std::string_view value)
    {
        append_u64_be(destination, static_cast<std::uint64_t>(value.size()));
        destination.append(value.data(), value.size());
    }

}
