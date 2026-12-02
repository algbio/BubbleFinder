// Reads and writes the order of node names in an index.
// Bubbles can use name ranks without copying a name for each pair.

#include <algorithm>
#include <cstring>
#include <ostream>
#include <stdexcept>
#include <type_traits>

#include "util/top_view.hpp"

namespace spqr_partition_index::top_view::writer
{
    namespace
    {
        [[noreturn]] void fail(const char *message)
        {
            throw std::runtime_error(message);
        }

        std::size_t native_size(std::uint64_t value)
        {
            if (value > std::numeric_limits<std::size_t>::max())
                fail("node name table exceeds address width");
            return static_cast<std::size_t>(value);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *message)
        {
            if (left > invalid_u64 - right)
                fail(message);
            return left + right;
        }

        bool fingerprint_is_nonzero(const std::array<std::uint8_t, 32> &fingerprint)
        {
            return std::any_of(fingerprint.begin(), fingerprint.end(),
                               [](std::uint8_t byte) { return byte != 0u; });
        }
    }

    bool owned_alias_raws_are_narrow(std::uint64_t global_node_count) noexcept
    {
        return global_node_count <= invalid_id;
    }

    void CanonicalNameNamespaceStorage::bind_owned_alias_raws() noexcept
    {
        // The object and its columns stay at the same addresses.
        packed_raws_.store(alias_raws_u32_.empty()
                               ? nullptr
                               : reinterpret_cast<const std::uint8_t *>(alias_raws_u32_.data()),
                           std::memory_order_relaxed);
    }

    void CanonicalNameNamespaceStorage::materialize() const
    {
        if (!dense_.bound())
            return;
        std::call_once(dense_materialized_, [this] { materialize_dense_columns(); });
    }

    void ValidatedCanonicalNameNamespaceView::materialize() const
    {
        require_bound();
        storage_->materialize();
    }

    namespace
    {
        struct GenericNamesHeader
        {
            std::array<char, 8> magic;
            std::uint32_t version;
            std::uint32_t flags;
            std::uint64_t nodes;
            std::uint64_t canonical;
            std::array<std::uint8_t, 32> fingerprint;
            std::uint64_t bytes;
        };
        static_assert(sizeof(GenericNamesHeader) == 72u);

        std::uint32_t unaligned_u32(const std::uint8_t *column, std::uint64_t index)
        {
            std::uint32_t value;
            std::memcpy(&value, column + index * sizeof(value), sizeof(value));
            return value;
        }
    }

    CanonicalNameNamespaceStorage::CanonicalNameNamespaceStorage(
        const void *payload, std::uint64_t bytes, std::uint64_t expected_nodes,
        const std::array<std::uint8_t, 32> &expected_fingerprint)
    {
        if (!payload || bytes < sizeof(GenericNamesHeader))
            fail("truncated NAMESIDX header");
        GenericNamesHeader header;
        std::memcpy(&header, payload, sizeof(header));
        if (header.magic != canonical_names_section_type || header.version != 1u ||
            (header.flags & ~1u) || header.nodes == 0u || header.nodes > invalid_id ||
            header.nodes != expected_nodes || header.canonical == 0u ||
            header.canonical > header.nodes || header.bytes != bytes ||
            header.fingerprint != expected_fingerprint ||
            !fingerprint_is_nonzero(header.fingerprint))
            fail("invalid NAMESIDX binding");
        mapped_singletons_ = (header.flags & 1u) != 0u;
        if (mapped_singletons_ && header.canonical != header.nodes)
            fail("NAMESIDX singleton coverage");
        const auto expected_bytes = sizeof(header) + 8u * header.nodes +
                                    (mapped_singletons_ ? 0u : 4u * (header.canonical + 1u));
        if (bytes != expected_bytes)
            fail("NAMESIDX column bounds");
        global_node_count_ = header.nodes;
        canonical_name_count_ = header.canonical;
        node_namespace_fingerprint_ = header.fingerprint;
        mapped_ranks_ = static_cast<const std::uint8_t *>(payload) + sizeof(header);
        rank_column_.store(mapped_ranks_, std::memory_order_relaxed);
        packed_raws_.store(mapped_ranks_ + 4u * header.nodes, std::memory_order_relaxed);
        if (!mapped_singletons_)
        {
            mapped_offsets_ = mapped_ranks_ + 8u * header.nodes;
            if (unaligned_u32(mapped_offsets_, 0u) != 0u ||
                unaligned_u32(mapped_offsets_, header.canonical) != header.nodes)
                fail("NAMESIDX alias prefix bounds");
        }
    }

    void CanonicalNameNamespaceStorage::write_generic_index(std::ostream &out) const
    {
        if (mapped_ranks_ || global_node_count_ > invalid_id)
            fail("NAMESIDX writer requires a bounded owned namespace");
        materialize();
        const bool singleton = global_node_count_ == canonical_name_count_;
        GenericNamesHeader header{canonical_names_section_type,
                                  1u,
                                  singleton ? 1u : 0u,
                                  global_node_count_,
                                  canonical_name_count_,
                                  node_namespace_fingerprint_,
                                  sizeof(GenericNamesHeader) + 8u * global_node_count_ +
                                      (singleton ? 0u : 4u * (canonical_name_count_ + 1u))};
        out.write(reinterpret_cast<const char *>(&header), sizeof(header));
        out.write(reinterpret_cast<const char *>(canonical_rank_by_global_raw_.data()),
                  static_cast<std::streamsize>(4u * global_node_count_));
        if (alias_raws_u32_.size() != native_size(global_node_count_))
            fail("NAMESIDX raw column bounds");
        out.write(reinterpret_cast<const char *>(alias_raws_u32_.data()),
                  static_cast<std::streamsize>(4u * global_node_count_));
        if (!singleton)
        {
            std::array<std::uint32_t, 16384u> buffer{};
            for (std::size_t begin = 0u; begin < alias_offsets_.size();)
            {
                const auto count = std::min(buffer.size(), alias_offsets_.size() - begin);
                for (std::size_t i = 0u; i != count; ++i)
                    buffer[i] = static_cast<std::uint32_t>(alias_offsets_[begin + i]);
                out.write(reinterpret_cast<const char *>(buffer.data()),
                          static_cast<std::streamsize>(4u * count));
                begin += count;
            }
        }
        if (!out)
            fail("NAMESIDX write failed");
    }

    void CanonicalNameNamespaceStorage::validate_full() const
    {
        // Only one id column is used, and its width is picked once, not per element
        const auto validate = [&](const auto &alias_raws, auto identity_offsets)
        {
            constexpr bool identity = decltype(identity_offsets)::value;
            const auto offset = [&](std::uint64_t index) -> std::uint64_t
            {
                if constexpr (identity)
                    return index;
                else
                    return alias_offsets_[native_size(index)];
            };
            const std::uint64_t offsets_size =
                identity ? canonical_name_count_ + 1u : alias_offsets_.size();
            if (global_node_count_ == 0u || canonical_name_count_ == 0u ||
                canonical_name_count_ > invalid_id ||
                canonical_rank_by_global_raw_.size() != native_size(global_node_count_) ||
                (identity &&
                 (canonical_name_count_ != global_node_count_ || !alias_offsets_.empty())) ||
                offsets_size != native_size(canonical_name_count_) + 1u || offsets_size == 0u ||
                offset(0u) != 0u || offset(offsets_size - 1u) != alias_raws.size() ||
                alias_raws.size() != native_size(global_node_count_) ||
                !fingerprint_is_nonzero(node_namespace_fingerprint_))
            {
                fail("invalid canonical name namespace header");
            }
            std::uint64_t alias_bound = 0u;
            for (std::uint64_t rank = 0; rank != canonical_name_count_; ++rank)
            {
                const std::uint64_t begin = offset(rank);
                const std::uint64_t end = offset(rank + 1u);
                if (begin >= end || end > alias_raws.size())
                {
                    fail("empty or invalid alias span");
                }
                for (std::uint64_t i = begin; i != end; ++i)
                {
                    const std::uint64_t raw = alias_raws[native_size(i)];
                    if (raw >= global_node_count_ ||
                        canonical_rank_by_global_raw_[native_size(raw)] != rank ||
                        (i != begin && alias_raws[native_size(i - 1u)] >= raw))
                    {
                        fail("invalid canonical alias binding");
                    }
                    alias_bound = checked_add(alias_bound, 1u, "canonical alias count overflow");
                }
            }
            std::uint64_t dense_bound = 0u;
            for (std::uint64_t raw = 0; raw != global_node_count_; ++raw)
            {
                const std::uint32_t rank_value = canonical_rank_by_global_raw_[native_size(raw)];
                if (rank_value == invalid_id || rank_value >= canonical_name_count_)
                {
                    fail("raw canonical rank is outside namespace");
                }
                dense_bound = checked_add(dense_bound, 1u, "raw canonical binding count overflow");
            }
            if (alias_bound != global_node_count_ || alias_bound != dense_bound ||
                alias_bound != alias_raws.size())
            {
                fail("index name alias count mismatch");
            }
        };
        if (dense_.bound())
        {
            if (!alias_raws_.empty() || global_node_count_ > invalid_id)
                fail("invalid canonical name namespace header");
            validate(alias_raws_u32_, std::true_type{});
            return;
        }
        const auto validate_owned = [&](const auto &aliases)
        {
            if (mapped_singletons_)
                validate(aliases, std::true_type{});
            else
                validate(aliases, std::false_type{});
        };
        if (alias_raws_u32_.empty())
        {
            validate_owned(alias_raws_);
            return;
        }
        if (!alias_raws_.empty() || global_node_count_ > invalid_id)
            fail("invalid canonical name namespace header");
        validate_owned(alias_raws_u32_);
    }

    ValidatedCanonicalNameNamespaceView CanonicalNameNamespaceStorage::view() const noexcept
    {
        ValidatedCanonicalNameNamespaceView result;
        result.storage_ = this;
        return result;
    }

    void ValidatedCanonicalNameNamespaceView::require_bound() const
    {
        if (storage_ == nullptr)
            fail("index name table is not bound");
    }

    std::uint64_t ValidatedCanonicalNameNamespaceView::canonical_names() const
    {
        require_bound();
        return storage_->canonical_name_count_;
    }

    std::uint32_t ValidatedCanonicalNameNamespaceView::rank(std::uint64_t node) const
    {
        require_bound();
        if (node >= storage_->global_node_count_)
            fail("node is outside the index name table");
        const auto *ranks = storage_->rank_column_.load(std::memory_order_acquire);
        const std::uint32_t result =
            ranks ? unaligned_u32(ranks, node) : storage_->dense_.rank(node);
        if (result == invalid_id || result >= storage_->canonical_name_count_)
            fail("node has no index name rank");
        return result;
    }

    std::uint64_t ValidatedCanonicalNameNamespaceView::representative(std::uint32_t rank) const
    {
        require_bound();
        if (rank >= storage_->canonical_name_count_)
            fail("name rank is outside the index name table");
        const auto offset = [&](std::uint64_t index)
        {
            if (storage_->mapped_singletons_)
                return index;
            if (storage_->mapped_ranks_)
                return std::uint64_t{unaligned_u32(storage_->mapped_offsets_, index)};
            return storage_->alias_offsets_[native_size(index)];
        };
        const auto begin = offset(rank);
        const auto end = offset(std::uint64_t{rank} + 1u);
        if (begin >= end || end > storage_->global_node_count_)
            fail("invalid node group in index name table");
        const auto *packed = storage_->packed_raws_.load(std::memory_order_acquire);
        if (packed)
            return unaligned_u32(packed, begin);
        if (storage_->dense_.bound())
            return storage_->dense_.unrank(begin);
        return storage_->alias_raws_[native_size(begin)];
    }
}
