// Keeps the local node order of one block in the BC tree, in a form that fits its shape.
#pragma once
#include "util/spqr64_bubbles.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bubblefinder::stats
{
    // Keeps a block's nodes in BC tree order. Memory grows with the block size, not the graph size
    class LocalNodes
    {
        enum class Mode
        {
            Tiny,
            Ascending,
            Descending,
            Dense,
            Sparse
        } mode_;
        spqr_index::WideArray nodes_;
        std::uint64_t begin_ = 0, size_ = 0, base_ = 0;
        std::vector<std::uint32_t> values32_;
        std::vector<std::uint64_t> values64_, keys_;
        std::size_t mask_ = 0;
        bool wide_ = false;
        static std::uint64_t hash(std::uint64_t x)
        {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }
        void allocate(std::size_t n)
        {
            if (wide_)
                values64_.resize(n);
            else
                values32_.resize(n);
        }
        void set(std::size_t i, std::uint64_t value)
        {
            if (wide_)
                values64_[i] = value;
            else
                values32_[i] = static_cast<std::uint32_t>(value);
        }
        std::uint64_t get(std::size_t i) const { return wide_ ? values64_[i] : values32_[i]; }

      public:
        void reset(spqr_index::WideArray nodes, std::uint64_t begin, std::uint64_t end)
        {
            nodes_ = nodes;
            begin_ = begin;
            size_ = end - begin;
            if (size_ <= 8)
            {
                mode_ = Mode::Tiny;
                return;
            }
            auto lo = nodes[begin], hi = lo;
            bool ascending = true, descending = lo >= size_ - 1;
            for (std::uint64_t i = 1; i < size_; ++i)
            {
                const auto node = nodes[begin + i];
                lo = std::min(lo, node);
                hi = std::max(hi, node);
                ascending = ascending && node == nodes[begin] + i;
                descending = descending && node == nodes[begin] - i;
            }
            if (ascending || descending)
            {
                mode_ = ascending ? Mode::Ascending : Mode::Descending;
                base_ = nodes[begin];
                return;
            }
            wide_ = size_ - 1 > std::numeric_limits<std::uint32_t>::max();
            // Divide to avoid overflow in the density check
            const auto span = hi - lo;
            if (span != std::numeric_limits<std::uint64_t>::max() && span / 4 < size_ &&
                span < std::numeric_limits<std::size_t>::max())
            {
                mode_ = Mode::Dense;
                base_ = lo;
                allocate(static_cast<std::size_t>(span + 1));
                for (std::uint64_t i = 0; i < size_; ++i)
                    set(nodes[begin + i] - lo, i);
            }
            else
            {
                mode_ = Mode::Sparse;
                std::size_t capacity = 16;
                while (capacity / 2 < size_)
                {
                    if (capacity > std::numeric_limits<std::size_t>::max() / 2)
                        throw std::overflow_error("stats local node table is too large");
                    capacity *= 2;
                }
                mask_ = capacity - 1;
                keys_.resize(capacity);
                std::fill(keys_.begin(), keys_.end(), std::numeric_limits<std::uint64_t>::max());
                allocate(capacity);
                for (std::uint64_t i = 0; i < size_; ++i)
                {
                    const auto node = nodes[begin + i];
                    auto slot = static_cast<std::size_t>(hash(node)) & mask_;
                    while (keys_[slot] != std::numeric_limits<std::uint64_t>::max())
                        slot = (slot + 1) & mask_;
                    keys_[slot] = node;
                    set(slot, i);
                }
            }
        }
        std::uint64_t operator[](std::uint64_t node) const
        {
            switch (mode_)
            {
            case Mode::Tiny:
                for (std::uint64_t i = 0; i < size_; ++i)
                    if (nodes_[begin_ + i] == node)
                        return i;
                throw std::runtime_error("stats edge endpoint outside its block");
            case Mode::Ascending:
                return node - base_;
            case Mode::Descending:
                return base_ - node;
            case Mode::Dense:
                return get(node - base_);
            case Mode::Sparse:
                auto slot = static_cast<std::size_t>(hash(node)) & mask_;
                while (keys_[slot] != node)
                {
                    if (keys_[slot] == std::numeric_limits<std::uint64_t>::max())
                        throw std::runtime_error("stats edge endpoint outside its block");
                    slot = (slot + 1) & mask_;
                }
                return get(slot);
            }
            throw std::runtime_error("invalid local node mode");
        }
    };
}
