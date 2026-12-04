// Minimality check behind --minimality on (the default). A pair of bubble ends is kept only when the region between
// them is not just a chain of smaller bubbles placed one after the other. It runs on all blocks, also the very big
// ones whose ids need 64 bits.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "util/spqr_partition_index.hpp"
#include "util/all_topology.hpp"

// Minimality check for one region, run serially for one query. Nothing is saved
#include <vector>
#include <utility>
#include <optional>
#include "util/top_view.hpp"
namespace bf_private_minimality
{
    bool query_enabled() noexcept;
    void configure_query(bool enabled);
    // Optional, only for the all command on an input graph. Skips storing the temporary first list
    // of factors, but the minimality check still runs
    class ScopedSourceMinimumCatalogue
    {
      public:
        explicit ScopedSourceMinimumCatalogue(bool allowed);
        ~ScopedSourceMinimumCatalogue();
        ScopedSourceMinimumCatalogue(const ScopedSourceMinimumCatalogue &) = delete;
        ScopedSourceMinimumCatalogue &operator=(const ScopedSourceMinimumCatalogue &) = delete;

      private:
        bool enabled_ = false;
    };
    bool source_minimum_catalogue_elision_enabled() noexcept;
    // state shared by one query's workers only, and never kept between queries
    class ScopedQuery
    {
      public:
        ScopedQuery();
        ~ScopedQuery();
        ScopedQuery(const ScopedQuery &) = delete;
        ScopedQuery &operator=(const ScopedQuery &) = delete;

      private:
        bool enabled_ = false;
    };
    // Uses the builder's name table during the TSV callback, instead of building it again
    class ScopedCanonicalAuthority
    {
      public:
        explicit ScopedCanonicalAuthority(
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView &);
        ~ScopedCanonicalAuthority();
        ScopedCanonicalAuthority(const ScopedCanonicalAuthority &) = delete;
        ScopedCanonicalAuthority &operator=(const ScopedCanonicalAuthority &) = delete;

      private:
        bool enabled_ = false;
    };
    std::optional<spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView>
    canonical_authority();
    // With signed endpoints, combos holds the side choices of each 2 separation pair, in pair order.
    // It is empty when the block keeps these sides with its own factors
    void append_completed_pairs(std::uint64_t global_block,
                                std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs,
                                std::vector<std::uint8_t> combos = {});
    using RawPair32 = std::pair<std::uint32_t, std::uint32_t>;
    static_assert(sizeof(RawPair32) == 8u, "compact RAW minimum pair layout");
    void append_completed_pairs32(std::uint64_t global_block, std::vector<RawPair32> pairs,
                                  std::vector<std::uint8_t> combos = {});
    void consume_completed_block(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
        const spqr_partition_index::topology_view::MappedTopologyView &,
        const spqr_partition_index::topology_view::TopologyBlockRecord &, std::uint64_t,
        std::uint64_t, const haplobubble::TwoSepBlockCertificate &, bool prepared_plan_only = false,
        // Table of endpoint sides for this block. Needed when narrow_minimum_sides() is on
        const haplobubble::spqr_topology::SideTableView *side_table = nullptr);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> take_raw_pairs_after_join();
    // The caller must merge the pairs before the join. Merging later is allowed only
    // when the rank table is borrowed
    struct RawPairHandoff
    {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs;
        bool deferred_union = false;
        // The same node pairs in 32 bit form, only when the graph fits.
        // Node ids are replaced in place by their rank in the sorted name list
        std::vector<RawPair32> pairs32;
        // With signed endpoints, the side choices for pairs and pairs32. 0 for blocks without sides
        std::vector<std::uint8_t> combos, combos32;
    };
    RawPairHandoff take_raw_candidates_after_join(bool has_rank_authority);
}

// Makes a smaller copy of a partitioned index that only `all --minimality on` can use.
namespace bfcore::spqri_projection
{

    inline constexpr spqr_partition_index::SectionType provenance_section_type = {
        'A', 'L', 'L', 'M', 'I', 'N', 'P', 'R'};
    inline constexpr spqr_partition_index::SectionType padding_section_type = {'P', 'R', 'O', 'J',
                                                                               'P', 'A', 'D', '\0'};

    struct Report
    {
        std::uint64_t source_bytes = 0;
        std::uint64_t output_bytes = 0;
        std::uint64_t omitted_payload_bytes = 0;
        std::string source_sha256;
        std::string provenance_json;
    };

    // Makes a smaller copy of a .spqri index without two big sections, usable only by `all --minimality on`.
    // Never overwrites the output, so keep the original for everything else
    Report project_all_minimal(const std::string &input, const std::string &output,
                               const std::string &expected_source_sha256 = {});

    // Returns -1 for another command, else the exit code
    int maybe_run_cli(int argc, char **argv);

}

// Private sort by (first, second) only. It doesn't drop or change pairs
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
namespace bf_private_minimality
{
    enum class PairSortKind
    {
        Detect,
        AlreadySorted,
        Comparison,
        Radix32
    };
    template <class T, class First, class Second>
    PairSortKind u32_pair_sort_kind(const std::vector<T> &data, First first, Second second)
    {
        const auto less = [&](const T &a, const T &b)
        {
            const auto x = first(a), y = first(b);
            return x < y || (x == y && second(a) < second(b));
        };
        if (std::is_sorted(data.begin(), data.end(), less))
            return PairSortKind::AlreadySorted;
        if (data.size() < 4096)
            return PairSortKind::Comparison;
        for (const auto &value : data)
            if (first(value) > std::numeric_limits<std::uint32_t>::max() ||
                second(value) > std::numeric_limits<std::uint32_t>::max())
                return PairSortKind::Comparison;
        return PairSortKind::Radix32;
    }
    template <class T, class First, class Second>
    void sort_u32_pair_records(std::vector<T> &data, First first, Second second,
                               PairSortKind kind = PairSortKind::Detect)
    {
        const auto less = [&](const T &a, const T &b)
        {
            const auto x = first(a), y = first(b);
            return x < y || (x == y && second(a) < second(b));
        };
        if (kind == PairSortKind::Detect)
            kind = u32_pair_sort_kind(data, first, second);
        if (kind == PairSortKind::AlreadySorted)
            return;
        if (kind == PairSortKind::Comparison)
        {
            std::sort(data.begin(), data.end(), less);
            return;
        }
        const auto key = [&](const T &value)
        { return (std::uint64_t(first(value)) << 32) | std::uint64_t(second(value)); };
        // Six stable 11 bit passes (the last uses 9 bits). Equal keys are kept
        std::vector<T> scratch(data.size());
        T *source = data.data();
        T *target = scratch.data();
        for (unsigned shift = 0; shift < 64; shift += 11)
        {
            std::array<std::size_t, 2048> counts{};
            for (std::size_t i = 0; i < data.size(); ++i)
                ++counts[(key(source[i]) >> shift) & 2047u];
            std::size_t prefix = 0;
            for (auto &count : counts)
            {
                const auto n = count;
                count = prefix;
                prefix += n;
            }
            for (std::size_t i = 0; i < data.size(); ++i)
                target[counts[(key(source[i]) >> shift) & 2047u]++] = source[i];
            std::swap(source, target);
        }
        if (source != data.data())
            std::copy(source, source + data.size(), data.begin());
    }
    // Same sort, but moves one extra byte with each pair (its sign combinations)
    template <class T>
    void sort_u32_pairs_with_payload(std::vector<T> &data, std::vector<std::uint8_t> &payload,
                                     PairSortKind kind = PairSortKind::Detect)
    {
        if (payload.size() != data.size())
            throw std::invalid_argument("pair payload size");
        const auto first = [](const T &x) { return x.first; };
        const auto second = [](const T &x) { return x.second; };
        if (kind == PairSortKind::Detect)
            kind = u32_pair_sort_kind(data, first, second);
        if (kind == PairSortKind::AlreadySorted)
            return;
        if (kind == PairSortKind::Comparison)
        {
            std::vector<std::pair<T, std::uint8_t>> zipped;
            zipped.reserve(data.size());
            for (std::size_t i = 0; i < data.size(); ++i)
                zipped.emplace_back(data[i], payload[i]);
            std::stable_sort(zipped.begin(), zipped.end(),
                             [](const auto &a, const auto &b)
                             {
                                 return a.first.first < b.first.first ||
                                        (a.first.first == b.first.first &&
                                         a.first.second < b.first.second);
                             });
            for (std::size_t i = 0; i < data.size(); ++i)
            {
                data[i] = zipped[i].first;
                payload[i] = zipped[i].second;
            }
            return;
        }
        const auto key = [&](const T &value)
        { return (std::uint64_t(first(value)) << 32) | std::uint64_t(second(value)); };
        std::vector<T> scratch(data.size());
        std::vector<std::uint8_t> payload_scratch(data.size());
        T *source = data.data();
        T *target = scratch.data();
        std::uint8_t *psource = payload.data();
        std::uint8_t *ptarget = payload_scratch.data();
        for (unsigned shift = 0; shift < 64; shift += 11)
        {
            std::array<std::size_t, 2048> counts{};
            for (std::size_t i = 0; i < data.size(); ++i)
                ++counts[(key(source[i]) >> shift) & 2047u];
            std::size_t prefix = 0;
            for (auto &count : counts)
            {
                const auto n = count;
                count = prefix;
                prefix += n;
            }
            for (std::size_t i = 0; i < data.size(); ++i)
            {
                const auto slot = counts[(key(source[i]) >> shift) & 2047u]++;
                target[slot] = source[i];
                ptarget[slot] = psource[i];
            }
            std::swap(source, target);
            std::swap(psource, ptarget);
        }
        if (source != data.data())
        {
            std::copy(source, source + data.size(), data.begin());
            std::copy(psource, psource + data.size(), payload.begin());
        }
    }
    // Input must be sorted. Merge equal pairs and OR their extra bytes
    template <class T>
    void unique_pairs_with_payload(std::vector<T> &data, std::vector<std::uint8_t> &payload)
    {
        if (payload.size() != data.size())
            throw std::invalid_argument("pair payload size");
        std::size_t out = 0;
        for (std::size_t i = 0; i < data.size(); ++i)
        {
            if (out && data[out - 1] == data[i])
            {
                payload[out - 1] |= payload[i];
                continue;
            }
            data[out] = data[i];
            payload[out] = payload[i];
            ++out;
        }
        data.resize(out);
        payload.resize(out);
    }
    template <class T> PairSortKind u32_pair_sort_kind(const std::vector<T> &data)
    {
        return u32_pair_sort_kind(
            data, [](const auto &x) { return x.first; }, [](const auto &x) { return x.second; });
    }
    template <class T>
    void sort_u32_pairs(std::vector<T> &data, PairSortKind kind = PairSortKind::Detect)
    {
        sort_u32_pair_records(
            data, [](const auto &x) { return x.first; }, [](const auto &x) { return x.second; },
            kind);
    }
}

// Temporary counters, not a bubble cache
// Check the bound before each increment so bad data can't overflow
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace bf_private_minimality
{
    class PackedPoleOccurrences
    {
        using Narrow = std::array<std::uint32_t, 2>;
        using Wide = std::array<std::uint64_t, 2>;
        std::vector<Narrow> narrow_;
        std::vector<Wide> wide_;
        std::uint64_t bound_;
        bool packed_;
        void increment(std::size_t vertex, unsigned field)
        {
            if (packed_)
            {
                auto &value = narrow_.at(vertex)[field];
                if (value >= bound_)
                    throw std::invalid_argument("pole occurrence exceeds immutable tree bound");
                ++value;
            }
            else
            {
                auto &value = wide_.at(vertex)[field];
                if (value >= bound_)
                    throw std::invalid_argument("pole occurrence exceeds immutable tree bound");
                ++value;
            }
        }

      public:
        PackedPoleOccurrences(std::size_t vertices, std::uint64_t bound, bool permit_packed = true)
            : bound_(bound),
              packed_(permit_packed && bound <= std::numeric_limits<std::uint32_t>::max())
        {
            if (!bound)
                throw std::invalid_argument("pole occurrence bound is empty");
            if (packed_)
                narrow_.resize(vertices);
            else
                wide_.resize(vertices);
        }
        bool packed() const { return packed_; }
        std::size_t size() const { return packed_ ? narrow_.size() : wide_.size(); }
        void occurrence(std::size_t vertex) { increment(vertex, 0); }
        void twin(std::size_t vertex) { increment(vertex, 1); }
        std::array<std::uint64_t, 2> counts(std::size_t vertex) const
        {
            if (packed_)
            {
                const auto &c = narrow_.at(vertex);
                return {c[0], c[1]};
            }
            return wide_.at(vertex);
        }
        void validate() const
        {
            if (packed_)
            {
                for (const auto &c : narrow_)
                    if (c[0] && std::uint64_t(c[0]) != std::uint64_t(c[1]) + 1)
                        throw std::invalid_argument(
                            "compact minimum raw occurrences not pole-connected");
            }
            else
            {
                for (const auto &c : wide_)
                    if (c[0] && c[0] != c[1] + 1)
                        throw std::invalid_argument(
                            "compact minimum raw occurrences not pole-connected");
            }
        }
    };
}

// Tracks which poles are present along a tree, to check that the tree nodes holding a pole
// stay connected.
// Needs bags without repeats, a valid tree and unique cuts
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>
namespace bf_private_minimality
{
    class CompactPresenceBitmap
    {
        std::uint64_t size_;
        std::vector<std::uint64_t> words_;

      public:
        explicit CompactPresenceBitmap(std::uint64_t count) : size_(count)
        {
            const auto words = count / 64u + (count % 64u != 0u);
            if (words > words_.max_size())
                throw std::length_error("minimum64 bitmap domain");
            words_.assign(static_cast<std::size_t>(words), 0u);
        }
        bool contains(std::uint64_t index) const
        {
            if (index >= size_)
                throw std::out_of_range("minimum64 bitmap index");
            return (words_[static_cast<std::size_t>(index / 64u)] >> (index % 64u)) & 1u;
        }
        bool insert(std::uint64_t index)
        {
            if (index >= size_)
                throw std::out_of_range("minimum64 bitmap index");
            auto &word = words_[static_cast<std::size_t>(index / 64u)];
            const auto mask = std::uint64_t{1} << (index % 64u);
            const bool present = (word & mask) != 0u;
            word |= mask;
            return !present;
        }
    };

    class CompactRunningIntersection
    {
        std::vector<std::int32_t> narrow_;
        std::vector<std::int64_t> wide_;
        CompactPresenceBitmap present_;
        std::int64_t bound_;
        void add(std::uint64_t vertex, int amount)
        {
            const auto old = narrow_.empty()
                                 ? wide_.at(static_cast<std::size_t>(vertex))
                                 : std::int64_t(narrow_.at(static_cast<std::size_t>(vertex)));
            if ((amount > 0 && old >= bound_) || (amount < 0 && old <= -bound_))
                throw std::invalid_argument("compact RI occurrence exceeds tree bound");
            const auto next = old + amount;
            if (narrow_.empty())
                wide_[static_cast<std::size_t>(vertex)] = next;
            else
                narrow_[static_cast<std::size_t>(vertex)] = static_cast<std::int32_t>(next);
        }

      public:
        CompactRunningIntersection(std::uint64_t vertices, std::uint32_t tree_nodes)
            : present_(vertices), bound_(tree_nodes)
        {
            if (!vertices || !tree_nodes)
                throw std::invalid_argument("compact RI empty RI domain");
            if (tree_nodes <= std::uint32_t(std::numeric_limits<std::int32_t>::max()))
            {
                if (vertices > narrow_.max_size())
                    throw std::length_error("compact RI RI domain");
                narrow_.assign(static_cast<std::size_t>(vertices), 0);
            }
            else
            {
                if (vertices > wide_.max_size())
                    throw std::length_error("compact RI RI domain");
                wide_.assign(static_cast<std::size_t>(vertices), 0);
            }
        }
        void occurrence(std::uint64_t vertex)
        {
            present_.insert(vertex);
            add(vertex, 1);
        }
        void twin(std::uint64_t vertex)
        {
            if (!present_.contains(vertex))
                throw std::invalid_argument("compact RI pole absent from counted bag");
            add(vertex, -1);
        }
        bool narrow_balance() const noexcept { return !narrow_.empty(); }
        std::uint64_t storage_bytes() const noexcept
        {
            const auto vertices = narrow_.empty() ? wide_.size() : narrow_.size();
            return std::uint64_t(narrow_.size()) * 4u + std::uint64_t(wide_.size()) * 8u +
                   8u * (vertices / 64u + (vertices % 64u != 0u));
        }
        void validate() const
        {
            const auto count = narrow_.empty() ? wide_.size() : narrow_.size();
            for (std::uint64_t i = 0; i < count; ++i)
            {
                const auto value = narrow_.empty()
                                       ? wide_[static_cast<std::size_t>(i)]
                                       : std::int64_t(narrow_[static_cast<std::size_t>(i)]);
                if (value != (present_.contains(i) ? 1 : 0))
                    throw std::invalid_argument("compact RI RAW occurrences not pole-connected");
            }
        }
    };

    // The plain API and counts() are kept for test callers
    class CompactRIAccumulator
    {
        std::optional<CompactRunningIntersection> balance_;
        std::optional<PackedPoleOccurrences> legacy_;

      public:
        CompactRIAccumulator(std::size_t v, std::uint32_t n, bool packed, bool admit)
        {
            if (admit)
                balance_.emplace(v, n);
            else
                legacy_.emplace(v, n, packed);
        }
        bool uses_balance() const noexcept { return balance_.has_value(); }
        void occurrence(std::size_t v)
        {
            if (balance_)
                balance_->occurrence(v);
            else
                legacy_->occurrence(v);
        }
        void twin(std::size_t v)
        {
            if (balance_)
                balance_->twin(v);
            else
                legacy_->twin(v);
        }
        void validate() const
        {
            if (balance_)
                balance_->validate();
            else
                legacy_->validate();
        }
    };

    // One bit per edge, to check that each edge is claimed once and that all are covered.

    // One bit per edge, for one user at a time. Each edge is claimed at most once,
    // so claimed == size means every edge was covered
    class EdgeOwnershipBitmap
    {
        std::size_t edge_count_;
        std::size_t claimed_ = 0;
        std::vector<std::uint64_t> words_;

      public:
        static constexpr std::size_t word_count(std::size_t edges) noexcept
        {
            // Don't use (edges + 63) / 64 because it can overflow
            return edges / 64 + (edges % 64 != 0);
        }

        explicit EdgeOwnershipBitmap(std::size_t edges)
            : edge_count_(edges), words_(word_count(edges), 0)
        {
        }

        std::size_t size() const noexcept { return edge_count_; }
        std::size_t claimed_count() const noexcept { return claimed_; }
        std::size_t storage_bytes() const noexcept { return words_.size() * sizeof(std::uint64_t); }

        // Returns true only the first time an edge in range is marked. Otherwise nothing changes
        bool claim(std::size_t edge) noexcept
        {
            if (edge >= edge_count_)
                return false;
            auto &word = words_[edge / 64];
            const auto bit = std::uint64_t{1} << (edge % 64);
            if (word & bit)
                return false;
            word |= bit;
            ++claimed_;
            return true;
        }

        bool complete() const noexcept { return claimed_ == edge_count_; }
    };

}

// Check that all values are different. Use a bitmap if it is no bigger than
// a sorted copy, else sort
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <vector>
namespace bf_private_minimality
{
    enum class MappingIdentityStrategy
    {
        Sorted,
        Bitmap,
        Sparse
    };
    template <class Iterator>
    MappingIdentityStrategy require_bounded_mapping_injective(Iterator first, Iterator last,
                                                              std::uint64_t domain,
                                                              const char *error)
    {
        using Value = typename std::iterator_traits<Iterator>::value_type;
        static_assert(sizeof(Value) == 4 || sizeof(Value) == 8,
                      "bounded identity requires u32/u64 values");
        const auto count = static_cast<std::uint64_t>(last - first);
        if (!count)
            return MappingIdentityStrategy::Sorted;
        if (std::is_sorted(first, last))
        {
            if (static_cast<std::uint64_t>(*(last - 1)) >= domain ||
                std::adjacent_find(first, last) != last)
                throw std::invalid_argument(error);
            return MappingIdentityStrategy::Sorted;
        }
        const auto words = domain / 64 + (domain % 64 != 0);
        // Don't multiply untrusted sizes here, because it could overflow
        if (words && words <= count / (sizeof(std::uint64_t) / sizeof(Value)))
        {
            std::vector<std::uint64_t> seen(static_cast<std::size_t>(words), 0);
            for (auto i = first; i != last; ++i)
            {
                const auto value = static_cast<std::uint64_t>(*i);
                if (value >= domain)
                    throw std::invalid_argument(error);
                const auto mask = std::uint64_t{1} << (value % 64);
                auto &slot = seen[static_cast<std::size_t>(value / 64)];
                if (slot & mask)
                    throw std::invalid_argument(error);
                slot |= mask;
            }
            return MappingIdentityStrategy::Bitmap;
        }
        std::vector<Value> sorted(first, last);
        std::sort(sorted.begin(), sorted.end());
        if (static_cast<std::uint64_t>(sorted.back()) >= domain ||
            std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument(error);
        return MappingIdentityStrategy::Sparse;
    }
}

// Reads the input edge table without copying it. Each real edge is checked once
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bf_private_minimality
{
    class PhysicalInputEdgeView
    {
      public:
        using value_type = std::pair<std::uint64_t, std::uint64_t>;

      private:
        std::size_t count_ = 0;
        const void *state_ = nullptr;
        value_type (*lookup_)(const void *, std::size_t) = nullptr;
        PhysicalInputEdgeView(std::size_t count, const void *state,
                              value_type (*lookup)(const void *, std::size_t))
            : count_(count), state_(state), lookup_(lookup)
        {
            if (!state || !lookup)
                throw std::invalid_argument("missing borrowed physical edge lookup");
        }

      public:
        PhysicalInputEdgeView(const std::vector<value_type> &values)
            : PhysicalInputEdgeView(
                  values.size(), &values, [](const void *state, std::size_t index) -> value_type
                  { return static_cast<const std::vector<value_type> *>(state)->at(index); })
        {
        }
        // Takes an lvalue so a temporary lookup cannot be passed. The lookup must outlive the pass
        template <class Lookup>
        static PhysicalInputEdgeView borrow(std::size_t count, Lookup &lookup)
        {
            return PhysicalInputEdgeView(count, &lookup,
                                         [](const void *state, std::size_t index) -> value_type
                                         { return (*static_cast<const Lookup *>(state))(index); });
        }
        bool same_backing(const PhysicalInputEdgeView &other) const noexcept
        {
            return count_ == other.count_ && state_ == other.state_ && lookup_ == other.lookup_;
        }
        std::size_t size() const noexcept { return count_; }
        bool empty() const noexcept { return count_ == 0; }
        value_type operator[](std::size_t index) const
        {
            if (index >= count_)
                throw std::out_of_range("borrowed physical edge index");
            return lookup_(state_, index);
        }
    };
}

// Edge endpoints with ids local to one block.
// Use only after checking that local ids map to distinct graph ids

namespace bf_private_minimality
{
    class BlockLocalPhysicalInputEdgeView
    {
        PhysicalInputEdgeView endpoints_;
        PhysicalInputEdgeView raw_fallback_;
        haplobubble::TwoSepNodeProjection projection_;
        std::uint64_t block_;

        BlockLocalPhysicalInputEdgeView(PhysicalInputEdgeView endpoints,
                                        PhysicalInputEdgeView raw_fallback,
                                        const haplobubble::TwoSepNodeProjection &projection,
                                        std::uint64_t block)
            : endpoints_(endpoints), raw_fallback_(raw_fallback), projection_(projection),
              block_(block)
        {
            if (!projection.block_nodes || !projection.raw_nodes || !projection.to_raw_global ||
                !projection.invalid_raw)
                throw std::invalid_argument(
                    "local physical endpoints require a complete RAW projection");
        }

      public:
        // The lookup must be an lvalue. Its table and the node mapping must outlive this call
        template <class Lookup>
        static BlockLocalPhysicalInputEdgeView
        borrow(const PhysicalInputEdgeView &raw_fallback, Lookup &lookup,
               const haplobubble::TwoSepNodeProjection &projection, std::uint64_t block)
        {
            return {PhysicalInputEdgeView::borrow(raw_fallback.size(), lookup), raw_fallback,
                    projection, block};
        }
        void require_binding(const haplobubble::TwoSepNodeProjection &projection,
                             std::uint64_t block, const PhysicalInputEdgeView &raw_fallback) const
        {
            if (block != block_ || !raw_fallback_.same_backing(raw_fallback) ||
                raw_fallback.size() != endpoints_.size() || projection.state != projection_.state ||
                projection.block_nodes != projection_.block_nodes ||
                projection.raw_nodes != projection_.raw_nodes ||
                projection.to_raw_global != projection_.to_raw_global ||
                projection.invalid_raw != projection_.invalid_raw)
                throw std::invalid_argument(
                    "local physical endpoints belong to another block/projection");
        }
        bool matches(std::size_t edge, std::uint32_t a, std::uint32_t b) const
        {
            const auto pair = endpoints_[edge];
            if (a >= projection_.block_nodes || b >= projection_.block_nodes ||
                pair.first >= projection_.block_nodes || pair.second >= projection_.block_nodes)
                throw std::invalid_argument("local physical endpoint outside block mapping");
            return (pair.first == a && pair.second == b) || (pair.first == b && pair.second == a);
        }
    };
}

// Checks an R node skeleton, read in place as CSR. It must be simple, biconnected and
// have min degree 3. Triconnectivity is not checked
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bf_private_minimality
{
    template <class Skeleton>
    void verify_native_r_family_admission_borrowed_csr(const Skeleton &skeleton)
    {
        const auto vertices = skeleton.node_count(), edges = skeleton.edge_count();
        const auto absent = std::numeric_limits<std::uint32_t>::max();
        if (vertices < 4u || vertices == absent || edges < 4u)
            throw std::invalid_argument("compact R family shape");
        const auto expected = 2ull * edges;
        std::uint64_t total = 0;
        {
            // One mark per node finds repeated edges without sorting. A total of 2E means every edge was seen
            std::vector<std::uint32_t> seen(vertices, absent);
            for (std::uint32_t vertex = 0; vertex < vertices; ++vertex)
            {
                const auto incidence = skeleton.incidences(vertex);
                if (incidence.size() < 3u)
                    throw std::invalid_argument("compact R degree below three");
                if (incidence.size() > std::min(edges, vertices - 1u) ||
                    incidence.size() > expected - total)
                    throw std::invalid_argument("compact R CSR incidence coverage");
                total += incidence.size();
                for (const auto index : incidence)
                {
                    if (index >= edges)
                        throw std::invalid_argument("compact R CSR edge range");
                    const auto edge = skeleton.edge(index);
                    if (edge.source >= vertices || edge.target >= vertices ||
                        edge.source == edge.target ||
                        (edge.source != vertex && edge.target != vertex))
                        throw std::invalid_argument("compact R invalid CSR incidence");
                    const auto other = edge.source == vertex ? edge.target : edge.source;
                    if (seen[other] == vertex)
                        throw std::invalid_argument("compact R duplicate or parallel incidence");
                    seen[other] = vertex;
                }
            }
        }
        if (total != expected)
            throw std::invalid_argument("compact R CSR incomplete edge coverage");
        std::vector<std::uint32_t> parent(vertices, absent), entry(vertices, 0u), low(vertices, 0u);
        struct Frame
        {
            std::uint32_t vertex, next;
        };
        std::vector<Frame> stack;
        std::uint32_t clock = 1u, root_children = 0u;
        entry[0] = low[0] = 1u;
        stack.push_back({0u, 0u});
        while (!stack.empty())
        {
            auto &frame = stack.back();
            const auto vertex = frame.vertex;
            const auto incidence = skeleton.incidences(vertex);
            if (frame.next < incidence.size())
            {
                const auto edge = skeleton.edge(incidence.at(frame.next++));
                const auto other = edge.source == vertex ? edge.target : edge.source;
                if (!entry[other])
                {
                    parent[other] = vertex;
                    if (vertex == 0u)
                        ++root_children;
                    entry[other] = low[other] = ++clock;
                    stack.push_back({other, 0u});
                }
                else if (other != parent[vertex])
                    low[vertex] = std::min(low[vertex], entry[other]);
            }
            else
            {
                stack.pop_back();
                if (parent[vertex] != absent)
                {
                    const auto previous = parent[vertex];
                    low[previous] = std::min(low[previous], low[vertex]);
                    if (parent[previous] != absent && low[vertex] >= entry[previous])
                        throw std::invalid_argument("compact R articulation is not admitted");
                }
            }
        }
        if (clock != vertices || root_children > 1u)
            throw std::invalid_argument(
                "compact R family is disconnected or has a root articulation");
    }

    // Drops 2 separation pairs on a tree edge next to a P node, because the P node
    // already gives the same pair. Used by --minimality.

    // Drops pairs on a tree edge next to a P node, because the P node gives the same pair.
    // Pairs on R and S tree edges and pairs inside one node are kept
    template <class Reader>
    class CanonicalPCutStorageSink final : public haplobubble::CanonicalTwoSepSink
    {
      public:
        CanonicalPCutStorageSink(haplobubble::CanonicalTwoSepSink &output, const Reader *reader,
                                 bool enabled)
            : output_(output), reader_(reader), enabled_(enabled && reader != nullptr)
        {
        }
        void push(const haplobubble::CanonicalTwoSepOccurrence &value) override
        {
            if (enabled_ && value.child_tree_node != value.parent_tree_node &&
                (reader_->node_type(value.child_tree_node) == 1u ||
                 reader_->node_type(value.parent_tree_node) == 1u))
            {
                ++omitted_;
                return;
            }
            output_.push(value);
        }
        void push_clique(const haplobubble::CanonicalTwoSepCliqueView &value) override
        {
            output_.push_clique(value);
        }
        // Dropped cuts have the same sides as the kept P node pair, so the output decides if sides are wanted
        bool wants_signed_endpoints() const noexcept override
        {
            return output_.wants_signed_endpoints();
        }
        std::uint64_t omitted_pairs() const noexcept { return omitted_; }

      private:
        haplobubble::CanonicalTwoSepSink &output_;
        const Reader *reader_;
        bool enabled_;
        std::uint64_t omitted_ = 0;
    };

}

// Builds the first list of factors from the graph. No haplotype or class filter is applied here
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bf_private_minimality
{
    class InitialFactorCatalogue
    {
        using Key = std::pair<std::uint64_t, std::uint64_t>;
        struct Factor
        {
            std::vector<std::uint64_t> endpoints;
            std::vector<Key> excluded;
            std::uint64_t block;
            std::uint32_t tree_node;
        };
        // Sorted (graph vertex, factor id) pairs. Size grows with endpoints, not with pairs
        std::vector<std::pair<std::uint64_t, std::size_t>> memberships_;
        std::vector<Key> explicit_;
        std::vector<Factor> factors_;
        const std::uint64_t raw_count_;
        bool sealed_ = false;
        bool readable_ = true;
        void require_open() const
        {
            if (sealed_)
                throw std::logic_error("initial initial catalogue is immutable after seal");
        }
        static Key key(std::uint64_t a, std::uint64_t b) { return a < b ? Key{a, b} : Key{b, a}; }

      public:
        explicit InitialFactorCatalogue(std::uint64_t raw_count) : raw_count_(raw_count)
        {
            if (!raw_count)
                throw std::invalid_argument("empty raw ID domain");
        }
        void mark_not_retained()
        {
            require_open();
            if (!factors_.empty() || !explicit_.empty())
                throw std::logic_error("nonempty initial catalogue cannot be marked discarded");
            readable_ = false;
        }
        void add(const haplobubble::CanonicalTwoSepOccurrence &occurrence)
        {
            require_open();
            if (occurrence.key.lo >= occurrence.key.hi || occurrence.key.hi >= raw_count_)
                throw std::invalid_argument("noncanonical initial physical pair");
            explicit_.emplace_back(occurrence.key.lo, occurrence.key.hi);
        }
        void add(const haplobubble::CanonicalTwoSepCliqueView &view)
        {
            require_open();
            if (view.endpoint_count < 3 || view.endpoints == nullptr ||
                view.endpoint_count > std::numeric_limits<std::size_t>::max() ||
                view.full_exclusion_count > std::numeric_limits<std::size_t>::max() ||
                (view.full_exclusion_count && view.full_exclusions == nullptr))
                throw std::invalid_argument("unbound initial physical factor");
            Factor factor{{}, {}, view.block, view.tree_node};
            factor.endpoints.assign(view.endpoints, view.endpoints + view.endpoint_count);
            if (factor.endpoints.back() >= raw_count_ ||
                !std::is_sorted(factor.endpoints.begin(), factor.endpoints.end()) ||
                std::adjacent_find(factor.endpoints.begin(), factor.endpoints.end()) !=
                    factor.endpoints.end())
                throw std::invalid_argument(
                    "initial factor endpoints not injective canonical raw IDs");
            factor.excluded.reserve(static_cast<std::size_t>(view.full_exclusion_count));
            for (std::uint64_t i = 0; i < view.full_exclusion_count; ++i)
            {
                const auto &ex = view.full_exclusions[i];
                if (ex.first_index >= ex.second_index || ex.second_index >= view.endpoint_count ||
                    ex.nontrivial_topology_mask != 0 || ex.topology_mask_override != 0)
                    throw std::invalid_argument(
                        "initial initial catalogue exception is not a full exclusion");
                factor.excluded.emplace_back(factor.endpoints[ex.first_index],
                                             factor.endpoints[ex.second_index]);
            }
            std::sort(factor.excluded.begin(), factor.excluded.end());
            factor.excluded.erase(std::unique(factor.excluded.begin(), factor.excluded.end()),
                                  factor.excluded.end());
            factors_.push_back(std::move(factor));
        }
        void seal()
        {
            require_open();
            std::vector<std::pair<std::uint64_t, std::size_t>> inverse;
            std::size_t count = 0;
            for (const auto &factor : factors_)
            {
                if (factor.endpoints.size() > inverse.max_size() - count)
                    throw std::length_error("initial inverse membership domain overflow");
                count += factor.endpoints.size();
            }
            inverse.reserve(count);
            for (std::size_t id = 0; id < factors_.size(); ++id)
                for (auto raw : factors_[id].endpoints)
                    inverse.emplace_back(raw, id);
            std::sort(inverse.begin(), inverse.end());
            std::sort(explicit_.begin(), explicit_.end());
            explicit_.erase(std::unique(explicit_.begin(), explicit_.end()), explicit_.end());
            memberships_ = std::move(inverse);
            sealed_ = true;
        }
        bool contains(std::uint64_t a, std::uint64_t b) const
        {
            if (!sealed_)
                throw std::logic_error("unsealed initial initial catalogue");
            if (!readable_)
                throw std::logic_error(
                    "qualification initial catalogue catalogue was not retained");
            if (a >= raw_count_ || b >= raw_count_)
                throw std::out_of_range("initial raw ID");
            if (a == b)
                return false;
            const auto pair = key(a, b);
            if (std::binary_search(explicit_.begin(), explicit_.end(), pair))
                return true;
            auto left = std::lower_bound(memberships_.begin(), memberships_.end(),
                                         std::make_pair(pair.first, std::size_t{0}));
            auto left_end = std::upper_bound(
                left, memberships_.end(),
                std::make_pair(pair.first, std::numeric_limits<std::size_t>::max()));
            auto right = std::lower_bound(memberships_.begin(), memberships_.end(),
                                          std::make_pair(pair.second, std::size_t{0}));
            auto right_end = std::upper_bound(
                right, memberships_.end(),
                std::make_pair(pair.second, std::numeric_limits<std::size_t>::max()));
            if (left_end - left > right_end - right)
            {
                std::swap(left, right);
                std::swap(left_end, right_end);
            }
            if (right == right_end)
                return false;
            const auto right_raw = right->first;
            // Binary search the larger list, and never rescan a big pole's list for each small leaf
            for (; left != left_end; ++left)
            {
                if (!std::binary_search(right, right_end, std::make_pair(right_raw, left->second)))
                    continue;
                const auto &excluded = factors_[left->second].excluded;
                if (!std::binary_search(excluded.begin(), excluded.end(), pair))
                    return true;
                // Excluded from this clique only, so keep looking in the other cliques
            }
            return false;
        }
        std::size_t factor_count() const noexcept { return factors_.size(); }
        std::size_t membership_count() const noexcept { return memberships_.size(); }
        std::size_t explicit_count() const noexcept { return explicit_.size(); }
    };
}

// Simple version for a single query. The main collector does not use it
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bf_private_minimality
{
    using Pair = std::pair<std::uint64_t, std::uint64_t>;

    struct CycleAdmission
    {
        bool complete_initial_catalogue = false;
        bool complete_closed_region_family = false;
        bool all_raw_serial_junctions_exposed = false;
        bool expansion_atoms_have_no_admissible_serial_split = false;
        std::string producer_binding;
    };

    struct ArcSplit
    {
        std::size_t start, length, left_length;
        std::uint64_t junction;
    };

    class SerialCycleKernel
    {
        // keeps only the small order and flag arrays, never the full pair set
        std::vector<std::uint64_t> vertices_;
        std::vector<std::uint8_t> adjacency_;
        // Bit 0 means the pair was in the first set, bit 1 marks a non atomic branch,
        // bit 2 (first byte only) means summaries are set. Saves one vector per S skeleton
        std::size_t advance(std::size_t start, std::size_t distance) const
        {
            // avoids start + distance overflow on big inputs
            const auto tail = vertices_.size() - start;
            return distance >= tail ? distance - tail : start + distance;
        }
        void validate_arc(std::size_t start, std::size_t length) const
        {
            if (start >= size() || length == 0 || length >= size() ||
                !initial_contains(start, advance(start, length)))
                throw std::invalid_argument("arc is outside the bound initial initial catalogue");
        }

      public:
        SerialCycleKernel(std::vector<std::uint64_t> cyclic_raw,
                          std::vector<std::uint8_t> adjacency, const CycleAdmission &admission,
                          bool prevalidated_raw_injective = false)
            : vertices_(std::move(cyclic_raw)), adjacency_(std::move(adjacency))
        {
            if (!admission.complete_initial_catalogue || !admission.complete_closed_region_family ||
                !admission.all_raw_serial_junctions_exposed ||
                !admission.expansion_atoms_have_no_admissible_serial_split ||
                admission.producer_binding.empty())
                throw std::invalid_argument("missing complete raw-cycle producer binding");
            if (size() < 3 || adjacency_.size() != size() ||
                std::any_of(adjacency_.begin(), adjacency_.end(),
                            [](auto flag) { return flag > 1; }))
                throw std::invalid_argument("invalid cycle or initial adjacency flags");
            // Pass true only if the map from block nodes to graph nodes and this cycle were already checked
            if (!prevalidated_raw_injective)
            {
                auto sorted = vertices_;
                std::sort(sorted.begin(), sorted.end());
                if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
                    throw std::invalid_argument("raw cycle vertices must be injective");
            }
        }
        std::size_t size() const noexcept { return vertices_.size(); }
        void bind_exact_branch_atomicity(std::vector<std::uint8_t> flags,
                                         const std::string &physical_binding)
        {
            if ((adjacency_.front() & 4u) || physical_binding.empty() || flags.size() != size() ||
                std::any_of(flags.begin(), flags.end(), [](auto f) { return f > 1; }))
                throw std::invalid_argument("invalid exact branch atomicity binding");
            for (std::size_t i = 0; i < size(); ++i)
                if (!flags[i])
                    adjacency_[i] |= 2u;
            adjacency_.front() |= 4u;
        }
        bool initial_contains(std::size_t a, std::size_t b) const
        {
            if (a >= size() || b >= size())
                throw std::out_of_range("cycle position");
            if (a == b)
                return false;
            if (advance(a, 1) == b)
                return (adjacency_[a] & 1u) != 0;
            if (advance(b, 1) == a)
                return (adjacency_[b] & 1u) != 0;
            return true;
        }
        bool arc_is_minimal(std::size_t start, std::size_t length) const
        {
            validate_arc(start, length);
            if (length == 1)
                return (adjacency_[start] & 2u) == 0;
            const bool first = (adjacency_[start] & 1u) != 0;
            const bool last = (adjacency_[advance(start, length - 1)] & 1u) != 0;
            if (length == 2)
                return !(first && last);
            if (length == 3)
                return !(first || last);
            return false;
        }
        bool minimality_exists(std::size_t a, std::size_t b) const
        {
            if (!initial_contains(a, b))
                throw std::invalid_argument("pair is outside the initial initial catalogue");
            const auto length = b >= a ? b - a : size() - (a - b);
            return arc_is_minimal(a, length) || arc_is_minimal(b, size() - length);
        }
        ArcSplit rejection_split(std::size_t start, std::size_t length) const
        {
            if (arc_is_minimal(start, length))
                throw std::invalid_argument("atomic region has no rejection certificate");
            if (length == 1)
                throw std::invalid_argument(
                    "serial expansion needs its child-region certificate, not a cycle junction");
            const auto left = length == 2   ? 1u
                              : length == 3 ? ((adjacency_[start] & 1u) ? 1u : 2u)
                                            : 2u;
            return {start, length, left, vertices_[advance(start, left)]};
        }
        template <class Sink> void visit_candidates(Sink &&sink) const
        {
            // At most 3k tests and no k^2 list. Duplicates are merged later by the union step
            visit_candidate_positions([&](std::size_t a, std::size_t b)
                                      { sink(std::minmax(vertices_[a], vertices_[b])); });
        }
        // Same candidates, given as positions (a, b) with b from a+1 to a+3. Signed mode reads both node sides
        template <class Sink> void visit_candidate_positions(Sink &&sink) const
        {
            for (std::size_t a = 0; a < size(); ++a)
            {
                for (std::size_t distance = 1; distance <= 3 && distance < size(); ++distance)
                {
                    const auto b = advance(a, distance);
                    if (initial_contains(a, b) && minimality_exists(a, b))
                        sink(a, b);
                }
            }
        }
        std::uint64_t vertex(std::size_t position) const { return vertices_.at(position); }
        template <class Sink> void visit_minimal_arcs(Sink &&sink) const
        {
            // order follows the cycle and is not sorted, and each region spans at most three S edges
            for (std::size_t a = 0; a < size(); ++a)
            {
                for (std::size_t distance = 1; distance <= 3 && distance < size(); ++distance)
                {
                    const auto b = advance(a, distance);
                    if (initial_contains(a, b) && arc_is_minimal(a, distance))
                        sink(Pair{std::min(vertices_[a], vertices_[b]),
                                  std::max(vertices_[a], vertices_[b])},
                             a, distance);
                }
            }
        }
        std::vector<Pair> retained_pairs() const
        {
            std::vector<Pair> out;
            visit_candidates([&](auto key) { out.emplace_back(key.first, key.second); });
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return out;
        }
    };

    // Builds the cycle of an S node skeleton in edge order, for the single thread cycle check.
    struct BoundCycle
    {
        std::uint64_t block;
        std::uint32_t tree_node;
        std::vector<std::uint32_t> cyclic_local_edges;
        SerialCycleKernel kernel;
    };

    // Builds the cycle of an S skeleton, ordered by its edge incidences.
    // The caller gives the starting region membership and how to close the region
    template <class Skeleton, class ProjectRaw, class InitialContains>
    BoundCycle bind_skeleton_cycle(const Skeleton &skeleton, ProjectRaw &&project_raw,
                                   InitialContains &&initial_contains,
                                   const CycleAdmission &admission, std::uint64_t block,
                                   std::uint32_t tree_node)
    {
        const std::uint32_t invalid = std::numeric_limits<std::uint32_t>::max();
        const auto n = skeleton.node_count();
        if (!skeleton.valid() || n < 3 || n == invalid || skeleton.edge_count() != n)
            throw std::invalid_argument("S skeleton must be one nonempty raw cycle");
        std::vector<std::array<std::uint32_t, 2>> incidence(n, {invalid, invalid});
        for (std::uint32_t edge = 0; edge < n; ++edge)
        {
            const auto record = skeleton.edge(edge);
            if (record.source >= n || record.target >= n || record.source == record.target)
                throw std::invalid_argument("invalid S incidence");
            for (auto node : {record.source, record.target})
            {
                auto &slots = incidence[node];
                if (slots[0] == invalid)
                    slots[0] = edge;
                else if (slots[1] == invalid)
                    slots[1] = edge;
                else
                    throw std::invalid_argument("S incidence degree exceeds two");
            }
        }
        for (auto slots : incidence)
            if (slots[1] == invalid)
                throw std::invalid_argument("S incidence degree is not two");
        std::vector<std::uint8_t> seen(n, 0), adjacency;
        std::vector<std::uint64_t> vertices;
        std::vector<std::uint32_t> edges;
        vertices.reserve(n);
        edges.reserve(n);
        adjacency.reserve(n);
        std::uint32_t current = 0, previous_edge = invalid;
        for (std::uint32_t step = 0; step < n; ++step)
        {
            if (seen[current])
                throw std::invalid_argument("S consists of multiple cycles");
            seen[current] = 1;
            const auto slots = incidence[current];
            const auto edge = slots[0] == previous_edge ? slots[1] : slots[0];
            const auto record = skeleton.edge(edge);
            const auto next = record.source == current ? record.target : record.source;
            const auto a = project_raw(skeleton.original(current));
            const auto b = project_raw(skeleton.original(next));
            vertices.push_back(a);
            edges.push_back(edge);
            // The callback may only check if the pair is in the first set, nothing else
            if constexpr (std::is_invocable_v<InitialContains, std::uint32_t, std::uint64_t,
                                              std::uint64_t>)
                adjacency.push_back(initial_contains(edge, a, b) ? 1 : 0);
            else
                adjacency.push_back(initial_contains(a, b) ? 1 : 0);
            current = next;
            previous_edge = edge;
        }
        if (current != 0)
            throw std::invalid_argument("S cyclic walk does not close exactly");
        return {block, tree_node, std::move(edges),
                SerialCycleKernel(std::move(vertices), std::move(adjacency), admission)};
    }
}

// Summaries of the two sides of each cut in the directed SPQR tree
// Readers may point to their parent's data instead of copying it
#include <array>
#include <limits>

namespace bf_private_minimality
{
    class NativeCutSideAtomicity
    {
      public:
        static constexpr std::size_t real_slot = std::numeric_limits<std::size_t>::max();
        struct ImmutableSide
        {
            std::uint32_t local, twin_local;
            std::uint8_t type;
        };
        // The tree columns must stay alive and must not change while this table exists
        struct ImmutableIncidences
        {
            const std::uint32_t *parent_edges = nullptr;
            const std::uint32_t *parent_twin_edges = nullptr;
            const std::uint8_t *node_types = nullptr;
            const void *context = nullptr;
            std::size_t (*delegated_source)(const void *, std::size_t) = nullptr;
        };

      private:
        static constexpr std::uint32_t bad = std::numeric_limits<std::uint32_t>::max();
        static constexpr std::uint64_t local_mask = (std::uint64_t{1} << 30) - 1;
        struct Side
        {
            std::uint32_t local = bad, twin_local = bad;
            std::uint8_t type = 3, atomic = 3;
        };
        struct Link
        {
            Pair poles{};
            std::array<Side, 2> sides;
        };
        struct CompactLink
        {
            std::uint32_t first = 0, second = 0;
            std::array<std::uint64_t, 2> sides{{~std::uint64_t{0}, ~std::uint64_t{0}}};
        };
        static_assert(sizeof(CompactLink) == 24, "compact cut record");
        std::vector<Link> links_;
        std::vector<CompactLink> compact_;
        // Separate arrays avoid padding, so each tree link takes 9 bytes
        static_assert(sizeof(std::array<std::uint32_t, 2>) == 8, "compact cut pole pair");
        std::vector<std::array<std::uint32_t, 2>> borrowed_poles_;
        std::vector<std::uint8_t> borrowed_flags_;
        ImmutableIncidences immutable_;
        const std::uint32_t *parents_;
        std::uint32_t root_, nodes_;
        std::uint64_t raw_bound_ = 0, incidence_bound_ = 0;
        std::vector<std::pair<std::size_t, std::size_t>> delegated_;
        bool borrowed_storage_ = false, borrowed_delegations_ = false, resolved_ = false;
        bool root_witness_claimed_ = false;
        std::size_t size() const { return nodes_; }
        std::size_t link_index(std::size_t child) const
        {
            if (child >= size() || child == root_)
                throw std::invalid_argument("exact cut outside actual tree link");
            return child - (child > root_);
        }
        ImmutableSide immutable_side(std::size_t slot) const
        {
            link_index(slot / 2);
            const auto child = slot / 2;
            const auto parent = parents_[child];
            if (parent >= size() || parent == child)
                throw std::invalid_argument("invalid immutable exact cut parent");
            const auto local = immutable_.parent_edges[child],
                       twin = immutable_.parent_twin_edges[child];
            const auto value = slot % 2 ? ImmutableSide{twin, local, immutable_.node_types[parent]}
                                        : ImmutableSide{local, twin, immutable_.node_types[child]};
            if (value.local == bad || value.twin_local == bad || value.type > 2)
                throw std::invalid_argument("invalid immutable exact cut coordinates/type");
            return value;
        }
        std::uint8_t verdict(std::size_t slot) const
        {
            if (!borrowed_storage_)
            {
                if (compact_.empty())
                    return links_.at(slot / 2).sides[slot % 2].atomic;
                return static_cast<std::uint8_t>(compact_.at(slot / 2).sides[slot % 2] >> 62);
            }
            return static_cast<std::uint8_t>(
                (borrowed_flags_.at(link_index(slot / 2)) >> (2 * (slot % 2))) & 3u);
        }
        Side side(std::size_t slot) const
        {
            if (borrowed_storage_)
            {
                const auto value = immutable_side(slot);
                return {value.local, value.twin_local, value.type, verdict(slot)};
            }
            if (compact_.empty())
                return links_.at(slot / 2).sides[slot % 2];
            const auto word = compact_.at(slot / 2).sides[slot % 2];
            const auto local = word & local_mask, twin = (word >> 30) & local_mask;
            return {local == local_mask ? bad : static_cast<std::uint32_t>(local),
                    twin == local_mask ? bad : static_cast<std::uint32_t>(twin),
                    static_cast<std::uint8_t>((word >> 60) & 3),
                    static_cast<std::uint8_t>((word >> 62) & 3)};
        }
        void set_side(std::size_t slot, Side value)
        {
            if (borrowed_storage_)
            {
                auto &flags = borrowed_flags_.at(link_index(slot / 2));
                const auto shift = 2 * (slot % 2);
                flags =
                    static_cast<std::uint8_t>((flags & ~(3u << shift)) | (value.atomic << shift));
                return;
            }
            if (compact_.empty())
            {
                links_.at(slot / 2).sides[slot % 2] = value;
                return;
            }
            if (value.local >= incidence_bound_ || value.twin_local >= incidence_bound_ ||
                value.local >= local_mask || value.twin_local >= local_mask)
                throw std::invalid_argument("compact cut index outside immutable incidence bound");
            compact_.at(slot / 2).sides[slot % 2] =
                std::uint64_t(value.local) | (std::uint64_t(value.twin_local) << 30) |
                (std::uint64_t(value.type) << 60) | (std::uint64_t(value.atomic) << 62);
        }
        Pair poles(std::size_t child) const
        {
            if (borrowed_storage_)
            {
                const auto &c = borrowed_poles_.at(link_index(child));
                return {c[0], c[1]};
            }
            if (compact_.empty())
                return links_.at(child).poles;
            const auto &c = compact_.at(child);
            return {c.first, c.second};
        }
        void set_poles(std::size_t child, Pair value)
        {
            if (borrowed_storage_)
            {
                if (value.second >= raw_bound_)
                    throw std::invalid_argument("compact cut poles outside immutable RAW bound");
                borrowed_poles_.at(link_index(child)) = {static_cast<std::uint32_t>(value.first),
                                                         static_cast<std::uint32_t>(value.second)};
                return;
            }
            if (compact_.empty())
            {
                links_.at(child).poles = value;
                return;
            }
            if (value.second >= raw_bound_)
                throw std::invalid_argument("compact cut poles outside immutable RAW bound");
            auto &c = compact_.at(child);
            c.first = static_cast<std::uint32_t>(value.first);
            c.second = static_cast<std::uint32_t>(value.second);
        }
        void resolve_delegation(std::size_t destination, std::size_t source)
        {
            if (source == real_slot || source == destination || source / 2 >= size() ||
                source / 2 == root_)
                throw std::invalid_argument("invalid P2 delegated cut summary");
            const auto s = side(source);
            if (s.type == 1 || s.atomic > 1)
                throw std::invalid_argument("unresolved or P/P delegated exact cut");
            auto d = side(destination);
            d.atomic = s.atomic;
            set_side(destination, d);
        }

      public:
        NativeCutSideAtomicity(std::uint32_t nodes, std::uint32_t root,
                               const std::uint32_t *parents, std::uint64_t raw_bound = 0,
                               std::uint64_t incidence_bound = 0,
                               ImmutableIncidences immutable = {nullptr, nullptr, nullptr, nullptr,
                                                                nullptr})
            : immutable_(immutable), parents_(parents), root_(root), nodes_(nodes)
        {
            if (!nodes || root >= nodes || !parents || parents[root] != bad)
                throw std::invalid_argument("exact cut table requires an immutable rooted tree");
            if ((immutable.parent_edges || immutable.parent_twin_edges || immutable.node_types ||
                 immutable.context || immutable.delegated_source) &&
                (!immutable.parent_edges || !immutable.parent_twin_edges || !immutable.node_types ||
                 !immutable.context || !immutable.delegated_source))
                throw std::invalid_argument("incomplete immutable exact cut capability");
            if (immutable.context && raw_bound &&
                raw_bound <= std::uint64_t(std::numeric_limits<std::uint32_t>::max()) + 1u)
            {
                raw_bound_ = raw_bound;
                borrowed_storage_ = true;
                borrowed_poles_.resize(std::size_t(nodes) - 1u);
                borrowed_flags_.assign(std::size_t(nodes) - 1u, 15u);
            }
            else if (raw_bound && raw_bound <= std::numeric_limits<std::uint32_t>::max() &&
                     incidence_bound && incidence_bound <= local_mask)
            {
                raw_bound_ = raw_bound;
                incidence_bound_ = incidence_bound;
                compact_.resize(nodes);
            }
            else
                links_.resize(nodes);
        }
        bool uses_compact_storage() const { return borrowed_storage_ || !compact_.empty(); }
        bool borrows_immutable_incidences() const { return borrowed_storage_; }
        // Uses a spare flag bit in the node's parent link, so no extra bitmap. The root has no link
        bool claim_node_witness(std::uint32_t node)
        {
            if (!borrowed_storage_ || node >= size())
                throw std::invalid_argument("node witness needs immutable compact cut storage");
            if (node == root_)
            {
                const bool first = !root_witness_claimed_;
                root_witness_claimed_ = true;
                return first;
            }
            auto &flags = borrowed_flags_.at(link_index(node));
            const bool first = (flags & 16u) == 0u;
            flags |= 16u;
            return first;
        }
        std::size_t retained_summary_bytes() const
        {
            return links_.capacity() * sizeof(Link) + compact_.capacity() * sizeof(CompactLink) +
                   borrowed_poles_.capacity() * sizeof(borrowed_poles_[0]) +
                   borrowed_flags_.capacity() + delegated_.capacity() * sizeof(delegated_[0]);
        }
        std::size_t slot(std::uint32_t node, std::uint32_t neighbor) const
        {
            if (node >= size() || neighbor >= size() || node == neighbor)
                throw std::invalid_argument("exact cut invalid neighbor");
            if (parents_[node] == neighbor)
                return std::size_t(node) * 2;
            if (parents_[neighbor] == node)
                return std::size_t(neighbor) * 2 + 1;
            throw std::invalid_argument("exact cut outside actual tree incidence");
        }
        void bind(std::size_t index, Pair value, std::uint32_t local, std::uint32_t twin_local,
                  std::uint8_t type, std::uint8_t atomic, std::size_t delegated_to = real_slot)
        {
            if (resolved_ || value.first >= value.second || type > 2 || atomic > 2 ||
                index / 2 == root_ || local == bad || twin_local == bad)
                throw std::invalid_argument("exact cut summary outside binding domain");
            if (verdict(index) != 3)
                throw std::invalid_argument("duplicate exact directed cut summary");
            if (borrowed_storage_)
            {
                const auto expected = immutable_side(index);
                if (local != expected.local || twin_local != expected.twin_local ||
                    type != expected.type)
                    throw std::invalid_argument(
                        "exact cut disagrees with immutable coordinates/type");
            }
            if (verdict(index ^ 1) != 3 && poles(index / 2) != value)
                throw std::invalid_argument("exact cut reciprocal poles disagree");
            if ((borrowed_storage_ && value.second >= raw_bound_) ||
                (!compact_.empty() && (value.second >= raw_bound_ || local >= incidence_bound_ ||
                                       twin_local >= incidence_bound_)))
                throw std::invalid_argument("compact cut summary outside immutable bounds");
            if (atomic == 2)
            {
                if (type != 1 || delegated_to == real_slot || delegated_to == index ||
                    delegated_to / 2 >= size() || delegated_to / 2 == root_ ||
                    (borrowed_storage_ &&
                     immutable_.delegated_source(immutable_.context, index) != delegated_to))
                    throw std::invalid_argument("invalid P2 delegated cut summary");
            }
            else if (delegated_to != real_slot)
                throw std::invalid_argument("atomic/non-atomic direct side must not delegate");
            set_poles(index / 2, value);
            set_side(index, {local, twin_local, type, atomic});
            if (atomic == 2)
            {
                if (borrowed_storage_)
                    borrowed_delegations_ = true;
                else
                    delegated_.push_back({index, delegated_to});
            }
        }
        void resolve()
        {
            if (resolved_)
                throw std::invalid_argument("exact cut table already resolved");
            for (std::size_t child = 0; child < size(); ++child)
                if (child != root_)
                {
                    const auto a = side(child * 2), b = side(child * 2 + 1);
                    if (a.atomic == 3 || b.atomic == 3 || a.local != b.twin_local ||
                        b.local != a.twin_local || (a.type < 2 && a.type == b.type))
                        throw std::invalid_argument(
                            "incomplete/nonreciprocal/unnormalized exact cut summaries");
                }
            if (borrowed_storage_ && borrowed_delegations_)
            {
                for (std::size_t child = 0; child < size(); ++child)
                    if (child != root_)
                        for (std::size_t direction = 0; direction < 2; ++direction)
                        {
                            const auto destination = child * 2 + direction;
                            if (verdict(destination) == 2)
                                resolve_delegation(
                                    destination,
                                    immutable_.delegated_source(immutable_.context, destination));
                        }
            }
            else
                for (const auto &[destination, source] : delegated_)
                    resolve_delegation(destination, source);
            resolved_ = true;
        }
        std::uint8_t atomic(std::size_t index) const
        {
            if (!resolved_)
                throw std::logic_error("exact cut table is not resolved");
            if (index == real_slot)
                return 1;
            const auto value = verdict(index);
            if (value > 1)
                throw std::logic_error("exact cut unresolved verdict");
            return value;
        }
        template <class Sink> void visit_atomic_cuts(Sink &&sink) const
        {
            if (!resolved_)
                throw std::logic_error("exact cut table is not resolved");
            if (borrowed_storage_)
            {
                for (std::size_t i = 0; i < borrowed_flags_.size(); ++i)
                    if (borrowed_flags_[i] & 5u)
                    {
                        const auto child = static_cast<std::uint32_t>(i + (i >= root_));
                        const auto &pair = borrowed_poles_[i];
                        sink(child, Pair{pair[0], pair[1]});
                    }
                return;
            }
            for (std::size_t child = 0; child < size(); ++child)
                if (child != root_)
                    if (atomic(child * 2) || atomic(child * 2 + 1))
                        sink(static_cast<std::uint32_t>(child), poles(child));
        }
        template <class Sink> void visit_atomic_pairs(Sink &&sink) const
        {
            visit_atomic_cuts([&](std::uint32_t, Pair pair) { sink(pair); });
        }
    };
}

// In signed output each pair kept by the minimality filter gets two sign bits, q = 2*first_minus + second_minus.
// They come from the side table while the skeleton is loaded. first is the smaller node id

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bf_private_minimality
{

    // Table of node sides for one block, one byte per tree node. The bytes may belong to the caller
    struct MinimumSideTable
    {
        const std::uint8_t *bytes = nullptr;
        std::uint64_t nodes = 0u;
    };

    // Gives the side of an input edge end from its orientation, the same way the snarl code does
    inline std::uint8_t topology_real_side(std::uint8_t orientation, std::uint32_t source,
                                           std::uint32_t target, std::uint32_t local)
    {
        if ((orientation & ~std::uint8_t{3u}) != 0u)
            throw std::invalid_argument("minimum 2sep sides: edge orientation");
        namespace se = haplobubble::signed_endpoints;
        if (source == local)
            return (orientation & 1u) ? se::side_minus : se::side_plus;
        if (target == local)
            return (orientation & 2u) ? se::side_plus : se::side_minus;
        return 0u;
    }

    // The tree node ids here are the side table's own node ids
    struct NarrowMinimumSides
    {
        MinimumSideTable table;
        const void *state = nullptr;
        std::uint8_t (*real_side)(const void *state, std::uint64_t edge,
                                  std::uint32_t block_local) = nullptr;
    };

    // Tree shape for the side state, as plain node type and parent arrays. The root has no parent
    struct NarrowSideTree
    {
        const std::uint8_t *types;
        const std::uint32_t *parents;
        std::uint32_t root;
    };
    inline haplobubble::TwoSepSideState narrow_side_state(const NarrowMinimumSides &sides,
                                                          const NarrowSideTree &tree)
    {
        haplobubble::TwoSepSideState state;
        state.table.bytes = sides.table.bytes;
        state.table.tree_nodes = sides.table.nodes;
        state.table.state = sides.state;
        state.table.real_side = sides.real_side;
        state.tree = &tree;
        state.node_type = [](const void *t, std::uint32_t node) -> std::uint8_t
        { return static_cast<const NarrowSideTree *>(t)->types[node]; };
        state.parent = [](const void *t, std::uint32_t node) -> std::uint32_t
        {
            const auto &self = *static_cast<const NarrowSideTree *>(t);
            return node == self.root ? haplobubble::two_sep_sides::no_parent : self.parents[node];
        };
        return state;
    }

    // Finds the side combinations of each edge of one cycle, in graph order.
    // Position p walks cyclic_local_edges from vertex 0, and edge p goes to p + 1
    template <class Skeleton, class RawOfLocal>
    void narrow_cycle_sides(const haplobubble::TwoSepSideState &state, const Skeleton &sk,
                            const std::vector<std::uint32_t> &cyclic_local_edges,
                            std::uint32_t node, std::uint32_t parent,
                            const RawOfLocal &raw_of_local, std::vector<std::uint8_t> &ports,
                            std::vector<std::uint8_t> &edge_combos)
    {
        namespace sides = haplobubble::two_sep_sides;
        constexpr auto bad = std::numeric_limits<std::uint32_t>::max();
        const auto k = cyclic_local_edges.size();
        const auto side_at = [&](std::uint32_t edge, std::uint32_t vertex) -> std::uint8_t
        {
            const auto e = sk.edge(edge);
            const auto x = sk.original(vertex),
                       y = sk.original(e.source == vertex ? e.target : e.source);
            if (e.real_edge != bad)
                return state.table.real_side(state.table.state, e.real_edge, x);
            return e.twin_tree_node == parent ? sides::outside_sides(state, node, x, y)
                                              : sides::down_sides(state, e.twin_tree_node, x, y);
        };
        std::vector<std::uint32_t> vertex_at(k);
        std::uint32_t vertex = 0;
        for (std::size_t p = 0; p < k; ++p)
        {
            vertex_at[p] = vertex;
            const auto e = sk.edge(cyclic_local_edges[p]);
            vertex = e.source == vertex ? e.target : e.source;
        }
        ports.resize(k);
        edge_combos.assign(k, 0u);
        for (std::size_t p = 0; p < k; ++p)
        {
            ports[p] = haplobubble::signed_endpoints::port(
                side_at(cyclic_local_edges[(p + k - 1u) % k], vertex_at[p]),
                side_at(cyclic_local_edges[p], vertex_at[p]));
            const auto e = sk.edge(cyclic_local_edges[p]);
            if (e.real_edge != bad)
                continue;
            const auto x = sk.original(e.source), y = sk.original(e.target);
            const auto twin = e.twin_tree_node;
            const auto combos_xy = twin == parent ? sides::arc_combos(state, node, twin, x, y)
                                                  : sides::arc_combos(state, twin, node, x, y);
            edge_combos[p] = sides::raw_order(combos_xy, raw_of_local(x), raw_of_local(y));
        }
    }

    // Sign combinations for the separation pair between child and its parent.
    // Flipped when the block node order and the graph node order differ
    inline std::uint8_t narrow_cut_combos(const haplobubble::TwoSepSideState &state,
                                          std::uint32_t child, std::uint32_t parent, bool raw_order)
    {
        // 0 and 1 follow the table's (lo, hi) order
        const auto lo_hi = haplobubble::two_sep_sides::arc_combos(state, child, parent, 0u, 1u);
        return static_cast<std::uint8_t>(
            (raw_order ? lo_hi : haplobubble::signed_endpoints::transpose_combo_set(lo_hi)) |
            haplobubble::signed_endpoints::minimum_combos_present);
    }

    template <class Kernel, class PairOut>
    void narrow_cycle_candidates(const Kernel &kernel, const std::vector<std::uint8_t> &ports,
                                 const std::vector<std::uint8_t> &edge_combos, PairOut &&out)
    {
        const auto k = kernel.size();
        kernel.visit_candidate_positions(
            [&](std::size_t a, std::size_t b)
            {
                const auto ra = kernel.vertex(a), rb = kernel.vertex(b);
                std::uint8_t value;
                if ((a + 1u) % k == b)
                    value = edge_combos[a];
                else if ((b + 1u) % k == a)
                    value = edge_combos[b];
                else
                    value = haplobubble::two_sep_sides::raw_order(
                        haplobubble::signed_endpoints::port_combos(ports[a], ports[b]), ra, rb);
                out(std::min(ra, rb), std::max(ra, rb),
                    static_cast<std::uint8_t>(
                        value | haplobubble::signed_endpoints::minimum_combos_present));
            });
    }

}

// Only a one way test. A wheel is 3 connected, and adding a vertex with at least 3 earlier
// neighbours keeps it so. A fail only means it was not shown. Parallel edges are rejected
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "util/query_memory_profile.hpp"

namespace bf_private_minimality
{
    enum class RigidAdmissionPolicy
    {
        IndependentConstruction,
        NativeFamilyRelative
    };
    // Same checks and messages as the version below, with less scratch memory
    template <class Offset, class Skeleton>
    void verify_native_r_family_admission_lean(const Skeleton &sk)
    {
        const auto n = sk.node_count(), m = sk.edge_count();
        const auto invalid = std::numeric_limits<std::uint32_t>::max();
        const auto mark = [&](const char *stage)
        {
            if (m >= (1u << 20u))
                bfcore::profile_query_memory(stage, n, m);
        };
        std::vector<Offset> offsets(static_cast<std::size_t>(n) + 1, 0);
        for (std::uint32_t i = 0; i < m; ++i)
        {
            const auto e = sk.edge(i);
            if (e.source >= n || e.target >= n || e.source == e.target)
                throw std::invalid_argument("invalid native rigid incidence");
            ++offsets[e.source + 1];
            ++offsets[e.target + 1];
        }
        for (std::uint32_t i = 0; i < n; ++i)
            if (offsets[i + 1] < 3)
                throw std::invalid_argument("native rigid local degree below three");
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        std::vector<std::uint32_t> neighbours(static_cast<std::size_t>(offsets.back()));
        // The prefix sums double as the fill cursor. Shift back after
        for (std::uint32_t i = 0; i < m; ++i)
        {
            const auto e = sk.edge(i);
            neighbours[offsets[e.source]++] = e.target;
            neighbours[offsets[e.target]++] = e.source;
        }
        for (std::size_t v = n; v > 0; --v)
            offsets[v] = offsets[v - 1];
        offsets[0] = 0;
        mark("rigid_admission_csr_built");
        {
            std::vector<std::uint32_t> seen(n, invalid);
            for (std::uint32_t v = 0; v < n; ++v)
                for (auto at = offsets[v]; at < offsets[std::size_t(v) + 1]; ++at)
                {
                    const auto w = neighbours[at];
                    if (seen[w] == v)
                        throw std::invalid_argument("parallel native rigid incidence");
                    seen[w] = v;
                }
        }
        mark("rigid_admission_sorted");
        std::vector<std::uint32_t> entry(n, 0), low(n, 0);
        struct Frame
        {
            std::uint32_t vertex, next;
        };
        std::vector<Frame> stack;
        // Each vertex is pushed once, so depth <= n
        stack.reserve(n);
        std::uint32_t clock = 1, root_children = 0;
        entry[0] = low[0] = clock;
        stack.push_back({0, 0});
        while (!stack.empty())
        {
            const auto depth = stack.size();
            auto &frame = stack.back();
            const auto v = frame.vertex;
            const auto begin = offsets[v];
            if (frame.next < offsets[std::size_t(v) + 1] - begin)
            {
                const auto w = neighbours[begin + frame.next++];
                if (!entry[w])
                {
                    if (!v)
                        ++root_children;
                    entry[w] = low[w] = ++clock;
                    stack.push_back({w, 0});
                }
                else
                {
                    const auto parent = depth >= 2 ? stack[depth - 2].vertex : invalid;
                    if (w != parent)
                        low[v] = std::min(low[v], entry[w]);
                }
            }
            else
            {
                stack.pop_back();
                if (!stack.empty())
                {
                    const auto p = stack.back().vertex;
                    low[p] = std::min(low[p], low[v]);
                    if (stack.size() >= 2 && low[v] >= entry[p])
                        throw std::invalid_argument(
                            "native rigid region connectivity not admitted");
                }
            }
        }
        mark("rigid_admission_dfs_done");
        if (clock != n || root_children > 1)
            throw std::invalid_argument("native rigid region connectivity not admitted");
    }
    template <class Skeleton> void verify_native_r_family_admission(const Skeleton &sk)
    {
        const auto n = sk.node_count(), m = sk.edge_count();
        if (n < 4 || m < 4)
            throw std::invalid_argument("rigid family lacks three remaining slots");
        if (std::getenv("BF_DISABLE_MINIMUM_R_ADMISSION_LEAN_CSR") == nullptr)
        {
            if (2ull * m <= std::numeric_limits<std::uint32_t>::max())
                verify_native_r_family_admission_lean<std::uint32_t>(sk);
            else
                verify_native_r_family_admission_lean<std::uint64_t>(sk);
            return;
        }
        const auto mark = [&](const char *stage)
        {
            if (m >= (1u << 20u))
                bfcore::profile_query_memory(stage, n, m);
        };
        // Build a CSR instead of sorting all edges. Parallel edges show up as equal sorted neighbours
        std::vector<std::size_t> offsets(static_cast<std::size_t>(n) + 1, 0);
        for (std::uint32_t i = 0; i < m; ++i)
        {
            const auto e = sk.edge(i);
            if (e.source >= n || e.target >= n || e.source == e.target)
                throw std::invalid_argument("invalid native rigid incidence");
            ++offsets[e.source + 1];
            ++offsets[e.target + 1];
        }
        for (std::uint32_t i = 0; i < n; ++i)
            if (offsets[i + 1] < 3)
                throw std::invalid_argument("native rigid local degree below three");
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        std::vector<std::uint32_t> neighbours(offsets.back());
        for (std::uint32_t i = 0; i < m; ++i)
        {
            const auto e = sk.edge(i);
            neighbours[cursor[e.source]++] = e.target;
            neighbours[cursor[e.target]++] = e.source;
        }
        mark("rigid_admission_csr_built");
        for (std::uint32_t v = 0; v < n; ++v)
        {
            const auto begin = neighbours.begin() + offsets[v],
                       end = neighbours.begin() + offsets[v + 1];
            std::sort(begin, end);
            if (std::adjacent_find(begin, end) != end)
                throw std::invalid_argument("parallel native rigid incidence");
        }
        mark("rigid_admission_sorted");
        const auto invalid = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::uint32_t> parent(n, invalid), entry(n, 0), low(n, 0), children(n, 0),
            stack;
        cursor = offsets;
        std::uint32_t clock = 1;
        entry[0] = low[0] = clock;
        stack.push_back(0);
        while (!stack.empty())
        {
            const auto v = stack.back();
            if (cursor[v] < offsets[v + 1])
            {
                const auto w = neighbours[cursor[v]++];
                if (!entry[w])
                {
                    parent[w] = v;
                    ++children[v];
                    entry[w] = low[w] = ++clock;
                    stack.push_back(w);
                }
                else if (w != parent[v])
                    low[v] = std::min(low[v], entry[w]);
            }
            else
            {
                stack.pop_back();
                if (parent[v] != invalid)
                {
                    const auto p = parent[v];
                    low[p] = std::min(low[p], low[v]);
                    if (parent[p] != invalid && low[v] >= entry[p])
                        throw std::invalid_argument(
                            "native rigid region connectivity not admitted");
                }
            }
        }
        mark("rigid_admission_dfs_done");
        if (clock != n || children[0] > 1)
            throw std::invalid_argument("native rigid region connectivity not admitted");
    }
    struct RigidAtomicConstruction
    {
        std::uint32_t tree_node = 0;
        std::uint32_t wheel_seed_size = 0;
        // local vertices are the hub, then the rim in cycle order, then the added ones
        std::vector<std::uint32_t> order;
    };
    template <class Skeleton>
    void verify_rigid_atomic_construction(const Skeleton &sk, const RigidAtomicConstruction &proof)
    {
        const auto n = sk.node_count(), seed = proof.wheel_seed_size;
        if (n < 4 || proof.order.size() != n || seed < 4 || seed > n)
            throw std::invalid_argument("incomplete rigid construction certificate");
        std::vector<std::uint32_t> rank(n, n), previous_neighbours(n, 0);
        for (std::uint32_t i = 0; i < n; ++i)
        {
            const auto v = proof.order[i];
            if (v >= n || rank[v] != n)
                throw std::invalid_argument("rigid construction order not injective");
            rank[v] = i;
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;
        edges.reserve(sk.edge_count());
        for (std::uint32_t i = 0; i < sk.edge_count(); ++i)
        {
            const auto e = sk.edge(i);
            if (e.source >= n || e.target >= n || e.source == e.target)
                throw std::invalid_argument("invalid rigid construction incidence");
            auto a = rank[e.source], b = rank[e.target];
            if (a > b)
                std::swap(a, b);
            edges.emplace_back(a, b);
        }
        std::sort(edges.begin(), edges.end());
        if (std::adjacent_find(edges.begin(), edges.end()) != edges.end())
            throw std::invalid_argument("parallel incidences hidden in a rigid atom");
        for (auto edge : edges)
            ++previous_neighbours[edge.second];
        auto has = [&](std::uint32_t a, std::uint32_t b)
        {
            if (a > b)
                std::swap(a, b);
            return std::binary_search(edges.begin(), edges.end(), std::make_pair(a, b));
        };
        for (std::uint32_t i = 1; i < seed; ++i)
            if (!has(0, i) || !has(i, i + 1 == seed ? 1 : i + 1))
                throw std::invalid_argument(
                    "rigid certificate seed is not an exact spanning wheel");
        for (std::uint32_t i = seed; i < n; ++i)
            if (previous_neighbours[i] < 3)
                throw std::invalid_argument(
                    "rigid addition lacks three distinct previous neighbours");
    }
}

// Sets up the S and P node minimality check for one tree. Bad trees fail before any output
#include <memory>
#include <string>

namespace bf_private_minimality
{
    struct FlatSkeleton
    {
        const haplobubble::GenericSpqrTreeView *tree;
        std::uint32_t node;
        bool valid() const { return node < tree->tree_nodes; }
        std::uint32_t node_count() const { return tree->skeleton_node_counts[node]; }
        std::uint32_t edge_count() const
        {
            return tree->skeleton_offsets[node + 1] - tree->skeleton_offsets[node];
        }
        std::uint32_t original(std::uint32_t local) const
        {
            return tree->mappings[tree->mapping_offsets[node] + local];
        }
        haplobubble::GenericSpqrEdge edge(std::uint32_t local) const
        {
            return tree->edge_at(tree->edge_state, tree->skeleton_offsets[node] + local);
        }
    };
    class InitialNativeSink final : public haplobubble::CanonicalTwoSepSink
    {
        InitialFactorCatalogue *catalogue_ = nullptr;
        bool discard_cliques_ = false;

      public:
        std::vector<Pair> explicit_pairs;
        InitialNativeSink() = default;
        explicit InitialNativeSink(bool discard_cliques) : discard_cliques_(discard_cliques) {}
        explicit InitialNativeSink(InitialFactorCatalogue &catalogue) : catalogue_(&catalogue) {}
        void push(const haplobubble::CanonicalTwoSepOccurrence &occurrence) override
        {
            if (catalogue_)
                catalogue_->add(occurrence);
            explicit_pairs.emplace_back(occurrence.key.lo, occurrence.key.hi);
        }
        void push_clique(const haplobubble::CanonicalTwoSepCliqueView &view) override
        {
            if (discard_cliques_)
                return;
            if (!catalogue_)
                throw std::logic_error("initial clique requires explicit qualification catalogue");
            catalogue_->add(view);
        }
    };
    struct BoundNormalizedSp
    {
        InitialFactorCatalogue initial;
        std::vector<BoundCycle> cycles;
        std::vector<Pair> explicit_pairs;
        std::string physical_binding;
        std::uint64_t terminal_s3_cycles_elided = 0;
        bool dense_raw_occurrence_validation = false;
        std::uint64_t small_mapping_arrays_elided = 0;
        bool raw_projection_cache_used = false;
        // Filled only for signed queries, as in CompactMinimum
        std::vector<std::uint8_t> explicit_combos;
        std::vector<std::vector<std::uint8_t>> cycle_ports, cycle_edge_combos;
        std::vector<Pair> retained_pairs() const
        {
            auto output = explicit_pairs;
            for (const auto &cycle : cycles)
                cycle.kernel.visit_candidates([&](auto pair)
                                              { output.emplace_back(pair.first, pair.second); });
            std::sort(output.begin(), output.end());
            output.erase(std::unique(output.begin(), output.end()), output.end());
            return output;
        }
        // Returns the pairs unsorted. Sort them and drop repeats once, after all blocks
        std::vector<Pair> take_unordered_retained_pairs()
        {
            auto output = std::move(explicit_pairs);
            for (const auto &cycle : cycles)
                cycle.kernel.visit_candidates([&](auto pair)
                                              { output.emplace_back(pair.first, pair.second); });
            return output;
        }
        std::vector<Pair> take_retained_pairs()
        {
            auto output = take_unordered_retained_pairs();
            sort_u32_pairs(output);
            output.erase(std::unique(output.begin(), output.end()), output.end());
            return output;
        }
        // Same as above but with signs. The sign combo of each pair goes into combos at the same index
        std::vector<Pair> take_unordered_retained_pairs(std::vector<std::uint8_t> &combos)
        {
            if (explicit_combos.size() != explicit_pairs.size() ||
                cycle_ports.size() != cycles.size() || cycle_edge_combos.size() != cycles.size())
                throw std::logic_error("normalized minimum signed sides were not bound");
            auto output = std::move(explicit_pairs);
            combos = std::move(explicit_combos);
            for (std::size_t c = 0; c < cycles.size(); ++c)
                narrow_cycle_candidates(cycles[c].kernel, cycle_ports[c], cycle_edge_combos[c],
                                        [&](std::uint64_t a, std::uint64_t b, std::uint8_t value)
                                        {
                                            output.emplace_back(a, b);
                                            combos.push_back(value);
                                        });
            return output;
        }
    };
    // Call after the caller's own first pass, with the real counts from it
    inline BoundNormalizedSp finish_normalized_raw_sp_initial_pass(
        const haplobubble::GenericSpqrTreeView &tree,
        const haplobubble::TwoSepNodeProjection &projection,
        const PhysicalInputEdgeView &complete_physical_input_edges, std::uint64_t block,
        const std::string &binding, BoundNormalizedSp result,
        const haplobubble::TwoSepBlockCertificate &certificate,
        const std::vector<RigidAtomicConstruction> &rigid_proofs, RigidAdmissionPolicy rigid_policy,
        bool retain_qualification_catalogue, bool derive_initial_explicit = false,
        bool exact_small_virtual_p = false, bool permit_raw_projection_cache = true,
        bool permit_compact_cut_storage = true, const NarrowMinimumSides *signed_sides = nullptr)
    {
        if (binding.empty() || complete_physical_input_edges.empty())
            throw std::invalid_argument("complete immutable physical block binding required");
        if (result.physical_binding != binding || !result.cycles.empty() ||
            certificate.block != block || certificate.tree_nodes != tree.tree_nodes ||
            !tree.tree_nodes || certificate.expected_tree_edges != tree.tree_nodes - 1 ||
            certificate.reciprocal_pairs != certificate.expected_tree_edges ||
            certificate.virtual_incidences != 2 * certificate.expected_tree_edges ||
            certificate.emitted_occurrences != certificate.expected_tree_edges ||
            certificate.s_nodes + certificate.p_nodes + certificate.r_nodes != tree.tree_nodes ||
            certificate.p_pair_factors != certificate.p_nodes ||
            certificate.s_clique_factors != certificate.s_nodes)
            throw std::invalid_argument("minimum actual initial pass certificate mismatch");
        if (derive_initial_explicit &&
            (retain_qualification_catalogue || !result.explicit_pairs.empty()))
            throw std::invalid_argument(
                "minimum derived initial pairs require an empty lean accumulator");
        std::vector<const RigidAtomicConstruction *> rigid(tree.tree_nodes, nullptr);
        for (const auto &proof : rigid_proofs)
        {
            if (proof.tree_node >= tree.tree_nodes || rigid[proof.tree_node] ||
                tree.node_types[proof.tree_node] != 2)
                throw std::invalid_argument("rigid certificate owner mismatch or duplicate");
            rigid[proof.tree_node] = &proof;
        }
        if (certificate.real_incidences != complete_physical_input_edges.size())
            throw std::invalid_argument("physical input ownership count mismatch");
        EdgeOwnershipBitmap owned(complete_physical_input_edges.size());
        std::vector<std::uint64_t> vertex_occurrences, vertex_twin_incidences;
        // Use a dense 32 bit counter array only if it is no bigger than the occurrence list
        std::vector<std::uint32_t> dense_occurrences, dense_twins;
        if (projection.raw_nodes && projection.raw_nodes <= tree.mapping_values &&
            tree.mapping_values < std::numeric_limits<std::uint32_t>::max())
        {
            dense_occurrences.assign(projection.raw_nodes, 0);
            dense_twins.assign(projection.raw_nodes, 0);
            result.dense_raw_occurrence_validation = true;
        }
        std::array<std::uint64_t, 3> observed_types{};
        std::uint64_t observed_s_endpoints = 0, observed_s_exclusions = 0;
        result.initial.seal();
        const CycleAdmission admission{true, true, true, true, binding};
        std::unique_ptr<NativeCutSideAtomicity> cut_sides;
        if (exact_small_virtual_p)
        {
            const auto bound =
                certificate.real_incidences >
                        std::numeric_limits<std::uint64_t>::max() - certificate.virtual_incidences
                    ? 0
                    : certificate.real_incidences + certificate.virtual_incidences;
            cut_sides = std::make_unique<NativeCutSideAtomicity>(
                tree.tree_nodes, tree.root, tree.parents,
                permit_compact_cut_storage ? projection.raw_nodes : 0,
                permit_compact_cut_storage ? bound : 0);
        }
        std::vector<std::vector<std::size_t>> cycle_branch_slots;
        std::vector<Pair> real_p_pairs;
        // For signed queries, read the sides of each 2 separation pair from the side table
        // while its skeleton is loaded
        if (signed_sides &&
            (!cut_sides || !signed_sides->table.bytes ||
             signed_sides->table.nodes != tree.tree_nodes || !signed_sides->real_side))
            throw std::invalid_argument(
                "normalized minimum signed sides need exact cuts and the block table");
        const NarrowSideTree side_tree{tree.node_types, tree.parents, tree.root};
        haplobubble::TwoSepSideState side_state;
        // One bit per tree node, set when its parent poles have the same order in the skeleton and the graph
        std::vector<bool> arc_raw_order;
        std::vector<std::uint8_t> real_p_combos;
        if (signed_sides)
        {
            side_state = narrow_side_state(*signed_sides, side_tree);
            arc_raw_order.assign(tree.tree_nodes, false);
        }
        const auto tree_parent = [&](std::uint32_t node)
        { return node == tree.root ? haplobubble::two_sep_sides::no_parent : tree.parents[node]; };
        // Cache only the map from local to global node id. Sparse or 64 bit id ranges use callbacks
        const auto uncached = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> projected;
        if (permit_raw_projection_cache && projection.block_nodes &&
            projection.block_nodes <= tree.mapping_values &&
            tree.mapping_values < std::numeric_limits<std::uint32_t>::max())
        {
            projected.assign(projection.block_nodes, uncached);
            result.raw_projection_cache_used = true;
        }
        auto raw = [&](std::uint32_t local)
        {
            if (local >= projection.block_nodes)
                throw std::out_of_range("physical block vertex");
            if (!projected.empty() && projected[local] != uncached)
                return projected[local];
            auto value = projection.to_raw_global(projection.state, local);
            if (value >= projection.raw_nodes || projection.invalid_raw(projection.state, value))
                throw std::invalid_argument("invalid neutral raw projection");
            if (!projected.empty())
                projected[local] = value;
            return value;
        };
        for (std::uint32_t node = 0; node < tree.tree_nodes; ++node)
        {
            FlatSkeleton sk{&tree, node};
            const auto type = tree.node_types[node];
            // 0=S, 1=P, 2=R. An R label here does not prove 3 connectivity
            if (type > 2 || (type == 0 && sk.node_count() < 3) ||
                (type == 1 && (sk.node_count() != 2 || !sk.edge_count())))
                throw std::invalid_argument("outside normalized raw S/P sufficient domain");
            ++observed_types[type];
            if (type == 0)
                observed_s_endpoints += sk.node_count();
            // Each real edge of a P node is a single edge, so it cannot split further. Small P nodes with
            // virtual edges need the full check, because what is left may still split
            if (!exact_small_virtual_p && type == 1 && sk.edge_count() < 3)
                for (std::uint32_t e = 0; e < sk.edge_count(); ++e)
                    if (sk.edge(e).real_edge == std::numeric_limits<std::uint32_t>::max())
                        throw std::invalid_argument(
                            "small virtual P needs exact series-branch binding");
            if (type == 2)
            {
                if (rigid_policy == RigidAdmissionPolicy::IndependentConstruction)
                {
                    if (!rigid[node])
                        throw std::invalid_argument("rigid atom not independently certified");
                    verify_rigid_atomic_construction(sk, *rigid[node]);
                }
                else
                    verify_native_r_family_admission(sk);
            }
            // most nodes are S3 triangles or two pole P bonds, so skip the heap arrays for them
            const auto vertex_count = sk.node_count();
            std::array<std::uint64_t, 3> small_vertices{}, small_sorted{};
            std::vector<std::uint64_t> large_vertices;
            std::uint64_t *vertices = nullptr;
            const std::uint64_t *sorted_begin = nullptr;
            if (vertex_count <= small_vertices.size())
            {
                for (std::uint32_t i = 0; i < vertex_count; ++i)
                    small_vertices[i] = raw(sk.original(i));
                small_sorted = small_vertices;
                std::sort(small_sorted.begin(), small_sorted.begin() + vertex_count);
                if (std::adjacent_find(small_sorted.begin(), small_sorted.begin() + vertex_count) !=
                    small_sorted.begin() + vertex_count)
                    throw std::invalid_argument("raw physical skeleton aliases");
                vertices = small_vertices.data();
                sorted_begin = small_sorted.data();
                ++result.small_mapping_arrays_elided;
            }
            else
            {
                large_vertices.reserve(vertex_count);
                for (std::uint32_t i = 0; i < vertex_count; ++i)
                    large_vertices.push_back(raw(sk.original(i)));
                require_bounded_mapping_injective(large_vertices.begin(), large_vertices.end(),
                                                  projection.raw_nodes,
                                                  "raw physical skeleton aliases");
                // sorted later, so insertion order here does not matter
                vertices = large_vertices.data();
                sorted_begin = large_vertices.data();
            }
            if (derive_initial_explicit && !cut_sides && type == 1)
                result.explicit_pairs.emplace_back(std::min(vertices[0], vertices[1]),
                                                   std::max(vertices[0], vertices[1]));
            if (result.dense_raw_occurrence_validation)
            {
                for (std::uint32_t i = 0; i < vertex_count; ++i)
                    ++dense_occurrences.at(vertices[i]);
            }
            else
                vertex_occurrences.insert(vertex_occurrences.end(), sorted_begin,
                                          sorted_begin + vertex_count);
            for (std::uint32_t i = 0; i < sk.edge_count(); ++i)
            {
                const auto edge = sk.edge(i);
                if (edge.source >= vertex_count || edge.target >= vertex_count ||
                    edge.source == edge.target)
                    throw std::invalid_argument("unowned loop or invalid physical incidence");
                const auto endpoints = std::minmax(vertices[edge.source], vertices[edge.target]);
                if (edge.real_edge != std::numeric_limits<std::uint32_t>::max())
                {
                    if (type == 0)
                        ++observed_s_exclusions;
                    if (edge.real_edge >= owned.size() || !owned.claim(edge.real_edge) ||
                        complete_physical_input_edges[edge.real_edge] !=
                            Pair{endpoints.first, endpoints.second})
                        throw std::invalid_argument(
                            "missing/duplicate/collapsed physical input edge");
                }
                else
                {
                    if (edge.twin_tree_node >= tree.tree_nodes ||
                        (type < 2 && tree.node_types[edge.twin_tree_node] == type))
                        throw std::invalid_argument("unnormalized adjacent S/S or P/P");
                    // count the subtree edge once, not once per virtual side
                    if (node < edge.twin_tree_node)
                    {
                        if (result.dense_raw_occurrence_validation)
                        {
                            for (auto value : {endpoints.first, endpoints.second})
                            {
                                auto &count = dense_twins.at(value);
                                if (count == std::numeric_limits<std::uint32_t>::max())
                                    throw std::invalid_argument("raw twin occurrence overflow");
                                ++count;
                            }
                        }
                        else
                        {
                            vertex_twin_incidences.push_back(endpoints.first);
                            vertex_twin_incidences.push_back(endpoints.second);
                        }
                        if (derive_initial_explicit && !cut_sides)
                            result.explicit_pairs.emplace_back(endpoints.first, endpoints.second);
                    }
                }
            }
            const bool cut_covered_s3 = cut_sides && !retain_qualification_catalogue && type == 0 &&
                                        sk.node_count() == 3 && sk.edge_count() == 3;
            if (cut_covered_s3)
            {
                std::array<unsigned, 3> degree{};
                for (std::uint32_t e = 0; e < 3; ++e)
                {
                    const auto edge = sk.edge(e);
                    ++degree[edge.source];
                    ++degree[edge.target];
                }
                if (degree != std::array<unsigned, 3>{2, 2, 2})
                    throw std::invalid_argument("exact raw S3 is not a simple cycle");
                ++result.terminal_s3_cycles_elided;
            }
            if (type == 0 && !cut_covered_s3)
            {
                result.cycles.push_back(bind_skeleton_cycle(
                    sk, raw,
                    [&](std::uint32_t edge, auto a, auto b)
                    {
                        return retain_qualification_catalogue
                                   ? result.initial.contains(a, b)
                                   : sk.edge(edge).real_edge ==
                                         std::numeric_limits<std::uint32_t>::max();
                    },
                    admission, block, node));
                if (signed_sides)
                {
                    std::vector<std::uint8_t> ports, edge_combos;
                    narrow_cycle_sides(side_state, sk, result.cycles.back().cyclic_local_edges,
                                       node, tree_parent(node), raw, ports, edge_combos);
                    result.cycle_ports.push_back(std::move(ports));
                    result.cycle_edge_combos.push_back(std::move(edge_combos));
                }
            }
            if (cut_sides)
            {
                const auto bad = std::numeric_limits<std::uint32_t>::max();
                std::vector<std::uint32_t> positions;
                if (type == 0 && !cut_covered_s3)
                {
                    const auto &cycle = result.cycles.back();
                    positions.resize(sk.edge_count(), bad);
                    std::vector<std::size_t> slots;
                    slots.reserve(sk.edge_count());
                    for (std::uint32_t p = 0; p < cycle.cyclic_local_edges.size(); ++p)
                    {
                        const auto e = cycle.cyclic_local_edges[p];
                        const auto edge = sk.edge(e);
                        positions[e] = p;
                        slots.push_back(edge.real_edge != bad
                                            ? NativeCutSideAtomicity::real_slot
                                            : (cut_sides->slot(node, edge.twin_tree_node) ^ 1));
                    }
                    cycle_branch_slots.push_back(std::move(slots));
                }
                for (std::uint32_t e = 0; e < sk.edge_count(); ++e)
                {
                    const auto edge = sk.edge(e);
                    const auto poles = std::minmax(vertices[edge.source], vertices[edge.target]);
                    const Pair pair{poles.first, poles.second};
                    if (edge.real_edge != bad)
                    {
                        if (type == 1)
                        {
                            real_p_pairs.push_back(pair);
                            if (signed_sides)
                            {
                                const auto x = sk.original(0), y = sk.original(1);
                                real_p_combos.push_back(static_cast<std::uint8_t>(
                                    haplobubble::two_sep_sides::raw_order(
                                        haplobubble::two_sep_sides::p_combos(side_state, node, x,
                                                                             y),
                                        vertices[0], vertices[1]) |
                                    haplobubble::signed_endpoints::minimum_combos_present));
                            }
                        }
                        continue;
                    }
                    if (signed_sides)
                    {
                        const auto x = sk.original(edge.source), y = sk.original(edge.target);
                        const auto twin = edge.twin_tree_node;
                        const auto child = tree_parent(node) == twin ? node : twin;
                        arc_raw_order[child] =
                            (x < y) == (vertices[edge.source] < vertices[edge.target]);
                    }
                    std::uint8_t atomic = 1;
                    auto delegated = NativeCutSideAtomicity::real_slot;
                    if (cut_covered_s3)
                    {
                        atomic = !(sk.edge((e + 1) % 3).real_edge == bad &&
                                   sk.edge((e + 2) % 3).real_edge == bad);
                    }
                    else if (type == 0)
                    {
                        const auto &kernel = result.cycles.back().kernel;
                        atomic =
                            kernel.arc_is_minimal((std::size_t(positions[e]) + 1) % kernel.size(),
                                                  kernel.size() - 1)
                                ? 1
                                : 0;
                    }
                    else if (type == 1 && sk.edge_count() < 3)
                    {
                        if (sk.edge_count() != 2)
                            throw std::invalid_argument("virtual P1 has an empty node-side region");
                        const auto other = sk.edge(1 - e);
                        if (other.real_edge == bad)
                        {
                            atomic = 2;
                            delegated = cut_sides->slot(node, other.twin_tree_node) ^ 1;
                        }
                    }
                    cut_sides->bind(cut_sides->slot(node, edge.twin_tree_node), pair, e,
                                    edge.twin_edge_index, type, atomic, delegated);
                }
            }
        }
        if (!owned.complete())
            throw std::invalid_argument("physical input edge absent from raw skeletons");
        if (result.dense_raw_occurrence_validation)
        {
            for (std::size_t v = 0; v < dense_occurrences.size(); ++v)
            {
                if (dense_occurrences[v])
                {
                    if (std::uint64_t(dense_twins[v]) + 1 != dense_occurrences[v])
                        throw std::invalid_argument(
                            "raw vertex occurrences do not form a pole-connected subtree");
                }
                else if (dense_twins[v])
                    throw std::invalid_argument("orphan raw twin vertex");
            }
        }
        else
        {
            std::sort(vertex_occurrences.begin(), vertex_occurrences.end());
            std::sort(vertex_twin_incidences.begin(), vertex_twin_incidences.end());
            std::size_t cursor = 0;
            for (std::size_t begin = 0; begin < vertex_occurrences.size();)
            {
                const auto value = vertex_occurrences[begin];
                const auto end = std::upper_bound(vertex_occurrences.begin() + begin,
                                                  vertex_occurrences.end(), value);
                const auto occurrences =
                    static_cast<std::size_t>(end - (vertex_occurrences.begin() + begin));
                const auto twin_begin = cursor;
                while (cursor < vertex_twin_incidences.size() &&
                       vertex_twin_incidences[cursor] == value)
                    ++cursor;
                if (cursor - twin_begin + 1 != occurrences)
                    throw std::invalid_argument(
                        "raw vertex occurrences do not form a pole-connected subtree");
                begin += occurrences;
            }
            if (cursor != vertex_twin_incidences.size())
                throw std::invalid_argument("orphan raw twin vertex");
        }
        if (certificate.s_nodes != observed_types[0] || certificate.p_nodes != observed_types[1] ||
            certificate.r_nodes != observed_types[2] ||
            certificate.s_clique_endpoints != observed_s_endpoints ||
            certificate.s_clique_exception_count != observed_s_exclusions ||
            certificate.s_clique_full_exclusion_count != observed_s_exclusions)
            throw std::invalid_argument("minimum raw native factor counters changed");
        if (cut_sides)
        {
            cut_sides->resolve();
            result.explicit_pairs = std::move(real_p_pairs);
            if (signed_sides)
            {
                result.explicit_combos = std::move(real_p_combos);
                cut_sides->visit_atomic_cuts(
                    [&](std::uint32_t child, Pair pair)
                    {
                        result.explicit_pairs.push_back(pair);
                        result.explicit_combos.push_back(narrow_cut_combos(
                            side_state, child, tree_parent(child), arc_raw_order[child]));
                    });
            }
            else
                cut_sides->visit_atomic_pairs([&](Pair pair)
                                              { result.explicit_pairs.push_back(pair); });
            if (cycle_branch_slots.size() != result.cycles.size())
                throw std::logic_error("missing raw cycle cut bindings");
            for (std::size_t c = 0; c < result.cycles.size(); ++c)
            {
                std::vector<std::uint8_t> flags;
                flags.reserve(cycle_branch_slots[c].size());
                for (const auto slot : cycle_branch_slots[c])
                    flags.push_back(cut_sides->atomic(slot));
                result.cycles[c].kernel.bind_exact_branch_atomicity(std::move(flags), binding);
            }
        }
        return result;
    }
    // Call only after the first pass has finished, while the tree and block are still alive
    inline BoundNormalizedSp bind_normalized_raw_sp_after_native_pass(
        const haplobubble::GenericSpqrTreeView &tree,
        const haplobubble::TwoSepNodeProjection &projection, const PhysicalInputEdgeView &physical,
        std::uint64_t block, const std::string &binding,
        const haplobubble::TwoSepBlockCertificate &certificate,
        const std::vector<RigidAtomicConstruction> &rigid_proofs = {},
        RigidAdmissionPolicy rigid_policy = RigidAdmissionPolicy::NativeFamilyRelative,
        bool exact_small_virtual_p = false, bool permit_raw_projection_cache = true,
        bool permit_compact_cut_storage = true, const NarrowMinimumSides *signed_sides = nullptr)
    {
        BoundNormalizedSp result{InitialFactorCatalogue(projection.raw_nodes), {}, {}, binding};
        result.initial.mark_not_retained();
        return finish_normalized_raw_sp_initial_pass(
            tree, projection, physical, block, binding, std::move(result), certificate,
            rigid_proofs, rigid_policy, false, true, exact_small_virtual_p,
            permit_raw_projection_cache, permit_compact_cut_storage, signed_sides);
    }
    inline BoundNormalizedSp bind_normalized_raw_sp(
        const haplobubble::GenericSpqrTreeView &tree,
        const haplobubble::TwoSepNodeProjection &projection,
        const PhysicalInputEdgeView &complete_physical_input_edges, std::uint64_t block,
        const std::string &binding, const std::vector<RigidAtomicConstruction> &rigid_proofs = {},
        RigidAdmissionPolicy rigid_policy = RigidAdmissionPolicy::IndependentConstruction,
        bool retain_qualification_catalogue = true, bool exact_small_virtual_p = false)
    {
        BoundNormalizedSp result{InitialFactorCatalogue(projection.raw_nodes), {}, {}, binding};
        InitialNativeSink sink = retain_qualification_catalogue ? InitialNativeSink(result.initial)
                                                                : InitialNativeSink(true);
        if (!retain_qualification_catalogue)
            result.initial.mark_not_retained();
        const auto certificate =
            haplobubble::CanonicalTwoSepFactorView::bind(tree, block).visit(projection, sink);
        result.explicit_pairs = std::move(sink.explicit_pairs);
        return finish_normalized_raw_sp_initial_pass(
            tree, projection, complete_physical_input_edges, block, binding, std::move(result),
            certificate, rigid_proofs, rigid_policy, retain_qualification_catalogue, false,
            exact_small_virtual_p);
    }
}

// Visits the compressed SP tree one skeleton at a time and never builds the full SPQR tree
// The input is one whole biconnected block
#include "sp_compress.h"
#include "util/spqr_partition_views.hpp"
#include <memory>

namespace bf_private_minimality
{
    // Maps each block vertex to its graph node id. Stored as u32 when all ids fit, else u64
    class BlockRawProjection
    {
        std::vector<std::uint32_t> narrow_;
        std::vector<std::uint64_t> wide_;
        bool narrow_mode_ = false;

      public:
        BlockRawProjection(std::size_t count, std::uint64_t raw_nodes)
            : narrow_mode_(raw_nodes <= std::numeric_limits<std::uint32_t>::max() &&
                           !std::getenv("BF_DISABLE_MINIMUM_NARROW_RAW_PROJECTION"))
        {
            if (narrow_mode_)
                narrow_.resize(count);
            else
                wide_.resize(count);
        }
        std::size_t size() const noexcept { return narrow_mode_ ? narrow_.size() : wide_.size(); }
        std::uint64_t operator[](std::size_t i) const noexcept
        {
            return narrow_mode_ ? narrow_[i] : wide_[i];
        }
        std::uint64_t at(std::size_t i) const { return narrow_mode_ ? narrow_.at(i) : wide_.at(i); }
        void set(std::size_t i, std::uint64_t value)
        {
            if (!narrow_mode_)
            {
                wide_[i] = value;
                return;
            }
            if (value > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("narrow RAW projection value outside u32");
            narrow_[i] = static_cast<std::uint32_t>(value);
        }
        void require_injective(std::uint64_t domain, const char *error) const
        {
            if (narrow_mode_)
                require_bounded_mapping_injective(narrow_.begin(), narrow_.end(), domain, error);
            else
                require_bounded_mapping_injective(wide_.begin(), wide_.end(), domain, error);
        }
        std::uint64_t capacity_bytes() const noexcept
        {
            return narrow_.capacity() * sizeof(std::uint32_t) +
                   wide_.capacity() * sizeof(std::uint64_t);
        }
        Pair pair(std::size_t a, std::size_t b) const noexcept
        {
            const auto x = (*this)[a], y = (*this)[b];
            return x < y ? Pair{x, y} : Pair{y, x};
        }
    };
    // Points to columns of the compressed tree without copying them
    // The cut table keeps only the poles and flags of each tree edge
    struct LentCutColumns
    {
        SpCompressLogicalPlan *plan = nullptr;
        const std::uint32_t *parents = nullptr;
        const std::uint8_t *types = nullptr;
        const std::uint32_t *parent_edges = nullptr;
        const std::uint32_t *twin_edges = nullptr;
        std::uint32_t nodes = 0;
        std::unique_ptr<SpCompressLogicalReader, decltype(&sp_compress_logical_reader_free_ffi)>
            reader{nullptr, sp_compress_logical_reader_free_ffi};
    };
    inline std::size_t lent_cut_p2_delegation(const void *context, std::size_t index)
    {
        const auto &c = *static_cast<const LentCutColumns *>(context);
        const auto bad = std::numeric_limits<std::uint32_t>::max();
        const auto child = static_cast<std::uint32_t>(index / 2);
        if (child >= c.nodes)
            throw std::invalid_argument("lent cut delegation outside tree");
        const auto node = index % 2 ? c.parents[child] : child;
        const auto local = index % 2 ? c.twin_edges[child] : c.parent_edges[child];
        if (node >= c.nodes || c.types[node] != 1 || local >= 2)
            throw std::invalid_argument("lent cut delegation outside virtual P2");
        const auto sk =
            sp_compress_logical_reader_materialize_skeleton_ffi(c.plan, c.reader.get(), node);
        if (sk.edges_len != 2 || !sk.edges_ptr)
            throw std::invalid_argument("lent cut delegation P2 skeleton");
        const auto other = sk.edges_ptr[1 - local];
        const auto neighbor = other.neighbor_tree_node;
        if (other.real_edge != bad || neighbor >= c.nodes || neighbor == node)
            throw std::invalid_argument("lent cut delegation lacks virtual complement");
        if (c.parents[node] == neighbor)
            return std::size_t(node) * 2 + 1;
        if (c.parents[neighbor] == node)
            return std::size_t(neighbor) * 2;
        throw std::invalid_argument("lent cut delegation outside actual tree incidence");
    }
    struct LogicalPlanDeleter
    {
        void operator()(SpCompressLogicalPlan *plan) const
        {
            if (plan)
                sp_compress_logical_plan_free(plan);
        }
    };
    using LogicalPlanOwner = std::shared_ptr<SpCompressLogicalPlan>;
    struct LogicalSkeleton
    {
        SpCompressLogicalSkeletonView view;
        // Points to a skeleton kept on the caller's stack. That skeleton keeps the reader alive
        const spqr_partition_index::spqr_view::BorrowedSpqrSkeleton *borrowed = nullptr;
        bool valid() const
        {
            return view.node_count && view.mapping_len == view.node_count && view.mapping_ptr &&
                   (borrowed ? borrowed->valid() && borrowed->node_count() == view.node_count &&
                                   borrowed->edge_count() == view.edges_len
                             : view.edges_ptr != nullptr);
        }
        std::uint32_t node_count() const { return view.node_count; }
        std::uint32_t edge_count() const { return view.edges_len; }
        std::uint32_t original(std::uint32_t i) const
        {
            if (i >= view.mapping_len)
                throw std::out_of_range("logical minimum mapping");
            return view.mapping_ptr[i];
        }
        haplobubble::GenericSpqrEdge edge(std::uint32_t i) const
        {
            if (i >= view.edges_len)
                throw std::out_of_range("logical minimum incidence");
            if (borrowed)
            {
                const auto e = borrowed->edge(i);
                return {e.source,         e.target,
                        e.real_edge,      std::numeric_limits<std::uint32_t>::max(),
                        e.twin_tree_node, e.twin_edge_index};
            }
            const auto e = view.edges_ptr[i];
            return {e.source,
                    e.target,
                    e.real_edge,
                    std::numeric_limits<std::uint32_t>::max(),
                    e.neighbor_tree_node,
                    e.neighbor_edge_index};
        }
        spqr_partition_index::spqr_view::SpqrIncidenceView incidences(std::uint32_t v) const
        {
            if (!borrowed)
                throw std::logic_error("logical minimum has no borrowed native CSR");
            return borrowed->incidences(v);
        }
    };
    // For signed queries, keeps one side byte per tree node
    using CompactMinimumSides = NarrowMinimumSides;
    struct CompactMinimum
    {
        // Holds the SP compression result that was already built. It is not rebuilt or copied
        LogicalPlanOwner owner;
        std::vector<BoundCycle> cycles;
        std::vector<Pair> explicit_pairs;
        std::string physical_binding;
        std::uint64_t terminal_s3_cycles_elided = 0;
        std::uint64_t leaf_s3_materializations_elided = 0;
        std::uint64_t discarded_initial_pair_writes_elided = 0;
        std::uint64_t parallel_three_materializations_elided = 0;
        // Only filled when the query asks for end sides, else empty.
        // Stores the side combinations of each kept pair and of each cycle edge
        std::vector<std::uint8_t> explicit_combos;
        std::vector<std::vector<std::uint8_t>> cycle_ports, cycle_edge_combos;
        std::vector<Pair> retained_pairs() const
        {
            auto result = explicit_pairs;
            for (const auto &cycle : cycles)
                cycle.kernel.visit_candidates([&](Pair key) { result.push_back(key); });
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end()), result.end());
            return result;
        }
        // Moves the pairs out unsorted. The caller must sort all pairs and remove duplicates
        std::vector<Pair> take_unordered_retained_pairs()
        {
            auto result = std::move(explicit_pairs);
            for (const auto &cycle : cycles)
                cycle.kernel.visit_candidates([&](Pair key) { result.push_back(key); });
            return result;
        }
        std::vector<Pair> take_retained_pairs()
        {
            auto result = take_unordered_retained_pairs();
            sort_u32_pairs(result);
            result.erase(std::unique(result.begin(), result.end()), result.end());
            return result;
        }
        // This version also returns the sign combinations of each pair, in the same order
        std::vector<Pair> take_unordered_retained_pairs(std::vector<std::uint8_t> &combos)
        {
            if (explicit_combos.size() != explicit_pairs.size() ||
                cycle_ports.size() != cycles.size() || cycle_edge_combos.size() != cycles.size())
                throw std::logic_error("compact minimum signed sides were not bound");
            auto result = std::move(explicit_pairs);
            combos = std::move(explicit_combos);
            for (std::size_t c = 0; c < cycles.size(); ++c)
                narrow_cycle_candidates(cycles[c].kernel, cycle_ports[c], cycle_edge_combos[c],
                                        [&](std::uint64_t a, std::uint64_t b, std::uint8_t value)
                                        {
                                            result.push_back({a, b});
                                            combos.push_back(value);
                                        });
            return result;
        }
    };
    // Passes one skeleton's pairs to the sink for the first list of pairs, only fixing their occurrence ids
    class LogicalInitialSink final : public haplobubble::CanonicalTwoSepSink
    {
        InitialNativeSink &sink_;
        std::uint32_t node_;
        haplobubble::CanonicalTwoSepSink *native_;

      public:
        LogicalInitialSink(InitialNativeSink &sink, std::uint32_t node,
                           haplobubble::CanonicalTwoSepSink *native = nullptr)
            : sink_(sink), node_(node), native_(native)
        {
        }
        void push(const haplobubble::CanonicalTwoSepOccurrence &source) override
        {
            auto occurrence = source;
            occurrence.child_tree_node = occurrence.parent_tree_node = node_;
            sink_.push(occurrence);
            if (native_)
                native_->push(occurrence);
        }
        void push_clique(const haplobubble::CanonicalTwoSepCliqueView &source) override
        {
            auto factor = source;
            factor.tree_node = node_;
            sink_.push_clique(factor);
            if (native_)
                native_->push_clique(factor);
        }
    };
    inline CompactMinimum bind_compact_native_minimum(
        LogicalPlanOwner owner, const haplobubble::TwoSepNodeProjection &projection,
        const PhysicalInputEdgeView &physical, std::uint64_t block, const std::string &binding,
        bool crosscheck_complete_initial_catalogue = false,
        haplobubble::CanonicalTwoSepSink *native_initial_sink = nullptr,
        const haplobubble::TwoSepBlockCertificate *completed_native_pass = nullptr,
        bool exact_small_virtual_p = false, bool permit_parallel_three = true,
        bool prepared_plan_only = false, bool permit_compact_cut_storage = true,
        bool permit_packed_occurrences = true, bool canonicalize_explicit_pairs = true,
        const BlockLocalPhysicalInputEdgeView *local_physical = nullptr,
        bool permit_ri_balance = true,
        const spqr_partition_index::spqr_view::CompactSpqrTree *native_r_owner = nullptr,
        const CompactMinimumSides *signed_sides = nullptr)
    {
        const auto bad = std::numeric_limits<std::uint32_t>::max();
        namespace sides = haplobubble::two_sep_sides;
        if (!owner || binding.empty() || physical.empty() || !projection.to_raw_global ||
            !projection.invalid_raw)
            throw std::invalid_argument("complete compact minimum physical binding required");
        // Readers may already be using the compressed tree, so never call prepare_readers while they run
        if (!prepared_plan_only && !sp_compress_logical_plan_prepare_readers_ffi(owner.get()))
            throw std::invalid_argument("compact native minimum plan not admitted");
        const auto tree = sp_compress_logical_plan_get_view(owner.get());
        const auto n = tree.node_count;
        const bool profile_memory =
            physical.size() >= (1u << 20u) && bfcore::profile_query_memory_enabled();
        const auto mark = [&](const char *stage)
        {
            if (profile_memory)
                bfcore::profile_query_memory(stage, n, physical.size());
        };
        mark("minimum_begin");
        if (prepared_plan_only)
        {
            std::uint32_t parent_count = 0, twin_count = 0;
            const auto *parents =
                sp_compress_logical_plan_parent_edges_ffi(owner.get(), false, &parent_count);
            const auto *twins =
                sp_compress_logical_plan_parent_edges_ffi(owner.get(), true, &twin_count);
            if (!completed_native_pass || !n || !parents || !twins || parent_count != n ||
                twin_count != n)
                throw std::invalid_argument(
                    "compact minimum requires already prepared immutable readers");
        }
        if (completed_native_pass)
        {
            const auto &c = *completed_native_pass;
            if (native_initial_sink || crosscheck_complete_initial_catalogue || !n ||
                c.block != block || c.tree_nodes != n || c.expected_tree_edges != n - 1 ||
                c.reciprocal_pairs != n - 1 || c.virtual_incidences != 2ull * (n - 1) ||
                c.emitted_occurrences != n - 1 || c.real_incidences != physical.size() ||
                c.s_nodes + c.p_nodes + c.r_nodes != n || c.p_pair_factors != c.p_nodes ||
                c.s_clique_factors != c.s_nodes)
                throw std::invalid_argument("compact minimum completed native pass mismatch");
        }
        if (!n || n == bad || tree.root >= n || tree.node_types_len != n ||
            tree.node_parents_len != n ||
            tree.child_offsets_len != static_cast<std::uint64_t>(n) + 1 ||
            tree.children_len != n - 1 || !tree.node_types_ptr || !tree.node_parents_ptr ||
            !tree.child_offsets_ptr || (n > 1 && !tree.children_ptr) || !projection.block_nodes ||
            projection.block_nodes >= bad)
            throw std::invalid_argument("incomplete compact native traversal columns");
        if (tree.node_parents_ptr[tree.root] != bad || tree.child_offsets_ptr[0] != 0 ||
            tree.child_offsets_ptr[n] != n - 1)
            throw std::invalid_argument("invalid compact native tree root/children");
        std::vector<std::uint8_t> seen(n, 0);
        std::vector<std::uint32_t> stack{tree.root};
        std::size_t visited = 0;
        while (!stack.empty())
        {
            const auto node = stack.back();
            stack.pop_back();
            if (node >= n || seen[node]++)
                throw std::invalid_argument("compact tree cycle or duplicate child");
            ++visited;
            const auto begin = tree.child_offsets_ptr[node], end = tree.child_offsets_ptr[node + 1];
            if (begin > end || end > n - 1)
                throw std::invalid_argument("compact child range");
            for (auto i = begin; i < end; ++i)
            {
                const auto child = tree.children_ptr[i];
                if (child >= n || child == tree.root || tree.node_parents_ptr[child] != node)
                    throw std::invalid_argument("compact child/parent mismatch");
                stack.push_back(child);
            }
        }
        if (visited != n)
            throw std::invalid_argument("disconnected compact native tree");
        mark("minimum_tree_validated");
        // Reuse the cached skeleton only for the same tree and block. The first pass has finished,
        // so this cannot race with the code that builds the CSR on demand
        if (native_r_owner &&
            (native_r_owner->private_minimum_plan_lease().get() != owner.get() ||
             native_r_owner->block() != static_cast<std::uint32_t>(block) ||
             native_r_owner->input_edge_count() != physical.size() ||
             native_r_owner->root() != tree.root || native_r_owner->tree_node_count() != n))
            throw std::invalid_argument("compact minimum native R owner binding mismatch");
        std::unique_ptr<SpCompressLogicalReader, decltype(&sp_compress_logical_reader_free_ffi)>
            reader(sp_compress_logical_reader_create_ffi(), sp_compress_logical_reader_free_ffi);
        if (!reader)
            throw std::bad_alloc();
        EdgeOwnershipBitmap owned(physical.size());
        BlockRawProjection raw(projection.block_nodes, projection.raw_nodes);
        for (std::uint32_t v = 0; v < raw.size(); ++v)
        {
            const auto value = projection.to_raw_global(projection.state, v);
            if (value >= projection.raw_nodes || projection.invalid_raw(projection.state, value))
                throw std::invalid_argument("invalid compact neutral raw projection");
            raw.set(v, value);
        }
        raw.require_injective(projection.raw_nodes, "noninjective physical block/raw projection");
        if (local_physical)
            local_physical->require_binding(projection, block, physical);
        mark("minimum_raw_projected");
        // Local ids map one to one to the original node ids, so equal local pairs mean equal original pairs
        const auto physical_matches = [&](std::uint32_t edge, std::uint32_t a, std::uint32_t b)
        {
            if (local_physical)
                return local_physical->matches(edge, a, b);
            return physical[edge] == raw.pair(a, b);
        };
        // Only test runs that cross check build the full first list of pairs.
        // Normal runs keep only pairs and cycles
        std::unique_ptr<InitialFactorCatalogue> initial;
        if (crosscheck_complete_initial_catalogue)
            initial = std::make_unique<InitialFactorCatalogue>(projection.raw_nodes);
        InitialNativeSink initial_sink =
            initial ? InitialNativeSink(*initial) : InitialNativeSink(true);
        haplobubble::TwoSepInternalFactorScratch factor_scratch;
        CompactMinimum result{std::move(owner), {}, {}, binding};
        std::unique_ptr<NativeCutSideAtomicity> cut_sides;
        LentCutColumns lent_columns;
        if (exact_small_virtual_p)
        {
            const auto virtual_count = 2ull * (n - 1);
            const auto bound =
                physical.size() > std::numeric_limits<std::uint64_t>::max() - virtual_count
                    ? 0
                    : physical.size() + virtual_count;
            NativeCutSideAtomicity::ImmutableIncidences lent{};
            if (completed_native_pass && prepared_plan_only && permit_compact_cut_storage &&
                !std::getenv("BF_DISABLE_MINIMUM_LENT_TREE_COLUMNS"))
            {
                std::uint32_t parent_count = 0, twin_count = 0;
                const auto *parent_edges = sp_compress_logical_plan_parent_edges_ffi(
                    result.owner.get(), false, &parent_count);
                const auto *twin_edges = sp_compress_logical_plan_parent_edges_ffi(
                    result.owner.get(), true, &twin_count);
                if (parent_edges && twin_edges && parent_count == n && twin_count == n)
                {
                    lent_columns.plan = result.owner.get();
                    lent_columns.parents = tree.node_parents_ptr;
                    lent_columns.types = tree.node_types_ptr;
                    lent_columns.parent_edges = parent_edges;
                    lent_columns.twin_edges = twin_edges;
                    lent_columns.nodes = n;
                    lent_columns.reader.reset(sp_compress_logical_reader_create_ffi());
                    if (!lent_columns.reader)
                        throw std::bad_alloc();
                    lent = {parent_edges, twin_edges, tree.node_types_ptr, &lent_columns,
                            &lent_cut_p2_delegation};
                }
            }
            cut_sides = std::make_unique<NativeCutSideAtomicity>(
                n, tree.root, tree.node_parents_ptr,
                permit_compact_cut_storage ? projection.raw_nodes : 0,
                permit_compact_cut_storage ? bound : 0, lent);
        }
        // For signed output, read pair sides from the side table at each P branch, cut and cycle
        if (signed_sides &&
            (!cut_sides || !signed_sides->table.bytes || signed_sides->table.nodes != n ||
             !signed_sides->real_side || canonicalize_explicit_pairs))
            throw std::invalid_argument(
                "compact minimum signed sides need exact cuts and the block table");
        const NarrowSideTree side_tree{tree.node_types_ptr, tree.node_parents_ptr, tree.root};
        haplobubble::TwoSepSideState side_state;
        // For each tree node, true when its parent poles are in the same order locally as in the graph
        std::vector<bool> arc_raw_order;
        std::vector<std::uint8_t> real_p_combos;
        if (signed_sides)
        {
            side_state = narrow_side_state(*signed_sides, side_tree);
            arc_raw_order.assign(n, false);
        }
        const auto arc_child = [&](std::uint32_t node, std::uint32_t twin)
        { return tree.node_parents_ptr[node] == twin ? node : twin; };
        const auto note_arc =
            [&](std::uint32_t node, std::uint32_t twin, std::uint32_t x, std::uint32_t y)
        {
            if (!signed_sides)
                return;
            const auto lo = std::min(x, y), hi = std::max(x, y);
            arc_raw_order[arc_child(node, twin)] = raw[lo] < raw[hi];
        };
        const bool admit_ri_balance =
            permit_ri_balance && permit_packed_occurrences &&
            n <= std::uint32_t(std::numeric_limits<std::int32_t>::max()) &&
            completed_native_pass != nullptr && cut_sides != nullptr;
        CompactRIAccumulator counts(projection.block_nodes, n, permit_packed_occurrences,
                                    admit_ri_balance);
        mark("minimum_tables_ready");
        if (profile_memory)
            bfcore::profile_query_columns(
                "minimum_tables",
                {{"tree_nodes", n},
                 {"block_nodes", projection.block_nodes},
                 {"physical_edges", physical.size()},
                 {"raw_bytes", raw.capacity_bytes()},
                 {"owned_bitmap_bytes", (physical.size() + 7u) / 8u},
                 {"cut_table_bytes", cut_sides ? cut_sides->retained_summary_bytes() : 0u},
                 {"cut_table_compact",
                  cut_sides ? std::uint64_t(cut_sides->uses_compact_storage()) : 0u},
                 {"ri_balance", std::uint64_t(counts.uses_balance())},
                 {"arc_raw_order_bits", std::uint64_t(arc_raw_order.size())}});
        // Collect the first list of pairs only when there is no cut table, or when it is checked or passed on
        const bool capture_initial_pairs = !cut_sides || initial || native_initial_sink;
        std::vector<std::vector<std::size_t>> cycle_branch_slots;
        std::vector<Pair> real_p_pairs;
        std::array<std::uint64_t, 3> observed_types{};
        std::uint64_t observed_s_endpoints = 0, observed_s_exclusions = 0;
        for (std::uint32_t node = 0; node < n; ++node)
        {
            // Reuse the leaf triangle (7 numbers) that the Rust side already built. Its edges are real, real, then virtual
            std::array<std::uint32_t, 7> leaf{};
            if (completed_native_pass && cut_sides && tree.node_types_ptr[node] == 0 &&
                sp_compress_logical_leaf_triangle_ffi(result.owner.get(), node, leaf.data()))
            {
                const auto a = leaf[0], middle = leaf[1], b = leaf[2], other = leaf[5];
                if (a >= raw.size() || middle >= raw.size() || b >= raw.size() || a == middle ||
                    a == b || middle == b || other >= n || other == node ||
                    tree.node_types_ptr[other] == 0 || leaf[6] == bad ||
                    (tree.node_parents_ptr[node] != other && tree.node_parents_ptr[other] != node))
                    throw std::invalid_argument("minimum leaf recipe invalid mapping/twin");
                for (unsigned i = 0; i < 2; ++i)
                {
                    const auto id = leaf[3 + i];
                    if (id >= owned.size() || !owned.claim(id) ||
                        !physical_matches(id, leaf[i], leaf[i + 1]))
                        throw std::invalid_argument("minimum leaf recipe input ownership mismatch");
                }
                counts.occurrence(a);
                counts.occurrence(middle);
                counts.occurrence(b);
                if (node < other)
                {
                    counts.twin(a);
                    counts.twin(b);
                }
                ++observed_types[0];
                observed_s_endpoints += 3;
                observed_s_exclusions += 2;
                const auto poles = raw.pair(a, b);
                // The other path is two real edges in a row, so it cannot be split in series
                cut_sides->bind(cut_sides->slot(node, other), poles, 2, leaf[6], 0, 1);
                note_arc(node, other, a, b);
                ++result.terminal_s3_cycles_elided;
                ++result.leaf_s3_materializations_elided;
                continue;
            }
            const auto type = tree.node_types_ptr[node];
            // For a P node with three edges, take its edges from the SP compression result
            // instead of building the skeleton. All checks still run
            std::array<std::uint32_t, 8> parallel{};
            std::array<SpCompressLogicalSkeletonEdge, 3> parallel_edges{};
            SpCompressLogicalSkeletonView skeleton{};
            std::optional<spqr_partition_index::spqr_view::BorrowedSpqrSkeleton> native_r;
            if (type == 2 && completed_native_pass && native_r_owner)
                native_r = native_r_owner->borrow_prepared_rigid_csr_after_join(node);
            const unsigned parent_code = completed_native_pass && permit_parallel_three && type == 1
                                             ? sp_compress_logical_parallel_three_ffi(
                                                   result.owner.get(), node, parallel.data())
                                             : 0;
            if (parent_code)
            {
                if (parent_code > 4 || parallel[0] >= parallel[1] ||
                    (node == tree.root) != (parent_code == 4))
                    throw std::invalid_argument("minimum P3 recipe mapping or root mismatch");
                for (unsigned e = 0; e < 3; ++e)
                {
                    const auto neighbor = parallel[2 + 2 * e], index = parallel[3 + 2 * e];
                    parallel_edges[e] = {0, 1, neighbor == bad ? index : bad, neighbor,
                                         neighbor == bad ? bad : index};
                    const bool parent_edge =
                        neighbor != bad && neighbor == tree.node_parents_ptr[node];
                    if (parent_edge != (parent_code == e + 1))
                        throw std::invalid_argument("minimum P3 recipe parent edge mismatch");
                }
                skeleton = {2, parallel.data(), 2, parallel_edges.data(), 3};
                ++result.parallel_three_materializations_elided;
            }
            else if (native_r)
            {
                const auto mapping = native_r->mapping();
                skeleton = {native_r->node_count(), mapping.data(),
                            static_cast<std::uint32_t>(mapping.size()), nullptr,
                            native_r->edge_count()};
            }
            else
                skeleton = sp_compress_logical_reader_materialize_skeleton_ffi(result.owner.get(),
                                                                               reader.get(), node);
            const LogicalSkeleton sk{skeleton, native_r ? &*native_r : nullptr};
            const bool profile_rigid =
                profile_memory && type == 2 && sk.edge_count() >= (1u << 20u);
            if (profile_rigid)
            {
                bfcore::profile_query_memory("minimum_rigid_skeleton_ready", sk.node_count(),
                                             sk.edge_count());
                bfcore::profile_query_columns(
                    "minimum_rigid", {{"tree_node", node},
                                      {"borrowed_native_csr", std::uint64_t(native_r.has_value())},
                                      {"vertices", sk.node_count()},
                                      {"edges", sk.edge_count()}});
            }
            if (!sk.valid() || type > 2 || (type == 0 && sk.node_count() < 3) ||
                (type == 1 && (sk.node_count() != 2 || !sk.edge_count())))
                throw std::invalid_argument("compact minimum outside normalized S/P/R domain");
            if (!exact_small_virtual_p && type == 1 && sk.edge_count() < 3)
                for (std::uint32_t e = 0; e < sk.edge_count(); ++e)
                    if (sk.edge(e).real_edge == bad)
                        throw std::invalid_argument(
                            "small compact virtual P needs exact series-branch binding");
            if (type == 2)
            {
                if (native_r)
                    verify_native_r_family_admission_borrowed_csr(sk);
                else
                    verify_native_r_family_admission(sk);
                if (profile_rigid)
                    bfcore::profile_query_memory("minimum_rigid_admitted", sk.node_count(),
                                                 sk.edge_count());
            }
            ++observed_types[type];
            if (type == 0)
                observed_s_endpoints += sk.node_count();
            // the reader keeps this mapping until the next skeleton build, so no copy is needed
            const auto *locals = sk.view.mapping_ptr;
            const auto local_count = sk.node_count();
            require_bounded_mapping_injective(locals, locals + local_count, raw.size(),
                                              "compact bag raw aliases or incomplete mapping");
            for (std::uint32_t i = 0; i < local_count; ++i)
                counts.occurrence(locals[i]);
            // Don't look up twin edges here, because that is quadratic for a big P parent
            for (std::uint32_t i = 0; i < sk.edge_count(); ++i)
            {
                const auto e = sk.edge(i);
                if (e.source >= local_count || e.target >= local_count || e.source == e.target)
                    throw std::invalid_argument("compact minimum invalid or unowned loop");
                const auto a = locals[e.source], b = locals[e.target];
                if (e.real_edge != bad)
                {
                    if (type == 0)
                        ++observed_s_exclusions;
                    if (e.real_edge >= owned.size() || !owned.claim(e.real_edge) ||
                        !physical_matches(e.real_edge, a, b))
                        throw std::invalid_argument("compact minimum input ownership mismatch");
                }
                else
                {
                    const auto other = e.twin_tree_node;
                    if (other >= n || (type < 2 && type == tree.node_types_ptr[other]) ||
                        (tree.node_parents_ptr[node] != other &&
                         tree.node_parents_ptr[other] != node))
                        throw std::invalid_argument("compact minimum unnormalized twin");
                    if (node < other)
                    {
                        counts.twin(a);
                        counts.twin(b);
                        haplobubble::CanonicalTwoSepOccurrence occurrence;
                        occurrence.key = {std::min(raw[a], raw[b]), std::max(raw[a], raw[b])};
                        occurrence.block = block;
                        occurrence.child_tree_node = node;
                        occurrence.parent_tree_node = other;
                        if (capture_initial_pairs)
                            initial_sink.push(occurrence);
                        else
                            ++result.discarded_initial_pair_writes_elided;
                        if (native_initial_sink)
                            native_initial_sink->push(occurrence);
                    }
                }
            }
            // Wrap this one skeleton as a tree with a single node, so no full tree is built
            const std::uint32_t offsets[2]{0, sk.edge_count()},
                mapping_offsets[2]{0, sk.node_count()}, counts[1]{sk.node_count()};
            haplobubble::GenericSpqrTreeView one;
            one.tree_nodes = 1;
            one.skeleton_node_counts = counts;
            one.skeleton_offsets = offsets;
            one.mapping_offsets = mapping_offsets;
            one.mappings = sk.view.mapping_ptr;
            one.mapping_values = sk.node_count();
            one.skeleton_edges = sk.edge_count();
            one.node_types = &type;
            one.edge_state = &sk;
            one.edge_at = [](const void *p, std::uint64_t e)
            { return static_cast<const LogicalSkeleton *>(p)->edge(e); };
            LogicalInitialSink adjusted(initial_sink, node, native_initial_sink);
            if ((type == 1 && capture_initial_pairs) || crosscheck_complete_initial_catalogue ||
                native_initial_sink)
                haplobubble::emit_internal_two_sep_factor(one, 0, projection, block, adjusted,
                                                          factor_scratch);
            else if (type == 1)
                ++result.discarded_initial_pair_writes_elided;
            // An S node with 3 edges gets its pairs from the cut summaries, so skip its cycle work
            const bool cut_covered_s3 = completed_native_pass && cut_sides && type == 0 &&
                                        sk.node_count() == 3 && sk.edge_count() == 3;
            if (cut_covered_s3)
            {
                std::array<unsigned, 3> degree{};
                for (std::uint32_t e = 0; e < 3; ++e)
                {
                    const auto edge = sk.edge(e);
                    ++degree[edge.source];
                    ++degree[edge.target];
                }
                if (degree != std::array<unsigned, 3>{2, 2, 2})
                    throw std::invalid_argument("exact terminal S3 is not a simple cycle");
                ++result.terminal_s3_cycles_elided;
            }
            if (type == 0 && !cut_covered_s3)
            {
                // Two neighbors joined by a real edge on an S cycle can't also sit together in another SPQR node,
                // so checking the virtual edge bit is enough
                const CycleAdmission admission{true, true, true, true, binding};
                result.cycles.push_back(bind_skeleton_cycle(
                    sk, [&](auto local) { return raw.at(local); },
                    [&](std::uint32_t edge, std::uint64_t, std::uint64_t)
                    { return sk.edge(edge).real_edge == bad; }, admission, block, node));
                if (signed_sides)
                {
                    std::vector<std::uint8_t> ports, edge_combos;
                    narrow_cycle_sides(
                        side_state, sk, result.cycles.back().cyclic_local_edges, node,
                        tree.node_parents_ptr[node],
                        [&](std::uint32_t local) { return raw[local]; }, ports, edge_combos);
                    result.cycle_ports.push_back(std::move(ports));
                    result.cycle_edge_combos.push_back(std::move(edge_combos));
                }
            }
            if (cut_sides)
            {
                // Reuses the skeleton built above and keeps only the cut flags and cycle branch links
                std::vector<std::uint32_t> cycle_positions;
                if (type == 0 && !cut_covered_s3)
                {
                    const auto &cycle = result.cycles.back();
                    cycle_positions.resize(sk.edge_count(), bad);
                    std::vector<std::size_t> slots;
                    slots.reserve(sk.edge_count());
                    for (std::uint32_t p = 0; p < cycle.cyclic_local_edges.size(); ++p)
                    {
                        const auto e = cycle.cyclic_local_edges[p];
                        const auto edge = sk.edge(e);
                        cycle_positions[e] = p;
                        slots.push_back(edge.real_edge != bad
                                            ? NativeCutSideAtomicity::real_slot
                                            : (cut_sides->slot(node, edge.twin_tree_node) ^ 1));
                    }
                    cycle_branch_slots.push_back(std::move(slots));
                }
                for (std::uint32_t e = 0; e < sk.edge_count(); ++e)
                {
                    const auto edge = sk.edge(e);
                    const Pair pair = raw.pair(sk.original(edge.source), sk.original(edge.target));
                    if (edge.real_edge != bad)
                    {
                        if (type == 1)
                        {
                            real_p_pairs.push_back(pair);
                            if (signed_sides)
                            {
                                const auto x = sk.original(0), y = sk.original(1);
                                real_p_combos.push_back(static_cast<std::uint8_t>(
                                    sides::raw_order(sides::p_combos(side_state, node, x, y),
                                                     raw[x], raw[y]) |
                                    haplobubble::signed_endpoints::minimum_combos_present));
                            }
                        }
                        continue;
                    }
                    note_arc(node, edge.twin_tree_node, sk.original(edge.source),
                             sk.original(edge.target));
                    std::uint8_t atomic = 1;
                    auto delegated = NativeCutSideAtomicity::real_slot;
                    if (cut_covered_s3)
                    {
                        const auto first = sk.edge((e + 1) % 3);
                        const auto last = sk.edge((e + 2) % 3);
                        // The other two edges of this cycle can only be split when both are virtual
                        atomic = !(first.real_edge == bad && last.real_edge == bad);
                    }
                    else if (type == 0)
                    {
                        const auto &kernel = result.cycles.back().kernel;
                        const auto start = (std::size_t(cycle_positions[e]) + 1) % kernel.size();
                        atomic = kernel.arc_is_minimal(start, kernel.size() - 1) ? 1 : 0;
                    }
                    else if (type == 1 && sk.edge_count() < 3)
                    {
                        if (sk.edge_count() != 2)
                            throw std::invalid_argument("virtual P1 has an empty node-side region");
                        const auto other = sk.edge(1 - e);
                        if (other.real_edge == bad)
                        {
                            atomic = 2;
                            delegated = cut_sides->slot(node, other.twin_tree_node) ^ 1;
                        }
                    }
                    cut_sides->bind(cut_sides->slot(node, edge.twin_tree_node), pair, e,
                                    edge.twin_edge_index, type, atomic, delegated);
                }
            }
            // Free a huge skeleton now. Nothing else points to it,
            // because cycles copy their order
            if (!native_r && !parent_code && sk.edge_count() >= (1u << 20u) &&
                !std::getenv("BF_DISABLE_MINIMUM_LARGE_SCRATCH_RELEASE"))
            {
                reader.reset(sp_compress_logical_reader_create_ffi());
                if (!reader)
                    throw std::bad_alloc();
                if (profile_memory)
                    bfcore::profile_query_memory("minimum_large_scratch_released", sk.node_count(),
                                                 sk.edge_count());
            }
        }
        if (profile_memory)
        {
            mark("minimum_scan_done");
            std::uint64_t positions = 0, local_edge_bytes = 0, slot_bytes = 0, port_bytes = 0;
            for (const auto &cycle : result.cycles)
            {
                positions += cycle.kernel.size();
                local_edge_bytes += bfcore::capacity_bytes(cycle.cyclic_local_edges);
            }
            for (const auto &slots : cycle_branch_slots)
                slot_bytes += bfcore::capacity_bytes(slots);
            for (const auto &ports : result.cycle_ports)
                port_bytes += bfcore::capacity_bytes(ports);
            for (const auto &combos : result.cycle_edge_combos)
                port_bytes += bfcore::capacity_bytes(combos);
            bfcore::profile_query_columns(
                "minimum_scan",
                {{"s_cycles", result.cycles.size()},
                 {"cycle_positions", positions},
                 {"cycles_vector_bytes", bfcore::capacity_bytes(result.cycles)},
                 {"cycle_local_edge_bytes", local_edge_bytes},
                 {"cycle_kernel_bytes_min", positions * 9u},
                 {"cycle_branch_slot_bytes",
                  slot_bytes + bfcore::capacity_bytes(cycle_branch_slots)},
                 {"cycle_side_bytes", port_bytes},
                 {"real_p_pair_bytes", bfcore::capacity_bytes(real_p_pairs)},
                 {"real_p_combo_bytes", bfcore::capacity_bytes(real_p_combos)},
                 {"initial_pair_bytes", bfcore::capacity_bytes(initial_sink.explicit_pairs)},
                 {"cut_table_bytes", cut_sides ? cut_sides->retained_summary_bytes() : 0u},
                 {"terminal_s3_elided", result.terminal_s3_cycles_elided},
                 {"leaf_s3_elided", result.leaf_s3_materializations_elided},
                 {"p3_elided", result.parallel_three_materializations_elided},
                 {"s_nodes", observed_types[0]},
                 {"p_nodes", observed_types[1]},
                 {"r_nodes", observed_types[2]}});
        }
        if (!owned.complete())
            throw std::invalid_argument("compact minimum missing physical edge");
        if (completed_native_pass)
        {
            const auto &c = *completed_native_pass;
            if (c.s_nodes != observed_types[0] || c.p_nodes != observed_types[1] ||
                c.r_nodes != observed_types[2] || c.s_clique_endpoints != observed_s_endpoints ||
                c.s_clique_exception_count != observed_s_exclusions ||
                c.s_clique_full_exclusion_count != observed_s_exclusions)
                throw std::invalid_argument("compact minimum native factor coverage mismatch");
        }
        counts.validate();
        if (initial)
            initial->seal();
        // Test only. Compare with the full starting table
        if (initial)
            for (const auto &cycle : result.cycles)
            {
                const auto sk = LogicalSkeleton{sp_compress_logical_reader_materialize_skeleton_ffi(
                    result.owner.get(), reader.get(), cycle.tree_node)};
                for (std::size_t v = 0; v < cycle.kernel.size(); ++v)
                {
                    const auto edge = sk.edge(cycle.cyclic_local_edges[v]);
                    const auto a = raw[sk.original(edge.source)], b = raw[sk.original(edge.target)];
                    if (cycle.kernel.initial_contains(v, (v + 1) % cycle.kernel.size()) !=
                        initial->contains(a, b))
                        throw std::logic_error(
                            "compact minimum native initial catalogue adjacency disagreement");
                }
            }
        result.explicit_pairs = std::move(initial_sink.explicit_pairs);
        if (cut_sides)
        {
            cut_sides->resolve();
            result.explicit_pairs = std::move(real_p_pairs);
            if (signed_sides)
            {
                result.explicit_combos = std::move(real_p_combos);
                cut_sides->visit_atomic_cuts(
                    [&](std::uint32_t child, Pair pair)
                    {
                        result.explicit_pairs.push_back(pair);
                        result.explicit_combos.push_back(narrow_cut_combos(
                            side_state, child, tree.node_parents_ptr[child], arc_raw_order[child]));
                    });
            }
            else
                cut_sides->visit_atomic_pairs([&](Pair pair)
                                              { result.explicit_pairs.push_back(pair); });
            if (cycle_branch_slots.size() != result.cycles.size())
                throw std::logic_error("missing exact compact cycle branch bindings");
            for (std::size_t c = 0; c < result.cycles.size(); ++c)
            {
                std::vector<std::uint8_t> flags;
                flags.reserve(cycle_branch_slots[c].size());
                for (const auto slot : cycle_branch_slots[c])
                    flags.push_back(cut_sides->atomic(slot));
                result.cycles[c].kernel.bind_exact_branch_atomicity(std::move(flags), binding);
            }
        }
        if (canonicalize_explicit_pairs)
        {
            sort_u32_pairs(result.explicit_pairs);
            result.explicit_pairs.erase(
                std::unique(result.explicit_pairs.begin(), result.explicit_pairs.end()),
                result.explicit_pairs.end());
        }
        if (profile_memory)
        {
            mark("minimum_cuts_resolved");
            bfcore::profile_query_columns(
                "minimum_result",
                {{"explicit_pair_bytes", bfcore::capacity_bytes(result.explicit_pairs)},
                 {"explicit_combo_bytes", bfcore::capacity_bytes(result.explicit_combos)}});
        }
        return result;
    }
}

// Minimality check (M_exists) for 64 bit graphs, run after the first pass is done.
// It reads the existing tree and edge table and never rebuilds the SPQR tree
#include "util/spqr64_index_reader.hpp"
#include "util/query64_outer_projection.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace bf_private_minimality
{
    inline constexpr bool minimum64_is_real_edge(std::uint64_t edge) noexcept
    {
        // UINT32_MAX is a valid real edge id here
        return edge != std::numeric_limits<std::uint64_t>::max();
    }

    class Minimum64Bitmap
    {
        std::uint64_t size_;
        std::vector<std::uint64_t> words_;

      public:
        explicit Minimum64Bitmap(std::uint64_t count) : size_(count)
        {
            const auto words = count / 64u + (count % 64u != 0u);
            if (words > words_.max_size())
                throw std::length_error("minimum64 bitmap domain");
            words_.assign(static_cast<std::size_t>(words), 0u);
        }
        bool contains(std::uint64_t index) const
        {
            if (index >= size_)
                throw std::out_of_range("minimum64 bitmap index");
            return (words_[static_cast<std::size_t>(index / 64u)] >> (index % 64u)) & 1u;
        }
        bool insert(std::uint64_t index)
        {
            if (index >= size_)
                throw std::out_of_range("minimum64 bitmap index");
            auto &word = words_[static_cast<std::size_t>(index / 64u)];
            const auto mask = std::uint64_t{1} << (index % 64u);
            const bool present = (word & mask) != 0u;
            word |= mask;
            return !present;
        }
    };

    // Check for repeats with a bitmap if dense, a sorted copy if sparse, or a stack if small
    template <class Lookup>
    inline void minimum64_require_injective(std::uint64_t count, std::uint64_t domain,
                                            const Lookup &value, const char *error)
    {
        if (!count)
            return;
        bool ordered = true;
        std::uint64_t previous = 0u;
        for (std::uint64_t i = 0; i < count; ++i)
        {
            const auto current = std::uint64_t(value(i));
            if (current >= domain)
                throw std::invalid_argument(error);
            if (i && current <= previous)
                ordered = false;
            previous = current;
        }
        if (ordered)
            return;
        if (count <= 8u)
        {
            for (std::uint64_t i = 0; i < count; ++i)
                for (std::uint64_t j = 0; j < i; ++j)
                    if (value(i) == value(j))
                        throw std::invalid_argument(error);
            return;
        }
        const auto words = domain / 64u + (domain % 64u != 0u);
        if (words <= count)
        {
            Minimum64Bitmap seen(domain);
            for (std::uint64_t i = 0; i < count; ++i)
                if (!seen.insert(value(i)))
                    throw std::invalid_argument(error);
        }
        else
        {
            std::vector<std::uint64_t> sorted;
            if (count > sorted.max_size())
                throw std::length_error("minimum64 sparse mapping domain");
            sorted.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i)
                sorted.push_back(value(i));
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
                throw std::invalid_argument(error);
        }
    }

    // Checks occurrences(v) - tree_poles(v) == 1 for every vertex that occurs.
    // Keeps the difference plus a 'present' bit. Present with 0 is an error
    class Minimum64RunningIntersection
    {
        std::vector<std::int32_t> narrow_;
        std::vector<std::int64_t> wide_;
        Minimum64Bitmap present_;
        std::int64_t bound_;
        void add(std::uint64_t vertex, int amount)
        {
            const auto old = narrow_.empty()
                                 ? wide_.at(static_cast<std::size_t>(vertex))
                                 : std::int64_t(narrow_.at(static_cast<std::size_t>(vertex)));
            const auto next = old + amount;
            if (next > bound_ || next < -bound_)
                throw std::invalid_argument("minimum64 occurrence exceeds tree bound");
            if (narrow_.empty())
                wide_[static_cast<std::size_t>(vertex)] = next;
            else
                narrow_[static_cast<std::size_t>(vertex)] = static_cast<std::int32_t>(next);
        }

      public:
        Minimum64RunningIntersection(std::uint64_t vertices, std::uint32_t tree_nodes)
            : present_(vertices), bound_(tree_nodes)
        {
            if (!vertices || !tree_nodes)
                throw std::invalid_argument("minimum64 empty RI domain");
            if (tree_nodes <= std::uint32_t(std::numeric_limits<std::int32_t>::max()))
            {
                if (vertices > narrow_.max_size())
                    throw std::length_error("minimum64 RI domain");
                narrow_.assign(static_cast<std::size_t>(vertices), 0);
            }
            else
            {
                if (vertices > wide_.max_size())
                    throw std::length_error("minimum64 RI domain");
                wide_.assign(static_cast<std::size_t>(vertices), 0);
            }
        }
        void occurrence(std::uint64_t vertex)
        {
            present_.insert(vertex);
            add(vertex, 1);
        }
        void twin(std::uint64_t vertex) { add(vertex, -1); }
        void validate() const
        {
            const auto count = narrow_.empty() ? wide_.size() : narrow_.size();
            for (std::uint64_t i = 0; i < count; ++i)
            {
                const auto value = narrow_.empty()
                                       ? wide_[static_cast<std::size_t>(i)]
                                       : std::int64_t(narrow_[static_cast<std::size_t>(i)]);
                if (value != (present_.contains(i) ? 1 : 0))
                    throw std::invalid_argument("minimum64 RAW occurrences not pole-connected");
            }
        }
    };

    // Each vertex must appear as new, not as a parent pole, in only one tree node
    // One bit per vertex catches a second time. Visit order does not matter
    template <class Mapping>
    inline void minimum64_note_introductions(Minimum64Bitmap &introduced, std::uint32_t vertices,
                                             const std::array<std::uint32_t, 2> &parent_poles,
                                             const Mapping &original)
    {
        for (std::uint32_t i = 0; i < vertices; ++i)
        {
            if (i == parent_poles[0] || i == parent_poles[1])
                continue;
            if (!introduced.insert(original(i)))
                throw std::invalid_argument("minimum64 RAW occurrences not pole-connected");
        }
    }

    // Checks that an R skeleton is simple, biconnected, with min degree three
    // It reads the existing adjacency arrays, no copy
    template <class Skeleton>
    inline void verify_native_r_family_admission64_incidences(const Skeleton &sk)
    {
        const auto n = sk.node_count(), m = sk.edge_count();
        const auto bad = std::numeric_limits<std::uint32_t>::max();
        if (n < 4u || m < 4u)
            throw std::invalid_argument("minimum64 R family shape");
        std::uint64_t incidence_count = 0u;
        {
            std::vector<std::uint32_t> seen(n, bad);
            for (std::uint32_t v = 0; v < n; ++v)
            {
                const auto incidences = sk.incidences(v);
                if (incidences.size() < 3u)
                    throw std::invalid_argument("minimum64 R degree below three");
                incidence_count += incidences.size();
                for (const auto index : incidences)
                {
                    if (index >= m)
                        throw std::invalid_argument("minimum64 R CSR edge range");
                    const auto e = sk.edge(index);
                    if (e.source >= n || e.target >= n || e.source == e.target ||
                        (e.source != v && e.target != v))
                        throw std::invalid_argument("minimum64 invalid R incidence");
                    const auto other = e.source == v ? e.target : e.source;
                    if (seen[other] == v)
                        throw std::invalid_argument("minimum64 parallel R incidence");
                    seen[other] = v;
                }
            }
        }
        if (incidence_count != 2ull * m)
            throw std::invalid_argument("minimum64 R CSR coverage");
        // Iterative DFS, and v's parent is the frame just below it, so no parent array
        std::vector<std::uint32_t> entry(n, 0u), low(n, 0u);
        struct Frame
        {
            std::uint32_t vertex, next;
        };
        std::vector<Frame> stack;
        // Depth <= n, so reserve once. Doubling would copy up to 16 GiB on a giant R
        stack.reserve(n);
        std::uint32_t clock = 1u, root_children = 0u;
        entry[0] = low[0] = 1u;
        stack.push_back({0u, 0u});
        while (!stack.empty())
        {
            const auto depth = stack.size();
            auto &frame = stack.back();
            const auto v = frame.vertex;
            const auto incidences = sk.incidences(v);
            if (frame.next < incidences.size())
            {
                const auto e = sk.edge(incidences.at(frame.next++));
                const auto w = e.source == v ? e.target : e.source;
                if (!entry[w])
                {
                    if (!v)
                        ++root_children;
                    entry[w] = low[w] = ++clock;
                    stack.push_back({w, 0u});
                }
                else
                {
                    const auto parent_v = depth >= 2u ? stack[depth - 2u].vertex : bad;
                    if (w != parent_v)
                        low[v] = std::min(low[v], entry[w]);
                }
            }
            else
            {
                stack.pop_back();
                if (!stack.empty())
                {
                    const auto p = stack.back().vertex;
                    low[p] = std::min(low[p], low[v]);
                    if (stack.size() >= 2u && low[v] >= entry[p])
                        throw std::invalid_argument("minimum64 R family not biconnected");
                }
            }
        }
        if (clock != n || root_children > 1u)
            throw std::invalid_argument("minimum64 R family not connected/biconnected");
    }

    // Same check with a neighbour list built here and freed on return, which uses less memory
    template <class Skeleton>
    inline void verify_native_r_family_admission64_neighbors(const Skeleton &sk)
    {
        const auto n = sk.node_count(), m = sk.edge_count();
        const auto bad = std::numeric_limits<std::uint32_t>::max();
        if (n < 4u || m < 4u)
            throw std::invalid_argument("minimum64 R family shape");
        std::vector<std::uint64_t> offsets(std::size_t(n) + 1u, 0u);
        for (std::uint32_t i = 0; i < m; ++i)
        {
            const auto e = sk.edge(i);
            if (e.source >= n || e.target >= n || e.source == e.target)
                throw std::invalid_argument("minimum64 invalid R incidence");
            ++offsets[std::size_t(e.source) + 1u];
            ++offsets[std::size_t(e.target) + 1u];
        }
        for (std::size_t v = 1; v < offsets.size(); ++v)
            offsets[v] += offsets[v - 1u];
        if (offsets.back() != 2ull * m)
            throw std::invalid_argument("minimum64 R CSR coverage");
        std::vector<std::uint32_t> neighbors(static_cast<std::size_t>(offsets.back()));
        // The prefix sums are used as write positions, so shift them back afterwards
        for (std::uint32_t i = 0; i < m; ++i)
        {
            const auto e = sk.edge(i);
            neighbors[offsets[e.source]++] = e.target;
            neighbors[offsets[e.target]++] = e.source;
        }
        for (std::size_t v = n; v > 0; --v)
            offsets[v] = offsets[v - 1u];
        offsets[0] = 0u;
        {
            std::vector<std::uint32_t> seen(n, bad);
            for (std::uint32_t v = 0; v < n; ++v)
            {
                const auto begin = offsets[v], end = offsets[std::size_t(v) + 1u];
                if (end - begin < 3u)
                    throw std::invalid_argument("minimum64 R degree below three");
                for (auto at = begin; at < end; ++at)
                {
                    const auto other = neighbors[at];
                    if (seen[other] == v)
                        throw std::invalid_argument("minimum64 parallel R incidence");
                    seen[other] = v;
                }
            }
        }
        std::vector<std::uint32_t> entry(n, 0u), low(n, 0u);
        struct Frame
        {
            std::uint32_t vertex, next;
        };
        std::vector<Frame> stack;
        stack.reserve(n);
        std::uint32_t clock = 1u, root_children = 0u;
        entry[0] = low[0] = 1u;
        stack.push_back({0u, 0u});
        while (!stack.empty())
        {
            const auto depth = stack.size();
            auto &frame = stack.back();
            const auto v = frame.vertex;
            const auto begin = offsets[v];
            if (frame.next < offsets[std::size_t(v) + 1u] - begin)
            {
                const auto w = neighbors[begin + frame.next++];
                if (!entry[w])
                {
                    if (!v)
                        ++root_children;
                    entry[w] = low[w] = ++clock;
                    stack.push_back({w, 0u});
                }
                else
                {
                    const auto parent_v = depth >= 2u ? stack[depth - 2u].vertex : bad;
                    if (w != parent_v)
                        low[v] = std::min(low[v], entry[w]);
                }
            }
            else
            {
                stack.pop_back();
                if (!stack.empty())
                {
                    const auto p = stack.back().vertex;
                    low[p] = std::min(low[p], low[v]);
                    if (stack.size() >= 2u && low[v] >= entry[p])
                        throw std::invalid_argument("minimum64 R family not biconnected");
                }
            }
        }
        if (clock != n || root_children > 1u)
            throw std::invalid_argument("minimum64 R family not connected/biconnected");
    }

    template <class Skeleton> inline bool minimum64_lazy_r_incidences(const Skeleton &)
    {
        return false;
    }
    inline bool minimum64_lazy_r_incidences(const spqr_partition_index::query64::SkeletonReader &sk)
    {
        return sk.lazy_incidence_csr();
    }

    // Use the neighbour list only when the skeleton would build its CSR just for this check
    template <class Skeleton> inline void verify_native_r_family_admission64(const Skeleton &sk)
    {
        if (minimum64_lazy_r_incidences(sk) &&
            !std::getenv("BF_DISABLE_MINIMUM_R_ADMISSION_NEIGHBOR_CSR"))
            verify_native_r_family_admission64_neighbors(sk);
        else
            verify_native_r_family_admission64_incidences(sk);
    }

    struct Minimum64Cycle
    {
        SerialCycleKernel kernel;
        std::vector<std::size_t> branches;
        // Signed mode only. ports[i] is the port of cycle position i
        // edge_combos[i] holds the sign choices of the edge (i, i+1)
        std::vector<std::uint8_t> ports, edge_combos;
    };

    inline NativeCutSideAtomicity::ImmutableSide minimum64_immutable_cut_side(const void *context,
                                                                              std::size_t index)
    {
        const auto &tree =
            *static_cast<const spqr_partition_index::query64::KernelTreeReader *>(context);
        const auto child = static_cast<std::uint32_t>(index / 2);
        const auto local = tree.transient_parent_edge(child);
        const auto twin = tree.transient_parent_twin_edge(child);
        return index % 2
                   ? NativeCutSideAtomicity::ImmutableSide{twin, local,
                                                           tree.node_type(tree.raw_parent(child))}
                   : NativeCutSideAtomicity::ImmutableSide{local, twin, tree.node_type(child)};
    }

    inline std::size_t minimum64_immutable_cut_delegation(const void *context, std::size_t index)
    {
        const auto &tree =
            *static_cast<const spqr_partition_index::query64::KernelTreeReader *>(context);
        const auto child = static_cast<std::uint32_t>(index / 2);
        const auto node = index % 2 ? tree.raw_parent(child) : child;
        const auto local = minimum64_immutable_cut_side(context, index).local;
        const auto sk = tree.skeleton(node);
        if (tree.node_type(node) != 1u || sk.edge_count() != 2u || local >= 2u)
            throw std::invalid_argument("minimum64 immutable delegation outside virtual P2");
        const auto other = sk.edge(1u - local);
        const auto neighbor = other.twin_tree_node;
        if (minimum64_is_real_edge(other.real_edge) || neighbor >= tree.tree_node_count() ||
            neighbor == node)
            throw std::invalid_argument("minimum64 immutable delegation lacks virtual complement");
        if (tree.raw_parent(node) == neighbor)
            return std::size_t(node) * 2u + 1u;
        if (tree.raw_parent(neighbor) == node)
            return std::size_t(neighbor) * 2u;
        throw std::invalid_argument("minimum64 immutable delegation outside actual tree incidence");
    }

    inline NativeCutSideAtomicity::ImmutableIncidences
    minimum64_immutable_cut_incidences(const spqr_partition_index::query64::KernelTreeReader &tree)
    {
        if (tree.compact_backed() && std::getenv("BF_DISABLE_MINIMUM_LENT_TREE_COLUMNS"))
            return {};
        const auto columns = tree.prepared_parent_columns();
        if (columns.edges.empty())
            return {};
        return {columns.edges.data(), columns.twins.data(), columns.types.data(), &tree,
                minimum64_immutable_cut_delegation};
    }

    template <class RetainedPair>
    inline std::vector<RetainedPair> collect_minimum_pairs64_as(
        const spqr_partition_index::query64::KernelTreeReader &source,
        const spqr_partition_index::topology_view::QueryMappedTopologyView64 &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        std::uint64_t raw_nodes, std::uint64_t global_block,
        const haplobubble::TwoSepBlockCertificate &certificate, bool consume_rigid_cache,
        const MinimumSideTable *side_table = nullptr, std::vector<std::uint8_t> *combos = nullptr)
    {
        namespace q64 = spqr_partition_index::query64;
        namespace sides = haplobubble::two_sep_sides;
        // Tree ids and per skeleton counts are u32. Global edge ids and offsets are u64.
        // The loops below only rely on the local u32 range
        static_assert(std::is_same_v<decltype(source.tree_node_count()), std::uint32_t>);
        static_assert(std::is_same_v<decltype(source.skeleton(0u).node_count()), std::uint32_t>);
        static_assert(std::is_same_v<decltype(source.skeleton(0u).edge_count()), std::uint32_t>);
        const auto bad = q64::no_id;
        const auto n = source.tree_node_count();
        const auto physical_count = block.input_edge_end - block.input_edge_begin;
        if constexpr (sizeof(RetainedPair) == 8u)
        {
            if (raw_nodes > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("minimum32 RAW node domain exceeds u32");
        }
        if (!source.valid() || !topology.valid() || !raw_nodes || !n || n == bad ||
            source.block() != block.block || block.node_end < block.node_begin ||
            block.input_edge_end < block.input_edge_begin ||
            block.input_edge_end > topology.block_input_endpoints().size ||
            source.input_edge_count() != physical_count || certificate.block != global_block ||
            certificate.tree_nodes != n || certificate.expected_tree_edges != n - 1u ||
            certificate.reciprocal_pairs != n - 1u ||
            certificate.virtual_incidences != 2ull * (n - 1u) ||
            certificate.emitted_occurrences != n - 1u ||
            certificate.real_incidences != physical_count ||
            certificate.s_nodes + certificate.p_nodes + certificate.r_nodes != n ||
            certificate.p_pair_factors != certificate.p_nodes ||
            certificate.s_clique_factors != certificate.s_nodes)
            throw std::invalid_argument(
                "minimum64 native initial catalogue certificate/binding mismatch");
        const auto input = topology.block_input_edges(block);
        auto tree = source.private_reader();
        haplobubble::query64::QueryOuterProjectionStorage projection_storage;
        const auto projection = haplobubble::query64::make_query64_outer_raw_projection(
            topology, block, raw_nodes, projection_storage);
        const auto project = [&](std::uint64_t local)
        {
            if (local >= projection.block_nodes)
                throw std::out_of_range("minimum64 block mapping");
            return projection.to_raw_global(projection.state, static_cast<std::uint32_t>(local));
        };
        minimum64_require_injective(projection.block_nodes, raw_nodes, project,
                                    "minimum64 noninjective block-to-RAW projection");
        // For the signed minimum, each kept pair also gets its side combinations from the side table
        const bool signed_minimum = side_table != nullptr;
        if (signed_minimum && (!combos || !side_table->bytes || side_table->nodes != n))
            throw std::invalid_argument("minimum64 signed side table binding");
        if (combos)
            combos->clear();
        using InputEdges = std::remove_cv_t<decltype(input)>;
        struct SideBinding
        {
            const q64::KernelTreeReader *tree;
            const InputEdges *edges;
        } side_binding{&source, &input};
        haplobubble::TwoSepSideState side_state;
        // One bit per tree node, set when its local pole order matches the original node order. n/8 bytes
        std::optional<Minimum64Bitmap> arc_raw_order;
        if (signed_minimum)
        {
            side_state.table.bytes = side_table->bytes;
            side_state.table.tree_nodes = side_table->nodes;
            side_state.table.state = &side_binding;
            side_state.table.real_side = [](const void *state, std::uint64_t edge,
                                            std::uint32_t local) -> std::uint8_t
            {
                const auto row = static_cast<const SideBinding *>(state)->edges->at(edge);
                return topology_real_side(row.orientation, row.endpoints.source,
                                          row.endpoints.target, local);
            };
            side_state.tree = &side_binding;
            side_state.node_type = [](const void *state, std::uint32_t node) -> std::uint8_t
            { return static_cast<const SideBinding *>(state)->tree->node_type(node); };
            side_state.parent = [](const void *state, std::uint32_t node) -> std::uint32_t
            { return static_cast<const SideBinding *>(state)->tree->raw_parent(node); };
            arc_raw_order.emplace(n);
        }
        const auto raw_ordered = [&](std::uint8_t combos_xy, std::uint32_t x, std::uint32_t y)
        { return sides::raw_order(combos_xy, project(x), project(y)); };
        const auto immutable_incidence = minimum64_immutable_cut_incidences(tree);
        std::optional<Minimum64RunningIntersection> occurrences;
        std::optional<Minimum64Bitmap> introduced;
        if (immutable_incidence.context)
            introduced.emplace(projection.block_nodes);
        else
            occurrences.emplace(projection.block_nodes, n);
        Minimum64Bitmap owned(physical_count);
        std::uint64_t owned_count = 0u;
        const auto parents = tree.node_parents();
        const auto cut_combos = [&](std::uint32_t child) -> std::uint8_t
        {
            // 0 and 1 follow the table's lo, hi order
            const auto lo_hi = sides::arc_combos(side_state, child, parents.at(child), 0u, 1u);
            return arc_raw_order->contains(child)
                       ? lo_hi
                       : haplobubble::signed_endpoints::transpose_combo_set(lo_hi);
        };
        const auto virtual_count = 2ull * (n - 1u);
        const auto incidence_bound =
            physical_count <= std::numeric_limits<std::uint64_t>::max() - virtual_count
                ? physical_count + virtual_count
                : 0u;
        NativeCutSideAtomicity cuts(n, tree.root(), parents.data(), raw_nodes, incidence_bound,
                                    immutable_incidence);
        const bool suppress_p_witnesses = cuts.borrows_immutable_incidences() &&
                                          !std::getenv("BF_DISABLE_MINIMUM_P_WITNESS_SUPPRESSION");
        // Read once per block, not per R node
        const bool neighbor_r_admission =
            !std::getenv("BF_DISABLE_MINIMUM_R_ADMISSION_NEIGHBOR_CSR");
        std::uint64_t suppressed_p_cut_occurrences = 0u;
        std::vector<Minimum64Cycle> cycles;
        std::vector<RetainedPair> retained;
        const auto retain = [&](Pair pair, std::uint8_t pair_combos = 0u)
        {
            if constexpr (sizeof(RetainedPair) == 8u)
            {
                if (pair.second >= raw_nodes || pair.first >= pair.second)
                    throw std::invalid_argument("minimum32 retained RAW pair bounds");
                retained.emplace_back(static_cast<std::uint32_t>(pair.first),
                                      static_cast<std::uint32_t>(pair.second));
            }
            else
                retained.push_back(pair);
            if (signed_minimum)
                combos->push_back(static_cast<std::uint8_t>(
                    pair_combos | haplobubble::signed_endpoints::minimum_combos_present));
        };
        std::array<std::uint64_t, 3> observed_types{};
        std::uint64_t observed_s_endpoints = 0u, observed_s_exclusions = 0u;
        // Diagnostics only. Uses sizes the loop reads anyway
        std::uint64_t rigid_nodes = 0u, rigid_vertices = 0u, rigid_edges = 0u;
        std::uint64_t rigid_vertices_max = 0u, rigid_edges_max = 0u;
        std::uint8_t root_type = 255u;
        std::uint64_t delegated_p2_sides = 0u, neighbor_r_admissions = 0u;
        std::uint32_t root_vertices = 0u, root_edges = 0u;
        const auto binding = std::string("minimum64-native-block-") + std::to_string(global_block);
        const CycleAdmission admission{true, true, true, true, binding};
        for (std::uint32_t node = 0; node < n; ++node)
        {
            const auto sk = tree.skeleton(node);
            const auto type = tree.node_type(node);
            const auto vertices = sk.node_count(), edges = sk.edge_count();
            if (!sk.valid() || type > 2u || !vertices || !edges ||
                (type == 0u && (vertices < 3u || edges != vertices)) ||
                (type == 1u && vertices != 2u))
                throw std::invalid_argument("minimum64 outside normalized S/P/R domain");
            minimum64_require_injective(
                vertices, projection.block_nodes,
                [&](std::uint64_t i) { return sk.original(static_cast<std::uint32_t>(i)); },
                "minimum64 noninjective skeleton mapping");
            if (introduced)
            {
                std::array<std::uint32_t, 2> poles{bad, bad};
                if (node != tree.root())
                {
                    const auto parent_edge = immutable_incidence.parent_edges[node];
                    if (parent_edge >= edges)
                        throw std::invalid_argument("minimum64 parent incidence range");
                    const auto parent = sk.edge(parent_edge);
                    if (minimum64_is_real_edge(parent.real_edge) ||
                        parent.twin_tree_node != parents.at(node) || parent.source >= vertices ||
                        parent.target >= vertices || parent.source == parent.target)
                        throw std::invalid_argument("minimum64 invalid introducing bag poles");
                    poles = {parent.source, parent.target};
                }
                minimum64_note_introductions(*introduced, vertices, poles,
                                             [&](std::uint32_t i) { return sk.original(i); });
            }
            else
            {
                for (std::uint32_t i = 0; i < vertices; ++i)
                    occurrences->occurrence(sk.original(i));
            }
            if (type == 2u)
            {
                if (neighbor_r_admission && minimum64_lazy_r_incidences(sk))
                {
                    verify_native_r_family_admission64_neighbors(sk);
                    ++neighbor_r_admissions;
                }
                else
                    verify_native_r_family_admission64_incidences(sk);
            }
            ++observed_types[type];
            if (type == 0u)
                observed_s_endpoints += vertices;
            for (std::uint32_t i = 0; i < edges; ++i)
            {
                const auto e = sk.edge(i);
                if (e.source >= vertices || e.target >= vertices || e.source == e.target)
                    throw std::invalid_argument("minimum64 invalid physical skeleton incidence");
                if (minimum64_is_real_edge(e.real_edge))
                {
                    if (type == 0u)
                        ++observed_s_exclusions;
                    if (e.real_edge >= physical_count || !owned.insert(e.real_edge))
                        throw std::invalid_argument(
                            "minimum64 missing/duplicate physical edge owner");
                    const auto physical = input.endpoint_at(e.real_edge);
                    const auto a = sk.original(e.source), b = sk.original(e.target);
                    // The node mapping has no repeats (checked above), so this compares with the original edge
                    if (!((physical.source == a && physical.target == b) ||
                          (physical.source == b && physical.target == a)))
                        throw std::invalid_argument("minimum64 physical edge endpoint mismatch");
                    ++owned_count;
                }
                else
                {
                    const auto other = e.twin_tree_node;
                    if (other >= n || other == node || e.twin_edge_index == bad ||
                        (type < 2u && type == tree.node_type(other)) ||
                        (parents.at(node) != other && parents.at(other) != node))
                        throw std::invalid_argument(
                            "minimum64 unnormalized/non-tree virtual incidence");
                    if (occurrences && node < other)
                    {
                        occurrences->twin(sk.original(e.source));
                        occurrences->twin(sk.original(e.target));
                    }
                    if (signed_minimum && parents.at(node) == other)
                    {
                        const auto x = sk.original(e.source), y = sk.original(e.target);
                        if ((x < y) == (project(x) < project(y)))
                            arc_raw_order->insert(node);
                    }
                }
            }
            const bool small_cycle = type == 0u && vertices == 3u;
            std::vector<std::uint32_t> positions;
            if (type == 0u && !small_cycle)
            {
                positions.assign(edges, bad);
                std::vector<std::uint64_t> raw;
                std::vector<std::uint8_t> adjacency;
                std::vector<std::size_t> branches;
                std::vector<std::uint8_t> ports, edge_combos;
                std::vector<std::uint32_t> walk_vertices, walk_edges;
                raw.reserve(vertices);
                adjacency.reserve(vertices);
                branches.reserve(vertices);
                if (signed_minimum)
                {
                    walk_vertices.reserve(vertices);
                    walk_edges.reserve(vertices);
                }
                const auto append = [&](std::uint32_t vertex, std::uint32_t edge)
                {
                    const auto e = sk.edge(edge);
                    if (signed_minimum)
                    {
                        walk_vertices.push_back(vertex);
                        walk_edges.push_back(edge);
                    }
                    positions[edge] = static_cast<std::uint32_t>(raw.size());
                    raw.push_back(project(sk.original(vertex)));
                    const bool virtual_edge = !minimum64_is_real_edge(e.real_edge);
                    adjacency.push_back(virtual_edge ? 1u : 0u);
                    branches.push_back(virtual_edge ? cuts.slot(node, e.twin_tree_node) ^ 1u
                                                    : NativeCutSideAtomicity::real_slot);
                };
                if (sk.has_cyclic_order())
                {
                    for (std::uint32_t i = 0; i < vertices; ++i)
                    {
                        const auto e = sk.edge(i);
                        const auto next = (std::uint64_t(i) + 1u) % vertices;
                        if (!((e.source == i && e.target == next) ||
                              (e.target == i && e.source == next)))
                            throw std::invalid_argument("minimum64 cyclic-order metadata mismatch");
                        append(i, i);
                    }
                }
                else
                {
                    Minimum64Bitmap seen(vertices);
                    std::uint32_t vertex = 0u, previous = bad;
                    for (std::uint32_t i = 0; i < vertices; ++i)
                    {
                        if (!seen.insert(vertex))
                            throw std::invalid_argument("minimum64 disconnected S cycles");
                        const auto incidence = sk.incidences(vertex);
                        if (incidence.size() != 2u)
                            throw std::invalid_argument("minimum64 S incidence degree");
                        if (incidence.at(0u) == incidence.at(1u) ||
                            (previous != bad && incidence.at(0u) != previous &&
                             incidence.at(1u) != previous))
                            throw std::invalid_argument("minimum64 S CSR incoming edge mismatch");
                        const auto edge =
                            incidence.at(0u) == previous ? incidence.at(1u) : incidence.at(0u);
                        if (edge >= edges)
                            throw std::invalid_argument("minimum64 S CSR edge range");
                        const auto e = sk.edge(edge);
                        if (e.source != vertex && e.target != vertex)
                            throw std::invalid_argument(
                                "minimum64 S CSR incidence endpoint mismatch");
                        append(vertex, edge);
                        vertex = e.source == vertex ? e.target : e.source;
                        previous = edge;
                    }
                    if (vertex)
                        throw std::invalid_argument("minimum64 S walk does not close");
                }
                if (signed_minimum)
                {
                    // Position i holds vertex i and the edge from i to i + 1
                    const auto parent = parents.at(node);
                    const auto side_at = [&](std::uint32_t edge,
                                             std::uint32_t vertex) -> std::uint8_t
                    {
                        const auto e = sk.edge(edge);
                        const auto x = sk.original(vertex);
                        const auto y = sk.original(e.source == vertex ? e.target : e.source);
                        if (minimum64_is_real_edge(e.real_edge))
                            return side_state.table.real_side(side_state.table.state, e.real_edge,
                                                              x);
                        return e.twin_tree_node == parent
                                   ? sides::outside_sides(side_state, node, x, y)
                                   : sides::down_sides(side_state, e.twin_tree_node, x, y);
                    };
                    const auto k = walk_vertices.size();
                    ports.resize(k);
                    edge_combos.assign(k, 0u);
                    for (std::size_t i = 0; i < k; ++i)
                    {
                        const auto previous = walk_edges[(i + k - 1u) % k];
                        ports[i] = haplobubble::signed_endpoints::port(
                            side_at(previous, walk_vertices[i]),
                            side_at(walk_edges[i], walk_vertices[i]));
                        const auto e = sk.edge(walk_edges[i]);
                        if (minimum64_is_real_edge(e.real_edge))
                            continue;
                        const auto x = sk.original(e.source), y = sk.original(e.target);
                        const auto twin = e.twin_tree_node;
                        edge_combos[i] = raw_ordered(
                            twin == parent ? sides::arc_combos(side_state, node, twin, x, y)
                                           : sides::arc_combos(side_state, twin, node, x, y),
                            x, y);
                    }
                }
                // The checks above already rule out repeats here
                cycles.push_back(
                    {SerialCycleKernel(std::move(raw), std::move(adjacency), admission, true),
                     std::move(branches), std::move(ports), std::move(edge_combos)});
            }
            else if (small_cycle)
            {
                std::array<unsigned, 3> degree{};
                for (std::uint32_t i = 0; i < edges; ++i)
                {
                    const auto e = sk.edge(i);
                    ++degree[e.source];
                    ++degree[e.target];
                }
                if (degree != std::array<unsigned, 3>{2u, 2u, 2u})
                    throw std::invalid_argument("minimum64 S3 is not a simple cycle");
            }
            bool real_parallel_branch = false;
            for (std::uint32_t i = 0; i < edges; ++i)
            {
                const auto e = sk.edge(i);
                if (minimum64_is_real_edge(e.real_edge))
                {
                    if (type == 1u && !real_parallel_branch)
                    {
                        retain({std::min(project(sk.original(e.source)),
                                         project(sk.original(e.target))),
                                std::max(project(sk.original(e.source)),
                                         project(sk.original(e.target)))},
                               signed_minimum
                                   ? raw_ordered(sides::p_combos(side_state, node, sk.original(0u),
                                                                 sk.original(1u)),
                                                 sk.original(0u), sk.original(1u))
                                   : 0u);
                        if (suppress_p_witnesses)
                            cuts.claim_node_witness(node);
                        real_parallel_branch = true;
                    }
                    continue;
                }
                const auto a = project(sk.original(e.source)), b = project(sk.original(e.target));
                std::uint8_t atomic = 1u;
                auto delegated = NativeCutSideAtomicity::real_slot;
                if (small_cycle)
                {
                    atomic = minimum64_is_real_edge(sk.edge((i + 1u) % 3u).real_edge) ||
                             minimum64_is_real_edge(sk.edge((i + 2u) % 3u).real_edge);
                }
                else if (type == 0u)
                {
                    const auto &kernel = cycles.back().kernel;
                    atomic = kernel.arc_is_minimal((std::size_t(positions[i]) + 1u) % kernel.size(),
                                                   kernel.size() - 1u);
                }
                else if (type == 1u && edges < 3u)
                {
                    if (edges != 2u)
                        throw std::invalid_argument("minimum64 virtual P1 has empty complement");
                    const auto other = sk.edge(1u - i);
                    if (!minimum64_is_real_edge(other.real_edge))
                    {
                        atomic = 2u;
                        delegated = cuts.slot(node, other.twin_tree_node) ^ 1u;
                        ++delegated_p2_sides;
                    }
                }
                cuts.bind(cuts.slot(node, e.twin_tree_node), Pair{std::min(a, b), std::max(a, b)},
                          i, e.twin_edge_index, type, atomic, delegated);
            }
            if (type == 2u)
            {
                ++rigid_nodes;
                rigid_vertices += vertices;
                rigid_edges += edges;
                rigid_vertices_max = std::max<std::uint64_t>(rigid_vertices_max, vertices);
                rigid_edges_max = std::max<std::uint64_t>(rigid_edges_max, edges);
            }
            if (node == tree.root())
            {
                root_type = type;
                root_vertices = vertices;
                root_edges = edges;
            }
            // Free every R skeleton now, not just giant ones, because this pass was its last user.
            // A later reader can rebuild it if needed
            if (consume_rigid_cache && type == 2u)
                tree.release_cached_rigid(node);
        }
        if (n >= 100000u && std::getenv("BF_PROFILE_QUERY_MEMORY"))
            std::fprintf(
                stderr,
                "[query-memory-counters] stage=minimality block=%llu tree_nodes=%u r_nodes=%llu "
                "r_vertices_sum=%llu r_edges_sum=%llu r_vertices_max=%llu r_edges_max=%llu "
                "root_type=%u root_vertices=%u root_edges=%u consume_rigid_cache=%u "
                "lent_tree_columns=%u cut_table_bytes=%llu p2_delegated_sides=%llu r_neighbor_admissions=%llu\n",
                static_cast<unsigned long long>(global_block), n,
                static_cast<unsigned long long>(rigid_nodes),
                static_cast<unsigned long long>(rigid_vertices),
                static_cast<unsigned long long>(rigid_edges),
                static_cast<unsigned long long>(rigid_vertices_max),
                static_cast<unsigned long long>(rigid_edges_max), unsigned(root_type),
                root_vertices, root_edges, unsigned(consume_rigid_cache),
                unsigned(cuts.borrows_immutable_incidences()),
                static_cast<unsigned long long>(cuts.retained_summary_bytes()),
                static_cast<unsigned long long>(delegated_p2_sides),
                static_cast<unsigned long long>(neighbor_r_admissions));
        if (owned_count != physical_count || observed_types[0] != certificate.s_nodes ||
            observed_types[1] != certificate.p_nodes || observed_types[2] != certificate.r_nodes ||
            observed_s_endpoints != certificate.s_clique_endpoints ||
            observed_s_exclusions != certificate.s_clique_exception_count ||
            observed_s_exclusions != certificate.s_clique_full_exclusion_count)
            throw std::invalid_argument(
                "minimum64 native initial catalogue/physical coverage mismatch");
        if (occurrences)
            occurrences->validate();
        cuts.resolve();
        if (suppress_p_witnesses)
        {
            cuts.visit_atomic_cuts(
                [&](std::uint32_t child, Pair pair)
                {
                    const auto parent = parents.at(child);
                    const auto p = immutable_incidence.node_types[child] == 1u    ? child
                                   : immutable_incidence.node_types[parent] == 1u ? parent
                                                                                  : bad;
                    // All entries of one P node have the same poles, so keep only the first
                    if (p != bad && !cuts.claim_node_witness(p))
                    {
                        ++suppressed_p_cut_occurrences;
                        return;
                    }
                    retain(pair, signed_minimum ? cut_combos(child) : 0u);
                });
        }
        else
            cuts.visit_atomic_cuts([&](std::uint32_t child, Pair pair)
                                   { retain(pair, signed_minimum ? cut_combos(child) : 0u); });
        for (auto &cycle : cycles)
        {
            std::vector<std::uint8_t> flags;
            flags.reserve(cycle.branches.size());
            for (const auto slot : cycle.branches)
                flags.push_back(cuts.atomic(slot));
            cycle.kernel.bind_exact_branch_atomicity(std::move(flags), binding);
            if (!signed_minimum)
            {
                cycle.kernel.visit_candidates(retain);
                continue;
            }
            const auto k = cycle.kernel.size();
            cycle.kernel.visit_candidate_positions(
                [&](std::size_t a, std::size_t b)
                {
                    const auto ra = cycle.kernel.vertex(a), rb = cycle.kernel.vertex(b);
                    std::uint8_t pair_combos;
                    if ((a + 1u) % k == b)
                        pair_combos = cycle.edge_combos[a];
                    else if ((b + 1u) % k == a)
                        pair_combos = cycle.edge_combos[b];
                    else
                        pair_combos = sides::raw_order(haplobubble::signed_endpoints::port_combos(
                                                           cycle.ports[a], cycle.ports[b]),
                                                       ra, rb);
                    retain({std::min(ra, rb), std::max(ra, rb)}, pair_combos);
                });
        }
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
            std::fprintf(
                stderr,
                "[diagnostic-memory] minimum_p_witness_suppression=%u omitted_occurrences=%llu retained_occurrences=%zu\n",
                unsigned(suppress_p_witnesses),
                static_cast<unsigned long long>(suppressed_p_cut_occurrences), retained.size());
#endif
        // The query collector removes duplicates later. No sort here
        return retained;
    }

    inline std::vector<Pair> collect_minimum_pairs64(
        const spqr_partition_index::query64::KernelTreeReader &source,
        const spqr_partition_index::topology_view::QueryMappedTopologyView64 &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        std::uint64_t raw_nodes, std::uint64_t global_block,
        const haplobubble::TwoSepBlockCertificate &certificate, bool consume_rigid_cache = false,
        const MinimumSideTable *side_table = nullptr, std::vector<std::uint8_t> *combos = nullptr)
    {
        return collect_minimum_pairs64_as<Pair>(source, topology, block, raw_nodes, global_block,
                                                certificate, consume_rigid_cache, side_table,
                                                combos);
    }

    inline std::vector<std::pair<std::uint32_t, std::uint32_t>> collect_minimum_pairs32(
        const spqr_partition_index::query64::KernelTreeReader &source,
        const spqr_partition_index::topology_view::QueryMappedTopologyView64 &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        std::uint64_t raw_nodes, std::uint64_t global_block,
        const haplobubble::TwoSepBlockCertificate &certificate, bool consume_rigid_cache = false,
        const MinimumSideTable *side_table = nullptr, std::vector<std::uint8_t> *combos = nullptr)
    {
        return collect_minimum_pairs64_as<std::pair<std::uint32_t, std::uint32_t>>(
            source, topology, block, raw_nodes, global_block, certificate, consume_rigid_cache,
            side_table, combos);
    }
}

// Adds the topology factors of this query to the pairs kept by minimality.
// The data behind each TopViewRef must stay alive while this is used
#include "util/all_output.hpp"
#include <algorithm>
#include <array>
#include <future>
#include <memory>
#include <queue>
#include <tuple>
#include <vector>
namespace bf_private_minimality
{
    namespace native_tv = spqr_partition_index::top_view;
    class SparseNativeMinimumJoin
    {
        struct Factor
        {
            std::size_t shard;
            std::uint64_t ordinal;
            bool small;
        };
        // One lookup per pair gives its masks and, for signed output, all its sign flags ORed together
        struct PairMasks
        {
            std::uint8_t topology = 0, nontrivial = 0;
            std::uint16_t flags = 0;
        };
        // Fields are ordered so there is no padding (16 bytes, not 24). Sorting is still by name, factor, index
        struct Membership
        {
            std::uint64_t factor;
            haplobubble::NameId name;
            std::uint32_t index;
            Membership() = default;
            Membership(haplobubble::NameId n, std::uint64_t f, std::uint32_t i)
                : factor(f), name(n), index(i)
            {
            }
            bool operator<(const Membership &other) const
            {
                return std::tie(name, factor, index) <
                       std::tie(other.name, other.factor, other.index);
            }
        };
        static_assert(sizeof(Membership) == 16, "minimum membership compact layout");
        const std::vector<native_tv::TopViewRef> &views_;
        // If set, also resolve signed snarl cliques for the isobubbles and allobubbles rows
        bool resolve_snarls_ = false;
        std::vector<Factor> factors_;
        std::vector<Membership> memberships_;
        std::vector<std::uint32_t> member_offsets_;
        std::vector<std::uint64_t> selected_names_;
        bool restricted_endpoints_ = false;
        bool stable_inverse_ = false;
        bool endpoint_requested(haplobubble::NameId name) const
        {
            return !restricted_endpoints_ ||
                   (name / 64 < selected_names_.size() &&
                    (selected_names_[name / 64] & (std::uint64_t{1} << (name % 64))));
        }
        struct SmallPair
        {
            haplobubble::NameId first, second;
            std::uint8_t topology, nontrivial;
            bool operator<(const SmallPair &other) const
            {
                return std::tie(first, second) < std::tie(other.first, other.second);
            }
        };
        std::vector<SmallPair> small_pairs_;
        static auto key(const native_tv::TopViewRef &view,
                        const native_tv::OrientedRelationRecord &r)
        {
            return haplobubble::PartitionAllOrientedKey{
                view.endpoint_rank(r.first_atom), view.endpoint_rank(r.second_atom),
                r.first_reverse != 0, r.second_reverse != 0};
        }
        static void combine(std::uint8_t &topology, std::uint8_t &nontrivial, std::uint8_t t,
                            std::uint8_t n)
        {
            if (!native_tv::valid_topology_masks(t, n) && t)
                throw std::invalid_argument("sparse join invalid masks");
            if (!t && n)
                throw std::invalid_argument("sparse join excluded pair has nontrivial bits");
            topology |= t;
            nontrivial |= n;
        }
        auto members(haplobubble::NameId name) const
        {
            if (!member_offsets_.empty())
                return std::make_pair(memberships_.begin() + member_offsets_.at(name),
                                      memberships_.begin() +
                                          member_offsets_.at(std::size_t(name) + 1));
            return std::make_pair(
                std::lower_bound(memberships_.begin(), memberships_.end(), Membership{name, 0, 0}),
                std::upper_bound(memberships_.begin(), memberships_.end(),
                                 Membership{name, std::numeric_limits<std::size_t>::max(),
                                            std::numeric_limits<std::uint32_t>::max()}));
        }
        // Merges the sorted pairs of all index parts, so each pair is read once. One merge per worker
        struct PairCursor
        {
            using Pair = std::pair<haplobubble::NameId, haplobubble::NameId>;
            struct Entry
            {
                Pair key;
                std::size_t shard;
                std::uint64_t pos;
            };
            struct Later
            {
                bool operator()(const Entry &a, const Entry &b) const
                {
                    return std::tie(a.key, a.shard) > std::tie(b.key, b.shard);
                }
            };
            const std::vector<native_tv::TopViewRef> &views;
            std::priority_queue<Entry, std::vector<Entry>, Later> heap;
            PairCursor(const std::vector<native_tv::TopViewRef> &source, Pair first) : views(source)
            {
                for (std::size_t shard = 0; shard < views.size(); ++shard)
                {
                    const auto &v = views[shard];
                    const auto pairs = v.pair_factors();
                    std::uint64_t lo = 0, hi = pairs.size;
                    while (lo < hi)
                    {
                        const auto mid = lo + (hi - lo) / 2;
                        const auto &p = pairs.at(mid);
                        if (Pair{v.endpoint_rank(p.first_atom), v.endpoint_rank(p.second_atom)} <
                            first)
                            lo = mid + 1;
                        else
                            hi = mid;
                    }
                    if (lo < pairs.size)
                    {
                        const auto &p = pairs.at(lo);
                        heap.push({{v.endpoint_rank(p.first_atom), v.endpoint_rank(p.second_atom)},
                                   shard,
                                   lo});
                    }
                }
            }
            PairMasks take(Pair wanted)
            {
                PairMasks masks;
                while (!heap.empty() && heap.top().key <= wanted)
                {
                    const auto e = heap.top();
                    heap.pop();
                    const auto &v = views[e.shard];
                    const auto pairs = v.pair_factors();
                    const auto &p = pairs.at(e.pos);
                    if (e.key == wanted)
                    {
                        combine(masks.topology, masks.nontrivial, p.topology_mask,
                                p.nontrivial_mask);
                        if (v.signed_endpoints())
                            masks.flags = static_cast<std::uint16_t>(masks.flags | p.flags);
                    }
                    auto next = e.pos + 1;
                    // If a key repeats inside one part of the index, use only its first record
                    while (next < pairs.size)
                    {
                        const auto &q = pairs.at(next);
                        const Pair k{v.endpoint_rank(q.first_atom), v.endpoint_rank(q.second_atom)};
                        if (k != e.key)
                        {
                            heap.push({k, e.shard, next});
                            break;
                        }
                        ++next;
                    }
                }
                return masks;
            }
        };

      public:
        // Sign combos of one pair (a, b) as bit sets. One for separation pairs,
        // and the snarl ones once they are known
        struct Sides
        {
            std::uint8_t two_sep_combos = 0;
            std::uint8_t snarl_present = 0;
            std::uint8_t snarl_nontrivial = 0;
        };
        // Walks the pairs kept by minimality for `all`. Directed events are handled elsewhere.
        // A kept separation pair is not always nontrivial for every bubble type
        class PhysicalCursor
        {
          public:
            PhysicalCursor(
                const SparseNativeMinimumJoin &owner,
                const std::vector<std::pair<haplobubble::NameId, haplobubble::NameId>> &selected,
                std::size_t begin = 0, std::size_t end = std::numeric_limits<std::size_t>::max())
                : owner_(owner), selected_(selected), position_(begin),
                  end_(end == std::numeric_limits<std::size_t>::max() ? selected.size() : end)
            {
                if (begin > end_ || end_ > selected.size())
                    throw std::out_of_range("physical minimum cursor interval");
                if (!empty())
                {
                    pairs_ = std::make_unique<PairCursor>(owner_.views_, selected_[begin]);
                    seek();
                }
            }
            bool empty() const noexcept { return position_ == end_; }
            const haplobubble::PartitionAllRow &value() const
            {
                if (empty())
                    throw std::out_of_range("physical minimum cursor at end");
                return current_;
            }
            const Sides &sides() const
            {
                if (empty())
                    throw std::out_of_range("physical minimum cursor at end");
                return sides_;
            }
            void advance()
            {
                if (empty())
                    throw std::out_of_range("physical minimum cursor at end");
                ++position_;
                if (!empty())
                    seek();
            }

          private:
            void seek()
            {
                const auto pair = selected_[position_];
                const auto masks = pairs_->take(pair);
                sides_ = {};
                current_ = owner_.resolve_base(
                    pair.first, pair.second, [](haplobubble::NameId, haplobubble::NameId)
                    { return haplobubble::StrengthClass::Unknown; }, nullptr, &masks, &sides_);
                if (!owner_.resolve_snarls_)
                {
                    current_.topology_mask &= native_tv::predicate_two_sep;
                    current_.nontrivial_topology_mask &= native_tv::predicate_two_sep;
                }
            }
            const SparseNativeMinimumJoin &owner_;
            const std::vector<std::pair<haplobubble::NameId, haplobubble::NameId>> &selected_;
            std::unique_ptr<PairCursor> pairs_;
            std::size_t position_ = 0;
            std::size_t end_ = 0;
            haplobubble::PartitionAllRow current_{};
            Sides sides_{};
        };
        SparseNativeMinimumJoin(std::vector<native_tv::TopViewRef> &&) = delete;
        explicit SparseNativeMinimumJoin(
            const std::vector<native_tv::TopViewRef> &views, bool permit_dense_inverse = true,
            bool permit_single_pair_s3 = true,
            const std::vector<std::pair<haplobubble::NameId, haplobubble::NameId>> *selected =
                nullptr,
            bool permit_stable_inverse = true,
            std::size_t stable_scratch_limit = std::size_t{512} << 20, bool resolve_snarls = false)
            : views_(views), resolve_snarls_(resolve_snarls)
        {
            if (views.empty())
                throw std::invalid_argument("minimum join has no native views");
            if (!views[0].valid())
                throw std::invalid_argument("minimum join native namespace mismatch");
            const auto names = views[0].header().canonical_name_count;
            if (selected)
            {
                for (std::size_t i = 0; i < selected->size(); ++i)
                {
                    const auto pair = (*selected)[i];
                    if (pair.first >= pair.second || pair.second >= names ||
                        (i && (*selected)[i - 1] >= pair))
                        throw std::invalid_argument(
                            "restricted minimum inverse requires sorted unique canonical selection");
                }
                // Use at most 4 bytes per name entry, so a huge sparse name range does not get a full size table
                std::uint64_t atoms = 0;
                for (const auto &v : views)
                {
                    if (!v.valid())
                        throw std::invalid_argument("minimum join native namespace mismatch");
                    if (v.atoms().size > std::numeric_limits<std::uint64_t>::max() - atoms)
                        throw std::invalid_argument("minimum native atom count overflow");
                    atoms += v.atoms().size;
                }
                const auto words = names / 64 + (names % 64 != 0);
                if (words <= atoms / 2)
                {
                    selected_names_.assign(static_cast<std::size_t>(words), 0);
                    restricted_endpoints_ = true;
                    for (const auto &pair : *selected)
                        for (const auto rank : {pair.first, pair.second})
                            selected_names_[rank / 64] |= std::uint64_t{1} << (rank % 64);
                }
            }
            std::size_t specialized_occurrences = 0;
            for (std::size_t s = 0; s < views.size(); ++s)
            {
                const auto &v = views[s];
                if (!v.valid() ||
                    v.header().canonical_name_count != views[0].header().canonical_name_count ||
                    v.header().global_node_count != views[0].header().global_node_count ||
                    v.header().node_namespace_fingerprint !=
                        views[0].header().node_namespace_fingerprint)
                    throw std::invalid_argument("minimum join native namespace mismatch");
                for (std::uint64_t c = 0; c < v.cliques().size; ++c)
                {
                    const auto &factor = v.cliques().at(c);
                    const auto id = factors_.size();
                    // Snarl cliques with signed endpoints. The `all` mode reads them directly,
                    // isobubbles and allobubbles are resolved here
                    const bool signed_snarls =
                        v.signed_endpoints() &&
                        (factor.flags & native_tv::clique_signed_endpoints_flag);
                    if (signed_snarls && !resolve_snarls_)
                        continue;
                    if (!signed_snarls && permit_single_pair_s3 && factor.endpoints_count == 3 &&
                        factor.exceptions_count <= 3)
                    {
                        std::array<haplobubble::NameId, 3> ranks{};
                        for (unsigned j = 0; j < 3; ++j)
                            ranks[j] = v.endpoint_rank(
                                v.clique_endpoints().at(factor.endpoints_begin + j));
                        if (!(ranks[0] < ranks[1] && ranks[1] < ranks[2]))
                            throw std::invalid_argument("minimum triangle rank order");
                        if (ranks[2] >= names)
                            throw std::invalid_argument("minimum membership rank domain");
                        std::array<std::uint8_t, 3> masks{};
                        masks.fill(
                            std::uint8_t(factor.topology_mask | (factor.nontrivial_mask << 4)));
                        for (std::uint64_t e = 0; e < factor.exceptions_count; ++e)
                        {
                            const auto &exception =
                                v.clique_exceptions().at(factor.exceptions_begin + e);
                            if (exception.first_index >= exception.second_index ||
                                exception.second_index >= 3)
                                throw std::invalid_argument("minimum triangle exception indices");
                            const auto q = exception.first_index == 0
                                               ? (exception.second_index == 1 ? 0u : 1u)
                                               : 2u;
                            const auto t =
                                exception.topology_override == native_tv::topology_mask_inherit
                                    ? factor.topology_mask
                                    : exception.topology_override;
                            masks[q] = std::uint8_t(t | (exception.nontrivial_mask << 4));
                        }
                        unsigned nonzero = 0, which = 0;
                        for (unsigned q = 0; q < 3; ++q)
                            if (masks[q])
                            {
                                ++nonzero;
                                which = q;
                            }
                        if (nonzero == 1 && (masks[which] & native_tv::predicate_two_sep))
                        {
                            const auto a = which == 2 ? 1u : 0u, b = which == 0 ? 1u : 2u;
                            std::uint8_t t = 0, n = 0;
                            combine(t, n, masks[which] & 15u, masks[which] >> 4u);
                            ++specialized_occurrences;
                            if (endpoint_requested(ranks[a]) && endpoint_requested(ranks[b]))
                                small_pairs_.push_back({ranks[a], ranks[b], t, n});
                            continue;
                        }
                    }
                    const auto membership_begin = memberships_.size();
                    haplobubble::NameId previous = 0;
                    for (std::uint32_t j = 0; j < factor.endpoints_count; ++j)
                    {
                        const auto rank =
                            v.endpoint_rank(v.clique_endpoints().at(factor.endpoints_begin + j));
                        if (rank >= names)
                            throw std::invalid_argument("minimum membership rank domain");
                        if (j && (signed_snarls ? rank < previous : rank <= previous))
                            throw std::invalid_argument("minimum join unsorted canonical clique");
                        if (endpoint_requested(rank))
                            memberships_.emplace_back(rank, id, j);
                        previous = rank;
                    }
                    if (!restricted_endpoints_ || memberships_.size() - membership_begin >= 2)
                        factors_.push_back({s, c, false});
                    else
                        memberships_.erase(memberships_.begin() + membership_begin,
                                           memberships_.end());
                }
                for (std::uint64_t c = 0; c < v.query_small_s3().size; ++c)
                {
                    const auto &small = v.query_small_s3().at(c);
                    const auto id = factors_.size();
                    if (!(small.ranks[0] < small.ranks[1] && small.ranks[1] < small.ranks[2]))
                        throw std::invalid_argument("minimum join S3 ranks");
                    if (small.ranks[2] >= names)
                        throw std::invalid_argument("minimum membership rank domain");
                    unsigned nonzero = 0, which = 0;
                    for (unsigned q = 1; q <= 3; ++q)
                        if (small.mask(q))
                        {
                            ++nonzero;
                            which = q;
                        }
                    // These small factors give only one pair, so store it with all its masks
                    if (permit_single_pair_s3 && nonzero == 1 &&
                        (small.mask(which) & native_tv::predicate_two_sep))
                    {
                        const auto a = which == 3 ? 1u : 0u, b = which == 1 ? 1u : 2u;
                        const auto packed = small.mask(which);
                        std::uint8_t t = 0, n = 0;
                        combine(t, n, packed & 15u, packed >> 4u);
                        ++specialized_occurrences;
                        if (endpoint_requested(small.ranks[a]) &&
                            endpoint_requested(small.ranks[b]))
                            small_pairs_.push_back({small.ranks[a], small.ranks[b], t, n});
                        continue;
                    }
                    const auto membership_begin = memberships_.size();
                    for (unsigned j = 0; j < 3; ++j)
                        if (endpoint_requested(small.ranks[j]))
                            memberships_.emplace_back(small.ranks[j], id, j);
                    if (!restricted_endpoints_ || memberships_.size() - membership_begin >= 2)
                        factors_.push_back({s, c, true});
                    else
                        memberships_.erase(memberships_.begin() + membership_begin,
                                           memberships_.end());
                }
            }
            sort_u32_pairs(small_pairs_);
            std::size_t kept = 0;
            for (std::size_t i = 0; i < small_pairs_.size(); ++i)
            {
                if (kept && small_pairs_[kept - 1].first == small_pairs_[i].first &&
                    small_pairs_[kept - 1].second == small_pairs_[i].second)
                    combine(small_pairs_[kept - 1].topology, small_pairs_[kept - 1].nontrivial,
                            small_pairs_[i].topology, small_pairs_[i].nontrivial);
                else
                {
                    if (kept != i)
                        small_pairs_[kept] = small_pairs_[i];
                    ++kept;
                }
            }
            small_pairs_.resize(kept);
            // Each triangle S node with one pair saves three 16 byte entries, but count only 24 bytes to stay safe
            const auto extra_names = names > memberships_.size() ? names - memberships_.size() : 0;
            const bool within_scratch_budget =
                !extra_names || extra_names / 3 + (extra_names % 3 != 0) <= specialized_occurrences;
            if (permit_dense_inverse && names &&
                memberships_.size() < std::numeric_limits<std::uint32_t>::max() &&
                names < std::numeric_limits<std::uint32_t>::max() && within_scratch_budget)
            {
                member_offsets_.assign(std::size_t(names) + 1, 0);
                for (const auto &membership : memberships_)
                {
                    if (membership.name >= names)
                        throw std::invalid_argument("minimum membership rank domain");
                    ++member_offsets_[std::size_t(membership.name) + 1];
                }
                for (std::size_t i = 1; i < member_offsets_.size(); ++i)
                    member_offsets_[i] += member_offsets_[i - 1];
                auto cursor = member_offsets_;
                // Records come in id order, so a stable scatter by name gives the same order as a sort.
                // Big inputs or a failed allocation fall back to the in place loop below
                std::unique_ptr<Membership[]> ordered;
                if (permit_stable_inverse && !memberships_.empty() &&
                    memberships_.size() <= stable_scratch_limit / sizeof(Membership))
                {
                    try
                    {
                        ordered.reset(new Membership[memberships_.size()]);
                    }
                    catch (const std::bad_alloc &)
                    { /* exact in-place fallback */
                    }
                }
                if (ordered)
                {
                    for (const auto &membership : memberships_)
                    {
                        const auto name = membership.name;
                        if (cursor[name] >= member_offsets_[std::size_t(name) + 1])
                            throw std::logic_error("minimum membership bucket overflow");
                        ordered[cursor[name]++] = membership;
                    }
                    for (std::size_t name = 0; name < std::size_t(names); ++name)
                        if (cursor[name] != member_offsets_[name + 1])
                            throw std::logic_error("minimum membership bucket incomplete");
                    std::copy(ordered.get(), ordered.get() + memberships_.size(),
                              memberships_.begin());
                    stable_inverse_ = true;
                }
                else
                {
                    // in place counting sort, so no second big array
                    for (std::size_t name = 0; name < std::size_t(names); ++name)
                    {
                        while (cursor[name] < member_offsets_[name + 1])
                        {
                            const auto index = cursor[name], destination = memberships_[index].name;
                            if (destination == name)
                            {
                                ++cursor[name];
                                continue;
                            }
                            if (cursor[destination] >=
                                member_offsets_[std::size_t(destination) + 1])
                                throw std::logic_error("minimum membership bucket overflow");
                            std::swap(memberships_[index], memberships_[cursor[destination]++]);
                        }
                        std::sort(memberships_.begin() + member_offsets_[name],
                                  memberships_.begin() + member_offsets_[name + 1]);
                    }
                }
            }
            else
                std::sort(memberships_.begin(), memberships_.end());
        }
        std::size_t membership_count() const { return memberships_.size(); }
        bool has_selected_endpoint_inverse() const { return restricted_endpoints_; }
        bool has_dense_inverse() const { return !member_offsets_.empty(); }
        bool has_stable_inverse() const { return stable_inverse_; }
        std::size_t single_pair_s3_count() const { return small_pairs_.size(); }
        bool has_oriented_relations() const
        {
            for (const auto &view : views_)
                if (view.oriented_relations().size)
                    return true;
            return false;
        }
        // Without oriented events, rows stay in pair order, so each range is written at once.
        // Freeze the haplotype classifier before calling this from several threads
        template <class NativeH, class Consumer>
        void visit_unoriented_rows(
            const std::vector<std::pair<haplobubble::NameId, haplobubble::NameId>> &selected,
            std::size_t begin, std::size_t end, NativeH &&classify, Consumer &&consume) const
        {
            if (has_oriented_relations())
                throw std::invalid_argument("minimum streaming requires no oriented events");
            if (begin > end || end > selected.size())
                throw std::out_of_range("minimum streaming selection interval");
            if (begin == end)
                return;
            const auto names = views_.front().header().canonical_name_count;
            // Also compare with the key before this batch, so splitting into batches can't hide bad order
            for (auto i = begin; i < end; ++i)
            {
                const auto pair = selected[i];
                if (pair.first >= pair.second || pair.second >= names ||
                    (i && selected[i - 1] >= pair))
                    throw std::invalid_argument(
                        "minimum streaming selection must be sorted unique");
            }
            PairCursor cursor(views_, selected[begin]);
            for (auto i = begin; i < end; ++i)
            {
                const auto masks = cursor.take(selected[i]);
                consume(
                    resolve_base(selected[i].first, selected[i].second, classify, nullptr, &masks));
            }
        }
        // A pair may have its directed keys swapped, so sort the selected rows by their real keys
        template <class NativeH>
        std::vector<haplobubble::PartitionAllRow> resolve_ordered(
            const std::vector<std::pair<haplobubble::NameId, haplobubble::NameId>> &selected,
            NativeH &&classify, std::uint32_t workers = 1) const
        {
            // freeze the haplotype classifier before asking for workers. Each chunk writes only its own rows
            std::vector<haplobubble::PartitionAllRow> rows(selected.size());
            for (std::size_t i = 0; i < selected.size(); ++i)
            {
                if (i && selected[i - 1] >= selected[i])
                    throw std::invalid_argument("minimum rank catalogue must be sorted unique");
            }
            const auto chunks =
                std::max<std::size_t>(1, std::min<std::size_t>(std::max<std::uint32_t>(1, workers),
                                                               selected.size() / 16384));
            const auto fill = [&](std::size_t chunk)
            {
                const auto begin = selected.size() * chunk / chunks,
                           end = selected.size() * (chunk + 1) / chunks;
                if (begin == end)
                    return;
                PairCursor cursor(views_, selected[begin]);
                for (auto i = begin; i < end; ++i)
                {
                    const auto masks = cursor.take(selected[i]);
                    rows[i] = resolve_base(selected[i].first, selected[i].second, classify, nullptr,
                                           &masks);
                }
            };
            std::vector<std::future<void>> tasks;
            tasks.reserve(chunks - 1);
            for (std::size_t chunk = 1; chunk < chunks; ++chunk)
                tasks.push_back(std::async(std::launch::async, fill, chunk));
            fill(0);
            for (auto &task : tasks)
                task.get();
            // walk pairs and events in order, so each directed event is read once with no binary search
            for (const auto &view : views_)
            {
                const auto relations = view.oriented_relations();
                for (std::uint64_t i = 0; i < relations.size; ++i)
                {
                    const auto &relation = relations.at(i);
                    if (!relation.topology_mask)
                        continue;
                    const auto requested = key(view, relation);
                    const std::pair<haplobubble::NameId, haplobubble::NameId> physical{
                        std::min(requested.first, requested.second),
                        std::max(requested.first, requested.second)};
                    const auto found = std::lower_bound(selected.begin(), selected.end(), physical);
                    if (found == selected.end() || *found != physical)
                        continue;
                    const auto index = static_cast<std::size_t>(found - selected.begin());
                    if (requested == haplobubble::partition_all_oriented_key(rows[index]))
                    {
                        combine(rows[index].topology_mask, rows[index].nontrivial_topology_mask,
                                relation.topology_mask, relation.nontrivial_mask);
                    }
                    else
                    {
                        rows.push_back({requested.first, requested.second, rows[index].strength,
                                        relation.topology_mask, relation.nontrivial_mask,
                                        haplobubble::invalid_partition_profile_id,
                                        haplobubble::invalid_partition_profile_id,
                                        requested.first_reverse, requested.second_reverse});
                    }
                }
            }
            const auto less = [](const auto &a, const auto &b) {
                return haplobubble::partition_all_oriented_key(a) <
                       haplobubble::partition_all_oriented_key(b);
            };
            // the base rows are already sorted, so sort only the new tail and merge
            std::sort(rows.begin() + selected.size(), rows.end(), less);
            std::inplace_merge(rows.begin(), rows.begin() + selected.size(), rows.end(), less);
            std::size_t kept = 0;
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                if (kept && haplobubble::partition_all_oriented_key(rows[kept - 1]) ==
                                haplobubble::partition_all_oriented_key(rows[i]))
                {
                    if (rows[kept - 1].strength != rows[i].strength)
                        throw std::logic_error("sparse minimum inconsistent H authority");
                    combine(rows[kept - 1].topology_mask, rows[kept - 1].nontrivial_topology_mask,
                            rows[i].topology_mask, rows[i].nontrivial_topology_mask);
                }
                else
                {
                    if (kept != i)
                        rows[kept] = rows[i];
                    ++kept;
                }
            }
            rows.resize(kept);
            return rows;
        }

      private:
        template <class NativeH>
        haplobubble::PartitionAllRow
        resolve_base(haplobubble::NameId a, haplobubble::NameId b, NativeH &&classify,
                     std::uint64_t *positions = nullptr, const PairMasks *pair_masks = nullptr,
                     Sides *sides = nullptr) const
        {
            if (a >= b || b >= views_[0].header().canonical_name_count)
                throw std::invalid_argument("minimum join physical canonical pair");
            if (!endpoint_requested(a) || !endpoint_requested(b))
                throw std::invalid_argument("minimum inverse endpoint outside requested selection");
            std::uint8_t topology = 0, nontrivial = 0;
            auto small = small_pairs_.begin();
            if (positions)
            {
                auto &pos = positions[views_.size()];
                while (pos < small_pairs_.size() &&
                       std::pair{small_pairs_[pos].first, small_pairs_[pos].second} <
                           std::pair{a, b})
                    ++pos;
                small = small_pairs_.begin() + pos;
            }
            else
                small = std::lower_bound(small_pairs_.begin(), small_pairs_.end(),
                                         SmallPair{a, b, 0, 0});
            if (small != small_pairs_.end() && small->first == a && small->second == b)
                combine(topology, nontrivial, small->topology, small->nontrivial);
            const auto pair_sides = [&](std::uint16_t flags)
            {
                if (!sides)
                    return;
                sides->two_sep_combos |= static_cast<std::uint8_t>((flags >> 8u) & 15u);
                sides->snarl_present |= static_cast<std::uint8_t>(flags & 15u);
                sides->snarl_nontrivial |= static_cast<std::uint8_t>((flags >> 4u) & 15u);
            };
            if (pair_masks)
            {
                combine(topology, nontrivial, pair_masks->topology, pair_masks->nontrivial);
                pair_sides(pair_masks->flags);
            }
            else
                for (std::size_t shard = 0; shard < views_.size(); ++shard)
                {
                    const auto &v = views_[shard];
                    const auto pairs = v.pair_factors();
                    std::uint64_t lo = 0, hi = pairs.size;
                    if (positions)
                    {
                        lo = positions[shard];
                        while (lo < hi)
                        {
                            const auto &p = pairs.at(lo);
                            if (std::pair{v.endpoint_rank(p.first_atom),
                                          v.endpoint_rank(p.second_atom)} >= std::pair{a, b})
                                break;
                            ++lo;
                        }
                        positions[shard] = lo;
                    }
                    else
                    {
                        while (lo < hi)
                        {
                            const auto mid = lo + (hi - lo) / 2;
                            const auto &p = pairs.at(mid);
                            if (std::pair{v.endpoint_rank(p.first_atom),
                                          v.endpoint_rank(p.second_atom)} < std::pair{a, b})
                                lo = mid + 1;
                            else
                                hi = mid;
                        }
                    }
                    if (lo < pairs.size)
                    {
                        const auto &p = pairs.at(lo);
                        if (v.endpoint_rank(p.first_atom) == a &&
                            v.endpoint_rank(p.second_atom) == b)
                        {
                            combine(topology, nontrivial, p.topology_mask, p.nontrivial_mask);
                            if (v.signed_endpoints())
                                pair_sides(p.flags);
                        }
                    }
                }
            const auto left = members(a), right = members(b);
            const bool use_left = left.second - left.first <= right.second - right.first;
            const auto sparse = use_left ? left : right, other = use_left ? right : left;
            for (auto m = sparse.first; m != sparse.second; ++m)
            {
                const auto id = m->factor;
                // A clique can hold both sides of the same node, so every match of the other name gives a pair
                for (auto found = std::lower_bound(other.first, other.second,
                                                   Membership{use_left ? b : a, id, 0});
                     found != other.second && found->factor == id; ++found)
                {
                    const auto i = use_left ? m->index : found->index;
                    const auto j = use_left ? found->index : m->index;
                    const auto &f = factors_[id];
                    const auto &v = views_[f.shard];
                    if (f.small)
                    {
                        const auto &small = v.query_small_s3().at(f.ordinal);
                        const auto q = i == 0 ? (j == 1 ? 1u : 2u) : 3u;
                        const auto packed = small.mask(q);
                        combine(topology, nontrivial, packed & 15u, packed >> 4u);
                    }
                    else
                    {
                        const auto &clique = v.cliques().at(f.ordinal);
                        auto t = clique.topology_mask, n = clique.nontrivial_mask;
                        std::uint64_t lo = 0, hi = clique.exceptions_count;
                        while (lo < hi)
                        {
                            const auto mid = lo + (hi - lo) / 2;
                            const auto &e = v.clique_exceptions().at(clique.exceptions_begin + mid);
                            if (std::pair{e.first_index, e.second_index} < std::pair{i, j})
                                lo = mid + 1;
                            else
                                hi = mid;
                        }
                        if (lo < clique.exceptions_count)
                        {
                            const auto &e = v.clique_exceptions().at(clique.exceptions_begin + lo);
                            if (e.first_index == i && e.second_index == j)
                            {
                                t = e.topology_override == native_tv::topology_mask_inherit
                                        ? t
                                        : e.topology_override;
                                n = e.nontrivial_mask;
                            }
                        }
                        // a full exclusion drops only this occurrence, another factor may still keep the pair
                        combine(topology, nontrivial, t, n);
                        // With signed output, the clique's endpoint signs give the sides of the pair
                        if (sides && t && v.signed_endpoints())
                        {
                            const auto signs = v.clique_endpoint_signs();
                            if (clique.flags & native_tv::clique_two_sep_ports_flag)
                            {
                                bool side_only = false;
                                if (lo < clique.exceptions_count)
                                {
                                    const auto &e =
                                        v.clique_exceptions().at(clique.exceptions_begin + lo);
                                    side_only = e.first_index == i && e.second_index == j &&
                                                e.flags == native_tv::exception_side_only_flag;
                                }
                                if (!side_only)
                                    sides->two_sep_combos |=
                                        haplobubble::signed_endpoints::port_combos(
                                            signs.at(clique.endpoints_begin + i),
                                            signs.at(clique.endpoints_begin + j));
                            }
                            else if (clique.flags & native_tv::clique_signed_endpoints_flag)
                            {
                                const auto bit = haplobubble::signed_endpoints::combo_bit(
                                    signs.at(clique.endpoints_begin + i) != 0u,
                                    signs.at(clique.endpoints_begin + j) != 0u);
                                if (t & native_tv::predicate_snarl)
                                    sides->snarl_present |= bit;
                                if (n & native_tv::predicate_snarl)
                                    sides->snarl_nontrivial |= bit;
                            }
                        }
                    }
                }
            }
            if (!(topology & native_tv::predicate_two_sep))
                throw std::invalid_argument(
                    "minimum candidate absent from native initial catalogue output");
            constexpr auto oriented = static_cast<std::uint8_t>(native_tv::predicate_superbubble |
                                                                native_tv::predicate_ultrabubble);
            topology &= static_cast<std::uint8_t>(~oriented);
            nontrivial &= static_cast<std::uint8_t>(~oriented);
            const auto strength = classify(a, b);
            return {a, b, strength, topology, nontrivial};
        }

      public:
        template <class NativeH>
        std::vector<haplobubble::PartitionAllRow>
        resolve(haplobubble::NameId a, haplobubble::NameId b, NativeH &&classify) const
        {
            const auto base = resolve_base(a, b, classify);
            const auto strength = base.strength;
            std::vector<haplobubble::PartitionAllRow> result{base};
            for (unsigned swapped = 0; swapped < 2; ++swapped)
                for (unsigned signs = 0; signs < 4; ++signs)
                {
                    const haplobubble::PartitionAllOrientedKey requested{
                        swapped ? b : a, swapped ? a : b, bool(signs & 1), bool(signs & 2)};
                    std::uint8_t t = 0, n = 0;
                    for (const auto &v : views_)
                    {
                        const auto relations = v.oriented_relations();
                        std::uint64_t lo = 0, hi = relations.size;
                        while (lo < hi)
                        {
                            const auto mid = lo + (hi - lo) / 2;
                            if (key(v, relations.at(mid)) < requested)
                                lo = mid + 1;
                            else
                                hi = mid;
                        }
                        if (lo < relations.size)
                        {
                            const auto &r = relations.at(lo);
                            if (key(v, r) == requested)
                                combine(t, n, r.topology_mask, r.nontrivial_mask);
                        }
                    }
                    if (!t)
                        continue; // never add missing reverse complement events
                    if (requested == haplobubble::partition_all_oriented_key(base))
                    {
                        result[0].topology_mask |= t;
                        result[0].nontrivial_topology_mask |= n;
                    }
                    else
                        result.push_back({requested.first, requested.second, strength, t, n,
                                          haplobubble::invalid_partition_profile_id,
                                          haplobubble::invalid_partition_profile_id,
                                          requested.first_reverse, requested.second_reverse});
                }
            std::sort(result.begin(), result.end(),
                      [](const auto &x, const auto &y)
                      {
                          return haplobubble::partition_all_oriented_key(x) <
                                 haplobubble::partition_all_oriented_key(y);
                      });
            return result;
        }
    };
}
