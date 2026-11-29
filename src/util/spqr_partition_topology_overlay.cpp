// Merges the bubble cliques and pairs found in each part of a split index, and sorts
// the pairs each clique leaves out.
#include "util/spqr_partition_topology_overlay.hpp"

#include "util/haplobubble.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace haplobubble
{
    namespace
    {

        constexpr std::uint8_t allowed_topology_mask = static_cast<std::uint8_t>(
            TopologySnarl | TopologyTwoSep | TopologySuperbubble | TopologyUltrabubble);

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid partition topology overlay: ") + detail);
        }

        void add(std::uint64_t &total, std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                throw std::overflow_error(detail);
            }
            total += value;
        }

        std::uint64_t checked_size(std::size_t value, const char *detail)
        {
            if constexpr (std::numeric_limits<std::size_t>::max() >
                          std::numeric_limits<std::uint64_t>::max())
            {
                if (value > std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::length_error(detail);
                }
            }
            return static_cast<std::uint64_t>(value);
        }

        std::uint64_t saturated_bytes(std::size_t count, std::size_t width) noexcept
        {
            constexpr std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
            if (width != 0u && count > static_cast<std::size_t>(maximum / width))
            {
                return maximum;
            }
            return static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(width);
        }

        void saturated_add(std::uint64_t &total, std::uint64_t value) noexcept
        {
            const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
            if (value > maximum - total)
            {
                total = maximum;
            }
            else
            {
                total += value;
            }
        }

        bool reserved_zero(const std::array<std::uint8_t, 6> &reserved) noexcept
        {
            for (const std::uint8_t byte : reserved)
            {
                if (byte != 0u)
                    return false;
            }
            return true;
        }

        void validate_masks(std::uint8_t topology_mask, std::uint8_t nontrivial_topology_mask)
        {
            if (topology_mask == 0u || (topology_mask & ~allowed_topology_mask) != 0u ||
                (nontrivial_topology_mask & ~topology_mask) != 0u)
            {
                fail("topology masks");
            }
        }

        void validate_pair(const spqr_topology::RawTopologyPair &pair, std::uint64_t raw_nodes)
        {
            spqr_topology::require_valid(pair);
            validate_masks(pair.topology_mask, pair.nontrivial_topology_mask);
            if (!reserved_zero(pair.reserved) || pair.hi >= raw_nodes)
            {
                fail("raw pair factor");
            }
        }

        void validate_clique(const ReducedRawTopologyClique &clique, std::uint64_t raw_nodes)
        {
            if (clique.endpoints.size() > std::numeric_limits<std::uint64_t>::max() ||
                clique.exceptions.size() > std::numeric_limits<std::uint64_t>::max())
            {
                throw std::length_error("raw topology clique is too large");
            }
            const spqr_topology::RawTopologyCliqueView view{
                clique.endpoints.data(),
                static_cast<std::uint64_t>(clique.endpoints.size()),
                clique.topology_mask,
                clique.nontrivial_topology_mask,
                0u,
                clique.factor_id,
                clique.exceptions.data(),
                static_cast<std::uint64_t>(clique.exceptions.size())};
            spqr_topology::require_valid(view);
            validate_masks(clique.topology_mask, clique.nontrivial_topology_mask);
            if (clique.endpoints.back() >= raw_nodes)
            {
                fail("raw clique endpoint");
            }
            for (const auto &exception : clique.exceptions)
            {
                if (!reserved_zero(exception.reserved))
                {
                    fail("raw clique exception");
                }
            }
        }

        std::uint8_t
        effective_exception_topology(const spqr_topology::RawTopologyCliqueException &exception,
                                     std::uint8_t default_topology_mask) noexcept
        {
            return spqr_topology::effective_topology_mask(exception, default_topology_mask);
        }

        bool is_full_exclusion(const spqr_topology::RawTopologyCliqueException &exception,
                               std::uint8_t default_topology_mask) noexcept
        {
            return effective_exception_topology(exception, default_topology_mask) == 0u;
        }

        template <class Value, class KeyOf>
        void stable_radix_u64(std::vector<Value> &values, std::vector<Value> &scratch,
                              const KeyOf &key_of)
        {
            std::array<std::size_t, 256> counts{};
            std::array<std::size_t, 256> offsets{};
            for (unsigned pass = 0; pass != 8; ++pass)
            {
                counts.fill(0);
                const unsigned shift = pass * 8u;
                for (const Value &value : values)
                {
                    ++counts[static_cast<std::uint8_t>(key_of(value) >> shift)];
                }
                std::size_t next = 0;
                for (std::size_t byte = 0; byte != counts.size(); ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const Value &value : values)
                {
                    const std::uint8_t byte = static_cast<std::uint8_t>(key_of(value) >> shift);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        void radix_sort_pairs(std::vector<spqr_topology::RawTopologyPair> &pairs)
        {
            if (pairs.size() < 2u)
                return;
            std::vector<spqr_topology::RawTopologyPair> scratch(pairs.size());
            stable_radix_u64(pairs, scratch,
                             [](const spqr_topology::RawTopologyPair &pair) { return pair.hi; });
            stable_radix_u64(pairs, scratch,
                             [](const spqr_topology::RawTopologyPair &pair) { return pair.lo; });
        }

        bool pair_less(const spqr_topology::RawTopologyPair &first,
                       const spqr_topology::RawTopologyPair &second) noexcept
        {
            return first.lo < second.lo || (first.lo == second.lo && first.hi < second.hi);
        }

        bool exception_less(const spqr_topology::RawTopologyCliqueException &first,
                            const spqr_topology::RawTopologyCliqueException &second) noexcept
        {
            if (first.first_index != second.first_index)
            {
                return first.first_index < second.first_index;
            }
            if (first.second_index != second.second_index)
            {
                return first.second_index < second.second_index;
            }
            if (first.topology_mask_override != second.topology_mask_override)
            {
                return first.topology_mask_override < second.topology_mask_override;
            }
            return first.nontrivial_topology_mask < second.nontrivial_topology_mask;
        }

        bool exception_equal(const spqr_topology::RawTopologyCliqueException &first,
                             const spqr_topology::RawTopologyCliqueException &second) noexcept
        {
            return first.first_index == second.first_index &&
                   first.second_index == second.second_index &&
                   first.topology_mask_override == second.topology_mask_override &&
                   first.nontrivial_topology_mask == second.nontrivial_topology_mask;
        }

        bool exception_vectors_equal(
            const std::vector<spqr_topology::RawTopologyCliqueException> &first,
            const std::vector<spqr_topology::RawTopologyCliqueException> &second)
        {
            return first.size() == second.size() &&
                   std::equal(first.begin(), first.end(), second.begin(), exception_equal);
        }

        bool clique_less(const ReducedRawTopologyClique &first,
                         const ReducedRawTopologyClique &second)
        {
            if (first.endpoints != second.endpoints)
            {
                return std::lexicographical_compare(first.endpoints.begin(), first.endpoints.end(),
                                                    second.endpoints.begin(),
                                                    second.endpoints.end());
            }
            if (first.topology_mask != second.topology_mask)
            {
                return first.topology_mask < second.topology_mask;
            }
            if (first.nontrivial_topology_mask != second.nontrivial_topology_mask)
            {
                return first.nontrivial_topology_mask < second.nontrivial_topology_mask;
            }
            if (!exception_vectors_equal(first.exceptions, second.exceptions))
            {
                return std::lexicographical_compare(
                    first.exceptions.begin(), first.exceptions.end(), second.exceptions.begin(),
                    second.exceptions.end(), exception_less);
            }
            return first.factor_id < second.factor_id;
        }

        bool same_clique_semantics(const ReducedRawTopologyClique &first,
                                   const ReducedRawTopologyClique &second)
        {
            return first.endpoints == second.endpoints &&
                   first.topology_mask == second.topology_mask &&
                   first.nontrivial_topology_mask == second.nontrivial_topology_mask &&
                   exception_vectors_equal(first.exceptions, second.exceptions);
        }

        void validate_reduced_certificate(const ReducedPartitionTopologyOverlay &overlay,
                                          std::uint64_t raw_nodes)
        {
            const auto &certificate = overlay.certificate();
            if (certificate.reducer_version != 2u || certificate.raw_nodes != raw_nodes ||
                certificate.reduced_pair_factor_count != overlay.pair_factors().size() ||
                certificate.reduced_clique_factor_count != overlay.clique_factors().size() ||
                certificate.duplicate_pair_factor_count > certificate.raw_pair_factor_count ||
                certificate.reduced_pair_factor_count !=
                    certificate.raw_pair_factor_count - certificate.duplicate_pair_factor_count ||
                certificate.duplicate_clique_factor_count > certificate.raw_clique_factor_count ||
                certificate.reduced_clique_factor_count !=
                    certificate.raw_clique_factor_count -
                        certificate.duplicate_clique_factor_count ||
                certificate.duplicate_clique_endpoint_count >
                    certificate.raw_clique_endpoint_count ||
                certificate.reduced_clique_endpoint_count !=
                    certificate.raw_clique_endpoint_count -
                        certificate.duplicate_clique_endpoint_count ||
                certificate.duplicate_clique_exception_count >
                    certificate.raw_clique_exception_count ||
                certificate.reduced_clique_exception_count !=
                    certificate.raw_clique_exception_count -
                        certificate.duplicate_clique_exception_count ||
                certificate.raw_clique_full_exclusion_count >
                    certificate.raw_clique_exception_count ||
                certificate.reduced_clique_full_exclusion_count >
                    certificate.reduced_clique_exception_count ||
                certificate.duplicate_clique_full_exclusion_count >
                    certificate.duplicate_clique_exception_count ||
                certificate.duplicate_clique_full_exclusion_count >
                    certificate.raw_clique_full_exclusion_count ||
                certificate.reduced_clique_full_exclusion_count !=
                    certificate.raw_clique_full_exclusion_count -
                        certificate.duplicate_clique_full_exclusion_count)
            {
                fail("reduced overlay certificate");
            }

            std::uint64_t endpoints = 0;
            std::uint64_t exceptions = 0;
            std::uint64_t full_exclusions = 0;
            const spqr_topology::RawTopologyPair *previous_pair = nullptr;
            for (const auto &pair : overlay.pair_factors())
            {
                validate_pair(pair, raw_nodes);
                if (previous_pair != nullptr && !pair_less(*previous_pair, pair))
                {
                    fail("reduced pair order");
                }
                previous_pair = &pair;
            }

            const ReducedRawTopologyClique *previous_clique = nullptr;
            for (const auto &clique : overlay.clique_factors())
            {
                validate_clique(clique, raw_nodes);
                if (previous_clique != nullptr && !clique_less(*previous_clique, clique))
                {
                    fail("reduced clique order");
                }
                previous_clique = &clique;
                add(endpoints,
                    checked_size(clique.endpoints.size(), "too many reduced clique endpoints"),
                    "reduced clique endpoint counter overflow");
                add(exceptions,
                    checked_size(clique.exceptions.size(), "too many reduced clique exceptions"),
                    "reduced clique exception counter overflow");
                for (const auto &exception : clique.exceptions)
                {
                    if (is_full_exclusion(exception, clique.topology_mask))
                    {
                        add(full_exclusions, 1u, "reduced clique full exclusion counter overflow");
                    }
                }
            }
            if (endpoints != certificate.reduced_clique_endpoint_count ||
                exceptions != certificate.reduced_clique_exception_count ||
                full_exclusions != certificate.reduced_clique_full_exclusion_count)
            {
                fail("reduced clique certificate");
            }
        }

    }

    PartitionTopologyOverlayCollector::PartitionTopologyOverlayCollector(std::uint64_t raw_nodes)
        : raw_nodes_(raw_nodes)
    {
        if (raw_nodes_ == 0u)
            fail("empty raw graph");
    }

    void PartitionTopologyOverlayCollector::push_pair(const spqr_topology::RawTopologyPair &pair)
    {
        if (finished_)
        {
            throw std::logic_error("partition topology overlay is sealed");
        }
        validate_pair(pair, raw_nodes_);
        if (raw_pair_factor_count_ == std::numeric_limits<std::uint64_t>::max())
        {
            throw std::overflow_error("raw topology pair factor counter overflow");
        }
        pair_factors_.push_back(pair);
        ++raw_pair_factor_count_;
    }

    void PartitionTopologyOverlayCollector::push_clique(
        const spqr_topology::RawTopologyCliqueView &clique)
    {
        if (finished_)
        {
            throw std::logic_error("partition topology overlay is sealed");
        }
        spqr_topology::require_valid(clique);
        validate_masks(clique.topology_mask, clique.nontrivial_topology_mask);
        if (clique.endpoint_count > std::numeric_limits<std::size_t>::max() ||
            clique.exception_count > std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("raw topology clique is too large");
        }

        std::uint64_t incoming_full_exclusions = 0;
        for (std::uint64_t index = 0; index != clique.exception_count; ++index)
        {
            if (is_full_exclusion(clique.exceptions[index], clique.topology_mask))
            {
                ++incoming_full_exclusions;
            }
        }
        if (raw_clique_factor_count_ == std::numeric_limits<std::uint64_t>::max() ||
            clique.endpoint_count >
                std::numeric_limits<std::uint64_t>::max() - raw_clique_endpoint_count_ ||
            clique.exception_count >
                std::numeric_limits<std::uint64_t>::max() - raw_clique_exception_count_ ||
            incoming_full_exclusions >
                std::numeric_limits<std::uint64_t>::max() - raw_clique_full_exclusion_count_)
        {
            throw std::overflow_error("raw topology clique counter overflow");
        }

        ReducedRawTopologyClique owned;
        owned.endpoints.assign(clique.endpoints,
                               clique.endpoints + static_cast<std::size_t>(clique.endpoint_count));
        owned.topology_mask = clique.topology_mask;
        owned.nontrivial_topology_mask = clique.nontrivial_topology_mask;
        owned.factor_id = clique.factor_id;
        if (owned.endpoints.back() >= raw_nodes_)
        {
            fail("raw clique endpoint");
        }

        owned.exceptions.reserve(static_cast<std::size_t>(clique.exception_count));
        for (std::uint64_t index = 0; index != clique.exception_count; ++index)
        {
            const auto &exception = clique.exceptions[index];
            const std::uint8_t effective_topology =
                effective_exception_topology(exception, clique.topology_mask);
            if (effective_topology != clique.topology_mask ||
                exception.nontrivial_topology_mask != clique.nontrivial_topology_mask)
            {
                auto normalized = exception;
                normalized.topology_mask_override = effective_topology == clique.topology_mask
                                                        ? spqr_topology::raw_topology_mask_inherit
                                                        : effective_topology;
                owned.exceptions.push_back(normalized);
            }
        }

        clique_factors_.push_back(std::move(owned));
        ++raw_clique_factor_count_;
        raw_clique_endpoint_count_ += clique.endpoint_count;
        raw_clique_exception_count_ += clique.exception_count;
        raw_clique_full_exclusion_count_ += incoming_full_exclusions;
    }

    void PartitionTopologyOverlayCollector::absorb_raw(PartitionTopologyOverlayCollector &&source)
    {
        if (this == &source)
        {
            throw std::logic_error("partition topology overlay cannot absorb itself");
        }
        if (finished_ || source.finished_)
        {
            throw std::logic_error("partition topology raw collector is sealed");
        }
        if (source.raw_nodes_ != raw_nodes_)
        {
            fail("raw collector node universe");
        }
        if (source.raw_pair_factor_count_ !=
                checked_size(source.pair_factors_.size(), "too many source raw pair factors") ||
            source.raw_clique_factor_count_ !=
                checked_size(source.clique_factors_.size(), "too many source raw clique factors") ||
            source.raw_clique_full_exclusion_count_ > source.raw_clique_exception_count_ ||
            raw_clique_full_exclusion_count_ > raw_clique_exception_count_)
        {
            fail("source collector is not an unreduced raw buffer");
        }

        std::uint64_t next_raw_pairs = raw_pair_factor_count_;
        std::uint64_t next_raw_cliques = raw_clique_factor_count_;
        std::uint64_t next_raw_endpoints = raw_clique_endpoint_count_;
        std::uint64_t next_raw_exceptions = raw_clique_exception_count_;
        std::uint64_t next_raw_full_exclusions = raw_clique_full_exclusion_count_;
        add(next_raw_pairs, source.raw_pair_factor_count_,
            "raw topology pair factor counter overflow");
        add(next_raw_cliques, source.raw_clique_factor_count_,
            "raw topology clique factor counter overflow");
        add(next_raw_endpoints, source.raw_clique_endpoint_count_,
            "raw topology clique endpoint counter overflow");
        add(next_raw_exceptions, source.raw_clique_exception_count_,
            "raw topology clique exception counter overflow");
        add(next_raw_full_exclusions, source.raw_clique_full_exclusion_count_,
            "raw topology clique full exclusion counter overflow");

        if (source.pair_factors_.size() > pair_factors_.max_size() - pair_factors_.size() ||
            source.clique_factors_.size() > clique_factors_.max_size() - clique_factors_.size())
        {
            throw std::length_error("absorbed raw topology collector is too large");
        }
        const std::size_t pair_size = pair_factors_.size() + source.pair_factors_.size();
        const std::size_t clique_size = clique_factors_.size() + source.clique_factors_.size();
        if (!pair_factors_.empty() && !source.pair_factors_.empty())
        {
            pair_factors_.reserve(pair_size);
        }
        if (!clique_factors_.empty() && !source.clique_factors_.empty())
        {
            clique_factors_.reserve(clique_size);
        }

        if (pair_factors_.empty())
        {
            pair_factors_ = std::move(source.pair_factors_);
        }
        else
        {
            pair_factors_.insert(pair_factors_.end(),
                                 std::make_move_iterator(source.pair_factors_.begin()),
                                 std::make_move_iterator(source.pair_factors_.end()));
        }
        if (clique_factors_.empty())
        {
            clique_factors_ = std::move(source.clique_factors_);
        }
        else
        {
            clique_factors_.insert(clique_factors_.end(),
                                   std::make_move_iterator(source.clique_factors_.begin()),
                                   std::make_move_iterator(source.clique_factors_.end()));
        }

        raw_pair_factor_count_ = next_raw_pairs;
        raw_clique_factor_count_ = next_raw_cliques;
        raw_clique_endpoint_count_ = next_raw_endpoints;
        raw_clique_exception_count_ = next_raw_exceptions;
        raw_clique_full_exclusion_count_ = next_raw_full_exclusions;

        std::vector<spqr_topology::RawTopologyPair>().swap(source.pair_factors_);
        std::vector<ReducedRawTopologyClique>().swap(source.clique_factors_);
        source.raw_pair_factor_count_ = 0u;
        source.raw_clique_factor_count_ = 0u;
        source.raw_clique_endpoint_count_ = 0u;
        source.raw_clique_exception_count_ = 0u;
        source.raw_clique_full_exclusion_count_ = 0u;
        source.finished_ = true;
    }

    void PartitionTopologyOverlayCollector::absorb(ReducedPartitionTopologyOverlay &&overlay)
    {
        if (finished_)
        {
            throw std::logic_error("partition topology overlay is sealed");
        }
        validate_reduced_certificate(overlay, raw_nodes_);
        const auto certificate = overlay.certificate();

        std::uint64_t next_raw_pairs = raw_pair_factor_count_;
        std::uint64_t next_raw_cliques = raw_clique_factor_count_;
        std::uint64_t next_raw_endpoints = raw_clique_endpoint_count_;
        std::uint64_t next_raw_exceptions = raw_clique_exception_count_;
        std::uint64_t next_raw_full_exclusions = raw_clique_full_exclusion_count_;
        add(next_raw_pairs, certificate.raw_pair_factor_count,
            "raw topology pair factor counter overflow");
        add(next_raw_cliques, certificate.raw_clique_factor_count,
            "raw topology clique factor counter overflow");
        add(next_raw_endpoints, certificate.raw_clique_endpoint_count,
            "raw topology clique endpoint counter overflow");
        add(next_raw_exceptions, certificate.raw_clique_exception_count,
            "raw topology clique exception counter overflow");
        add(next_raw_full_exclusions, certificate.raw_clique_full_exclusion_count,
            "raw topology clique full exclusion counter overflow");

        if (overlay.pair_factors_.size() > pair_factors_.max_size() - pair_factors_.size() ||
            overlay.clique_factors_.size() > clique_factors_.max_size() - clique_factors_.size())
        {
            throw std::length_error("absorbed partition topology overlay is too large");
        }
        pair_factors_.insert(pair_factors_.end(),
                             std::make_move_iterator(overlay.pair_factors_.begin()),
                             std::make_move_iterator(overlay.pair_factors_.end()));
        clique_factors_.insert(clique_factors_.end(),
                               std::make_move_iterator(overlay.clique_factors_.begin()),
                               std::make_move_iterator(overlay.clique_factors_.end()));

        raw_pair_factor_count_ = next_raw_pairs;
        raw_clique_factor_count_ = next_raw_cliques;
        raw_clique_endpoint_count_ = next_raw_endpoints;
        raw_clique_exception_count_ = next_raw_exceptions;
        raw_clique_full_exclusion_count_ = next_raw_full_exclusions;
    }

    std::uint64_t PartitionTopologyOverlayCollector::scratch_bytes() const noexcept
    {
        std::uint64_t total =
            saturated_bytes(pair_factors_.capacity(), sizeof(spqr_topology::RawTopologyPair));
        saturated_add(
            total, saturated_bytes(clique_factors_.capacity(), sizeof(ReducedRawTopologyClique)));
        for (const ReducedRawTopologyClique &clique : clique_factors_)
        {
            saturated_add(total,
                          saturated_bytes(clique.endpoints.capacity(), sizeof(std::uint64_t)));
            saturated_add(total,
                          saturated_bytes(clique.exceptions.capacity(),
                                          sizeof(spqr_topology::RawTopologyCliqueException)));
        }
        return total;
    }

    std::uint64_t PartitionTopologyOverlayCollector::estimated_finish_peak_bytes() const noexcept
    {
        std::uint64_t total = scratch_bytes();
        saturated_add(
            total, saturated_bytes(pair_factors_.size(), sizeof(spqr_topology::RawTopologyPair)));
        return total;
    }

    ReducedPartitionTopologyOverlay PartitionTopologyOverlayCollector::finish()
    {
        if (finished_)
        {
            throw std::logic_error("partition topology overlay is already finished");
        }

        radix_sort_pairs(pair_factors_);
        std::size_t pair_out = 0;
        for (const auto &pair : pair_factors_)
        {
            if (pair_out != 0u && spqr_topology::same_raw_pair(pair_factors_[pair_out - 1u], pair))
            {
                auto &reduced = pair_factors_[pair_out - 1u];
                reduced.topology_mask =
                    static_cast<std::uint8_t>(reduced.topology_mask | pair.topology_mask);
                reduced.nontrivial_topology_mask = static_cast<std::uint8_t>(
                    reduced.nontrivial_topology_mask | pair.nontrivial_topology_mask);
                validate_masks(reduced.topology_mask, reduced.nontrivial_topology_mask);
            }
            else
            {
                pair_factors_[pair_out++] = pair;
            }
        }
        pair_factors_.resize(pair_out);

        std::sort(clique_factors_.begin(), clique_factors_.end(), clique_less);
        std::size_t clique_out = 0;
        for (std::size_t index = 0; index != clique_factors_.size(); ++index)
        {
            if (clique_out != 0u &&
                same_clique_semantics(clique_factors_[clique_out - 1u], clique_factors_[index]))
            {
                clique_factors_[clique_out - 1u].factor_id = std::min(
                    clique_factors_[clique_out - 1u].factor_id, clique_factors_[index].factor_id);
            }
            else
            {
                if (clique_out != index)
                {
                    clique_factors_[clique_out] = std::move(clique_factors_[index]);
                }
                ++clique_out;
            }
        }
        clique_factors_.resize(clique_out);

        PartitionTopologyOverlayCertificate certificate;
        certificate.raw_nodes = raw_nodes_;
        certificate.raw_pair_factor_count = raw_pair_factor_count_;
        certificate.raw_clique_factor_count = raw_clique_factor_count_;
        certificate.raw_clique_endpoint_count = raw_clique_endpoint_count_;
        certificate.raw_clique_exception_count = raw_clique_exception_count_;
        certificate.raw_clique_full_exclusion_count = raw_clique_full_exclusion_count_;
        certificate.reduced_pair_factor_count =
            checked_size(pair_factors_.size(), "too many reduced topology pair factors");
        certificate.reduced_clique_factor_count =
            checked_size(clique_factors_.size(), "too many reduced topology clique factors");

        for (const ReducedRawTopologyClique &clique : clique_factors_)
        {
            validate_clique(clique, raw_nodes_);
            add(certificate.reduced_clique_endpoint_count,
                checked_size(clique.endpoints.size(), "too many reduced clique endpoints"),
                "reduced clique endpoint counter overflow");
            add(certificate.reduced_clique_exception_count,
                checked_size(clique.exceptions.size(), "too many reduced clique exceptions"),
                "reduced clique exception counter overflow");
            for (const auto &exception : clique.exceptions)
            {
                if (is_full_exclusion(exception, clique.topology_mask))
                {
                    add(certificate.reduced_clique_full_exclusion_count, 1u,
                        "reduced clique full exclusion counter overflow");
                }
            }
        }
        if (certificate.raw_clique_full_exclusion_count > certificate.raw_clique_exception_count ||
            certificate.reduced_pair_factor_count > certificate.raw_pair_factor_count ||
            certificate.reduced_clique_factor_count > certificate.raw_clique_factor_count ||
            certificate.reduced_clique_endpoint_count > certificate.raw_clique_endpoint_count ||
            certificate.reduced_clique_exception_count > certificate.raw_clique_exception_count ||
            certificate.reduced_clique_full_exclusion_count >
                certificate.raw_clique_full_exclusion_count)
        {
            throw std::logic_error("partition topology overlay reduction grew its input");
        }
        certificate.duplicate_pair_factor_count =
            certificate.raw_pair_factor_count - certificate.reduced_pair_factor_count;
        certificate.duplicate_clique_factor_count =
            certificate.raw_clique_factor_count - certificate.reduced_clique_factor_count;
        certificate.duplicate_clique_endpoint_count =
            certificate.raw_clique_endpoint_count - certificate.reduced_clique_endpoint_count;
        certificate.duplicate_clique_exception_count =
            certificate.raw_clique_exception_count - certificate.reduced_clique_exception_count;
        certificate.duplicate_clique_full_exclusion_count =
            certificate.raw_clique_full_exclusion_count -
            certificate.reduced_clique_full_exclusion_count;

        ReducedPartitionTopologyOverlay result;
        result.pair_factors_ = std::move(pair_factors_);
        result.clique_factors_ = std::move(clique_factors_);
        result.certificate_ = certificate;
        finished_ = true;
        return result;
    }

    namespace
    {

        constexpr NameId invalid_canonical_name = std::numeric_limits<NameId>::max();

        struct MappedCliqueException
        {
            NameId first = 0;
            NameId second = 0;
            std::uint8_t topology_mask = 0;
            std::uint8_t nontrivial_topology_mask = 0;
        };

        struct FlatCanonicalException
        {
            std::uint64_t key = 0;
            std::uint64_t clique_index = 0;
            std::uint8_t topology_mask = 0;
            std::uint8_t nontrivial_topology_mask = 0;
        };

    }

}
