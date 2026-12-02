// Types for the bubble pairs and cliques found by the SPQR search.
// A bit mask says if each one is a snarl, superbubble, ultrabubble or two node cut.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace haplobubble::spqr_topology
{

    inline constexpr std::uint32_t spqr_topology_certificate_version = 1u;

    inline constexpr bool valid_topology_masks(std::uint8_t topology_mask,
                                               std::uint8_t nontrivial_topology_mask) noexcept
    {
        return topology_mask != 0u &&
               (nontrivial_topology_mask & static_cast<std::uint8_t>(~topology_mask)) == 0u;
    }

    // One pair of graph nodes. Masks are non empty, and nontrivial bits must also be set in topology
    struct RawTopologyPair
    {
        std::uint64_t lo = 0;
        std::uint64_t hi = 0;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::array<std::uint8_t, 6> reserved{};
    };

    // Deprecated alias. Use RawTopologyPair
    using RawTopologyOccurrence = RawTopologyPair;

    static_assert(sizeof(RawTopologyPair) == 24, "raw topology pairs must remain compact");
    static_assert(std::is_standard_layout_v<RawTopologyPair>,
                  "raw topology pairs must remain standard-layout");
    static_assert(std::is_trivially_copyable_v<RawTopologyPair>,
                  "raw topology pairs must remain trivially copyable");

    inline constexpr bool is_valid(const RawTopologyPair &pair) noexcept
    {
        return pair.lo < pair.hi &&
               valid_topology_masks(pair.topology_mask, pair.nontrivial_topology_mask);
    }

    inline void require_valid(const RawTopologyPair &pair)
    {
        if (!is_valid(pair))
        {
            throw std::invalid_argument("invalid raw topology pair");
        }
    }

    inline RawTopologyPair make_raw_topology_pair(std::uint64_t first_raw_ordinal,
                                                  std::uint64_t second_raw_ordinal,
                                                  std::uint8_t topology_mask,
                                                  std::uint8_t nontrivial_topology_mask)
    {
        if (second_raw_ordinal < first_raw_ordinal)
        {
            std::swap(first_raw_ordinal, second_raw_ordinal);
        }
        RawTopologyPair result{
            first_raw_ordinal, second_raw_ordinal, topology_mask, nontrivial_topology_mask, {}};
        require_valid(result);
        return result;
    }

    inline RawTopologyOccurrence make_raw_topology_occurrence(std::uint64_t first_raw_ordinal,
                                                              std::uint64_t second_raw_ordinal,
                                                              std::uint8_t topology_mask,
                                                              std::uint8_t nontrivial_topology_mask)
    {
        return make_raw_topology_pair(first_raw_ordinal, second_raw_ordinal, topology_mask,
                                      nontrivial_topology_mask);
    }

    inline constexpr bool same_raw_pair(const RawTopologyPair &first,
                                        const RawTopologyPair &second) noexcept
    {
        return first.lo == second.lo && first.hi == second.hi;
    }

    // 0xff means to use the clique's default mask
    inline constexpr std::uint8_t raw_topology_mask_inherit = 0xffu;

    // One pair override in a clique. Last byte 0xff means default mask, and 0 means excluded
    struct RawTopologyCliqueException
    {
        std::uint64_t first_index = 0;
        std::uint64_t second_index = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::array<std::uint8_t, 6> reserved{};
        std::uint8_t topology_mask_override = raw_topology_mask_inherit;
    };

    static_assert(sizeof(RawTopologyCliqueException) == 24,
                  "raw topology clique exceptions must remain compact");
    static_assert(offsetof(RawTopologyCliqueException, nontrivial_topology_mask) == 16,
                  "raw topology clique exception ABI changed");
    static_assert(offsetof(RawTopologyCliqueException, topology_mask_override) == 23,
                  "raw topology clique exception override must use the tail byte");
    static_assert(std::is_standard_layout_v<RawTopologyCliqueException>,
                  "raw topology clique exceptions must remain standard-layout");
    static_assert(std::is_trivially_copyable_v<RawTopologyCliqueException>,
                  "raw topology clique exceptions must remain trivially copyable");

    inline constexpr bool
    has_topology_mask_override(const RawTopologyCliqueException &exception) noexcept
    {
        return exception.topology_mask_override != raw_topology_mask_inherit;
    }

    inline constexpr std::uint8_t
    effective_topology_mask(const RawTopologyCliqueException &exception,
                            std::uint8_t default_topology_mask) noexcept
    {
        return has_topology_mask_override(exception) ? exception.topology_mask_override
                                                     : default_topology_mask;
    }

    inline constexpr bool
    has_zero_reserved_bytes(const RawTopologyCliqueException &exception) noexcept
    {
        for (std::uint8_t byte : exception.reserved)
        {
            if (byte != 0u)
            {
                return false;
            }
        }
        return true;
    }

    inline constexpr bool is_valid(const RawTopologyCliqueException &exception,
                                   std::uint64_t endpoint_count,
                                   std::uint8_t topology_mask) noexcept
    {
        const std::uint8_t effective_mask = effective_topology_mask(exception, topology_mask);
        return exception.first_index < exception.second_index &&
               exception.second_index < endpoint_count && has_zero_reserved_bytes(exception) &&
               (!has_topology_mask_override(exception) ||
                (effective_mask & static_cast<std::uint8_t>(~topology_mask)) == 0u) &&
               (exception.nontrivial_topology_mask & static_cast<std::uint8_t>(~effective_mask)) ==
                   0u;
    }

    inline constexpr bool exception_less(const RawTopologyCliqueException &first,
                                         const RawTopologyCliqueException &second) noexcept
    {
        return first.first_index < second.first_index || (first.first_index == second.first_index &&
                                                          first.second_index < second.second_index);
    }

    // Only valid during push_clique(). Endpoints sorted. Never expand it to all pairs
    struct RawTopologyCliqueView
    {
        const std::uint64_t *endpoints = nullptr;
        std::uint64_t endpoint_count = 0;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        // 0 when there are no signs. Only the signed ALL query sets it
        std::uint8_t endpoint_signs = 0;
        std::uint64_t factor_id = 0;
        const RawTopologyCliqueException *exceptions = nullptr;
        std::uint64_t exception_count = 0;
    };

    static_assert(sizeof(RawTopologyCliqueView) == 48 &&
                      offsetof(RawTopologyCliqueView, factor_id) == 24,
                  "raw topology clique views must remain compact");

    inline bool is_valid(const RawTopologyCliqueView &clique) noexcept
    {
        if (clique.endpoints == nullptr || clique.endpoint_count < 2u ||
            !valid_topology_masks(clique.topology_mask, clique.nontrivial_topology_mask) ||
            (clique.exception_count != 0u && clique.exceptions == nullptr))
        {
            return false;
        }
        for (std::uint64_t index = 1; index < clique.endpoint_count; ++index)
        {
            if (clique.endpoints[index - 1u] >= clique.endpoints[index])
            {
                return false;
            }
        }
        for (std::uint64_t index = 0; index < clique.exception_count; ++index)
        {
            const RawTopologyCliqueException &exception = clique.exceptions[index];
            if (!is_valid(exception, clique.endpoint_count, clique.topology_mask) ||
                (index != 0u && !exception_less(clique.exceptions[index - 1u], exception)))
            {
                return false;
            }
        }
        return true;
    }

    inline void require_valid(const RawTopologyCliqueView &clique)
    {
        if (!is_valid(clique))
        {
            throw std::invalid_argument("invalid raw topology clique");
        }
    }

    inline RawTopologyCliqueView make_raw_topology_clique_view(
        const std::uint64_t *endpoints, std::uint64_t endpoint_count, std::uint8_t topology_mask,
        std::uint8_t nontrivial_topology_mask, std::uint64_t factor_id,
        const RawTopologyCliqueException *exceptions = nullptr, std::uint64_t exception_count = 0)
    {
        RawTopologyCliqueView result{
            endpoints, endpoint_count, topology_mask, nontrivial_topology_mask,
            0u,        factor_id,      exceptions,    exception_count};
        require_valid(result);
        return result;
    }

    // One side of a cut. local_node is per section, raw_node is global, sign 0 is '+' and 1 is '-'.
    // unique_neighbor is invalid when the side has zero or several real neighbours
    struct SignedRawSnarlSide
    {
        std::uint64_t raw_node = 0;
        std::uint32_t local_node = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t unique_neighbor = std::numeric_limits<std::uint32_t>::max();
        std::uint8_t sign = 0;
    };

    // Gets signed snarl results when snarls run alone. Never saved. Each worker has its own one
    class SignedRawSnarlSink
    {
      public:
        virtual ~SignedRawSnarlSink() = default;
        // Only for the standalone pair format. It must not change the unsigned masks of the `all` output
        virtual bool legacy_loop_triviality() const noexcept { return false; }
        // Opt in. The callback borrows the sides, so don't keep the pointer or change state
        virtual bool wants_clique_occurrences() const noexcept { return false; }
        virtual void push_snarl_clique(const SignedRawSnarlSide *, std::uint64_t)
        {
            throw std::logic_error("signed native clique callback was not implemented");
        }
        virtual void push_snarl(std::uint64_t first, std::uint8_t first_sign, std::uint64_t second,
                                std::uint8_t second_sign, bool nontrivial,
                                std::uint32_t first_local,
                                std::uint32_t second_local) = 0; // 0=plus, 1=minus
    };

    // Borrowed side bytes of one block, valid until the workspace moves to the next block
    struct SideTableView
    {
        const std::uint8_t *bytes = nullptr;
        std::uint64_t tree_nodes = 0;
        const void *state = nullptr;
        std::uint8_t (*real_side)(const void *state, std::uint64_t edge,
                                  std::uint32_t block_local) = nullptr;
        bool valid() const noexcept { return bytes != nullptr && real_side != nullptr; }
    };

    class RawTopologySink
    {
      public:
        virtual ~RawTopologySink() = default;
        virtual void push_pair(const RawTopologyPair &pair) = 0;
        virtual void push_clique(const RawTopologyCliqueView &clique) = 0;
        virtual SignedRawSnarlSink *signed_snarl_sink() noexcept { return nullptr; }
        // Only the ALL, isobubbles and allobubbles output asks for node sides with each pair
        virtual bool wants_signed_endpoints() const noexcept { return false; }
        // Off by default. Sinks get every event. Only a collector that opts in gets fewer
        virtual bool accepts_known_p() const noexcept { return false; }
        virtual void push_known_p_pair(std::uint32_t, const RawTopologyPair &pair)
        {
            push_pair(pair);
        }
        virtual void push_known_p_clique(std::uint32_t, const RawTopologyCliqueView &clique)
        {
            push_clique(clique);
        }
    };

    class CountingRawTopologySink final : public RawTopologySink
    {
      public:
        explicit CountingRawTopologySink(RawTopologySink &downstream) noexcept
            : downstream_(downstream)
        {
        }

        SignedRawSnarlSink *signed_snarl_sink() noexcept override
        {
            return downstream_.signed_snarl_sink();
        }
        bool wants_signed_endpoints() const noexcept override
        {
            return downstream_.wants_signed_endpoints();
        }

        bool accepts_known_p() const noexcept override { return downstream_.accepts_known_p(); }
        void push_known_p_pair(std::uint32_t owner, const RawTopologyPair &pair) override
        {
            require_valid(pair);
            if (pair_factors_ == std::numeric_limits<std::uint64_t>::max())
                throw std::overflow_error("known P logical pair count overflow");
            downstream_.push_known_p_pair(owner, pair);
            ++pair_factors_;
        }
        void push_known_p_clique(std::uint32_t owner, const RawTopologyCliqueView &clique) override
        {
            require_valid(clique);
            if (clique_factors_ == std::numeric_limits<std::uint64_t>::max() ||
                clique_endpoints_ >
                    std::numeric_limits<std::uint64_t>::max() - clique.endpoint_count ||
                clique_exceptions_ >
                    std::numeric_limits<std::uint64_t>::max() - clique.exception_count)
                throw std::overflow_error("known P logical clique count overflow");
            downstream_.push_known_p_clique(owner, clique);
            ++clique_factors_;
            clique_endpoints_ += clique.endpoint_count;
            clique_exceptions_ += clique.exception_count;
        }

        void push_pair(const RawTopologyPair &pair) override
        {
            require_valid(pair);
            if (pair_factors_ == std::numeric_limits<std::uint64_t>::max())
            {
                throw std::overflow_error("raw topology pair counter overflow");
            }
            downstream_.push_pair(pair);
            ++pair_factors_;
        }

        void push_clique(const RawTopologyCliqueView &clique) override
        {
            require_valid(clique);
            if (clique_factors_ == std::numeric_limits<std::uint64_t>::max() ||
                clique_endpoints_ >
                    std::numeric_limits<std::uint64_t>::max() - clique.endpoint_count ||
                clique_exceptions_ >
                    std::numeric_limits<std::uint64_t>::max() - clique.exception_count)
            {
                throw std::overflow_error("raw topology clique counter overflow");
            }
            downstream_.push_clique(clique);
            ++clique_factors_;
            clique_endpoints_ += clique.endpoint_count;
            clique_exceptions_ += clique.exception_count;
        }

        std::uint64_t pair_factors() const noexcept { return pair_factors_; }
        std::uint64_t clique_factors() const noexcept { return clique_factors_; }
        std::uint64_t clique_endpoints() const noexcept { return clique_endpoints_; }
        std::uint64_t clique_exceptions() const noexcept { return clique_exceptions_; }

      private:
        RawTopologySink &downstream_;
        std::uint64_t pair_factors_ = 0;
        std::uint64_t clique_factors_ = 0;
        std::uint64_t clique_endpoints_ = 0;
        std::uint64_t clique_exceptions_ = 0;
    };

    struct SpqrTopologyCertificate
    {
        std::uint32_t certificate_version = spqr_topology_certificate_version;
        std::uint32_t reserved = 0;
        std::uint64_t trees = 0;
        std::uint64_t tree_nodes = 0;
        std::uint64_t tree_arcs = 0;
        std::uint64_t postorder_visits = 0;
        std::uint64_t preorder_visits = 0;
        std::uint64_t reroot_edges = 0;
        std::uint64_t pair_factors = 0;
        std::uint64_t clique_factors = 0;
        std::uint64_t clique_endpoints = 0;
        std::uint64_t clique_exceptions = 0;
    };

}
