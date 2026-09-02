// Output of the all command. Gives each bubble pair its class and writes the TSV while it is made, so the whole
// list is never kept in memory.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "util/all_output.hpp"
#include "util/haplobubble.hpp"
#include "util/safe_files.hpp"

// Sorts the bubble pairs of a split index into isobubbles and allobubbles and writes one row per pair.
namespace haplobubble
{
    namespace
    {

        constexpr std::uint8_t allowed_topology_mask = static_cast<std::uint8_t>(
            TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep);

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid partitioned all classifier input: ") +
                                     detail);
        }

        void add(std::uint64_t &total, std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                throw std::overflow_error(detail);
            }
            total += value;
        }

        void validate_selection(CompactSelection selection)
        {
            if (selection != CompactSelection::All && selection != CompactSelection::Iso &&
                selection != CompactSelection::Allo)
            {
                fail("selection");
            }
        }

        void validate_masks(std::uint8_t topology_mask, std::uint8_t nontrivial_topology_mask,
                            bool require_two_sep)
        {
            if (topology_mask == 0u || (topology_mask & ~allowed_topology_mask) != 0u ||
                (nontrivial_topology_mask & ~topology_mask) != 0u ||
                (require_two_sep && ((topology_mask & TopologyTwoSep) == 0u ||
                                     (nontrivial_topology_mask & TopologyTwoSep) == 0u)))
            {
                fail("topology masks");
            }
        }

        std::uint64_t choose_two(std::uint64_t count)
        {
            if (count < 2u)
                return 0u;
            std::uint64_t left = count;
            std::uint64_t right = count - 1u;
            if ((left & 1u) == 0u)
            {
                left /= 2u;
            }
            else
            {
                right /= 2u;
            }
            if (left != 0u && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                throw std::overflow_error("canonical clique pair counter overflow");
            }
            return left * right;
        }

        void validate_universe_cliques(const CanonicalPartitionTwoSep &canonical)
        {
            const auto &certificate = canonical.certificate();
            const auto &cliques = canonical.universe_cliques();
            if (certificate.dropped_empty_universe_clique_factor_count >
                    certificate.raw_universe_clique_factor_count ||
                certificate.canonical_universe_clique_factor_count !=
                    certificate.raw_universe_clique_factor_count -
                        certificate.dropped_empty_universe_clique_factor_count ||
                certificate.canonical_universe_clique_factor_count != cliques.size() ||
                certificate.canonical_universe_clique_endpoint_count >
                    certificate.raw_universe_clique_endpoint_count ||
                certificate.canonical_universe_clique_full_exclusion_count >
                    certificate.raw_universe_clique_full_exclusion_count)
            {
                fail("canonical universe clique certificate");
            }

            std::uint64_t endpoints = 0u;
            std::uint64_t full_exclusions = 0u;
            std::uint64_t pair_occurrences = 0u;
            const std::size_t name_count = canonical.candidates().names.size();
            for (const auto &clique : cliques)
            {
                if (clique.endpoints.size() < 2u ||
                    !std::is_sorted(clique.endpoints.begin(), clique.endpoints.end()) ||
                    std::adjacent_find(clique.endpoints.begin(), clique.endpoints.end()) !=
                        clique.endpoints.end() ||
                    clique.endpoints.back() >= name_count)
                {
                    fail("canonical universe clique");
                }

                const CanonicalPartitionTwoSepFullExclusion *previous = nullptr;
                for (const auto &exclusion : clique.full_exclusions)
                {
                    if (exclusion.first >= exclusion.second || exclusion.second >= name_count ||
                        (previous != nullptr && (previous->first > exclusion.first ||
                                                 (previous->first == exclusion.first &&
                                                  previous->second >= exclusion.second))))
                    {
                        fail("canonical universe clique full exclusion");
                    }
                    previous = &exclusion;
                }

                const std::uint64_t clique_pairs = choose_two(clique.endpoints.size());
                if (clique.full_exclusions.size() > clique_pairs)
                {
                    fail("canonical universe clique pair count");
                }
                add(endpoints, clique.endpoints.size(),
                    "canonical universe endpoint counter overflow");
                add(full_exclusions, clique.full_exclusions.size(),
                    "canonical universe full exclusion counter overflow");
                add(pair_occurrences, clique_pairs - clique.full_exclusions.size(),
                    "canonical universe pair occurrence counter overflow");
            }

            if (endpoints != certificate.canonical_universe_clique_endpoint_count ||
                full_exclusions != certificate.canonical_universe_clique_full_exclusion_count ||
                pair_occurrences != certificate.canonical_factor_pair_occurrences)
            {
                fail("canonical universe clique counts");
            }
        }

        void validate_overlay_certificate(const CanonicalPartitionTwoSep &canonical)
        {
            const auto &certificate = canonical.overlay_certificate();
            const auto &topology_certificate = canonical.topology_overlay_certificate();
            const auto &cliques = canonical.topology_cliques();
            if (topology_certificate.canonicalizer_version != 2u ||
                topology_certificate.input_clique_factor_count !=
                    certificate.reduced_clique_factor_count ||
                topology_certificate.input_clique_endpoint_count !=
                    certificate.reduced_clique_endpoint_count ||
                topology_certificate.input_clique_exception_count !=
                    certificate.reduced_clique_exception_count ||
                topology_certificate.input_clique_full_exclusion_count !=
                    certificate.reduced_clique_full_exclusion_count ||
                topology_certificate.preserved_clique_factor_count !=
                    certificate.preserved_clique_factor_count ||
                topology_certificate.preserved_clique_endpoint_count !=
                    certificate.preserved_clique_endpoint_count ||
                topology_certificate.preserved_clique_exception_count !=
                    certificate.preserved_clique_exception_count ||
                topology_certificate.preserved_clique_full_exclusion_count !=
                    certificate.preserved_clique_full_exclusion_count ||
                topology_certificate.dropped_clique_full_exclusion_count !=
                    certificate.dropped_clique_full_exclusion_count ||
                topology_certificate.preserved_clique_factor_count >
                    topology_certificate.input_clique_factor_count ||
                topology_certificate.dropped_clique_factor_count !=
                    topology_certificate.input_clique_factor_count -
                        topology_certificate.preserved_clique_factor_count ||
                topology_certificate.preserved_clique_endpoint_count >
                    topology_certificate.input_clique_endpoint_count ||
                topology_certificate.dropped_clique_endpoint_count !=
                    topology_certificate.input_clique_endpoint_count -
                        topology_certificate.preserved_clique_endpoint_count ||
                topology_certificate.preserved_clique_exception_count >
                    topology_certificate.input_clique_exception_count ||
                topology_certificate.dropped_clique_exception_count !=
                    topology_certificate.input_clique_exception_count -
                        topology_certificate.preserved_clique_exception_count ||
                topology_certificate.preserved_clique_full_exclusion_count >
                    topology_certificate.input_clique_full_exclusion_count ||
                topology_certificate.dropped_clique_full_exclusion_count !=
                    topology_certificate.input_clique_full_exclusion_count -
                        topology_certificate.preserved_clique_full_exclusion_count)
            {
                fail("canonical topology overlay certificate");
            }
            if (certificate.merge_version == 0u)
            {
                if (certificate.raw_pair_factor_count != 0u ||
                    certificate.reduced_pair_factor_count != 0u ||
                    certificate.duplicate_pair_factor_count != 0u ||
                    certificate.matched_pair_factor_count != 0u ||
                    certificate.outside_universe_pair_factor_count != 0u ||
                    certificate.raw_clique_factor_count != 0u ||
                    certificate.raw_clique_endpoint_count != 0u ||
                    certificate.raw_clique_exception_count != 0u ||
                    certificate.raw_clique_full_exclusion_count != 0u ||
                    certificate.reduced_clique_factor_count != 0u ||
                    certificate.reduced_clique_endpoint_count != 0u ||
                    certificate.reduced_clique_exception_count != 0u ||
                    certificate.reduced_clique_full_exclusion_count != 0u ||
                    certificate.duplicate_clique_factor_count != 0u ||
                    certificate.duplicate_clique_endpoint_count != 0u ||
                    certificate.duplicate_clique_exception_count != 0u ||
                    certificate.duplicate_clique_full_exclusion_count != 0u ||
                    certificate.preserved_clique_factor_count != 0u ||
                    certificate.preserved_clique_endpoint_count != 0u ||
                    certificate.preserved_clique_exception_count != 0u ||
                    certificate.preserved_clique_full_exclusion_count != 0u ||
                    certificate.dropped_clique_full_exclusion_count != 0u || !cliques.empty())
                {
                    fail("absent topology overlay certificate");
                }
                return;
            }
            if (certificate.merge_version != 2u ||
                certificate.duplicate_pair_factor_count > certificate.raw_pair_factor_count ||
                certificate.reduced_pair_factor_count !=
                    certificate.raw_pair_factor_count - certificate.duplicate_pair_factor_count ||
                certificate.matched_pair_factor_count > certificate.reduced_pair_factor_count ||
                certificate.outside_universe_pair_factor_count !=
                    certificate.reduced_pair_factor_count - certificate.matched_pair_factor_count ||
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
                certificate.duplicate_clique_full_exclusion_count >
                    certificate.raw_clique_full_exclusion_count ||
                certificate.reduced_clique_full_exclusion_count !=
                    certificate.raw_clique_full_exclusion_count -
                        certificate.duplicate_clique_full_exclusion_count ||
                certificate.preserved_clique_factor_count != cliques.size() ||
                certificate.preserved_clique_factor_count >
                    certificate.reduced_clique_factor_count ||
                certificate.preserved_clique_endpoint_count >
                    certificate.reduced_clique_endpoint_count ||
                certificate.preserved_clique_exception_count >
                    certificate.reduced_clique_exception_count ||
                certificate.preserved_clique_full_exclusion_count >
                    certificate.reduced_clique_full_exclusion_count ||
                certificate.dropped_clique_full_exclusion_count !=
                    certificate.reduced_clique_full_exclusion_count -
                        certificate.preserved_clique_full_exclusion_count)
            {
                fail("topology overlay certificate");
            }

            std::uint64_t endpoints = 0;
            std::uint64_t exceptions = 0;
            std::uint64_t full_exclusions = 0;
            for (std::size_t index = 0; index != cliques.size(); ++index)
            {
                const auto &clique = cliques[index];
                validate_masks(clique.topology_mask, clique.nontrivial_topology_mask, false);
                if (clique.factor_id != index || clique.endpoints.size() < 2u ||
                    !std::is_sorted(clique.endpoints.begin(), clique.endpoints.end()) ||
                    std::adjacent_find(clique.endpoints.begin(), clique.endpoints.end()) !=
                        clique.endpoints.end() ||
                    clique.endpoints.back() >= canonical.candidates().names.size())
                {
                    fail("canonical topology clique");
                }
                const CanonicalPartitionTopologyCliqueException *previous = nullptr;
                for (const auto &exception : clique.exceptions)
                {
                    if (exception.first >= exception.second ||
                        exception.second >= canonical.candidates().names.size() ||
                        (exception.topology_mask & ~clique.topology_mask) != 0u ||
                        (exception.nontrivial_topology_mask & ~exception.topology_mask) != 0u ||
                        (previous != nullptr && (previous->first > exception.first ||
                                                 (previous->first == exception.first &&
                                                  previous->second >= exception.second))))
                    {
                        fail("canonical topology clique exception");
                    }
                    if (exception.topology_mask == 0u)
                    {
                        add(full_exclusions, 1u,
                            "canonical clique full exclusion counter overflow");
                    }
                    previous = &exception;
                }
                add(endpoints, clique.endpoints.size(),
                    "canonical clique endpoint counter overflow");
                add(exceptions, clique.exceptions.size(),
                    "canonical clique exception counter overflow");
            }
            if (endpoints != certificate.preserved_clique_endpoint_count ||
                exceptions != certificate.preserved_clique_exception_count ||
                full_exclusions != certificate.preserved_clique_full_exclusion_count)
            {
                fail("canonical topology clique counts");
            }
        }

        void validate_canonical(const CanonicalPartitionTwoSep &canonical)
        {
            const CompactIdCandidates &candidates = canonical.candidates();
            const CanonicalPartitionTwoSepCertificate &certificate = canonical.certificate();
            if (certificate.canonicalizer_version != 2u || certificate.raw_nodes == 0u ||
                certificate.raw_global_unique > certificate.raw_occurrences ||
                certificate.canonical_raw_universe_pair_count > certificate.raw_global_unique ||
                certificate.canonical_name_pairs < certificate.canonical_raw_universe_pair_count ||
                certificate.raw_duplicate_occurrences !=
                    certificate.raw_occurrences - certificate.raw_global_unique ||
                certificate.canonical_name_count != candidates.names.size() ||
                certificate.canonical_name_pairs != candidates.explicit_pairs.size() ||
                certificate.referenced_raw_nodes < certificate.canonical_name_count ||
                certificate.aliased_raw_nodes !=
                    certificate.referenced_raw_nodes - certificate.canonical_name_count ||
                certificate.name_alias_collapses !=
                    certificate.raw_global_unique - certificate.canonical_raw_universe_pair_count ||
                certificate.canonical_self_pairs != 0u || !candidates.snarls.empty())
            {
                fail("canonical certificate");
            }
            for (std::size_t index = 1; index < candidates.names.size(); ++index)
            {
                if (candidates.names[index - 1u] >= candidates.names[index])
                {
                    fail("canonical name order");
                }
            }
            validate_universe_cliques(canonical);
            validate_overlay_certificate(canonical);
        }

        void validate_postings(const spqr_partition_index::haplotype_postings::View &postings,
                               std::uint64_t raw_nodes)
        {
            if (!postings.valid() || postings.counts().graph_nodes != raw_nodes ||
                !postings.has_exact_payload_fingerprints() ||
                !postings.has_canonical_name_union() || !postings.topology_validated())
            {
                fail("haplotype postings binding");
            }
        }

        StrengthClass classify_profiles(std::uint32_t first, std::uint32_t second) noexcept
        {
            if (first == 0u || second == 0u)
                return StrengthClass::Unknown;
            return first == second ? StrengthClass::Iso : StrengthClass::Allo;
        }

        bool keep(CompactSelection selection, StrengthClass strength) noexcept
        {
            if (selection == CompactSelection::All)
                return true;
            if (selection == CompactSelection::Iso)
            {
                return strength == StrengthClass::Iso;
            }
            return strength == StrengthClass::Allo;
        }

        void validate_pair(const CompactIdPair &pair, std::size_t name_count,
                           const CompactIdPair *previous)
        {
            if (pair.first.reverse || pair.second.reverse || pair.first.name >= name_count ||
                pair.second.name >= name_count || pair.first.name >= pair.second.name)
            {
                fail("canonical pair");
            }
            validate_masks(pair.topology_mask, pair.nontrivial_topology_mask, true);
            if (previous != nullptr && (previous->first.name > pair.first.name ||
                                        (previous->first.name == pair.first.name &&
                                         previous->second.name >= pair.second.name)))
            {
                fail("canonical pair order");
            }
        }

        void validate_pair_visit(const CanonicalPartitionTwoSep &canonical,
                                 const CanonicalTwoSepVisitCertificate &visit,
                                 std::uint64_t observed_pairs)
        {
            std::uint64_t occurrences = visit.explicit_pair_occurrences;
            add(occurrences, visit.clique_pair_occurrences,
                "canonical pair occurrence counter overflow");
            std::uint64_t heap_limit = visit.clique_factor_count;
            add(heap_limit, 1u, "canonical pair cursor heap limit overflow");

            const auto &canonical_certificate = canonical.certificate();
            const std::uint64_t expected_full_exclusions =
                canonical_certificate.canonical_universe_clique_full_exclusion_count;
            if (visit.visitor_version != 2u ||
                visit.explicit_pair_occurrences != canonical.candidates().explicit_pairs.size() ||
                visit.clique_factor_count != canonical.universe_cliques().size() ||
                visit.clique_pair_occurrences !=
                    canonical_certificate.canonical_factor_pair_occurrences ||
                visit.full_exclusions_skipped != expected_full_exclusions ||
                visit.duplicate_pair_occurrences > occurrences ||
                visit.unique_pairs != occurrences - visit.duplicate_pair_occurrences ||
                visit.unique_pairs != observed_pairs || visit.peak_heap_entries > heap_limit)
            {
                throw std::logic_error(
                    "partitioned all classifier traversal counts are inconsistent");
            }
        }

        std::vector<std::uint32_t>
        bind_profiles(const CanonicalPartitionTwoSep &canonical,
                      const spqr_partition_index::haplotype_postings::View &postings,
                      PartitionAllClassifierCertificate &certificate)
        {
            const auto &canonical_certificate = canonical.certificate();
            const auto &candidates = canonical.candidates();
            std::vector<std::uint32_t> profiles(candidates.names.size(), 0u);
            std::uint64_t raw_bindings = 0;
            std::uint64_t alias_checks = 0;
            for (std::size_t index = 0; index != candidates.names.size(); ++index)
            {
                const NameId name = static_cast<NameId>(index);
                const CanonicalRawOrdinalSpan ordinals = canonical.raw_ordinals(name);
                if (ordinals.size == 0u)
                {
                    fail("canonical name has no raw ordinal");
                }
                const std::uint64_t first_raw = ordinals.at(0u);
                if (first_raw >= canonical_certificate.raw_nodes)
                {
                    fail("raw ordinal");
                }
                const std::uint32_t profile = postings.profile_id(first_raw);
                std::uint64_t previous_raw = first_raw;
                for (std::uint64_t ordinal = 1u; ordinal != ordinals.size; ++ordinal)
                {
                    const std::uint64_t raw = ordinals.at(ordinal);
                    if (raw <= previous_raw || raw >= canonical_certificate.raw_nodes)
                    {
                        fail("raw ordinal order");
                    }
                    if (postings.profile_id(raw) != profile)
                    {
                        fail(
                            "aliased global node names have different haplotype postings profiles");
                    }
                    previous_raw = raw;
                    ++alias_checks;
                }
                profiles[index] = profile;
                add(raw_bindings, ordinals.size, "canonical raw binding counter overflow");
            }
            if (raw_bindings != canonical_certificate.referenced_raw_nodes ||
                alias_checks != canonical_certificate.aliased_raw_nodes)
            {
                fail("raw-name binding certificate");
            }
            certificate.referenced_raw_nodes = raw_bindings;
            certificate.alias_profile_checks = alias_checks;
            return profiles;
        }

        class VectorRowSink final : public PartitionAllRowSink
        {
          public:
            explicit VectorRowSink(std::vector<PartitionAllRow> &rows) noexcept : rows_(rows) {}

            void push(const PartitionAllRow &row) override { rows_.push_back(row); }

          private:
            std::vector<PartitionAllRow> &rows_;
        };

        class ClassifierPairSink final : public CanonicalTwoSepPairSink
        {
          public:
            ClassifierPairSink(const CanonicalPartitionTwoSep &canonical,
                               const std::vector<std::uint32_t> &profiles,
                               CompactSelection selection, PartitionAllRowSink &output,
                               PartitionAllClassifierCertificate &certificate) noexcept
                : canonical_(canonical), profiles_(profiles), selection_(selection),
                  output_(output), certificate_(certificate)
            {
            }

            void push(const CompactIdPair &pair) override
            {
                validate_pair(pair, profiles_.size(), have_previous_ ? &previous_ : nullptr);

                const CanonicalTopologyMaskMatch match =
                    canonical_.resolve_topology(pair.first.name, pair.second.name);
                add(certificate_.topology_clique_queries, 1u,
                    "topology clique query counter overflow");
                add(certificate_.matched_topology_clique_factors, match.matched_clique_factors,
                    "matched topology clique factor counter overflow");
                add(certificate_.matched_topology_clique_exceptions,
                    match.matched_clique_exceptions,
                    "matched topology clique exception counter overflow");
                add(certificate_.matched_topology_clique_full_exclusions,
                    match.matched_clique_full_exclusions,
                    "matched topology clique full exclusion counter overflow");

                const std::uint8_t topology_mask =
                    static_cast<std::uint8_t>(pair.topology_mask | match.topology_mask);
                const std::uint8_t nontrivial_topology_mask = static_cast<std::uint8_t>(
                    pair.nontrivial_topology_mask | match.nontrivial_topology_mask);
                validate_masks(topology_mask, nontrivial_topology_mask, true);

                const StrengthClass strength =
                    classify_profiles(profiles_[pair.first.name], profiles_[pair.second.name]);
                if (strength == StrengthClass::Iso)
                {
                    add(certificate_.iso_pairs, 1u, "isobubble pair counter overflow");
                }
                else if (strength == StrengthClass::Allo)
                {
                    add(certificate_.allo_pairs, 1u, "allobubble pair counter overflow");
                }
                else
                {
                    add(certificate_.unknown_pairs, 1u, "unknown pair counter overflow");
                }
                add(certificate_.input_pairs, 1u, "input pair counter overflow");

                if (keep(selection_, strength))
                {
                    output_.push({pair.first.name, pair.second.name, strength, topology_mask,
                                  nontrivial_topology_mask, profiles_[pair.first.name],
                                  profiles_[pair.second.name]});
                    add(certificate_.emitted_pairs, 1u, "emitted pair counter overflow");
                }

                previous_ = pair;
                have_previous_ = true;
            }

          private:
            const CanonicalPartitionTwoSep &canonical_;
            const std::vector<std::uint32_t> &profiles_;
            CompactSelection selection_;
            PartitionAllRowSink &output_;
            PartitionAllClassifierCertificate &certificate_;
            CompactIdPair previous_{};
            bool have_previous_ = false;
        };

    }

    const std::string &PartitionAllRows::name(NameId id) const
    {
        return names().at(id);
    }

    PartitionAllClassifierCertificate
    classify_partitioned_all_stream(const CanonicalPartitionTwoSep &canonical,
                                    const spqr_partition_index::haplotype_postings::View &postings,
                                    CompactSelection selection, PartitionAllRowSink &sink)
    {
        validate_selection(selection);
        validate_canonical(canonical);
        const auto &canonical_certificate = canonical.certificate();
        validate_postings(postings, canonical_certificate.raw_nodes);

        PartitionAllClassifierCertificate certificate;
        certificate.selection = selection;
        certificate.raw_nodes = canonical_certificate.raw_nodes;
        certificate.canonical_names = canonical.candidates().names.size();
        const std::vector<std::uint32_t> profiles = bind_profiles(canonical, postings, certificate);

        ClassifierPairSink pair_sink(canonical, profiles, selection, sink, certificate);
        certificate.pair_visit = canonical.visit_pairs(pair_sink);
        validate_pair_visit(canonical, certificate.pair_visit, certificate.input_pairs);

        std::uint64_t expected_emitted = certificate.input_pairs;
        if (selection == CompactSelection::Iso)
        {
            expected_emitted = certificate.iso_pairs;
        }
        else if (selection == CompactSelection::Allo)
        {
            expected_emitted = certificate.allo_pairs;
        }
        if (certificate.topology_clique_queries != certificate.input_pairs ||
            certificate.iso_pairs > certificate.input_pairs ||
            certificate.allo_pairs > certificate.input_pairs - certificate.iso_pairs ||
            certificate.unknown_pairs !=
                certificate.input_pairs - certificate.iso_pairs - certificate.allo_pairs ||
            certificate.matched_topology_clique_exceptions >
                certificate.matched_topology_clique_factors ||
            certificate.matched_topology_clique_full_exclusions >
                certificate.matched_topology_clique_exceptions ||
            certificate.emitted_pairs != expected_emitted)
        {
            throw std::logic_error("partitioned all classifier counts are inconsistent");
        }
        return certificate;
    }

    // Writes the results of the all topology run as a sorted stream, one row for each oriented pair.
    namespace
    {

        constexpr std::uint8_t writer_allowed_topology_mask = static_cast<std::uint8_t>(
            TopologySnarl | TopologyTwoSep | TopologySuperbubble | TopologyUltrabubble);
        constexpr std::size_t output_buffer_size = 4u * 1024u * 1024u;
        constexpr char tsv_header[] = "left\tright\ttopology_class\thaplotype_class\n";

        [[noreturn]] void writer_fail(const std::string &detail)
        {
            throw std::runtime_error("invalid partitioned all stream writer: " + detail);
        }

        std::size_t selection_slot(CompactSelection selection)
        {
            switch (selection)
            {
            case CompactSelection::All:
                return 0u;
            case CompactSelection::Iso:
                return 1u;
            case CompactSelection::Allo:
                return 2u;
            }
            writer_fail("sink selection");
        }

        const char *selection_name(CompactSelection selection)
        {
            switch (selection)
            {
            case CompactSelection::All:
                return "all";
            case CompactSelection::Iso:
                return "isobubbles";
            case CompactSelection::Allo:
                return "allobubbles";
            }
            writer_fail("sink selection");
        }

        bool selection_keeps(CompactSelection selection, StrengthClass strength)
        {
            switch (selection)
            {
            case CompactSelection::All:
                return strength == StrengthClass::Iso || strength == StrengthClass::Allo ||
                       strength == StrengthClass::Unknown;
            case CompactSelection::Iso:
                return strength == StrengthClass::Iso;
            case CompactSelection::Allo:
                return strength == StrengthClass::Allo;
            }
            writer_fail("sink selection");
        }

        const char *strength_name(StrengthClass strength)
        {
            switch (strength)
            {
            case StrengthClass::Iso:
                return "isobubbles";
            case StrengthClass::Allo:
                return "allobubbles";
            case StrengthClass::Unknown:
                return "unknown";
            }
            writer_fail("row strength");
        }

        void increment(std::uint64_t &value, const char *counter)
        {
            if (value == std::numeric_limits<std::uint64_t>::max())
            {
                writer_fail(std::string(counter) + " counter overflow");
            }
            ++value;
        }

        void validate_sinks(const std::vector<PartitionAllStreamSinkSpec> &sinks)
        {
            if (sinks.empty())
                writer_fail("no output sink");

            std::array<bool, 3> seen_selection{};
            for (std::size_t index = 0; index != sinks.size(); ++index)
            {
                const auto &sink = sinks[index];
                const std::size_t slot = selection_slot(sink.selection);
                if (seen_selection[slot])
                {
                    writer_fail("duplicate output selection");
                }
                seen_selection[slot] = true;
                if (sink.path.empty() || sink.path.back() == '/')
                {
                    writer_fail("empty output path or directory path");
                }
                for (std::size_t previous = 0; previous != index; ++previous)
                {
                    if (sinks[previous].path == sink.path)
                    {
                        writer_fail("duplicate output path");
                    }
                }
            }
        }

        void write_all(std::FILE *output, const char *data, std::size_t size)
        {
            if (output == nullptr)
                writer_fail("null output stream");
            while (size != 0u)
            {
                const std::size_t written = std::fwrite(data, 1u, size, output);
                if (written == 0u)
                {
                    writer_fail("failed while writing TSV output");
                }
                data += written;
                size -= written;
            }
        }

        void append_field(std::string &row, const std::string &value)
        {
            for (const char ch : value)
            {
                if (ch == '\t')
                {
                    row += "\\t";
                }
                else if (ch == '\n')
                {
                    row += "\\n";
                }
                else if (ch == '\r')
                {
                    row += "\\r";
                }
                else if (ch == '\\')
                {
                    row += "\\\\";
                }
                else
                {
                    row.push_back(ch);
                }
            }
        }

        void append_topology(std::string &row, std::uint8_t mask)
        {
            bool wrote = false;
            const auto append = [&](const char *value)
            {
                if (wrote)
                    row.push_back(',');
                row += value;
                wrote = true;
            };
            if ((mask & TopologySnarl) != 0u)
                append("snarl");
            if ((mask & TopologyTwoSep) != 0u)
                append("2sep");
            if ((mask & TopologySuperbubble) != 0u)
            {
                append("superbubble");
            }
            if ((mask & TopologyUltrabubble) != 0u)
            {
                append("ultrabubble");
            }
            if (!wrote)
                writer_fail("empty rendered topology");
        }

        std::uint64_t expected_emitted(const PartitionAllStreamCertificate &certificate,
                                       CompactSelection selection)
        {
            switch (selection)
            {
            case CompactSelection::All:
                return certificate.rendered_pairs;
            case CompactSelection::Iso:
                return certificate.rendered_iso_pairs;
            case CompactSelection::Allo:
                return certificate.rendered_allo_pairs;
            }
            writer_fail("sink selection");
        }

        std::string output_description(CompactSelection selection)
        {
            return std::string("partitioned ") + selection_name(selection) +
                   " streaming TSV output";
        }

    }

    bool operator==(const PartitionAllOrientedKey &left,
                    const PartitionAllOrientedKey &right) noexcept
    {
        return left.first == right.first && left.second == right.second &&
               left.first_reverse == right.first_reverse &&
               left.second_reverse == right.second_reverse;
    }

    bool operator!=(const PartitionAllOrientedKey &left,
                    const PartitionAllOrientedKey &right) noexcept
    {
        return !(left == right);
    }

    bool operator<(const PartitionAllOrientedKey &left,
                   const PartitionAllOrientedKey &right) noexcept
    {
        if (left.first != right.first)
            return left.first < right.first;
        if (left.first_reverse != right.first_reverse)
        {
            return left.first_reverse < right.first_reverse;
        }
        if (left.second != right.second)
            return left.second < right.second;
        return left.second_reverse < right.second_reverse;
    }

    PartitionAllOrientedKey partition_all_oriented_key(const PartitionAllRow &row) noexcept
    {
        return {row.first, row.second, row.first_reverse, row.second_reverse};
    }

    PartitionAllOrientedKey reverse_complement(PartitionAllOrientedKey key) noexcept
    {
        return {key.second, key.first, !key.second_reverse, !key.first_reverse};
    }

    namespace
    {

        void reconcile_profile(std::uint32_t &target, std::uint32_t source, const char *detail)
        {
            if (target == invalid_partition_profile_id)
            {
                target = source;
            }
            else if (source != invalid_partition_profile_id && target != source)
            {
                writer_fail(detail);
            }
        }

        void merge_same_oriented_key(PartitionAllRow &target, const PartitionAllRow &source)
        {
            if (partition_all_oriented_key(target) != partition_all_oriented_key(source) ||
                target.strength != source.strength)
            {
                writer_fail("oriented row key or strength mismatch");
            }
            reconcile_profile(target.first_profile, source.first_profile,
                              "oriented first profile mismatch");
            reconcile_profile(target.second_profile, source.second_profile,
                              "oriented second profile mismatch");
            target.topology_mask =
                static_cast<std::uint8_t>(target.topology_mask | source.topology_mask);
            target.nontrivial_topology_mask = static_cast<std::uint8_t>(
                target.nontrivial_topology_mask | source.nontrivial_topology_mask);
            if ((target.nontrivial_topology_mask &
                 static_cast<std::uint8_t>(~target.topology_mask)) != 0u)
            {
                writer_fail("oriented merged topology masks");
            }
        }

        void add_rendered_strength(PartitionAllStreamCertificate &certificate,
                                   StrengthClass strength)
        {
            increment(certificate.rendered_pairs, "rendered pair");
            switch (strength)
            {
            case StrengthClass::Iso:
                increment(certificate.rendered_iso_pairs, "rendered isobubble pair");
                break;
            case StrengthClass::Allo:
                increment(certificate.rendered_allo_pairs, "rendered allobubble pair");
                break;
            case StrengthClass::Unknown:
                increment(certificate.rendered_unknown_pairs, "rendered unknown pair");
                break;
            }
        }

    }

    struct PartitionAllOrientedRowMerger::Impl
    {
        Impl(const PartitionAllOrientedOverlay &overlay_in, const std::vector<NameId> &remap_in,
             PartitionAllRowSink &output_in)
            : overlay(overlay_in), remap(remap_in), output(output_in)
        {
            certificate.oriented_overlay_rows = static_cast<std::uint64_t>(overlay.rows.size());
            for (std::size_t index = 1u; index != overlay.rows.size(); ++index)
            {
                if (!(partition_all_oriented_key(overlay.rows[index - 1u]) <
                      partition_all_oriented_key(overlay.rows[index])))
                {
                    writer_fail("oriented overlay row order");
                }
            }
        }

        PartitionAllRow normalize_bidirected(const PartitionAllRow &input)
        {
            if (input.first >= remap.size() || input.second >= remap.size() ||
                input.first_reverse || input.second_reverse)
            {
                writer_fail("bidirected row remap");
            }
            PartitionAllRow row = input;
            row.first = remap[input.first];
            row.second = remap[input.second];
            row.first_reverse = false;
            row.second_reverse = false;
            constexpr std::uint8_t oriented_only =
                static_cast<std::uint8_t>(TopologySuperbubble | TopologyUltrabubble);
            row.topology_mask = static_cast<std::uint8_t>(
                row.topology_mask & static_cast<std::uint8_t>(~oriented_only));
            row.nontrivial_topology_mask = static_cast<std::uint8_t>(
                row.nontrivial_topology_mask & static_cast<std::uint8_t>(~oriented_only));
            if (row.topology_mask == 0u || (row.nontrivial_topology_mask &
                                            static_cast<std::uint8_t>(~row.topology_mask)) != 0u)
            {
                writer_fail("empty or invalid bidirected row after orientation split");
            }
            return row;
        }

        void emit(const PartitionAllRow &row)
        {
            output.push(row);
            increment(certificate.emitted_rows, "merged output row");
        }

        void flush_before(PartitionAllOrientedKey key)
        {
            while (overlay_index != overlay.rows.size() &&
                   partition_all_oriented_key(overlay.rows[overlay_index]) < key)
            {
                emit(overlay.rows[overlay_index++]);
            }
        }

        void push_bidirected(const PartitionAllRow &input)
        {
            if (finished)
                writer_fail("bidirected push after oriented merge finish");
            increment(certificate.bidirected_input_rows, "bidirected input row");
            PartitionAllRow row = normalize_bidirected(input);
            const PartitionAllOrientedKey key = partition_all_oriented_key(row);
            if (have_previous_bidirected && !(previous_bidirected < key))
            {
                writer_fail("bidirected row order after name remap");
            }
            flush_before(key);
            if (overlay_index != overlay.rows.size() &&
                partition_all_oriented_key(overlay.rows[overlay_index]) == key)
            {
                merge_same_oriented_key(row, overlay.rows[overlay_index]);
                ++overlay_index;
                increment(certificate.exact_key_merges, "exact oriented key merge");
            }
            emit(row);
            previous_bidirected = key;
            have_previous_bidirected = true;
        }

        PartitionAllOrientedMergeCertificate finish_merge()
        {
            if (finished)
                writer_fail("duplicate oriented merge finish");
            while (overlay_index != overlay.rows.size())
            {
                emit(overlay.rows[overlay_index++]);
            }
            finished = true;
            return certificate;
        }

        const PartitionAllOrientedOverlay &overlay;
        const std::vector<NameId> &remap;
        PartitionAllRowSink &output;
        std::size_t overlay_index = 0u;
        PartitionAllOrientedKey previous_bidirected{};
        bool have_previous_bidirected = false;
        bool finished = false;
        PartitionAllOrientedMergeCertificate certificate{};
    };

    PartitionAllOrientedRowMerger::PartitionAllOrientedRowMerger(
        const PartitionAllOrientedOverlay &overlay,
        const std::vector<NameId> &bidirected_name_remap, PartitionAllRowSink &output)
        : impl_(std::make_unique<Impl>(overlay, bidirected_name_remap, output))
    {
    }

    PartitionAllOrientedRowMerger::~PartitionAllOrientedRowMerger() = default;

    void PartitionAllOrientedRowMerger::push(const PartitionAllRow &row)
    {
        if (impl_ == nullptr)
            writer_fail("detached oriented row merger");
        impl_->push_bidirected(row);
    }

    PartitionAllOrientedMergeCertificate PartitionAllOrientedRowMerger::finish()
    {
        if (impl_ == nullptr)
            writer_fail("detached oriented row merger");
        return impl_->finish_merge();
    }

    struct PartitionAllStreamWriter::Impl
    {
        Impl(std::uint64_t canonical_names_in, const PartitionAllNameAppender &append_name_in,
             bool include_trivial_in, const std::vector<PartitionAllStreamSinkSpec> &sink_specs_in,
             const std::vector<std::FILE *> &outputs_in)
            : canonical_names(canonical_names_in), append_name(append_name_in),
              include_trivial(include_trivial_in), sink_specs(sink_specs_in), outputs(outputs_in)
        {
            certificate.include_trivial = include_trivial;
            certificate.canonical_names = canonical_names;
            certificate.sinks.reserve(sink_specs.size());
            for (const auto &sink : sink_specs)
            {
                certificate.sinks.push_back({sink.selection, 0u});
            }
            row_buffer.reserve(256u);
        }

        void push(const PartitionAllRow &row)
        {
            if (finished)
                writer_fail("push after finalization");
            if (row.first >= canonical_names || row.second >= canonical_names ||
                (row.first == row.second && row.first_reverse == row.second_reverse))
            {
                writer_fail("TSV row endpoints");
            }
            const PartitionAllOrientedKey key = partition_all_oriented_key(row);
            if (have_previous && !(previous_key < key))
            {
                writer_fail("TSV oriented row order");
            }
            if (row.topology_mask == 0u ||
                (row.topology_mask & static_cast<std::uint8_t>(~writer_allowed_topology_mask)) !=
                    0u ||
                (row.nontrivial_topology_mask &
                 static_cast<std::uint8_t>(~writer_allowed_topology_mask)) != 0u ||
                (row.nontrivial_topology_mask & static_cast<std::uint8_t>(~row.topology_mask)) !=
                    0u)
            {
                writer_fail("TSV row topology masks");
            }

            const char *rendered_strength = strength_name(row.strength);
            increment(certificate.input_pairs, "input pair");
            switch (row.strength)
            {
            case StrengthClass::Iso:
                increment(certificate.iso_pairs, "isobubble pair");
                break;
            case StrengthClass::Allo:
                increment(certificate.allo_pairs, "allobubble pair");
                break;
            case StrengthClass::Unknown:
                increment(certificate.unknown_pairs, "unknown pair");
                break;
            }

            const std::uint8_t topology =
                include_trivial ? row.topology_mask : row.nontrivial_topology_mask;
            const bool render = topology != 0u;
            if (render)
            {
                add_rendered_strength(certificate, row.strength);
            }

            if (render)
            {
                row_buffer.clear();
                const std::size_t first_begin = row_buffer.size();
                append_name(row.first, row_buffer);
                if (row_buffer.size() == first_begin)
                {
                    writer_fail("empty mapped first endpoint name");
                }
                row_buffer.push_back(row.first_reverse ? '-' : '+');
                row_buffer.push_back('\t');
                const std::size_t second_begin = row_buffer.size();
                append_name(row.second, row_buffer);
                if (row_buffer.size() == second_begin)
                {
                    writer_fail("empty mapped second endpoint name");
                }
                row_buffer.push_back(row.second_reverse ? '-' : '+');
                row_buffer.push_back('\t');
                append_topology(row_buffer, topology);
                row_buffer.push_back('\t');
                row_buffer += rendered_strength;
                row_buffer.push_back('\n');

                for (std::size_t index = 0; index != sink_specs.size(); ++index)
                {
                    if (!selection_keeps(sink_specs[index].selection, row.strength))
                    {
                        continue;
                    }
                    write_all(outputs[index], row_buffer.data(), row_buffer.size());
                    increment(certificate.sinks[index].emitted_pairs, "emitted pair");
                }
            }

            previous_key = key;
            have_previous = true;
        }

        void finish()
        {
            if (finished)
                writer_fail("duplicate finalization");
            if (certificate.iso_pairs > certificate.input_pairs ||
                certificate.allo_pairs > certificate.input_pairs - certificate.iso_pairs ||
                certificate.unknown_pairs !=
                    certificate.input_pairs - certificate.iso_pairs - certificate.allo_pairs)
            {
                writer_fail("strength counters");
            }
            if (certificate.rendered_pairs > certificate.input_pairs ||
                certificate.rendered_iso_pairs > certificate.rendered_pairs ||
                certificate.rendered_allo_pairs >
                    certificate.rendered_pairs - certificate.rendered_iso_pairs ||
                certificate.rendered_unknown_pairs != certificate.rendered_pairs -
                                                          certificate.rendered_iso_pairs -
                                                          certificate.rendered_allo_pairs)
            {
                writer_fail("rendered strength counters");
            }
            for (std::size_t index = 0; index != certificate.sinks.size(); ++index)
            {
                if (certificate.sinks[index].emitted_pairs !=
                    expected_emitted(certificate, certificate.sinks[index].selection))
                {
                    writer_fail("sink emitted counter");
                }
                if (std::fflush(outputs[index]) != 0 || std::ferror(outputs[index]) != 0)
                {
                    writer_fail("failed while finalizing TSV output");
                }
            }
            finished = true;
        }

        std::uint64_t canonical_names = 0u;
        const PartitionAllNameAppender &append_name;
        bool include_trivial = false;
        const std::vector<PartitionAllStreamSinkSpec> &sink_specs;
        const std::vector<std::FILE *> &outputs;
        PartitionAllStreamCertificate certificate;
        std::string row_buffer;
        PartitionAllOrientedKey previous_key{};
        bool have_previous = false;
        bool finished = false;
    };

    PartitionAllStreamWriter::PartitionAllStreamWriter(Impl *implementation) noexcept
        : implementation_(implementation)
    {
    }

    void PartitionAllStreamWriter::push(const PartitionAllRow &row)
    {
        if (implementation_ == nullptr)
        {
            writer_fail("detached stream writer");
        }
        implementation_->push(row);
    }

    PartitionAllStreamCertificate write_partition_all_streams_atomic_mapped(
        const std::vector<PartitionAllStreamSinkSpec> &sinks, std::uint64_t canonical_names,
        const PartitionAllNameAppender &append_name, bool include_trivial,
        const PartitionAllRowStream &producer)
    {
        validate_sinks(sinks);
        const std::uint64_t maximum_names =
            static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u;
        if (canonical_names == 0u || canonical_names > maximum_names || !append_name)
        {
            writer_fail("mapped name source");
        }
        if (!producer)
            writer_fail("empty row producer");

        std::vector<std::vector<char>> output_buffers(sinks.size());
        for (auto &buffer : output_buffers)
        {
            buffer.resize(output_buffer_size);
        }
        std::vector<std::FILE *> outputs(sinks.size(), nullptr);
        PartitionAllStreamCertificate result;
        std::uint64_t producer_invocations = 0;

        std::function<void(std::size_t)> open_sink;
        open_sink = [&](std::size_t index)
        {
            if (index == sinks.size())
            {
                for (std::FILE *output : outputs)
                {
                    write_all(output, tsv_header, sizeof(tsv_header) - 1u);
                }

                PartitionAllStreamWriter::Impl implementation(canonical_names, append_name,
                                                              include_trivial, sinks, outputs);
                PartitionAllStreamWriter writer(&implementation);
                increment(producer_invocations, "producer invocation");
                if (producer_invocations != 1u)
                {
                    writer_fail("producer invoked more than once");
                }
                producer(writer);
                implementation.finish();
                result = implementation.certificate;
                return;
            }

            atomic_output::write_file(sinks[index].path, output_description(sinks[index].selection),
                                      [&](std::FILE *output)
                                      {
                                          if (std::setvbuf(output, output_buffers[index].data(),
                                                           _IOFBF,
                                                           output_buffers[index].size()) != 0)
                                          {
                                              writer_fail("cannot install TSV output buffer");
                                          }
                                          outputs[index] = output;
                                          try
                                          {
                                              open_sink(index + 1u);
                                          }
                                          catch (...)
                                          {
                                              outputs[index] = nullptr;
                                              throw;
                                          }
                                          outputs[index] = nullptr;
                                      });
        };

        open_sink(0u);
        if (producer_invocations != 1u)
        {
            writer_fail("producer invocation count");
        }
        return result;
    }

}
