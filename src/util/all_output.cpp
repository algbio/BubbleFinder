// Output of the all command. Gives each bubble pair its class and writes the TSV while it is made, so the whole
// list is never kept in memory.

#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "util/all_output.hpp"
#include "util/haplobubble.hpp"
#include "util/safe_files.hpp"
#include "util/all_topology.hpp"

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
        // Version 2 of the `all` TSV. Its endpoint column names make old readers reject the file
        constexpr char tsv_header[] =
            "factor_type\tleft_signed\tright_signed\ttopology_class\thaplotype_class\trepresented_pairs\n";

        const char *active_tsv_header() noexcept
        {
            return tsv_header;
        }

        std::size_t active_tsv_header_size() noexcept
        {
            return sizeof(tsv_header) - 1u;
        }

        char sign_char(std::uint8_t sign)
        {
            switch (sign)
            {
            case 0u:
                return '+';
            case 1u:
                return '-';
            case 2u:
                return '.';
            }
            throw std::runtime_error("invalid partitioned all stream writer: endpoint sign");
        }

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

        // isobubble means the same non empty haplotype set at both ends
        // allobubble means both sets are non empty but different
        const char *strength_name(StrengthClass strength)
        {
            switch (strength)
            {
            case StrengthClass::Iso:
                return "isobubble";
            case StrengthClass::Allo:
                return "allobubble";
            case StrengthClass::Unknown:
                return "unknown";
            }
            writer_fail("row strength");
        }

        const char *factor_kind_name(PartitionAllFactorKind kind)
        {
            switch (kind)
            {
            case PartitionAllFactorKind::Clique:
                return "clique";
            case PartitionAllFactorKind::Bipartite:
                return "bipartite";
            case PartitionAllFactorKind::CliqueExcept:
                return "clique_except";
            case PartitionAllFactorKind::BipartiteExcept:
                return "bipartite_except";
            case PartitionAllFactorKind::Exception:
                return "exception";
            case PartitionAllFactorKind::Exclude:
                return "exclude";
            }
            writer_fail("factor kind");
        }

        void add_count(std::uint64_t &value, std::uint64_t amount, const char *counter)
        {
            if (amount > std::numeric_limits<std::uint64_t>::max() - value)
            {
                writer_fail(std::string(counter) + " counter overflow");
            }
            value += amount;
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
             const std::vector<std::FILE *> &outputs_in,
             std::vector<std::string> *batch_outputs_in = nullptr)
            : canonical_names(canonical_names_in), append_name(append_name_in),
              include_trivial(include_trivial_in), sink_specs(sink_specs_in), outputs(outputs_in),
              batch_outputs(batch_outputs_in)
        {
            certificate.include_trivial = include_trivial;
            certificate.signed_endpoints = true;
            certificate.canonical_names = canonical_names;
            certificate.sinks.reserve(sink_specs.size());
            for (const auto &sink : sink_specs)
            {
                certificate.sinks.push_back({sink.selection, 0u});
            }
            row_buffer.reserve(256u);
        }

        bool any_sink_keeps(StrengthClass strength) const
        {
            for (const auto &sink : sink_specs)
            {
                if (selection_keeps(sink.selection, strength))
                    return true;
            }
            return false;
        }

        // rows come sorted by left name, often repeated, so cache the last written names
        void append_cached_endpoint(NameId id, char sign, std::uint64_t &cached_id,
                                    std::string &cached)
        {
            if (id != cached_id)
            {
                cached.clear();
                append_name(id, cached);
                if (cached.empty())
                    writer_fail("empty mapped endpoint name");
                cached_id = id;
            }
            row_buffer += cached;
            row_buffer.push_back(sign);
        }

        void append_endpoint(NameId id, char sign)
        {
            const std::size_t begin = row_buffer.size();
            append_name(id, row_buffer);
            if (row_buffer.size() == begin)
            {
                writer_fail("empty mapped endpoint name");
            }
            row_buffer.push_back(sign);
        }

        void append_endpoint(NameId id, bool reverse) { append_endpoint(id, reverse ? '-' : '+'); }

        void append_rank(NameId id)
        {
            row_buffer.push_back('@');
            row_buffer += std::to_string(id);
        }

        void append_endpoint_range(NameId first, NameId last, char reverse)
        {
            append_rank(first);
            row_buffer.push_back(':');
            append_endpoint(first, reverse);
            row_buffer += "..";
            append_rank(last);
            row_buffer.push_back(':');
            append_endpoint(last, reverse);
        }

        void append_group_separator(bool &first_token)
        {
            if (first_token)
            {
                first_token = false;
            }
            else
            {
                row_buffer.push_back(',');
            }
        }

        bool append_numeric_endpoint_group(const std::vector<NameId> &ids, char reverse)
        {
            constexpr std::size_t maximum_numeric_sort = 1000000u;
            if (ids.size() > maximum_numeric_sort)
                return false;
            struct NumericEndpoint
            {
                std::uint64_t value = 0u;
                NameId id = 0u;
            };
            std::vector<NumericEndpoint> numeric;
            numeric.reserve(ids.size());
            std::string rendered;
            for (NameId id : ids)
            {
                rendered.clear();
                append_name(id, rendered);
                if (rendered.empty())
                    return false;
                if (rendered.size() > 1u && rendered.front() == '0')
                {
                    return false;
                }
                std::uint64_t value = 0u;
                const auto parsed =
                    std::from_chars(rendered.data(), rendered.data() + rendered.size(), value);
                if (parsed.ec != std::errc{} || parsed.ptr != rendered.data() + rendered.size() ||
                    std::to_string(value) != rendered)
                {
                    return false;
                }
                numeric.push_back({value, id});
            }
            std::sort(numeric.begin(), numeric.end(),
                      [](const NumericEndpoint &left, const NumericEndpoint &right)
                      { return left.value < right.value; });
            for (std::size_t index = 1u; index != numeric.size(); ++index)
            {
                if (numeric[index - 1u].value == numeric[index].value)
                {
                    return false;
                }
            }

            constexpr std::size_t minimum_progression = 4u;
            bool first_token = true;
            auto append_value = [&](std::uint64_t value)
            {
                row_buffer += std::to_string(value);
                row_buffer.push_back(reverse);
            };

            std::size_t index = 0u;
            while (index != numeric.size())
            {
                std::size_t end = index + 1u;
                std::uint64_t step = 0u;
                if (index + 1u < numeric.size())
                {
                    step = numeric[index + 1u].value - numeric[index].value;
                    if (step != 0u)
                    {
                        end = index + 2u;
                        while (end != numeric.size() &&
                               numeric[end].value - numeric[end - 1u].value == step)
                        {
                            ++end;
                        }
                    }
                }
                const std::size_t run = end - index;
                if (step != 0u && run >= minimum_progression)
                {
                    append_group_separator(first_token);
                    append_value(numeric[index].value);
                    row_buffer += "..";
                    append_value(numeric[end - 1u].value);
                    if (step != 1u)
                    {
                        row_buffer.push_back('/');
                        row_buffer += std::to_string(step);
                    }
                    index = end;
                }
                else
                {
                    append_group_separator(first_token);
                    append_value(numeric[index].value);
                    ++index;
                }
            }
            return true;
        }

        void append_endpoint_group_explicit(const std::vector<NameId> &ids, char reverse)
        {
            constexpr std::size_t minimum_range = 4u;
            if (!canonical_endpoint_ranges_only && ids.size() >= minimum_range &&
                append_numeric_endpoint_group(ids, reverse))
            {
                return;
            }
            bool first_token = true;
            std::size_t index = 0u;
            while (index != ids.size())
            {
                std::size_t end = index + 1u;
                while (end != ids.size() && ids[end] == ids[end - 1u] + 1u)
                {
                    ++end;
                }
                const std::size_t run = end - index;
                if (run >= minimum_range)
                {
                    append_group_separator(first_token);
                    append_endpoint_range(ids[index], ids[end - 1u], reverse);
                }
                else
                {
                    for (std::size_t offset = index; offset != end; ++offset)
                    {
                        append_group_separator(first_token);
                        append_endpoint(ids[offset], reverse);
                    }
                }
                index = end;
            }
        }

        void append_all_except_group(const std::vector<NameId> &ids, bool reverse)
        {
            std::vector<NameId> excluded;
            const std::uint64_t total = canonical_names;
            if (total > static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u)
            {
                writer_fail("canonical namespace exceeds endpoint id width");
            }
            excluded.reserve(static_cast<std::size_t>(total - ids.size()));
            std::size_t present = 0u;
            for (std::uint64_t value = 0u; value != total; ++value)
            {
                const NameId id = static_cast<NameId>(value);
                if (present != ids.size() && ids[present] == id)
                {
                    ++present;
                }
                else
                {
                    excluded.push_back(id);
                }
            }
            if (present != ids.size())
                writer_fail("unsorted endpoint group for complement");
            row_buffer += reverse ? "all-" : "all+";
            if (!excluded.empty())
            {
                row_buffer += "_except(";
                append_endpoint_group_explicit(excluded, reverse ? '-' : '+');
                row_buffer.push_back(')');
            }
        }

        void append_endpoint_group(const std::vector<NameId> &ids, bool reverse = false)
        {
            if (ids.empty())
                return;
            append_endpoint_group_explicit(ids, reverse ? '-' : '+');
        }

        // endpoints are grouped by sign, in order '.', '+', '-' (only for display)
        void append_signed_endpoint_group(const std::vector<NameId> &ids,
                                          const std::vector<std::uint8_t> &signs)
        {
            if (ids.empty())
                return;
            if (ids.size() == 1u)
            {
                // Only one endpoint on this side, so reuse the name the previous row wrote
                append_cached_endpoint(ids.front(), sign_char(signs.front()), cached_left_id,
                                       cached_left_name);
                return;
            }
            bool first_token = true;
            for (const std::uint8_t sign : {std::uint8_t{2u}, std::uint8_t{0u}, std::uint8_t{1u}})
            {
                signed_group_scratch.clear();
                for (std::size_t i = 0; i != ids.size(); ++i)
                    if (signs[i] == sign)
                        signed_group_scratch.push_back(ids[i]);
                if (signed_group_scratch.empty())
                    continue;
                append_group_separator(first_token);
                append_endpoint_group_explicit(signed_group_scratch, sign_char(sign));
            }
        }

        void validate_signed_group(const std::vector<NameId> &ids,
                                   const std::vector<std::uint8_t> &signs,
                                   bool allow_both_sides) const
        {
            if (signs.size() != ids.size())
                writer_fail("signed factor endpoint signs");
            for (std::size_t i = 0; i != ids.size(); ++i)
            {
                if (signs[i] > 2u)
                    writer_fail("signed factor endpoint sign");
                if (i == 0u)
                    continue;
                if (ids[i - 1u] > ids[i] ||
                    (ids[i - 1u] == ids[i] &&
                     (!allow_both_sides || signs[i - 1u] >= signs[i] || signs[i] == 2u)))
                    writer_fail("signed factor endpoint order");
            }
        }

        void add_strength_counts(StrengthClass strength, std::uint64_t amount)
        {
            add_count(certificate.input_pairs, amount, "input pair");
            switch (strength)
            {
            case StrengthClass::Iso:
                add_count(certificate.iso_pairs, amount, "isobubble pair");
                break;
            case StrengthClass::Allo:
                add_count(certificate.allo_pairs, amount, "allobubble pair");
                break;
            case StrengthClass::Unknown:
                add_count(certificate.unknown_pairs, amount, "unknown pair");
                break;
            }
        }

        void add_rendered_strength_counts(StrengthClass strength, std::uint64_t amount)
        {
            add_count(certificate.rendered_pairs, amount, "rendered pair");
            switch (strength)
            {
            case StrengthClass::Iso:
                add_count(certificate.rendered_iso_pairs, amount, "rendered isobubble pair");
                break;
            case StrengthClass::Allo:
                add_count(certificate.rendered_allo_pairs, amount, "rendered allobubble pair");
                break;
            case StrengthClass::Unknown:
                add_count(certificate.rendered_unknown_pairs, amount, "rendered unknown pair");
                break;
            }
        }

        static bool sorted_unique_names(const std::vector<NameId> &ids)
        {
            for (std::size_t index = 1u; index < ids.size(); ++index)
            {
                if (ids[index - 1u] >= ids[index])
                    return false;
            }
            return true;
        }

        static std::uint64_t choose_two_checked(std::uint64_t n)
        {
            if (n < 2u)
                return 0u;
            if (n > std::numeric_limits<std::uint64_t>::max() / (n - 1u))
            {
                writer_fail("clique represented pair count overflow");
            }
            return (n * (n - 1u)) / 2u;
        }

        static std::uint64_t multiply_checked(std::uint64_t left, std::uint64_t right)
        {
            if (left != 0u && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                writer_fail("bipartite represented pair count overflow");
            }
            return left * right;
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
            // rows are sorted by (first, second, sign byte) with first < second.
            // Directed superbubble rows are (source, sink), so first may be bigger
            if (row.first == row.second || row.first_reverse || row.second_reverse ||
                !signed_endpoints::valid_row_signs(row.signs))
                writer_fail("signed TSV row endpoints");
            if (row.first > row.second && (row.topology_mask != TopologySuperbubble ||
                                           (row.nontrivial_topology_mask &
                                            static_cast<std::uint8_t>(~TopologySuperbubble)) != 0u))
                writer_fail("signed TSV row with first > second is not a superbubble");
            if (have_previous &&
                !(previous_key < key || (previous_key == key && previous_signs < row.signs)))
                writer_fail("signed TSV row order");
            previous_signs = row.signs;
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
            add_strength_counts(row.strength, 1u);

            const std::uint8_t topology =
                include_trivial ? row.topology_mask : row.nontrivial_topology_mask;
            const bool render = topology != 0u;
            if (render)
            {
                add_rendered_strength_counts(row.strength, 1u);
            }

            // Check and count every row, but only format the rows that some output keeps
            if (render && any_sink_keeps(row.strength))
            {
                row_buffer.clear();
                row_buffer += "pair";
                row_buffer.push_back('	');
                {
                    const bool dot = signed_endpoints::row_sides(row.signs) == 0u;
                    if (dot)
                        increment(certificate.unsigned_placeholder_rows, "placeholder row");
                    const char first_sign = dot                                            ? '.'
                                            : signed_endpoints::row_first_minus(row.signs) ? '-'
                                                                                           : '+';
                    const char second_sign = dot                                             ? '.'
                                             : signed_endpoints::row_second_minus(row.signs) ? '-'
                                                                                             : '+';
                    append_cached_endpoint(row.first, first_sign, cached_left_id, cached_left_name);
                    row_buffer.push_back('	');
                    append_cached_endpoint(row.second, second_sign, cached_right_id,
                                           cached_right_name);
                }
                row_buffer.push_back('	');
                append_topology(row_buffer, topology);
                row_buffer.push_back('\t');
                row_buffer += rendered_strength;
                row_buffer.push_back('\t');
                row_buffer += "1";
                row_buffer.push_back('\n');

                for (std::size_t index = 0; index != sink_specs.size(); ++index)
                {
                    if (!selection_keeps(sink_specs[index].selection, row.strength))
                    {
                        continue;
                    }
                    if (batch_outputs != nullptr)
                        batch_outputs->at(index).append(row_buffer);
                    else
                        write_all(outputs[index], row_buffer.data(), row_buffer.size());
                    add_count(certificate.sinks[index].emitted_pairs, 1u, "emitted pair");
                    if (endpoints != nullptr)
                    {
                        endpoints->mark(row.first);
                        endpoints->mark(row.second);
                    }
                }
            }

            if (!have_previous)
                first_key = key;
            previous_key = key;
            have_previous = true;
        }

        void push_factor(const PartitionAllFactorRow &row)
        {
            if (finished)
                writer_fail("factor push after finalization");
            constexpr std::size_t reusable_endpoint_limit = 64u;
            std::vector<NameId> large_left;
            std::vector<NameId> large_right;
            auto &left_endpoints =
                row.left.size() <= reusable_endpoint_limit ? factor_left_scratch : large_left;
            auto &right_endpoints =
                row.right.size() <= reusable_endpoint_limit ? factor_right_scratch : large_right;
            left_endpoints = row.left;
            right_endpoints = row.right;
            const bool excluded = row.kind == PartitionAllFactorKind::Exclude;
            // a group may list both sides of one name. Factor rows never have a direction
            validate_signed_group(left_endpoints, row.left_signs, true);
            validate_signed_group(right_endpoints, row.right_signs, true);
            if (row.left_reverse || row.right_reverse)
                writer_fail("signed factor row orientation");
            if ((!excluded && row.represented_pairs == 0u) ||
                (excluded && row.represented_pairs != 0u) ||
                (!excluded && row.topology_mask == 0u) || (excluded && row.topology_mask != 0u) ||
                (row.topology_mask & static_cast<std::uint8_t>(~writer_allowed_topology_mask)) !=
                    0u ||
                (row.nontrivial_topology_mask &
                 static_cast<std::uint8_t>(~writer_allowed_topology_mask)) != 0u ||
                (row.nontrivial_topology_mask & static_cast<std::uint8_t>(~row.topology_mask)) !=
                    0u)
            {
                writer_fail("factor row");
            }
            // both sides of one name in a clique are not a pair, so fewer than C(n, 2) pairs
            std::uint64_t same_name_sides = 0u;
            for (std::size_t i = 1u; i < left_endpoints.size(); ++i)
                same_name_sides += left_endpoints[i] == left_endpoints[i - 1u];
            for (NameId id : left_endpoints)
            {
                if (id >= canonical_names)
                    writer_fail("factor left endpoint");
            }
            for (NameId id : right_endpoints)
            {
                if (id >= canonical_names)
                    writer_fail("factor right endpoint");
            }
            if (row.kind == PartitionAllFactorKind::Clique ||
                row.kind == PartitionAllFactorKind::CliqueExcept)
            {
                const std::uint64_t maximum =
                    choose_two_checked(left_endpoints.size()) - same_name_sides;
                if (!right_endpoints.empty() || left_endpoints.size() < 2u ||
                    (row.kind == PartitionAllFactorKind::Clique &&
                     row.represented_pairs != maximum) ||
                    (row.kind == PartitionAllFactorKind::CliqueExcept &&
                     (row.represented_pairs == 0u || row.represented_pairs > maximum)))
                {
                    writer_fail("clique factor row shape (kind " +
                                std::to_string(static_cast<unsigned>(row.kind)) + ", endpoints " +
                                std::to_string(left_endpoints.size()) + ", right " +
                                std::to_string(right_endpoints.size()) + ", represented " +
                                std::to_string(row.represented_pairs) + ", maximum " +
                                std::to_string(maximum) + ")");
                }
            }
            else if (row.kind == PartitionAllFactorKind::Bipartite ||
                     row.kind == PartitionAllFactorKind::BipartiteExcept)
            {
                // a name may be on both sides with different signs, and those cross pairs don't count
                std::uint64_t same_name_cross = 0u;
                {
                    std::size_t left = 0u, right = 0u;
                    while (left != left_endpoints.size() && right != right_endpoints.size())
                    {
                        if (left_endpoints[left] < right_endpoints[right])
                        {
                            ++left;
                            continue;
                        }
                        if (right_endpoints[right] < left_endpoints[left])
                        {
                            ++right;
                            continue;
                        }
                        const NameId name = left_endpoints[left];
                        std::size_t left_end = left, right_end = right;
                        while (left_end != left_endpoints.size() &&
                               left_endpoints[left_end] == name)
                            ++left_end;
                        while (right_end != right_endpoints.size() &&
                               right_endpoints[right_end] == name)
                            ++right_end;
                        for (std::size_t i = left; i != left_end; ++i)
                            for (std::size_t j = right; j != right_end; ++j)
                                if (row.left_signs[i] == row.right_signs[j] ||
                                    row.left_signs[i] == 2u)
                                    writer_fail("overlapping bipartite endpoint groups");
                        same_name_cross +=
                            static_cast<std::uint64_t>(left_end - left) * (right_end - right);
                        left = left_end;
                        right = right_end;
                    }
                }
                const std::uint64_t maximum =
                    multiply_checked(left_endpoints.size(), right_endpoints.size()) -
                    same_name_cross;
                if (left_endpoints.empty() || right_endpoints.empty() ||
                    (row.kind == PartitionAllFactorKind::Bipartite &&
                     row.represented_pairs != maximum) ||
                    (row.kind == PartitionAllFactorKind::BipartiteExcept &&
                     (row.represented_pairs == 0u || row.represented_pairs > maximum)))
                {
                    writer_fail("bipartite factor row shape");
                }
            }
            else if (row.kind == PartitionAllFactorKind::Exception ||
                     row.kind == PartitionAllFactorKind::Exclude)
            {
                if (left_endpoints.size() != 1u || right_endpoints.size() != 1u ||
                    left_endpoints.front() == right_endpoints.front() ||
                    (row.kind == PartitionAllFactorKind::Exception &&
                     row.represented_pairs != 1u) ||
                    (row.kind == PartitionAllFactorKind::Exclude && row.represented_pairs != 0u))
                {
                    writer_fail("exception factor row shape");
                }
            }
            else
            {
                writer_fail("factor kind");
            }

            const char *rendered_strength = strength_name(row.strength);
            if (!excluded)
            {
                add_strength_counts(row.strength, row.represented_pairs);
            }
            const std::uint8_t topology =
                include_trivial ? row.topology_mask : row.nontrivial_topology_mask;
            const bool render = !excluded && topology != 0u;
            if (render)
            {
                add_rendered_strength_counts(row.strength, row.represented_pairs);
            }
            if (render && any_sink_keeps(row.strength))
            {
                row_buffer.clear();
                row_buffer += factor_kind_name(row.kind);
                row_buffer.push_back('\t');
                if (std::all_of(row.left_signs.begin(), row.left_signs.end(),
                                [](auto v) { return v == 2u; }) &&
                    std::all_of(row.right_signs.begin(), row.right_signs.end(),
                                [](auto v) { return v == 2u; }))
                    increment(certificate.unsigned_placeholder_rows, "placeholder row");
                append_signed_endpoint_group(left_endpoints, row.left_signs);
                row_buffer.push_back('\t');
                append_signed_endpoint_group(right_endpoints, row.right_signs);
                row_buffer.push_back('\t');
                if (excluded)
                    row_buffer += "excluded";
                else
                    append_topology(row_buffer, topology);
                row_buffer.push_back('\t');
                row_buffer += rendered_strength;
                row_buffer.push_back('\t');
                row_buffer += std::to_string(row.represented_pairs);
                row_buffer.push_back('\n');

                for (std::size_t index = 0u; index != sink_specs.size(); ++index)
                {
                    if (!excluded && !selection_keeps(sink_specs[index].selection, row.strength))
                    {
                        continue;
                    }
                    if (batch_outputs != nullptr)
                        (*batch_outputs)[index].append(row_buffer);
                    else
                        write_all(outputs[index], row_buffer.data(), row_buffer.size());
                    add_count(certificate.sinks[index].emitted_pairs, row.represented_pairs,
                              "emitted pair");
                    if (endpoints != nullptr)
                    {
                        for (const NameId id : left_endpoints)
                            endpoints->mark(id);
                        for (const NameId id : right_endpoints)
                            endpoints->mark(id);
                    }
                }
            }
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
                if (batch_outputs == nullptr &&
                    (std::fflush(outputs[index]) != 0 || std::ferror(outputs[index]) != 0))
                {
                    writer_fail("failed while finalizing TSV output");
                }
            }
            finished = true;
        }

        std::uint64_t canonical_names = 0u;
        const PartitionAllNameAppender &append_name;
        bool include_trivial = false;
        bool canonical_endpoint_ranges_only = false;
        std::uint8_t previous_signs = 0u;
        std::vector<NameId> signed_group_scratch;
        const std::vector<PartitionAllStreamSinkSpec> &sink_specs;
        const std::vector<std::FILE *> &outputs;
        std::vector<std::string> *batch_outputs = nullptr;
        PartitionAllEndpointSet *endpoints = nullptr; // only with a single output
        PartitionAllStreamCertificate certificate;
        std::string row_buffer;
        std::uint64_t cached_left_id = ~std::uint64_t{0}; // this start value is never a real NameId
        std::uint64_t cached_right_id = ~std::uint64_t{0};
        std::string cached_left_name;
        std::string cached_right_name;
        std::vector<NameId> factor_left_scratch;
        std::vector<NameId> factor_right_scratch;
        PartitionAllOrientedKey previous_key{};
        PartitionAllOrientedKey first_key{};
        bool allow_batch_pairs = false;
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
        if (implementation_->batch_outputs != nullptr && !implementation_->allow_batch_pairs)
            writer_fail("ordered pair row in independent factor batch");
        implementation_->push(row);
    }

    void PartitionAllStreamWriter::push_factor(const PartitionAllFactorRow &row)
    {
        if (implementation_ == nullptr)
        {
            writer_fail("detached stream writer");
        }
        implementation_->push_factor(row);
    }

    void PartitionAllStreamWriter::use_canonical_endpoint_ranges_only()
    {
        if (!implementation_ || implementation_->finished ||
            implementation_->certificate.input_pairs)
            writer_fail("endpoint range policy after output started");
        implementation_->canonical_endpoint_ranges_only = true;
    }

    void PartitionAllStreamWriter::factor_batches(
        std::uint64_t count, std::uint32_t workers,
        const std::function<void(std::uint64_t, PartitionAllStreamWriter &)> &producer)
    {
        run_batches(count, workers, producer, false);
    }

    void PartitionAllStreamWriter::ordered_row_batches(
        std::uint64_t count, std::uint32_t workers,
        const std::function<void(std::uint64_t, PartitionAllStreamWriter &)> &producer)
    {
        run_batches(count, workers, producer, true);
    }

    void PartitionAllStreamWriter::run_batches(
        std::uint64_t count, std::uint32_t workers,
        const std::function<void(std::uint64_t, PartitionAllStreamWriter &)> &producer,
        bool ordered_pairs)
    {
        if (!implementation_ || implementation_->finished || !producer || workers == 0u ||
            implementation_->batch_outputs != nullptr)
            writer_fail("factor batch binding");
        if (count == 0u)
            return;
        if (workers == 1u || count == 1u)
        {
            for (std::uint64_t i = 0; i < count; ++i)
                producer(i, *this);
            return;
        }
        auto &target = *implementation_;
        const auto producers =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(workers - 1u, count));
        struct Product
        {
            std::vector<std::string> bytes;
            PartitionAllStreamCertificate certificate;
            PartitionAllOrientedKey first{}, last{};
            bool has_pairs = false;
            bool ready = false;
        };
        std::vector<Product> ring(producers * 2u);
        std::mutex mutex;
        std::condition_variable changed;
        std::uint64_t next = 0u, consumed = 0u;
        bool stop = false;
        std::exception_ptr error;
        const auto work = [&]
        {
            try
            {
                while (true)
                {
                    std::uint64_t ordinal;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        changed.wait(
                            lock,
                            [&] { return stop || next == count || next - consumed < ring.size(); });
                        if (stop || next == count)
                            return;
                        ordinal = next++;
                    }
                    Product product;
                    product.bytes.resize(target.sink_specs.size());
                    Impl local(target.canonical_names, target.append_name, target.include_trivial,
                               target.sink_specs, target.outputs, &product.bytes);
                    local.allow_batch_pairs = ordered_pairs;
                    local.canonical_endpoint_ranges_only = target.canonical_endpoint_ranges_only;
                    local.endpoints = target.endpoints;
                    PartitionAllStreamWriter writer(&local);
                    producer(ordinal, writer);
                    local.finish();
                    product.certificate = std::move(local.certificate);
                    product.has_pairs = local.have_previous;
                    product.first = local.first_key;
                    product.last = local.previous_key;
                    product.ready = true;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        ring[ordinal % ring.size()] = std::move(product);
                    }
                    changed.notify_all();
                }
            }
            catch (...)
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error)
                    error = std::current_exception();
                stop = true;
                changed.notify_all();
            }
        };
        std::vector<std::thread> pool;
        try
        {
            for (unsigned i = 0; i < producers; ++i)
                pool.emplace_back(work);
            for (std::uint64_t ordinal = 0; ordinal < count; ++ordinal)
            {
                Product product;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] { return stop || ring[ordinal % ring.size()].ready; });
                    if (stop)
                        break;
                    auto &slot = ring[ordinal % ring.size()];
                    product = std::move(slot);
                    slot.ready = false;
                    consumed = ordinal + 1u;
                }
                changed.notify_all();
                const auto &c = product.certificate;
                if (product.has_pairs)
                {
                    if (!ordered_pairs ||
                        (target.have_previous && !(target.previous_key < product.first)))
                        writer_fail("ordered pair key across batch boundary");
                    if (!target.have_previous)
                        target.first_key = product.first;
                    target.previous_key = product.last;
                    target.have_previous = true;
                }
                if (c.canonical_names != target.canonical_names ||
                    c.include_trivial != target.include_trivial || !c.signed_endpoints ||
                    c.sinks.size() != target.sink_specs.size())
                    writer_fail("factor batch certificate binding");
                add_count(target.certificate.unsigned_placeholder_rows, c.unsigned_placeholder_rows,
                          "factor batch");
                for (auto field : {&PartitionAllStreamCertificate::input_pairs,
                                   &PartitionAllStreamCertificate::iso_pairs,
                                   &PartitionAllStreamCertificate::allo_pairs,
                                   &PartitionAllStreamCertificate::unknown_pairs,
                                   &PartitionAllStreamCertificate::rendered_pairs,
                                   &PartitionAllStreamCertificate::rendered_iso_pairs,
                                   &PartitionAllStreamCertificate::rendered_allo_pairs,
                                   &PartitionAllStreamCertificate::rendered_unknown_pairs})
                    add_count(target.certificate.*field, c.*field, "factor batch");
                for (std::size_t i = 0; i < c.sinks.size(); ++i)
                {
                    if (c.sinks[i].selection != target.sink_specs[i].selection)
                        writer_fail("factor batch selection");
                    write_all(target.outputs[i], product.bytes[i].data(), product.bytes[i].size());
                    add_count(target.certificate.sinks[i].emitted_pairs, c.sinks[i].emitted_pairs,
                              "factor batch sink");
                }
            }
        }
        catch (...)
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            changed.notify_all();
            for (auto &thread : pool)
                thread.join();
            throw;
        }
        for (auto &thread : pool)
            thread.join();
        if (error)
            std::rethrow_exception(error);
    }

    namespace
    {
        std::optional<std::string> g_endpoint_haplotypes_request;
    }

    EndpointHaplotypesRequest::EndpointHaplotypesRequest(std::string path)
    {
        if (path.empty())
            writer_fail("empty endpoint haplotypes path");
        had_previous_ = g_endpoint_haplotypes_request.has_value();
        if (had_previous_)
            previous_ = *g_endpoint_haplotypes_request;
        g_endpoint_haplotypes_request = std::move(path);
    }

    EndpointHaplotypesRequest::~EndpointHaplotypesRequest()
    {
        if (had_previous_)
            g_endpoint_haplotypes_request = previous_;
        else
            g_endpoint_haplotypes_request.reset();
    }

    const std::string *requested_endpoint_haplotypes_path() noexcept
    {
        return g_endpoint_haplotypes_request ? &*g_endpoint_haplotypes_request : nullptr;
    }

    void write_endpoint_haplotypes_header(std::FILE *output, const std::vector<std::string> *names,
                                          std::uint64_t carriers)
    {
        if (names != nullptr && names->size() != carriers)
            writer_fail("endpoint haplotype names binding");
        std::string buffer = "#haplotypes\t" + std::to_string(carriers) + "\n";
        for (std::uint64_t index = 0u; index != carriers; ++index)
        {
            buffer += "#haplotype\t";
            buffer += std::to_string(index);
            buffer.push_back('\t');
            if (names != nullptr)
                append_field(buffer, (*names)[static_cast<std::size_t>(index)]);
            else
                buffer += "unnamed:" + std::to_string(index);
            buffer.push_back('\n');
            if (buffer.size() >= (1u << 16u))
            {
                write_all(output, buffer.data(), buffer.size());
                buffer.clear();
            }
        }
        buffer += "segment\thaplotypes\n";
        write_all(output, buffer.data(), buffer.size());
    }

    void write_empty_haplotype_selection_atomic(CompactSelection selection,
                                                const std::string &output_path)
    {
        if (selection != CompactSelection::Iso && selection != CompactSelection::Allo)
            writer_fail("empty haplotype projection requires isobubble or allobubble");
        validate_sinks({{selection, output_path}});
        const auto write_tsv = [&]
        {
            atomic_output::write_file(
                output_path, output_description(selection), [](std::FILE *output)
                { write_all(output, active_tsv_header(), active_tsv_header_size()); });
        };
        const std::string *side = requested_endpoint_haplotypes_path();
        if (side == nullptr)
        {
            write_tsv();
            return;
        }
        if (*side == output_path)
            writer_fail("endpoint haplotypes side file aliases the TSV");
        // no eligible haplotype, so write "#haplotypes 0" and no rows
        atomic_output::write_file(*side, "endpoint haplotypes TSV output",
                                  [&](std::FILE *output)
                                  {
                                      write_tsv();
                                      write_endpoint_haplotypes_header(output, nullptr, 0u);
                                  });
    }

    PartitionAllEndpointSet::PartitionAllEndpointSet(std::uint64_t canonical_names)
        : names_(canonical_names),
          words_(static_cast<std::size_t>(canonical_names / 64u + (canonical_names % 64u != 0u)),
                 0u)
    {
    }

    PartitionAllStreamCertificate write_partition_all_streams_atomic_mapped(
        const std::vector<PartitionAllStreamSinkSpec> &sinks, std::uint64_t canonical_names,
        const PartitionAllNameAppender &append_name, bool include_trivial,
        const PartitionAllRowStream &producer, PartitionAllEndpointSet *endpoints,
        const PartitionAllRowsFinished &rows_finished)
    {
        validate_sinks(sinks);
        if (endpoints != nullptr &&
            (sinks.size() != 1u || endpoints->canonical_names() != canonical_names))
            writer_fail("endpoint set binding (one sink, one bit per canonical name)");
        if (rows_finished && endpoints == nullptr)
            writer_fail("rows-finished callback without endpoint set");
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
                    write_all(output, active_tsv_header(), active_tsv_header_size());
                }

                PartitionAllStreamWriter::Impl implementation(canonical_names, append_name,
                                                              include_trivial, sinks, outputs);
                implementation.endpoints = endpoints;
                PartitionAllStreamWriter writer(&implementation);
                increment(producer_invocations, "producer invocation");
                if (producer_invocations != 1u)
                {
                    writer_fail("producer invoked more than once");
                }
                producer(writer);
                implementation.finish();
                result = implementation.certificate;
                if (rows_finished)
                    rows_finished(*endpoints);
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
