// Answers a query on a saved .spqri index. It fills the top view from the stored SPQR trees and writes the
// bubbles from it.

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "util/top_view.hpp"
#include "util/index_haplotypes.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/all_output.hpp"
#include "util/spqr_partition_strict_reload.hpp"
#include "util/all_topology.hpp"
#include "util/safe_files.hpp"

// Reloads the saved bubble tables of a partitioned index and builds the minimal pairs
// (see --minimality) from them.
namespace haplobubble
{
    namespace
    {

        namespace tv = spqr_partition_index::top_view;
        namespace hp = spqr_partition_index::haplotype_postings;

        [[noreturn]] void fail(const std::string &detail)
        {
            throw std::runtime_error("invalid partitioned TOPVIEW reload: " + detail);
        }

        void add(std::uint64_t &value, std::uint64_t increment, const char *detail)
        {
            if (increment > std::numeric_limits<std::uint64_t>::max() - value)
            {
                throw std::overflow_error(detail);
            }
            value += increment;
        }

        void validate_selection(CompactSelection selection)
        {
            if (selection != CompactSelection::All && selection != CompactSelection::Iso &&
                selection != CompactSelection::Allo)
            {
                fail("selection");
            }
        }

        void append_escaped(std::string &output, std::string_view value)
        {
            if (value.empty())
                fail("empty canonical name");
            for (const char ch : value)
            {
                if (ch == 9)
                {
                    output.push_back(92);
                    output.push_back(116);
                }
                else if (ch == 10)
                {
                    output.push_back(92);
                    output.push_back(110);
                }
                else if (ch == 13)
                {
                    output.push_back(92);
                    output.push_back(114);
                }
                else if (ch == 92)
                {
                    output.push_back(92);
                    output.push_back(92);
                }
                else
                    output.push_back(ch);
            }
        }

        std::string_view rendered_name(const spqr_partition_index::BorrowedGlobalNodeName &name,
                                       std::array<char, 20> &storage)
        {
            if (name.is_string())
                return name.string_view_value();
            const auto encoded = std::to_chars(storage.data(), storage.data() + storage.size(),
                                               name.numeric_value());
            if (encoded.ec != std::errc{})
                fail("numeric canonical name");
            return {storage.data(), static_cast<std::size_t>(encoded.ptr - storage.data())};
        }

        bool rendered_less(const spqr_partition_index::BorrowedGlobalNodeName &left,
                           const spqr_partition_index::BorrowedGlobalNodeName &right)
        {
            std::array<char, 20> left_storage{};
            std::array<char, 20> right_storage{};
            return rendered_name(left, left_storage) < rendered_name(right, right_storage);
        }

        struct BoundTopViews
        {
            spqr_partition_index::MappedOuterV4Index outer;
            hp::View postings;
            spqr_partition_index::MappedGlobalNodeNamesView names;
            std::vector<tv::MappedTopView> views;
            std::uint64_t canonical_names = 0u;
        };

        BoundTopViews bind_top_views(const std::string &path)
        {
            BoundTopViews result;
            result.outer = spqr_partition_index::MappedOuterV4Index(path);
            if (!result.outer.valid() || result.outer.shard_count() == 0u ||
                result.outer.global_counts().nodes == 0u)
            {
                fail("empty outer-v4 index");
            }

            result.postings = hp::bind_unique(result.outer);
            if (!result.postings.valid() ||
                result.postings.counts().graph_nodes != result.outer.global_counts().nodes ||
                !result.postings.has_exact_payload_fingerprints() ||
                !result.postings.has_canonical_name_union() ||
                !result.postings.topology_validated())
            {
                fail("haplotype postings binding");
            }
            const auto *names_section = result.outer.find_unique_section(
                spqr_partition_index::global_node_names_section_type);
            if (names_section == nullptr)
                fail("missing GLOBNAME section");
            result.names = spqr_partition_index::MappedGlobalNodeNamesView::bind_shallow(
                result.outer.section_payload(*names_section));
            if (!result.names.valid() || result.names.count() != result.outer.global_counts().nodes)
            {
                fail("GLOBNAME binding");
            }

            const std::uint64_t shard_count = result.outer.shard_count();
            std::vector<const spqr_partition_index::MappedOuterV4Index::MappedSection *> sections(
                static_cast<std::size_t>(shard_count), nullptr);
            for (const auto &section : result.outer.sections())
            {
                if (section.descriptor.type != tv::top_view_section_type)
                    continue;
                const auto payload = result.outer.section_payload(section);
                const auto header = tv::peek_header({payload.data, payload.size});
                if (header.shard_index >= shard_count)
                {
                    fail("TOPVIEW shard index outside outer catalogue");
                }
                auto *&slot = sections[static_cast<std::size_t>(header.shard_index)];
                if (slot != nullptr)
                    fail("duplicate TOPVIEW section for shard");
                slot = &section;
                if (result.canonical_names == 0u)
                {
                    result.canonical_names = header.canonical_name_count;
                }
                else if (result.canonical_names != header.canonical_name_count)
                {
                    fail("mixed TOPVIEW canonical name domains");
                }
            }
            if (result.canonical_names == 0u ||
                result.canonical_names >
                    static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u)
            {
                fail("TOPVIEW canonical name count");
            }

            result.views.reserve(static_cast<std::size_t>(shard_count));
            for (std::uint64_t shard_index = 0u; shard_index != shard_count; ++shard_index)
            {
                const auto *section = sections[static_cast<std::size_t>(shard_index)];
                if (section == nullptr)
                {
                    fail("missing required TOPVIEW section for shard " +
                         std::to_string(shard_index) + "; rebuild the .spqri with TOPVIEW");
                }
                const auto &shard = result.outer.shard(shard_index);
                const auto payload = result.outer.section_payload(*section);
                tv::ExpectedBindings expected;
                expected.shard_index = shard_index;
                expected.shard_offset = shard.descriptor.offset;
                expected.shard_size = shard.descriptor.size;
                expected.global_node_count = result.outer.global_counts().nodes;
                expected.shard_node_count = shard.descriptor.counts.nodes;
                expected.canonical_name_count = result.canonical_names;
                expected.node_namespace_fingerprint = result.postings.header().globname_fingerprint;
                result.views.push_back(
                    tv::MappedTopView::bind({payload.data, payload.size}, expected));
            }
            return result;
        }

        struct CachedProfile
        {
            static constexpr std::uint32_t uninitialized =
                std::numeric_limits<std::uint32_t>::max();
            std::uint32_t direct_id = uninitialized;
            std::uint32_t union_index = uninitialized;
        };

        class TopViewNamespace
        {
          public:
            TopViewNamespace(const std::vector<tv::MappedTopView> &views,
                             const spqr_partition_index::MappedGlobalNodeNamesView &names,
                             const hp::View &postings,
                             PartitionTopViewMergeCertificate &certificate)
                : views_(views), names_(names), postings_(postings), certificate_(certificate)
            {
                if (views_.empty())
                    fail("no TOPVIEW shards");
                canonical_names_ = views_.front().header().canonical_name_count;
                validate_and_merge_atoms();
                if (!entries_.empty())
                    build_lookup();
            }

            std::uint64_t size() const noexcept { return canonical_names_; }

            void append_name(NameId id, std::string &output) const
            {
                const ReferencedAtom &referenced = entry(id);
                const auto &atom = views_[referenced.shard].atoms().at(referenced.atom);
                const auto name = names_.name(atom.representative_global_raw);
                std::array<char, 20> storage{};
                append_escaped(output, rendered_name(name, storage));
            }

            StrengthClass classify(NameId first, NameId second)
            {
                const CachedProfile left = profile(first);
                const CachedProfile right = profile(second);
                if (empty(left) || empty(right))
                    return StrengthClass::Unknown;
                if (equal(left, right))
                    return StrengthClass::Iso;
                return StrengthClass::Allo;
            }

          private:
            struct ReferencedAtom
            {
                std::uint32_t rank = tv::invalid_id;
                std::uint32_t shard = tv::invalid_id;
                std::uint64_t atom = tv::invalid_u64;
                CachedProfile profile{};
            };

            void validate_atom(const tv::MappedTopView &view, std::uint64_t ordinal,
                               const spqr_partition_index::BorrowedGlobalNodeName &expected)
            {
                const auto atoms = view.atoms();
                const auto offsets = view.alias_offsets();
                const auto aliases = view.alias_raws();
                const auto &atom = atoms.at(ordinal);
                if (atom.reserved != 0u || atom.canonical_name_rank >= canonical_names_ ||
                    atom.representative_global_raw >= names_.count() ||
                    offsets.size != atoms.size + 1u || offsets.at(0u) != 0u ||
                    offsets.at(atoms.size) != aliases.size || ordinal + 1u >= offsets.size ||
                    (ordinal != 0u &&
                     atoms.at(ordinal - 1u).canonical_name_rank >= atom.canonical_name_rank))
                {
                    fail("TOPVIEW atom binding/order");
                }
                const std::uint64_t begin = offsets.at(ordinal);
                const std::uint64_t end = offsets.at(ordinal + 1u);
                if (begin >= end || end > aliases.size ||
                    aliases.at(begin) != atom.representative_global_raw)
                {
                    fail("TOPVIEW alias span");
                }
                for (std::uint64_t index = begin; index != end; ++index)
                {
                    const std::uint64_t raw = aliases.at(index);
                    if (raw >= names_.count() || names_.name(raw) != expected ||
                        (index != begin && aliases.at(index - 1u) >= raw))
                    {
                        fail("TOPVIEW alias namespace");
                    }
                }
            }

            bool same_alias_span(std::size_t first_shard, std::uint64_t first_atom,
                                 std::size_t second_shard, std::uint64_t second_atom) const
            {
                const auto first_offsets = views_[first_shard].alias_offsets();
                const auto first_aliases = views_[first_shard].alias_raws();
                const auto second_offsets = views_[second_shard].alias_offsets();
                const auto second_aliases = views_[second_shard].alias_raws();
                const std::uint64_t first_begin = first_offsets.at(first_atom);
                const std::uint64_t first_end = first_offsets.at(first_atom + 1u);
                const std::uint64_t second_begin = second_offsets.at(second_atom);
                const std::uint64_t second_end = second_offsets.at(second_atom + 1u);
                if (first_end - first_begin != second_end - second_begin)
                    return false;
                for (std::uint64_t offset = 0u; offset != first_end - first_begin; ++offset)
                {
                    if (first_aliases.at(first_begin + offset) !=
                        second_aliases.at(second_begin + offset))
                    {
                        return false;
                    }
                }
                return true;
            }

            void validate_and_merge_atoms()
            {
                std::vector<std::uint64_t> positions(views_.size(), 0u);
                bool have_previous = false;
                std::uint32_t previous_rank = 0u;
                spqr_partition_index::BorrowedGlobalNodeName previous_name;
                while (true)
                {
                    std::uint32_t rank = tv::invalid_id;
                    for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                    {
                        const auto atoms = views_[shard].atoms();
                        if (positions[shard] < atoms.size)
                        {
                            rank = std::min(rank, atoms.at(positions[shard]).canonical_name_rank);
                        }
                    }
                    if (rank == tv::invalid_id)
                        break;
                    if (have_previous && rank <= previous_rank)
                    {
                        fail("TOPVIEW atom rank merge order");
                    }

                    bool found = false;
                    std::size_t source_shard = 0u;
                    std::uint64_t source_atom = 0u;
                    spqr_partition_index::BorrowedGlobalNodeName canonical;
                    for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                    {
                        const auto atoms = views_[shard].atoms();
                        if (positions[shard] == atoms.size ||
                            atoms.at(positions[shard]).canonical_name_rank != rank)
                        {
                            continue;
                        }
                        const std::uint64_t atom_ordinal = positions[shard];
                        const auto &atom = atoms.at(atom_ordinal);
                        const auto candidate = names_.name(atom.representative_global_raw);
                        if (!found)
                        {
                            canonical = candidate;
                            source_shard = shard;
                            source_atom = atom_ordinal;
                            found = true;
                        }
                        else if (candidate != canonical ||
                                 !same_alias_span(source_shard, source_atom, shard, atom_ordinal))
                        {
                            fail("TOPVIEW canonical atom differs across shards");
                        }
                        validate_atom(views_[shard], atom_ordinal, canonical);
                        ++positions[shard];
                        add(certificate_.atom_records, 1u, "TOPVIEW atom count overflow");
                    }
                    if (!found || (have_previous && !rendered_less(previous_name, canonical)))
                    {
                        fail("TOPVIEW referenced atom ranks are not lexical");
                    }
                    if (source_shard >= static_cast<std::size_t>(tv::invalid_id) ||
                        entries_.size() >= static_cast<std::size_t>(tv::invalid_id))
                    {
                        fail("TOPVIEW referenced atom index width");
                    }
                    entries_.push_back(
                        {rank, static_cast<std::uint32_t>(source_shard), source_atom, {}});
                    previous_rank = rank;
                    previous_name = canonical;
                    have_previous = true;
                }
                for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                {
                    if (positions[shard] != views_[shard].atoms().size)
                    {
                        fail("TOPVIEW atom rank merge did not finish");
                    }
                    const auto atoms = views_[shard].atoms();
                    const auto offsets = views_[shard].alias_offsets();
                    const auto aliases = views_[shard].alias_raws();
                    if (atoms.empty() && (offsets.size != 1u || offsets.at(0u) != 0u))
                    {
                        fail("TOPVIEW zero-atom alias offsets");
                    }
                    if (atoms.empty() &&
                        (!aliases.empty() || !views_[shard].pair_factors().empty() ||
                         !views_[shard].cliques().empty() ||
                         !views_[shard].clique_endpoints().empty() ||
                         !views_[shard].clique_exceptions().empty() ||
                         !views_[shard].oriented_relations().empty() ||
                         !views_[shard].oriented_rc_order().empty()))
                    {
                        fail("TOPVIEW zero-atom structural payload");
                    }
                    add(certificate_.alias_raws, aliases.size, "TOPVIEW alias count overflow");
                }
                certificate_.canonical_names = canonical_names_;
            }

            void build_lookup()
            {
                const bool dense = canonical_names_ <= entries_.size() * 2u;
                if (dense)
                {
                    if (canonical_names_ > lookup_.max_size())
                    {
                        fail("TOPVIEW dense lookup size");
                    }
                    lookup_.assign(static_cast<std::size_t>(canonical_names_), tv::invalid_id);
                    lookup_mask_ = 0u;
                    for (std::uint32_t index = 0u; index != entries_.size(); ++index)
                    {
                        lookup_[entries_[index].rank] = index;
                    }
                    return;
                }

                std::uint64_t wanted = entries_.size() + entries_.size() / 4u + 1u;
                std::uint64_t capacity = 2u;
                while (capacity < wanted)
                {
                    if (capacity > static_cast<std::uint64_t>(lookup_.max_size()) / 2u)
                    {
                        fail("TOPVIEW sparse lookup size");
                    }
                    capacity *= 2u;
                }
                lookup_.assign(static_cast<std::size_t>(capacity), tv::invalid_id);
                lookup_mask_ = capacity - 1u;
                for (std::uint32_t index = 0u; index != entries_.size(); ++index)
                {
                    std::uint64_t slot = hash_rank(entries_[index].rank) & lookup_mask_;
                    while (lookup_[slot] != tv::invalid_id)
                    {
                        slot = (slot + 1u) & lookup_mask_;
                    }
                    lookup_[slot] = index;
                }
            }

            static std::uint64_t hash_rank(std::uint32_t rank) noexcept
            {
                return static_cast<std::uint64_t>(rank) * 11400714819323198485ull;
            }

            std::uint32_t entry_index(std::uint32_t rank) const
            {
                if (entries_.empty())
                    fail("TOPVIEW zero-atom namespace lookup");
                if (rank >= canonical_names_)
                    fail("name rank outside namespace");
                if (lookup_mask_ == 0u)
                {
                    const std::uint32_t index = lookup_.at(rank);
                    if (index == tv::invalid_id)
                        fail("unreferenced canonical name rank");
                    return index;
                }
                std::uint64_t slot = hash_rank(rank) & lookup_mask_;
                for (std::uint64_t probes = 0u; probes != lookup_.size(); ++probes)
                {
                    const std::uint32_t index = lookup_[slot];
                    if (index == tv::invalid_id)
                        break;
                    if (entries_[index].rank == rank)
                        return index;
                    slot = (slot + 1u) & lookup_mask_;
                }
                fail("unreferenced canonical name rank");
            }

            const ReferencedAtom &entry(std::uint32_t rank) const
            {
                return entries_.at(entry_index(rank));
            }

            CachedProfile build_profile(const ReferencedAtom &source)
            {
                const auto &view = views_[source.shard];
                const auto offsets = view.alias_offsets();
                const auto aliases = view.alias_raws();
                const std::uint64_t begin = offsets.at(source.atom);
                const std::uint64_t end = offsets.at(source.atom + 1u);
                if (begin == end)
                    fail("canonical atom has no aliases");

                const std::uint32_t first_id = postings_.profile_id(aliases.at(begin));
                const std::uint64_t words = postings_.counts().words_per_profile;
                std::vector<std::uint64_t> merged;
                bool union_started = false;
                for (std::uint64_t index = begin + 1u; index != end; ++index)
                {
                    const std::uint32_t id = postings_.profile_id(aliases.at(index));
                    if (!union_started && id == first_id)
                        continue;
                    if (!union_started)
                    {
                        if (words > static_cast<std::uint64_t>(merged.max_size()))
                        {
                            fail("haplotype postings union word count");
                        }
                        merged.assign(static_cast<std::size_t>(words), 0u);
                        const auto first = postings_.profile_words(first_id);
                        if (first.size != words)
                            fail("haplotype postings profile width");
                        for (std::uint64_t word = 0u; word != words; ++word)
                        {
                            merged[static_cast<std::size_t>(word)] = first.at(word);
                        }
                        union_started = true;
                    }
                    const auto profile = postings_.profile_words(id);
                    if (profile.size != words)
                        fail("haplotype postings profile width");
                    for (std::uint64_t word = 0u; word != words; ++word)
                    {
                        merged[static_cast<std::size_t>(word)] |= profile.at(word);
                    }
                }

                CachedProfile result;
                if (!union_started)
                {
                    result.direct_id = first_id;
                    return result;
                }
                if (union_profiles_.size() >=
                    static_cast<std::size_t>(CachedProfile::uninitialized))
                {
                    fail("too many TOPVIEW union profiles");
                }
                result.direct_id = CachedProfile::uninitialized;
                result.union_index = static_cast<std::uint32_t>(union_profiles_.size());
                union_profiles_.push_back(std::move(merged));
                add(certificate_.union_profiles, 1u, "TOPVIEW union profile count overflow");
                return result;
            }

            CachedProfile profile(std::uint32_t rank)
            {
                ReferencedAtom &referenced = entries_.at(entry_index(rank));
                CachedProfile &cached = referenced.profile;
                if (cached.direct_id == CachedProfile::uninitialized &&
                    cached.union_index == CachedProfile::uninitialized)
                {
                    cached = build_profile(referenced);
                    add(certificate_.profile_cache_misses, 1u,
                        "TOPVIEW profile cache count overflow");
                }
                return cached;
            }

            bool empty(const CachedProfile &profile) const
            {
                if (profile.union_index != CachedProfile::uninitialized)
                {
                    const auto &words = union_profiles_.at(profile.union_index);
                    return std::all_of(words.begin(), words.end(),
                                       [](std::uint64_t word) { return word == 0u; });
                }
                return profile.direct_id == 0u;
            }

            std::uint64_t word(const CachedProfile &profile, std::uint64_t index) const
            {
                if (profile.union_index != CachedProfile::uninitialized)
                {
                    return union_profiles_.at(profile.union_index)
                        .at(static_cast<std::size_t>(index));
                }
                return postings_.profile_words(profile.direct_id).at(index);
            }

            bool equal(const CachedProfile &left, const CachedProfile &right) const
            {
                if (left.union_index == CachedProfile::uninitialized &&
                    right.union_index == CachedProfile::uninitialized)
                {
                    return left.direct_id == right.direct_id;
                }
                const std::uint64_t words = postings_.counts().words_per_profile;
                for (std::uint64_t index = 0u; index != words; ++index)
                {
                    if (word(left, index) != word(right, index))
                        return false;
                }
                return true;
            }

            const std::vector<tv::MappedTopView> &views_;
            const spqr_partition_index::MappedGlobalNodeNamesView &names_;
            const hp::View &postings_;
            PartitionTopViewMergeCertificate &certificate_;
            std::uint64_t canonical_names_ = 0u;
            std::vector<ReferencedAtom> entries_;
            std::vector<std::uint32_t> lookup_;
            std::uint64_t lookup_mask_ = 0u;
            std::vector<std::vector<std::uint64_t>> union_profiles_;
        };

        struct StructuralRow
        {
            PartitionAllOrientedKey key{};
            std::uint8_t topology_mask = 0u;
            std::uint8_t nontrivial_mask = 0u;
        };

        class BaseFactorCursor
        {
          public:
            enum class Kind : std::uint8_t
            {
                pairs,
                clique
            };

            static BaseFactorCursor pairs(const tv::MappedTopView &view)
            {
                BaseFactorCursor result(view, Kind::pairs);
                result.seek_pair();
                return result;
            }

            static BaseFactorCursor clique(const tv::MappedTopView &view,
                                           std::uint64_t clique_index)
            {
                BaseFactorCursor result(view, Kind::clique);
                result.clique_index_ = clique_index;
                result.prepare_clique();
                result.seek_clique_pair();
                return result;
            }

            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("base factor cursor at end");
                return current_;
            }

            void advance()
            {
                if (empty_)
                    fail("base factor cursor at end");
                const auto previous = current_.key;
                if (kind_ == Kind::pairs)
                {
                    ++pair_index_;
                    seek_pair();
                }
                else
                {
                    advance_combination();
                    seek_clique_pair();
                }
                if (!empty_ && !(previous < current_.key))
                {
                    fail("TOPVIEW factor cursor is not strictly ordered");
                }
            }

          private:
            BaseFactorCursor(const tv::MappedTopView &view, Kind kind) : view_(&view), kind_(kind)
            {
            }

            static NameId rank(const tv::MappedTopView &view, std::uint32_t atom)
            {
                const auto atoms = view.atoms();
                if (atom >= atoms.size)
                    fail("TOPVIEW factor atom");
                return atoms.at(atom).canonical_name_rank;
            }

            void seek_pair()
            {
                const auto pairs = view_->pair_factors();
                if (pair_index_ == pairs.size)
                {
                    empty_ = true;
                    return;
                }
                const auto &pair = pairs.at(pair_index_);
                if (pair.flags != 0u || pair.reserved != 0u ||
                    !tv::valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                    (pair.topology_mask & tv::predicate_two_sep) == 0u)
                {
                    fail("TOPVIEW pair factor");
                }
                const NameId first = rank(*view_, pair.first_atom);
                const NameId second = rank(*view_, pair.second_atom);
                if (first >= second)
                    fail("TOPVIEW pair factor key");
                current_ = {
                    {first, second, false, false}, pair.topology_mask, pair.nontrivial_mask};
                empty_ = false;
            }

            void prepare_clique()
            {
                const auto cliques = view_->cliques();
                if (clique_index_ >= cliques.size)
                    fail("TOPVIEW clique cursor index");
                clique_ = cliques.at(clique_index_);
                const auto endpoints = view_->clique_endpoints();
                const auto exceptions = view_->clique_exceptions();
                if (clique_.endpoints_count < 2u || clique_.flags != 0u || clique_.reserved != 0u ||
                    clique_.endpoints_begin > endpoints.size ||
                    clique_.endpoints_count > endpoints.size - clique_.endpoints_begin ||
                    clique_.exceptions_begin > exceptions.size ||
                    clique_.exceptions_count > exceptions.size - clique_.exceptions_begin ||
                    !tv::valid_topology_masks(clique_.topology_mask, clique_.nontrivial_mask) ||
                    (clique_.topology_mask & tv::predicate_two_sep) == 0u)
                {
                    fail("TOPVIEW clique factor");
                }
                NameId previous = 0u;
                for (std::uint32_t index = 0u; index != clique_.endpoints_count; ++index)
                {
                    const NameId current =
                        rank(*view_, endpoints.at(clique_.endpoints_begin + index));
                    if (index != 0u && previous >= current)
                    {
                        fail("TOPVIEW clique endpoint order");
                    }
                    previous = current;
                }
                const tv::CliqueExceptionRecord *previous_exception = nullptr;
                for (std::uint32_t index = 0u; index != clique_.exceptions_count; ++index)
                {
                    const auto &exception = exceptions.at(clique_.exceptions_begin + index);
                    const std::uint8_t effective =
                        exception.topology_override == tv::topology_mask_inherit
                            ? clique_.topology_mask
                            : exception.topology_override;
                    if (exception.first_index >= exception.second_index ||
                        exception.second_index >= clique_.endpoints_count ||
                        exception.flags != 0u ||
                        (effective & static_cast<std::uint8_t>(~clique_.topology_mask)) != 0u ||
                        (exception.nontrivial_mask & static_cast<std::uint8_t>(~effective)) != 0u ||
                        (previous_exception != nullptr &&
                         std::pair{previous_exception->first_index,
                                   previous_exception->second_index} >=
                             std::pair{exception.first_index, exception.second_index}))
                    {
                        fail("TOPVIEW clique exception");
                    }
                    previous_exception = &exception;
                }
                first_index_ = 0u;
                second_index_ = 1u;
                exception_index_ = 0u;
            }

            void advance_combination()
            {
                ++second_index_;
                if (second_index_ == clique_.endpoints_count)
                {
                    ++first_index_;
                    second_index_ = first_index_ + 1u;
                }
            }

            void seek_clique_pair()
            {
                const auto endpoints = view_->clique_endpoints();
                const auto exceptions = view_->clique_exceptions();
                while (first_index_ + 1u < clique_.endpoints_count)
                {
                    std::uint8_t topology = clique_.topology_mask;
                    std::uint8_t nontrivial = clique_.nontrivial_mask;
                    if (exception_index_ < clique_.exceptions_count)
                    {
                        const auto &exception =
                            exceptions.at(clique_.exceptions_begin + exception_index_);
                        const auto current = std::pair{first_index_, second_index_};
                        const auto exception_key =
                            std::pair{exception.first_index, exception.second_index};
                        if (exception_key < current)
                        {
                            fail("TOPVIEW clique exception cursor");
                        }
                        if (exception_key == current)
                        {
                            topology = exception.topology_override == tv::topology_mask_inherit
                                           ? clique_.topology_mask
                                           : exception.topology_override;
                            nontrivial = exception.nontrivial_mask;
                            ++exception_index_;
                        }
                    }
                    const std::uint32_t first_atom =
                        endpoints.at(clique_.endpoints_begin + first_index_);
                    const std::uint32_t second_atom =
                        endpoints.at(clique_.endpoints_begin + second_index_);
                    const NameId first = rank(*view_, first_atom);
                    const NameId second = rank(*view_, second_atom);
                    if (topology != 0u)
                    {
                        if (!tv::valid_topology_masks(topology, nontrivial) ||
                            (topology & tv::predicate_two_sep) == 0u || first >= second)
                        {
                            fail("TOPVIEW clique pair");
                        }
                        current_ = {{first, second, false, false}, topology, nontrivial};
                        empty_ = false;
                        return;
                    }
                    if (nontrivial != 0u)
                        fail("excluded clique pair is nontrivial");
                    advance_combination();
                }
                if (exception_index_ != clique_.exceptions_count)
                {
                    fail("unconsumed TOPVIEW clique exception");
                }
                empty_ = true;
            }

            const tv::MappedTopView *view_ = nullptr;
            Kind kind_ = Kind::pairs;
            std::uint64_t pair_index_ = 0u;
            std::uint64_t clique_index_ = 0u;
            tv::CliqueFactorRecord clique_{};
            std::uint32_t first_index_ = 0u;
            std::uint32_t second_index_ = 1u;
            std::uint32_t exception_index_ = 0u;
            StructuralRow current_{};
            bool empty_ = true;
        };

        PartitionAllOrientedKey clique_lower_bound(const tv::MappedTopView &view,
                                                   std::uint64_t clique_index)
        {
            const auto cliques = view.cliques();
            const auto endpoints = view.clique_endpoints();
            const auto atoms = view.atoms();
            if (clique_index >= cliques.size)
                fail("TOPVIEW clique frontier index");
            const auto &clique = cliques.at(clique_index);
            if (clique.endpoints_count < 2u || clique.endpoints_begin > endpoints.size ||
                clique.endpoints_count > endpoints.size - clique.endpoints_begin)
            {
                fail("TOPVIEW clique frontier span");
            }
            const std::uint32_t first_atom = endpoints.at(clique.endpoints_begin);
            const std::uint32_t second_atom = endpoints.at(clique.endpoints_begin + 1u);
            if (first_atom >= atoms.size || second_atom >= atoms.size)
            {
                fail("TOPVIEW clique frontier atom");
            }
            const NameId first = atoms.at(first_atom).canonical_name_rank;
            const NameId second = atoms.at(second_atom).canonical_name_rank;
            if (first >= second)
                fail("TOPVIEW clique frontier key");
            return {first, second, false, false};
        }

        class BaseStream
        {
          public:
            BaseStream(const std::vector<tv::MappedTopView> &views,
                       PartitionTopViewMergeCertificate &certificate)
                : views_(views), next_clique_(views.size(), 0u), certificate_(certificate)
            {
                for (const auto &view : views_)
                {
                    add(certificate_.pair_factors, view.pair_factors().size,
                        "TOPVIEW pair count overflow");
                    add(certificate_.clique_factors, view.cliques().size,
                        "TOPVIEW clique count overflow");
                    add(certificate_.clique_endpoints, view.clique_endpoints().size,
                        "TOPVIEW clique endpoint count overflow");
                    add(certificate_.clique_exceptions, view.clique_exceptions().size,
                        "TOPVIEW clique exception count overflow");
                    BaseFactorCursor cursor = BaseFactorCursor::pairs(view);
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                }
                update_peak();
                advance();
            }

            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("base stream at end");
                return current_;
            }

            void advance()
            {
                admit_cliques();
                if (heap_.empty())
                {
                    empty_ = true;
                    return;
                }
                const StructuralRow first = heap_.top().value();
                StructuralRow merged = first;
                do
                {
                    BaseFactorCursor cursor = heap_.top();
                    heap_.pop();
                    const StructuralRow occurrence = cursor.value();
                    merged.topology_mask =
                        static_cast<std::uint8_t>(merged.topology_mask | occurrence.topology_mask);
                    merged.nontrivial_mask = static_cast<std::uint8_t>(merged.nontrivial_mask |
                                                                       occurrence.nontrivial_mask);
                    add(certificate_.base_factor_occurrences, 1u,
                        "TOPVIEW base occurrence count overflow");
                    cursor.advance();
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                    admit_cliques();
                } while (!heap_.empty() && heap_.top().value().key == first.key);
                if (!tv::valid_topology_masks(merged.topology_mask, merged.nontrivial_mask) ||
                    (merged.topology_mask & tv::predicate_two_sep) == 0u)
                {
                    fail("merged TOPVIEW base masks");
                }
                current_ = merged;
                empty_ = false;
                add(certificate_.base_unique_pairs, 1u, "TOPVIEW base unique count overflow");
            }

          private:
            struct CursorCompare
            {
                bool operator()(const BaseFactorCursor &left, const BaseFactorCursor &right) const
                {
                    return right.value().key < left.value().key;
                }
            };

            void update_peak()
            {
                certificate_.peak_factor_heap_entries =
                    std::max(certificate_.peak_factor_heap_entries,
                             static_cast<std::uint64_t>(heap_.size()));
            }

            bool next_frontier(std::size_t &shard, PartitionAllOrientedKey &key) const
            {
                bool found = false;
                for (std::size_t candidate = 0u; candidate != views_.size(); ++candidate)
                {
                    if (next_clique_[candidate] == views_[candidate].cliques().size)
                    {
                        continue;
                    }
                    const auto candidate_key =
                        clique_lower_bound(views_[candidate], next_clique_[candidate]);
                    if (!found || candidate_key < key)
                    {
                        shard = candidate;
                        key = candidate_key;
                        found = true;
                    }
                }
                return found;
            }

            void admit_cliques()
            {
                while (true)
                {
                    std::size_t shard = 0u;
                    PartitionAllOrientedKey frontier{};
                    if (!next_frontier(shard, frontier))
                        return;
                    if (!heap_.empty() && heap_.top().value().key < frontier)
                        return;

                    const std::uint64_t clique_index = next_clique_[shard]++;
                    BaseFactorCursor cursor = BaseFactorCursor::clique(views_[shard], clique_index);
                    if (next_clique_[shard] < views_[shard].cliques().size)
                    {
                        const auto next = clique_lower_bound(views_[shard], next_clique_[shard]);
                        if (next < frontier)
                        {
                            fail("TOPVIEW clique frontier order");
                        }
                    }
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                    update_peak();
                }
            }

            const std::vector<tv::MappedTopView> &views_;
            std::vector<std::uint64_t> next_clique_;
            PartitionTopViewMergeCertificate &certificate_;
            std::priority_queue<BaseFactorCursor, std::vector<BaseFactorCursor>, CursorCompare>
                heap_;
            StructuralRow current_{};
            bool empty_ = true;
        };

        class OrientedStream
        {
          public:
            OrientedStream(const std::vector<tv::MappedTopView> &views,
                           PartitionTopViewMergeCertificate &certificate)
                : views_(views), positions_(views.size(), 0u), certificate_(certificate),
                  heap_(Compare{this})
            {
                for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                {
                    add(certificate_.oriented_relations, views_[shard].oriented_relations().size,
                        "TOPVIEW relation count overflow");
                    if (!views_[shard].oriented_relations().empty())
                        heap_.push(shard);
                }
                advance();
            }

            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("oriented stream at end");
                return current_;
            }
            void advance()
            {
                if (heap_.empty())
                {
                    empty_ = true;
                    return;
                }
                const StructuralRow first = row(heap_.top());
                StructuralRow merged = first;
                do
                {
                    const std::size_t shard = heap_.top();
                    heap_.pop();
                    const StructuralRow occurrence = row(shard);
                    merged.topology_mask =
                        static_cast<std::uint8_t>(merged.topology_mask | occurrence.topology_mask);
                    merged.nontrivial_mask = static_cast<std::uint8_t>(merged.nontrivial_mask |
                                                                       occurrence.nontrivial_mask);
                    ++positions_[shard];
                    if (positions_[shard] < views_[shard].oriented_relations().size)
                    {
                        const StructuralRow next = row(shard);
                        if (!(occurrence.key < next.key))
                        {
                            fail("TOPVIEW oriented relation order");
                        }
                        heap_.push(shard);
                    }
                } while (!heap_.empty() && row(heap_.top()).key == first.key);
                if (!tv::valid_topology_masks(merged.topology_mask, merged.nontrivial_mask))
                {
                    fail("merged TOPVIEW oriented masks");
                }
                current_ = merged;
                empty_ = false;
                add(certificate_.oriented_unique_rows, 1u, "TOPVIEW oriented row count overflow");
            }

          private:
            StructuralRow row(std::size_t shard) const
            {
                const auto &view = views_.at(shard);
                const auto &relation = view.oriented_relations().at(positions_[shard]);
                const auto atoms = view.atoms();
                if (relation.first_atom >= atoms.size || relation.second_atom >= atoms.size ||
                    relation.first_reverse > 1u || relation.second_reverse > 1u ||
                    relation.reserved != 0u ||
                    (relation.flags & ~tv::allowed_oriented_relation_flags) != 0u ||
                    !tv::valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
                {
                    fail("TOPVIEW oriented relation");
                }
                const bool ordered = (relation.flags & tv::oriented_relation_ordered_flag) != 0u;
                if (relation.kind == tv::OrientedRelationKind::directed_superbubble)
                {
                    if (!ordered || (relation.topology_mask & tv::predicate_superbubble) == 0u ||
                        (relation.topology_mask & tv::predicate_ultrabubble) != 0u)
                    {
                        fail("TOPVIEW directed superbubble relation");
                    }
                }
                else if (relation.kind == tv::OrientedRelationKind::signed_ultrabubble)
                {
                    const std::uint8_t required =
                        static_cast<std::uint8_t>(tv::predicate_snarl | tv::predicate_ultrabubble);
                    if (ordered || (relation.topology_mask & required) != required)
                    {
                        fail("TOPVIEW signed ultrabubble relation");
                    }
                }
                else
                {
                    fail("TOPVIEW oriented relation kind");
                }
                const NameId first = atoms.at(relation.first_atom).canonical_name_rank;
                const NameId second = atoms.at(relation.second_atom).canonical_name_rank;
                StructuralRow result{
                    {first, second, relation.first_reverse != 0u, relation.second_reverse != 0u},
                    relation.topology_mask,
                    relation.nontrivial_mask};
                if (first == second && result.key.first_reverse == result.key.second_reverse)
                {
                    fail("TOPVIEW oriented self relation");
                }
                if (relation.kind == tv::OrientedRelationKind::signed_ultrabubble &&
                    reverse_complement(result.key) < result.key)
                {
                    fail("TOPVIEW ultrabubble key is not RC-canonical");
                }
                return result;
            }

            struct Compare
            {
                const OrientedStream *owner = nullptr;
                bool operator()(std::size_t left, std::size_t right) const
                {
                    return owner->row(right).key < owner->row(left).key;
                }
            };
            const std::vector<tv::MappedTopView> &views_;
            std::vector<std::uint64_t> positions_;
            PartitionTopViewMergeCertificate &certificate_;
            std::priority_queue<std::size_t, std::vector<std::size_t>, Compare> heap_;
            StructuralRow current_{};
            bool empty_ = true;
        };

        void add_strength(PartitionTopViewMergeCertificate &certificate, StrengthClass strength)
        {
            if (strength == StrengthClass::Iso)
            {
                add(certificate.iso_rows, 1u, "TOPVIEW isobubble count overflow");
            }
            else if (strength == StrengthClass::Allo)
            {
                add(certificate.allo_rows, 1u, "TOPVIEW allobubble count overflow");
            }
            else
            {
                add(certificate.unknown_rows, 1u, "TOPVIEW unknown count overflow");
            }
        }

        void stream_final_rows(BaseStream &base, OrientedStream &oriented, TopViewNamespace &names,
                               PartitionAllStreamWriter &writer,
                               PartitionTopViewMergeCertificate &certificate)
        {
            constexpr std::uint8_t oriented_only =
                static_cast<std::uint8_t>(tv::predicate_superbubble | tv::predicate_ultrabubble);
            PartitionAllOrientedKey previous{};
            bool have_previous = false;
            while (!base.empty() || !oriented.empty())
            {
                StructuralRow row;
                const bool use_base = oriented.empty() ||
                                      (!base.empty() && !(oriented.value().key < base.value().key));
                if (use_base)
                {
                    row = base.value();
                    base.advance();
                    row.topology_mask = static_cast<std::uint8_t>(
                        row.topology_mask & static_cast<std::uint8_t>(~oriented_only));
                    row.nontrivial_mask = static_cast<std::uint8_t>(
                        row.nontrivial_mask & static_cast<std::uint8_t>(~oriented_only));
                    if (row.topology_mask == 0u)
                    {
                        fail("TOPVIEW base row became empty after orientation split");
                    }
                    if (!oriented.empty() && oriented.value().key == row.key)
                    {
                        row.topology_mask = static_cast<std::uint8_t>(
                            row.topology_mask | oriented.value().topology_mask);
                        row.nontrivial_mask = static_cast<std::uint8_t>(
                            row.nontrivial_mask | oriented.value().nontrivial_mask);
                        oriented.advance();
                        add(certificate.exact_key_merges, 1u, "TOPVIEW exact merge count overflow");
                    }
                }
                else
                {
                    row = oriented.value();
                    oriented.advance();
                }
                if (have_previous && !(previous < row.key))
                {
                    fail("TOPVIEW final row order");
                }
                if (!tv::valid_topology_masks(row.topology_mask, row.nontrivial_mask))
                {
                    fail("TOPVIEW final topology masks");
                }
                const StrengthClass strength = names.classify(row.key.first, row.key.second);
                writer.push({row.key.first, row.key.second, strength, row.topology_mask,
                             row.nontrivial_mask, invalid_partition_profile_id,
                             invalid_partition_profile_id, row.key.first_reverse,
                             row.key.second_reverse});
                add(certificate.final_rows, 1u, "TOPVIEW final row count overflow");
                add_strength(certificate, strength);
                previous = row.key;
                have_previous = true;
            }
        }

    }

    void validate_partition_top_view_merge_certificate(
        const PartitionTopViewMergeCertificate &certificate,
        const PartitionAllStreamCertificate &writer)
    {
        const bool inconsistent_zero_atoms =
            certificate.atom_records == 0u &&
            (certificate.alias_raws != 0u || certificate.pair_factors != 0u ||
             certificate.clique_factors != 0u || certificate.clique_endpoints != 0u ||
             certificate.clique_exceptions != 0u || certificate.oriented_relations != 0u ||
             certificate.base_factor_occurrences != 0u || certificate.base_unique_pairs != 0u ||
             certificate.oriented_unique_rows != 0u || certificate.exact_key_merges != 0u ||
             certificate.final_rows != 0u || certificate.iso_rows != 0u ||
             certificate.allo_rows != 0u || certificate.unknown_rows != 0u ||
             certificate.profile_cache_misses != 0u || certificate.union_profiles != 0u ||
             certificate.peak_factor_heap_entries != 0u);
        if (certificate.reader_version != 1u || certificate.shards == 0u ||
            certificate.canonical_names == 0u || inconsistent_zero_atoms ||
            certificate.alias_raws < certificate.atom_records ||
            certificate.base_unique_pairs > certificate.base_factor_occurrences ||
            certificate.exact_key_merges > certificate.base_unique_pairs ||
            certificate.exact_key_merges > certificate.oriented_unique_rows ||
            certificate.final_rows != certificate.base_unique_pairs +
                                          certificate.oriented_unique_rows -
                                          certificate.exact_key_merges ||
            certificate.iso_rows > certificate.final_rows ||
            certificate.allo_rows > certificate.final_rows - certificate.iso_rows ||
            certificate.unknown_rows !=
                certificate.final_rows - certificate.iso_rows - certificate.allo_rows ||
            certificate.profile_cache_misses > certificate.canonical_names ||
            certificate.union_profiles > certificate.profile_cache_misses ||
            writer.writer_version != 2u || writer.canonical_names != certificate.canonical_names ||
            writer.input_pairs != certificate.final_rows ||
            writer.iso_pairs != certificate.iso_rows ||
            writer.allo_pairs != certificate.allo_rows ||
            writer.unknown_pairs != certificate.unknown_rows)
        {
            fail("TOPVIEW merge certificate");
        }
    }

    PartitionTopViewStreamResult reload_partition_top_view_to_tsv(const std::string &outer_v4_path,
                                                                  const std::string &output_path,
                                                                  CompactSelection selection,
                                                                  bool include_trivial)
    {
        validate_selection(selection);
        if (outer_v4_path.empty() || output_path.empty() || outer_v4_path == output_path)
        {
            fail("input/output path");
        }
        BoundTopViews bound = bind_top_views(outer_v4_path);
        PartitionTopViewStreamResult result;
        result.merge.shards = bound.views.size();
        TopViewNamespace namespace_view(bound.views, bound.names, bound.postings, result.merge);

        const std::vector<PartitionAllStreamSinkSpec> sinks = {{selection, output_path}};
        const PartitionAllNameAppender append_name = [&](NameId id, std::string &row)
        { namespace_view.append_name(id, row); };
        bool producer_called = false;
        result.writer = write_partition_all_streams_atomic_mapped(
            sinks, namespace_view.size(), append_name, include_trivial,
            [&](PartitionAllStreamWriter &writer)
            {
                if (producer_called)
                    fail("TOPVIEW stream producer replay");
                producer_called = true;
                BaseStream base(bound.views, result.merge);
                OrientedStream oriented(bound.views, result.merge);
                stream_final_rows(base, oriented, namespace_view, writer, result.merge);
            });
        if (!producer_called)
            fail("TOPVIEW stream producer not called");
        validate_partition_top_view_merge_certificate(result.merge, result.writer);
        return result;
    }

    // Runs the all, isobubbles and allobubbles queries straight from one mapped partitioned index.
    namespace
    {

        constexpr std::uint8_t allowed_topology_mask = static_cast<std::uint8_t>(
            TopologySnarl | TopologyTwoSep | TopologySuperbubble | TopologyUltrabubble);

        [[noreturn]] void strict_fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid partitioned strict reload: ") + detail);
        }

        std::uint8_t strict_topology_request_mask(CompactSelection selection)
        {
            validate_selection(selection);
            return selection == CompactSelection::All
                       ? spqr_topology::mapped_topology_supported_mask
                       : static_cast<std::uint8_t>(TopologyTwoSep);
        }

        bool has_split_work(const spqr_topology::AllTopologyCertificate &certificate) noexcept
        {
            const auto &traversal = certificate.split_tree_totals;
            const auto &metrics = certificate.metrics;
            return certificate.split_components != 0u || certificate.split_blocks != 0u ||
                   traversal.trees != 0u || traversal.tree_nodes != 0u ||
                   traversal.tree_arcs != 0u || traversal.postorder_visits != 0u ||
                   traversal.preorder_visits != 0u || traversal.reroot_edges != 0u ||
                   traversal.pair_factors != 0u || traversal.clique_factors != 0u ||
                   traversal.clique_endpoints != 0u || traversal.clique_exceptions != 0u ||
                   metrics.split_spqr_build_count != 0u || metrics.split_spqr_bind_count != 0u ||
                   metrics.split_tree_count != 0u ||
                   metrics.split_spqr_postorder_sweep_count != 0u ||
                   metrics.split_spqr_preorder_sweep_count != 0u;
        }

        bool
        has_raw_overlay_factors(const spqr_topology::AllTopologyCertificate &certificate) noexcept
        {
            const auto &metrics = certificate.metrics;
            return certificate.raw_tree_totals.pair_factors != 0u ||
                   certificate.raw_tree_totals.clique_factors != 0u ||
                   certificate.raw_tree_totals.clique_endpoints != 0u ||
                   certificate.raw_tree_totals.clique_exceptions != 0u ||
                   certificate.non_tree_totals.pair_factors != 0u ||
                   certificate.non_tree_totals.clique_factors != 0u ||
                   certificate.non_tree_totals.clique_endpoints != 0u ||
                   certificate.non_tree_totals.clique_exceptions != 0u ||
                   metrics.raw_pair_factor_count != 0u || metrics.raw_clique_factor_count != 0u ||
                   metrics.raw_clique_endpoint_count != 0u ||
                   metrics.raw_clique_exception_count != 0u;
        }

        void
        validate_strict_topology_scope(const spqr_topology::AllTopologyCertificate &certificate,
                                       CompactSelection selection)
        {
            const std::uint8_t expected = strict_topology_request_mask(selection);
            if (certificate.requested_topology_mask != expected)
            {
                strict_fail("strict topology request mask");
            }
            if (selection != CompactSelection::All &&
                (has_split_work(certificate) || has_raw_overlay_factors(certificate) ||
                 certificate.signed_ultrabubble_events != 0u ||
                 certificate.directed_superbubble_events != 0u))
            {
                strict_fail("isobubbles/allobubbles performed non-2sep topology work");
            }
        }

        std::uint8_t hex_nibble(char value)
        {
            if (value >= '0' && value <= '9')
            {
                return static_cast<std::uint8_t>(value - '0');
            }
            if (value >= 'a' && value <= 'f')
            {
                return static_cast<std::uint8_t>(value - 'a' + 10);
            }
            if (value >= 'A' && value <= 'F')
            {
                return static_cast<std::uint8_t>(value - 'A' + 10);
            }
            strict_fail("SHA-256 encoder returned non-hexadecimal output");
        }

        bool
        digest_matches_hex(const spqr_partition_index::haplotype_postings::Sha256Digest &expected,
                           const std::string &actual)
        {
            if (actual.size() != expected.size() * 2u)
            {
                strict_fail("SHA-256 encoder returned the wrong width");
            }
            for (std::size_t index = 0; index != expected.size(); ++index)
            {
                const std::uint8_t byte = static_cast<std::uint8_t>(
                    (hex_nibble(actual[index * 2u]) << 4u) | hex_nibble(actual[index * 2u + 1u]));
                if (byte != expected[index])
                    return false;
            }
            return true;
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
            return false;
        }

        void
        validate_classifier_certificate_fields(const PartitionAllClassifierCertificate &certificate,
                                               std::size_t canonical_names,
                                               std::uint64_t emitted_rows)
        {
            validate_selection(certificate.selection);
            if (certificate.classifier_version != 2u || certificate.raw_nodes == 0u ||
                certificate.canonical_names != canonical_names ||
                certificate.pair_visit.unique_pairs != certificate.input_pairs ||
                certificate.topology_clique_queries != certificate.input_pairs ||
                certificate.emitted_pairs != emitted_rows ||
                certificate.iso_pairs > certificate.input_pairs ||
                certificate.allo_pairs > certificate.input_pairs ||
                certificate.unknown_pairs > certificate.input_pairs ||
                certificate.iso_pairs > certificate.input_pairs - certificate.allo_pairs ||
                certificate.unknown_pairs !=
                    certificate.input_pairs - certificate.iso_pairs - certificate.allo_pairs)
            {
                strict_fail("classifier certificate");
            }

            std::uint64_t expected_emitted = certificate.input_pairs;
            if (certificate.selection == CompactSelection::Iso)
            {
                expected_emitted = certificate.iso_pairs;
            }
            else if (certificate.selection == CompactSelection::Allo)
            {
                expected_emitted = certificate.allo_pairs;
            }
            if (certificate.emitted_pairs != expected_emitted)
            {
                strict_fail("classifier selection count");
            }
        }

        struct StrictBindings
        {
            spqr_partition_index::haplotype_postings::View postings;
            spqr_partition_index::MappedGlobalNodeNamesView names;
            std::uint64_t raw_nodes = 0;
        };

        StrictBindings bind_strict_inputs(const spqr_partition_index::MappedPartitionViews &mapped)
        {
            if (!mapped.valid())
                strict_fail("outer-v4 mmap owner");
            const auto &outer = mapped.index();
            const std::uint64_t raw_nodes = outer.global_counts().nodes;
            if (raw_nodes == 0u)
                strict_fail("empty raw graph");

            const auto *names_section =
                outer.find_unique_section(spqr_partition_index::global_node_names_section_type);
            if (names_section == nullptr)
            {
                strict_fail("outer-v4 index has no GLOBNAME section");
            }
            const auto postings = spqr_partition_index::haplotype_postings::bind_unique(outer);
            const auto names = bind_partition_strict_global_names(
                outer.section_payload(*names_section), postings, raw_nodes);
            return {postings, names, raw_nodes};
        }

        spqr_topology::AllTopologyCertificate disabled_all_topology_certificate()
        {
            spqr_topology::AllTopologyCertificate certificate;
            certificate.orchestrator_version = 0u;
            certificate.two_sep_factors.adapter_version = 0u;
            certificate.raw_tree_totals.certificate_version = 0u;
            certificate.split_tree_totals.certificate_version = 0u;
            certificate.non_tree_totals.certificate_version = 0u;
            return certificate;
        }

        class StrictSignedUltrabubbleCapture final
            : public spqr_topology::MappedSignedUltrabubbleSink
        {
          public:
            explicit StrictSignedUltrabubbleCapture(
                std::vector<spqr_topology::SignedRawUltrabubbleEvent> &events) noexcept
                : events_(events)
            {
            }

            void push(const spqr_topology::MappedSignedUltrabubbleEvent &mapped) override
            {
                events_.push_back(mapped.event);
            }

          private:
            std::vector<spqr_topology::SignedRawUltrabubbleEvent> &events_;
        };

        class StrictDirectedSuperbubbleCapture final
            : public spqr_topology::MappedDirectedRawSuperbubbleSink
        {
          public:
            explicit StrictDirectedSuperbubbleCapture(
                std::vector<spqr_topology::DirectedRawSuperbubbleEvent> &events) noexcept
                : events_(events)
            {
            }

            void push(const spqr_topology::MappedDirectedRawSuperbubbleEvent &mapped) override
            {
                events_.push_back(mapped.event);
            }

          private:
            std::vector<spqr_topology::DirectedRawSuperbubbleEvent> &events_;
        };

        struct StrictCanonicalBuild
        {
            CanonicalPartitionTwoSep canonical;
            spqr_topology::AllTopologyCertificate all_topology =
                disabled_all_topology_certificate();
            std::vector<spqr_topology::SignedRawUltrabubbleEvent> signed_ultrabubbles;
            std::vector<spqr_topology::DirectedRawSuperbubbleEvent> directed_superbubbles;
            bool all_topology_route = false;
            bool oriented_events_captured = false;
            std::uint32_t effective_workers = 1u;
        };

        std::uint32_t bounded_workers(const spqr_partition_index::MappedPartitionViews &mapped,
                                      std::uint32_t requested)
        {
            if (requested == 0u)
                strict_fail("zero workers");
            const std::uint64_t shards = mapped.shard_count();
            if (shards == 0u)
                strict_fail("empty shard catalogue");
            return static_cast<std::uint32_t>(std::min<std::uint64_t>(requested, shards));
        }

        StrictCanonicalBuild
        build_strict_canonical(const spqr_partition_index::MappedPartitionViews &mapped,
                               const spqr_partition_index::MappedGlobalNodeNamesView &names,
                               std::uint64_t raw_nodes, CompactSelection selection,
                               std::uint32_t requested_workers, bool capture_oriented)
        {
            StrictCanonicalBuild result;
            validate_selection(selection);
            result.oriented_events_captured =
                capture_oriented && selection == CompactSelection::All;
            if (raw_nodes != mapped.index().global_counts().nodes)
            {
                strict_fail("strict raw node count changed after binding");
            }

            result.all_topology_route = true;
            result.effective_workers = bounded_workers(mapped, requested_workers);
            PartitionCanonicalTwoSepCollector universe;
            spqr_topology::AllTopologyWorkspace workspace(result.effective_workers);
            StrictSignedUltrabubbleCapture ultrabubble_capture(result.signed_ultrabubbles);
            StrictDirectedSuperbubbleCapture superbubble_capture(result.directed_superbubbles);
            spqr_topology::MappedTopologyRequest request;
            request.requested_topology_mask = strict_topology_request_mask(selection);
            request.two_sep_sink = &universe;
            if (result.oriented_events_captured)
            {
                request.ultrabubble_sink = &ultrabubble_capture;
                request.superbubble_sink = &superbubble_capture;
            }
            spqr_topology::AllTopologyResult collected =
                spqr_topology::collect_mapped_topologies(mapped, request, workspace);
            if (collected.certificate.orchestrator_version !=
                    spqr_topology::all_topology_orchestrator_version ||
                collected.certificate.workers != result.effective_workers ||
                collected.certificate.shards != mapped.shard_count())
            {
                strict_fail("all-topology orchestration certificate");
            }
            validate_strict_topology_scope(collected.certificate, selection);

            if ((result.oriented_events_captured &&
                 (result.signed_ultrabubbles.size() !=
                      collected.certificate.signed_ultrabubble_events ||
                  result.directed_superbubbles.size() !=
                      collected.certificate.directed_superbubble_events)) ||
                (!result.oriented_events_captured &&
                 (!result.signed_ultrabubbles.empty() || !result.directed_superbubbles.empty())))
            {
                strict_fail("strict oriented event capture counts");
            }

            universe.seal_raw(collected.certificate.two_sep_factors);
            universe.merge_raw_overlay(std::move(collected.topology_overlay));
            result.canonical = universe.finish(names);
            collected.certificate.metrics.record_universe_projection(
                result.canonical.overlay_certificate());
            collected.certificate.metrics.validate(selection == CompactSelection::All);
            result.all_topology = std::move(collected.certificate);
            return result;
        }

        bool same_counts(const spqr_partition_index::GlobalCounts &left,
                         const spqr_partition_index::GlobalCounts &right) noexcept
        {
            return left.nodes == right.nodes && left.edges == right.edges &&
                   left.components == right.components && left.blocks == right.blocks;
        }

        bool same_counts(const spqr_partition_index::ShardCounts &left,
                         const spqr_partition_index::ShardCounts &right) noexcept
        {
            return left.nodes == right.nodes && left.edges == right.edges &&
                   left.components == right.components && left.blocks == right.blocks;
        }

        void
        validate_reader_mapping_identity(const spqr_partition_index::Reader &reader,
                                         const spqr_partition_index::MappedPartitionViews &mapped)
        {
            if (!mapped.valid() ||
                !same_counts(reader.global_counts(), mapped.index().global_counts()) ||
                reader.shards().size() != mapped.index().shards().size() ||
                reader.sections().size() != mapped.index().sections().size())
            {
                strict_fail("Reader/mmap outer-v4 identity");
            }
            for (std::size_t index = 0; index != reader.shards().size(); ++index)
            {
                const auto &left = reader.shards()[index];
                const auto &right = mapped.index().shards()[index].descriptor;
                if (left.offset != right.offset || left.size != right.size ||
                    !same_counts(left.counts, right.counts))
                {
                    strict_fail("Reader/mmap shard identity");
                }
            }
            for (std::size_t index = 0; index != reader.sections().size(); ++index)
            {
                const auto &left = reader.sections()[index];
                const auto &right = mapped.index().sections()[index].descriptor;
                if (left.type != right.type || left.offset != right.offset ||
                    left.size != right.size)
                {
                    strict_fail("Reader/mmap section identity");
                }
            }
        }

        void validate_mapped_certificate(const PartitionStrictMappedCertificate &certificate,
                                         std::size_t canonical_names)
        {
            validate_selection(certificate.selection);
            validate_classifier_certificate_fields(certificate.classifier, canonical_names,
                                                   certificate.classifier.emitted_pairs);
            if (certificate.reload_version != 1u || certificate.requested_workers == 0u ||
                certificate.effective_workers == 0u || certificate.consumer_calls != 1u ||
                certificate.classifier.selection != CompactSelection::All ||
                !certificate.all_topology_route ||
                certificate.all_topology.orchestrator_version !=
                    spqr_topology::all_topology_orchestrator_version ||
                certificate.all_topology.workers != certificate.effective_workers ||
                certificate.overlay_merge.merge_version != 2u)
            {
                strict_fail("mapped strict callback certificate");
            }
            validate_strict_topology_scope(certificate.all_topology, certificate.selection);
        }

        class StreamWriterRowSink final : public PartitionAllRowSink
        {
          public:
            explicit StreamWriterRowSink(PartitionAllStreamWriter &writer) noexcept
                : writer_(writer)
            {
            }

            void push(const PartitionAllRow &row) override { writer_.push(row); }

          private:
            PartitionAllStreamWriter &writer_;
        };

        class StrictVectorRowSink final : public PartitionAllRowSink
        {
          public:
            explicit StrictVectorRowSink(std::vector<PartitionAllRow> &rows) noexcept : rows_(rows)
            {
            }

            void push(const PartitionAllRow &row) override { rows_.push_back(row); }

          private:
            std::vector<PartitionAllRow> &rows_;
        };

        std::string
        render_oriented_name(const spqr_partition_index::MappedGlobalNodeNamesView &names,
                             std::uint64_t raw)
        {
            if (raw >= names.count() || raw >= names.trash_begin())
            {
                strict_fail("oriented event raw endpoint");
            }
            const auto borrowed = names.name(raw);
            if (borrowed.is_string())
            {
                const std::string_view value = borrowed.string_view_value();
                if (value.empty())
                    strict_fail("empty oriented event name");
                return std::string(value);
            }
            std::array<char, 20> storage{};
            const auto encoded = std::to_chars(storage.data(), storage.data() + storage.size(),
                                               borrowed.numeric_value());
            if (encoded.ec != std::errc{})
            {
                strict_fail("numeric oriented event name");
            }
            return std::string(storage.data(), encoded.ptr);
        }

        NameId find_oriented_name(const std::vector<std::string> &names, const std::string &value)
        {
            const auto found = std::lower_bound(names.begin(), names.end(), value);
            if (found == names.end() || *found != value)
            {
                strict_fail("oriented event name was not interned");
            }
            const std::size_t index = static_cast<std::size_t>(found - names.begin());
            if (index > std::numeric_limits<NameId>::max())
            {
                strict_fail("oriented name id overflow");
            }
            return static_cast<NameId>(index);
        }

        StrengthClass strict_profile_strength(std::uint32_t first, std::uint32_t second) noexcept
        {
            if (first == 0u || second == 0u)
            {
                return StrengthClass::Unknown;
            }
            return first == second ? StrengthClass::Iso : StrengthClass::Allo;
        }

        struct StrictOrientedRows
        {
            std::vector<std::string> names;
            std::vector<NameId> bidirected_name_remap;
            PartitionAllOrientedOverlay overlay;
        };

        StrictOrientedRows build_strict_oriented_rows(const StrictCanonicalBuild &built,
                                                      const StrictBindings &bindings)
        {
            StrictOrientedRows result;
            const auto &bidirected_names = built.canonical.candidates().names;
            const std::size_t half_max = std::vector<std::uint64_t>{}.max_size() / 2u;
            if (built.directed_superbubbles.size() > half_max ||
                built.signed_ultrabubbles.size() > half_max - built.directed_superbubbles.size())
            {
                strict_fail("oriented event ordinal capacity");
            }
            std::vector<std::uint64_t> event_ordinals;
            event_ordinals.reserve(
                (built.directed_superbubbles.size() + built.signed_ultrabubbles.size()) * 2u);
            for (const auto &event : built.directed_superbubbles)
            {
                event_ordinals.push_back(event.source_global_raw_ordinal);
                event_ordinals.push_back(event.target_global_raw_ordinal);
            }
            for (const auto &event : built.signed_ultrabubbles)
            {
                event_ordinals.push_back(event.first_raw_ordinal);
                event_ordinals.push_back(event.second_raw_ordinal);
            }
            std::sort(event_ordinals.begin(), event_ordinals.end());
            event_ordinals.erase(std::unique(event_ordinals.begin(), event_ordinals.end()),
                                 event_ordinals.end());

            result.names = bidirected_names;
            if (event_ordinals.size() > result.names.max_size() - result.names.size())
            {
                strict_fail("oriented output name capacity");
            }
            result.names.reserve(result.names.size() + event_ordinals.size());
            for (const std::uint64_t raw : event_ordinals)
            {
                result.names.push_back(render_oriented_name(bindings.names, raw));
            }
            std::sort(result.names.begin(), result.names.end());
            result.names.erase(std::unique(result.names.begin(), result.names.end()),
                               result.names.end());

            std::vector<NameId> event_name_ids;
            event_name_ids.reserve(event_ordinals.size());
            for (const std::uint64_t raw : event_ordinals)
            {
                event_name_ids.push_back(
                    find_oriented_name(result.names, render_oriented_name(bindings.names, raw)));
            }
            const std::uint64_t maximum_names =
                static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u;
            if (result.names.size() > maximum_names)
            {
                strict_fail("oriented output name table exceeds NameId");
            }

            result.bidirected_name_remap.reserve(bidirected_names.size());
            for (const std::string &name : bidirected_names)
            {
                result.bidirected_name_remap.push_back(find_oriented_name(result.names, name));
            }

            std::vector<std::uint32_t> profiles(result.names.size(), invalid_partition_profile_id);
            std::vector<std::uint8_t> profile_bound(result.names.size(), 0u);
            const auto bind_profile = [&](NameId name, std::uint64_t raw)
            {
                if (raw >= bindings.raw_nodes)
                {
                    strict_fail("oriented haplotype postings raw endpoint");
                }
                const std::uint32_t profile = bindings.postings.profile_id(raw);
                if (profile_bound[name] != 0u && profiles[name] != profile)
                {
                    strict_fail(
                        "aliased oriented names have different haplotype postings profiles");
                }
                profiles[name] = profile;
                profile_bound[name] = 1u;
                return profile;
            };

            for (std::size_t old_name = 0u; old_name != bidirected_names.size(); ++old_name)
            {
                const NameId mapped = result.bidirected_name_remap[old_name];
                const CanonicalRawOrdinalSpan ordinals =
                    built.canonical.raw_ordinals(static_cast<NameId>(old_name));
                if (ordinals.size == 0u)
                {
                    strict_fail("bidirected name has no raw profile binding");
                }
                for (std::uint64_t index = 0u; index != ordinals.size; ++index)
                {
                    (void)bind_profile(mapped, ordinals.at(index));
                }
            }

            const auto endpoint = [&](std::uint64_t raw)
            {
                const auto found =
                    std::lower_bound(event_ordinals.begin(), event_ordinals.end(), raw);
                if (found == event_ordinals.end() || *found != raw)
                {
                    strict_fail("oriented event ordinal was not interned");
                }
                const std::size_t index = static_cast<std::size_t>(found - event_ordinals.begin());
                const NameId name = event_name_ids.at(index);
                const std::uint32_t profile = bind_profile(name, raw);
                return std::pair<NameId, std::uint32_t>{name, profile};
            };

            std::vector<PartitionAllRow> superbubbles;
            superbubbles.reserve(built.directed_superbubbles.size());
            constexpr std::uint8_t superbubble_mask =
                static_cast<std::uint8_t>(TopologySuperbubble);
            for (const auto &event : built.directed_superbubbles)
            {
                const auto source = endpoint(event.source_global_raw_ordinal);
                const auto target = endpoint(event.target_global_raw_ordinal);
                PartitionAllRow row;
                row.first = source.first;
                row.second = target.first;
                row.strength = strict_profile_strength(source.second, target.second);
                row.topology_mask = superbubble_mask;
                row.nontrivial_topology_mask = event.nontrivial ? superbubble_mask : 0u;
                row.first_profile = source.second;
                row.second_profile = target.second;
                row.first_reverse = event.source_reverse;
                row.second_reverse = event.target_reverse;
                superbubbles.push_back(row);
            }

            std::vector<PartitionAllRow> ultrabubbles;
            ultrabubbles.reserve(built.signed_ultrabubbles.size());
            for (const auto &event : built.signed_ultrabubbles)
            {
                const auto first = endpoint(event.first_raw_ordinal);
                const auto second = endpoint(event.second_raw_ordinal);
                PartitionAllRow row;
                row.first = first.first;
                row.second = second.first;
                row.strength = strict_profile_strength(first.second, second.second);
                row.topology_mask = event.topology_mask;
                row.nontrivial_topology_mask = event.nontrivial_topology_mask;
                row.first_profile = first.second;
                row.second_profile = second.second;
                const PartitionUltrabubbleHandleOrientation orientation =
                    partition_ultrabubble_sides_to_handle_orientation(event.first_sign,
                                                                      event.second_sign);
                row.first_reverse = orientation.first_reverse;
                row.second_reverse = orientation.second_reverse;
                ultrabubbles.push_back(row);
            }

            result.overlay = reduce_partition_all_oriented_events(std::move(superbubbles),
                                                                  std::move(ultrabubbles));
            if (result.overlay.certificate.input_superbubble_events !=
                    built.directed_superbubbles.size() ||
                result.overlay.certificate.input_ultrabubble_events !=
                    built.signed_ultrabubbles.size())
            {
                strict_fail("oriented overlay input event counts");
            }
            return result;
        }

        void
        validate_strict_stream_certificate_impl(const PartitionStrictStreamCertificate &certificate)
        {
            if (certificate.reload_version != 4u)
            {
                strict_fail("strict TOPVIEW stream certificate version");
            }
            validate_selection(certificate.selection);
            const auto &writer = certificate.writer;
            if (!certificate.all_topology_route || certificate.requested_workers == 0u ||
                certificate.effective_workers == 0u ||
                certificate.effective_workers > certificate.requested_workers ||
                writer.writer_version != 3u || writer.sinks.size() != 1u ||
                writer.sinks.front().selection != certificate.selection)
            {
                strict_fail("strict TOPVIEW stream certificate");
            }
            validate_partition_top_view_merge_certificate(certificate.top_view, writer);

            // Version 4 does not use the classifier counts. They must be zero
            if (certificate.classifier.input_pairs != 0u ||
                certificate.classifier.emitted_pairs != 0u ||
                certificate.oriented_overlay.input_superbubble_events != 0u ||
                certificate.oriented_overlay.input_ultrabubble_events != 0u ||
                certificate.oriented_overlay.emitted_rows != 0u ||
                certificate.oriented_merge.bidirected_input_rows != 0u ||
                certificate.oriented_merge.oriented_overlay_rows != 0u ||
                certificate.oriented_merge.emitted_rows != 0u)
            {
                strict_fail("mixed legacy/TOPVIEW stream certificate");
            }
        }

        template <class Consumer>
        PartitionStrictMappedCertificate
        reload_partition_strict_mapped_impl(const spqr_partition_index::Reader &reader,
                                            const std::string &outer_v4_path, std::uint32_t workers,
                                            CompactSelection selection, bool capture_oriented,
                                            Consumer &&consumer)
        {
            validate_selection(selection);
            if (outer_v4_path.empty() || workers == 0u)
            {
                strict_fail("mapped strict callback arguments");
            }

            spqr_partition_index::MappedPartitionViews mapped(outer_v4_path);
            validate_reader_mapping_identity(reader, mapped);
            const StrictBindings bindings = bind_strict_inputs(mapped);
            StrictCanonicalBuild built = build_strict_canonical(
                mapped, bindings.names, bindings.raw_nodes, selection, workers, capture_oriented);

            PartitionStrictMappedCertificate certificate;
            certificate.selection = selection;
            certificate.all_topology_route = built.all_topology_route;
            certificate.requested_workers = workers;
            certificate.effective_workers = built.effective_workers;
            certificate.overlay_merge = built.canonical.overlay_certificate();
            certificate.all_topology = built.all_topology;

            // All checks are done before the callback, and it runs once and can't be replayed
            certificate.consumer_calls = 1u;
            certificate.classifier = consumer(built, bindings);
            validate_mapped_certificate(certificate, built.canonical.candidates().names.size());
            return certificate;
        }

    }

    void validate_partition_strict_stream_certificate(
        const PartitionStrictStreamCertificate &certificate)
    {
        validate_strict_stream_certificate_impl(certificate);
    }

    spqr_partition_index::MappedGlobalNodeNamesView bind_partition_strict_global_names(
        spqr_partition_index::MappedOuterV4Index::ByteSpan payload,
        const spqr_partition_index::haplotype_postings::View &postings,
        std::uint64_t expected_graph_nodes)
    {
        if (payload.data == nullptr || payload.size == 0u ||
            payload.size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            strict_fail("GLOBNAME payload");
        }
        if (!postings.valid() || postings.counts().graph_nodes != expected_graph_nodes ||
            !postings.has_exact_payload_fingerprints() || !postings.has_canonical_name_union() ||
            !postings.topology_validated())
        {
            strict_fail("haplotype postings binding");
        }

        auto names = spqr_partition_index::MappedGlobalNodeNamesView::bind_shallow(payload);
        if (!names.valid() || names.count() != expected_graph_nodes ||
            names.trash_begin() > names.count())
        {
            strict_fail("GLOBNAME node binding");
        }

        const std::string_view bytes(reinterpret_cast<const char *>(payload.data),
                                     static_cast<std::size_t>(payload.size));
        const std::string digest = bfcore::sha256_hex(bytes);
        if (!digest_matches_hex(postings.header().globname_fingerprint, digest))
        {
            strict_fail("GLOBNAME payload fingerprint does not match haplotype postings");
        }
        return names;
    }

    PartitionStrictStreamCertificate
    reload_partition_strict_to_tsv(const std::string &outer_v4_path, const std::string &output_path,
                                   CompactSelection selection, bool include_trivial,
                                   std::uint32_t workers)
    {
        validate_selection(selection);
        if (outer_v4_path.empty() || output_path.empty() || outer_v4_path == output_path)
        {
            strict_fail("strict TOPVIEW stream paths");
        }
        if (workers == 0u)
            strict_fail("zero workers");

        // Bubbles are never read from the index. Recompute them from the mapped trees
        PartitionTopViewStreamResult streamed = compute_partition_spqr_to_tsv(
            outer_v4_path, output_path, selection, include_trivial, workers);

        PartitionStrictStreamCertificate certificate;
        certificate.selection = selection;
        certificate.all_topology_route = true;
        certificate.requested_workers = workers;
        certificate.effective_workers = workers;
        certificate.writer = std::move(streamed.writer);
        certificate.top_view = std::move(streamed.merge);
        validate_partition_strict_stream_certificate(certificate);
        return certificate;
    }

}
