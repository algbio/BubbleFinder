// Answers a query on a saved .spqri index. It fills the top view from the stored SPQR trees and writes the
// bubbles from it.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/top_view.hpp"
#include "stats/requests.hpp"
#include "util/spqr_partition_strict_reload.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqri_builder.hpp"
#include "io/graph_io.hpp"
#include "io/snarl_clique_cover.hpp"
#include "util/index_haplotypes.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/all_output.hpp"
#include "util/all_topology.hpp"

// Reloads the saved bubble tables of a partitioned index and builds the minimal pairs
// (see --minimality) from them.
namespace haplobubble
{
    namespace
    {

        namespace tv = spqr_partition_index::top_view;
        namespace hp = spqr_partition_index::haplotype_postings;

        class ReloadPhaseTimer
        {
          public:
            ReloadPhaseTimer()
                : enabled_(std::getenv("BF_PROFILE_TOPVIEW_RELOAD") != nullptr),
                  previous_(enabled_ ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{})
            {
            }

            void mark(const char *phase)
            {
                if (!enabled_)
                    return;
                const auto now = std::chrono::steady_clock::now();
                std::fprintf(stderr, "[topview-reload] phase=%s seconds=%.6f\n", phase,
                             std::chrono::duration<double>(now - previous_).count());
                previous_ = now;
            }

          private:
            bool enabled_;
            std::chrono::steady_clock::time_point previous_;
        };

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

        class GlobalNamesRef
        {
          public:
            static GlobalNamesRef
            borrow(const spqr_partition_index::MappedGlobalNodeNamesView &mapped)
            {
                if (!mapped.valid())
                    fail("mapped GLOBNAME view is not bound");
                GlobalNamesRef result;
                result.mapped_ = &mapped;
                return result;
            }

            static GlobalNamesRef borrow(const gfa_wide::Graph &direct)
            {
                if (direct.node_count() == 0u)
                    fail("direct GFA name table is empty");
                GlobalNamesRef result;
                result.direct_ = &direct;
                return result;
            }

            std::uint64_t count() const
            {
                if (mapped_ != nullptr)
                    return mapped_->count();
                if (direct_ != nullptr)
                    return direct_->node_count();
                fail("unbound global name source");
            }

            bool dense_numeric_range(std::uint64_t &base, std::uint64_t &size) const
            {
                if (mapped_ != nullptr)
                {
                    if (mapped_->has_stored_names() || mapped_->trash_begin() != mapped_->count())
                    {
                        return false;
                    }
                    base = mapped_->numeric_base();
                    size = mapped_->count();
                    return true;
                }
                if (direct_ != nullptr && direct_->has_dense_numeric_names())
                {
                    base = direct_->numeric_name_base();
                    size = direct_->node_count();
                    return true;
                }
                return false;
            }

            std::uint64_t trash_begin() const
            {
                if (mapped_ != nullptr)
                    return mapped_->trash_begin();
                if (direct_ != nullptr)
                    return std::min(direct_->trash_node_begin, direct_->node_count());
                fail("unbound global name source");
            }

            spqr_partition_index::BorrowedGlobalNodeName name(std::uint64_t ordinal) const
            {
                if (mapped_ != nullptr)
                    return mapped_->name(ordinal);
                if (direct_ == nullptr || ordinal >= direct_->node_count())
                {
                    fail("direct global name ordinal");
                }
                if (direct_->node_has_numeric_name(ordinal))
                {
                    return spqr_partition_index::BorrowedGlobalNodeName::from_numeric(
                        direct_->numeric_node_name(ordinal));
                }
                return spqr_partition_index::BorrowedGlobalNodeName::from_string(
                    direct_->node_name(ordinal));
            }

          private:
            const spqr_partition_index::MappedGlobalNodeNamesView *mapped_ = nullptr;
            const gfa_wide::Graph *direct_ = nullptr;
        };

        struct ProfileWordsRef
        {
            const std::uint64_t *data = nullptr;
            std::uint64_t size = 0u;

            std::uint64_t at(std::uint64_t index) const
            {
                if (data == nullptr || index >= size)
                {
                    fail("profile word index");
                }
                return data[static_cast<std::size_t>(index)];
            }
        };

        class ProfileRef
        {
          public:
            static ProfileRef borrow(const hp::View &mapped)
            {
                if (!mapped.valid())
                    fail("mapped haplotype postings view is not bound");
                ProfileRef result;
                result.mapped_ = &mapped;
                return result;
            }

            static ProfileRef borrow(const hp::PreparedProfileView &direct)
            {
                if (!direct.valid())
                    fail("prepared haplotype postings view is not bound");
                ProfileRef result;
                result.direct_ = &direct;
                return result;
            }

            const hp::Counts &counts() const
            {
                if (mapped_ != nullptr)
                    return mapped_->counts();
                if (direct_ != nullptr)
                    return direct_->counts();
                fail("unbound profile source");
            }

            std::uint32_t profile_id(std::uint64_t graph_node) const
            {
                if (mapped_ != nullptr)
                    return mapped_->profile_id(graph_node);
                if (direct_ != nullptr)
                    return direct_->profile_id(graph_node);
                fail("unbound profile source");
            }

            ProfileWordsRef profile_words(std::uint32_t profile_id) const
            {
                if (mapped_ != nullptr)
                {
                    const auto words = mapped_->profile_words(profile_id);
                    return {words.data, words.size};
                }
                if (direct_ != nullptr)
                {
                    const auto words = direct_->profile_words(profile_id);
                    return {words.data, words.size};
                }
                fail("unbound profile source");
            }

          private:
            const hp::View *mapped_ = nullptr;
            const hp::PreparedProfileView *direct_ = nullptr;
        };

        struct BoundTopViews
        {
            spqr_partition_index::MappedOuterV4Index outer;
            hp::View postings;
            spqr_partition_index::MappedGlobalNodeNamesView names;
            std::vector<tv::TopViewRef> views;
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
                result.views.push_back(tv::TopViewRef::borrow(
                    tv::MappedTopView::bind({payload.data, payload.size}, expected)));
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

        // Writes the little endian file read by the counting tool, buffered. Normal queries do not use it
        class FactorExportOutput
        {
          public:
            explicit FactorExportOutput(std::ostream &out) : out_(out) {}
            void byte(std::uint8_t value)
            {
                if (used_ == data_.size())
                    flush();
                data_[used_++] = static_cast<char>(value);
            }
            void u16(std::uint16_t value)
            {
                for (unsigned i = 0; i < 2; ++i)
                    byte(value >> (8 * i));
            }
            void u32(std::uint32_t value)
            {
                for (unsigned i = 0; i < 4; ++i)
                    byte(value >> (8 * i));
            }
            void u64(std::uint64_t value)
            {
                for (unsigned i = 0; i < 8; ++i)
                    byte(value >> (8 * i));
            }
            void magic(const char *value)
            {
                for (unsigned i = 0; i < 8; ++i)
                    byte(value[i]);
            }
            void flush()
            {
                out_.write(data_.data(), static_cast<std::streamsize>(used_));
                if (!out_)
                    fail("factor export write");
                used_ = 0;
            }
            void header(std::uint64_t vertices, std::uint64_t profiles, std::uint64_t words,
                        std::uint64_t cliques, std::uint64_t pairs, std::uint64_t oriented)
            {
                magic("BFUCF001");
                u32(1);
                u32(0);
                for (auto value : {vertices, profiles, words, cliques, pairs, oriented})
                    u64(value);
            }

          private:
            std::ostream &out_;
            std::array<char, 65536> data_{};
            std::size_t used_ = 0;
        };

        class TopViewNamespace
        {
          public:
            TopViewNamespace(const std::vector<tv::TopViewRef> &views, GlobalNamesRef names,
                             ProfileRef postings, PartitionTopViewMergeCertificate &certificate)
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

            std::string_view name(NameId id, std::array<char, 20> &storage) const
            {
                const ReferencedAtom &referenced = entry(id);
                const auto &atom = views_[referenced.shard].atoms().at(referenced.atom);
                const auto name = names_.name(atom.representative_global_raw);
                return rendered_name(name, storage);
            }

            void append_name(NameId id, std::string &output) const
            {
                std::array<char, 20> storage{};
                append_escaped(output, name(id, storage));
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

            bool empty_profile(NameId id) { return empty(profile(id)); }

            bool same_profile(NameId first, NameId second)
            {
                return equal(profile(first), profile(second));
            }

            void prepare_parallel_profiles()
            {
                if (profiles_frozen_)
                    return;
                // Do all lazy updates now, on this thread, and after this the workers only read
                for (auto &entry : entries_)
                {
                    auto &cached = entry.profile;
                    if (cached.direct_id == CachedProfile::uninitialized &&
                        cached.union_index == CachedProfile::uninitialized)
                    {
                        cached = build_profile(entry);
                        add(certificate_.profile_cache_misses, 1u,
                            "TOPVIEW profile cache count overflow");
                    }
                }
                profiles_frozen_ = true;
            }

            // Only used by the stats export, not by normal query output
            void visit_classified_vertices(
                const std::function<void(NameId, std::string_view, std::uint32_t)> &consume)
            {
                const auto width = postings_.counts().words_per_profile;
                std::vector<std::vector<std::uint64_t>> groups(
                    1, std::vector<std::uint64_t>(width, 0u));
                std::unordered_map<std::uint64_t, std::uint32_t> known;
                std::unordered_multimap<std::uint64_t, std::uint32_t> hashes;
                const auto hash_words = [](const auto &words)
                {
                    std::uint64_t h = 1469598103934665603ull;
                    for (auto w : words)
                    {
                        h ^= w;
                        h *= 1099511628211ull;
                    }
                    return h;
                };
                hashes.emplace(hash_words(groups.front()), 0u);
                std::vector<std::uint64_t> scratch(width);
                for (const auto &e : entries_)
                {
                    const auto p = profile(e.rank);
                    const auto key = p.union_index != CachedProfile::uninitialized
                                         ? (std::uint64_t(p.union_index) << 1) | 1u
                                         : std::uint64_t(p.direct_id) << 1;
                    auto found = known.find(key);
                    std::uint32_t group = 0u;
                    if (found != known.end())
                        group = found->second;
                    else
                    {
                        for (std::uint64_t i = 0; i < width; ++i)
                            scratch[i] = word(p, i);
                        const auto h = hash_words(scratch);
                        const auto range = hashes.equal_range(h);
                        group = CachedProfile::uninitialized;
                        for (auto it = range.first; it != range.second; ++it)
                            if (groups[it->second] == scratch)
                            {
                                group = it->second;
                                break;
                            }
                        if (group == CachedProfile::uninitialized)
                        {
                            if (groups.size() >= CachedProfile::uninitialized)
                                fail("stats class group width");
                            group = static_cast<std::uint32_t>(groups.size());
                            groups.push_back(scratch);
                            hashes.emplace(h, group);
                        }
                        known.emplace(key, group);
                    }
                    std::array<char, 20> storage{};
                    consume(e.rank, name(e.rank, storage), group);
                }
            }

            void export_factor_namespace(FactorExportOutput &out, std::uint64_t cliques,
                                         std::uint64_t pairs, std::uint64_t oriented)
            {
                const auto width = postings_.counts().words_per_profile;
                std::vector<std::uint64_t> dictionary(width, 0u), scratch(width);
                std::unordered_map<std::uint64_t, std::uint32_t> remap;
                std::unordered_multimap<std::uint64_t, std::uint32_t> hashes;
                const auto hash_words = [&](const std::uint64_t *words)
                {
                    std::uint64_t h = 1469598103934665603ull;
                    for (std::uint64_t i = 0; i < width; ++i)
                    {
                        h ^= words[i];
                        h *= 1099511628211ull;
                    }
                    return h;
                };
                hashes.emplace(hash_words(dictionary.data()), 0u);
                const auto profile_key = [](CachedProfile p)
                {
                    return p.union_index != CachedProfile::uninitialized
                               ? (std::uint64_t(p.union_index) << 1) | 1u
                               : std::uint64_t(p.direct_id) << 1;
                };
                std::uint64_t count = 1;
                for (const auto &entry : entries_)
                {
                    const auto p = profile(entry.rank);
                    const auto key = profile_key(p);
                    if (remap.find(key) != remap.end())
                        continue;
                    for (std::uint64_t i = 0; i < width; ++i)
                        scratch[i] = word(p, i);
                    const auto h = hash_words(scratch.data());
                    const auto range = hashes.equal_range(h);
                    auto id = CachedProfile::uninitialized;
                    for (auto it = range.first; it != range.second; ++it)
                    {
                        if (std::equal(scratch.begin(), scratch.end(),
                                       dictionary.begin() + it->second * width))
                        {
                            id = it->second;
                            break;
                        }
                    }
                    if (id == CachedProfile::uninitialized)
                    {
                        if (count >= CachedProfile::uninitialized)
                            fail("factor profile ID overflow");
                        id = static_cast<std::uint32_t>(count++);
                        dictionary.insert(dictionary.end(), scratch.begin(), scratch.end());
                        hashes.emplace(h, id);
                    }
                    remap.emplace(key, id);
                }
                out.header(entries_.size(), count, width, cliques, pairs, oriented);
                for (auto value : dictionary)
                    out.u64(value);
                for (const auto &entry : entries_)
                {
                    out.u32(entry.rank);
                    out.u32(remap.at(profile_key(profile(entry.rank))));
                }
            }

          private:
            struct ReferencedAtom
            {
                std::uint32_t rank = tv::invalid_id;
                std::uint32_t shard = tv::invalid_id;
                std::uint64_t atom = tv::invalid_u64;
                CachedProfile profile{};
            };

            void validate_atom(const tv::TopViewRef &view, std::uint64_t ordinal,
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
                std::uint64_t atom_upper_bound = 0u;
                for (const auto &view : views_)
                {
                    add(atom_upper_bound, view.atoms().size, "TOPVIEW atom reserve overflow");
                }
                atom_upper_bound = std::min(atom_upper_bound, canonical_names_);
                if (atom_upper_bound > entries_.max_size())
                {
                    fail("TOPVIEW referenced atom reserve size");
                }
                // Reserve once. Growing would keep two copies of a huge list in memory
                entries_.reserve(static_cast<std::size_t>(atom_upper_bound));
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
                    if (profiles_frozen_)
                        fail("unprepared profile in parallel factor output");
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

            const std::vector<tv::TopViewRef> &views_;
            GlobalNamesRef names_;
            ProfileRef postings_;
            PartitionTopViewMergeCertificate &certificate_;
            std::uint64_t canonical_names_ = 0u;
            std::vector<ReferencedAtom> entries_;
            std::vector<std::uint32_t> lookup_;
            std::uint64_t lookup_mask_ = 0u;
            std::vector<std::vector<std::uint64_t>> union_profiles_;
            bool profiles_frozen_ = false;
        };

        struct StructuralRow
        {
            PartitionAllOrientedKey key{};
            std::uint8_t topology_mask = 0u;
            std::uint8_t nontrivial_mask = 0u;
        };

        using InputRange = std::pair<std::uint64_t, std::uint64_t>;

        class BaseFactorCursor
        {
          public:
            enum class Kind : std::uint8_t
            {
                pairs,
                clique
            };

            static BaseFactorCursor pairs(const tv::TopViewRef &view, std::uint64_t begin = 0u,
                                          std::uint64_t end = tv::invalid_u64)
            {
                BaseFactorCursor result(view, Kind::pairs);
                if (end == tv::invalid_u64)
                    end = view.pair_factors().size;
                if (begin > end || end > view.pair_factors().size)
                    fail("pair cursor range");
                result.pair_index_ = begin;
                result.pair_end_ = end;
                result.seek_pair();
                if (begin && begin < end)
                {
                    const auto first = result.current_.key;
                    --result.pair_index_;
                    result.seek_pair();
                    if (!(result.current_.key < first))
                        fail("pair order at range boundary");
                    ++result.pair_index_;
                    result.seek_pair();
                }
                return result;
            }

            static BaseFactorCursor clique(const tv::TopViewRef &view, std::uint64_t clique_index)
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
            BaseFactorCursor(const tv::TopViewRef &view, Kind kind) : view_(&view), kind_(kind) {}

            static NameId rank(const tv::TopViewRef &view, std::uint32_t atom)
            {
                const auto atoms = view.atoms();
                if (atom >= atoms.size)
                    fail("TOPVIEW factor atom");
                return atoms.at(atom).canonical_name_rank;
            }

            void seek_pair()
            {
                const auto pairs = view_->pair_factors();
                if (pair_index_ == pair_end_)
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
                tv::CliqueExceptionRecord previous_exception{};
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
                        (index != 0u &&
                         std::pair{previous_exception.first_index,
                                   previous_exception.second_index} >=
                             std::pair{exception.first_index, exception.second_index}))
                    {
                        fail("TOPVIEW clique exception");
                    }
                    previous_exception = exception;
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

            const tv::TopViewRef *view_ = nullptr;
            Kind kind_ = Kind::pairs;
            std::uint64_t pair_index_ = 0u;
            std::uint64_t pair_end_ = 0u;
            std::uint64_t clique_index_ = 0u;
            tv::CliqueFactorRecord clique_{};
            std::uint32_t first_index_ = 0u;
            std::uint32_t second_index_ = 1u;
            std::uint32_t exception_index_ = 0u;
            StructuralRow current_{};
            bool empty_ = true;
        };

        PartitionAllOrientedKey clique_lower_bound(const tv::TopViewRef &view,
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

        void count_base_catalogue(const tv::TopViewRef &view,
                                  PartitionTopViewMergeCertificate &certificate,
                                  bool include_cliques)
        {
            add(certificate.pair_factors, view.pair_factors().size, "TOPVIEW pair count overflow");
            add(certificate.clique_factors, view.cliques().size, "TOPVIEW clique count overflow");
            add(certificate.clique_endpoints, view.clique_endpoints().size,
                "TOPVIEW clique endpoint count overflow");
            add(certificate.clique_exceptions, view.clique_exceptions().size,
                "TOPVIEW clique exception count overflow");
            const auto small = view.query_small_s3();
            if (small.size && include_cliques)
                fail("query S3 requires factor-preserving rendering");
            add(certificate.clique_factors, small.size, "query S3 logical factors");
            add(certificate.clique_endpoints, small.size * 3u, "query S3 logical endpoints");
            for (std::uint64_t i = 0; i < small.size; ++i)
                add(certificate.clique_exceptions, small.at(i).exception_count(),
                    "query S3 logical exceptions");
        }

        class BaseStream
        {
          public:
            BaseStream(const std::vector<tv::TopViewRef> &views,
                       PartitionTopViewMergeCertificate &certificate,
                       bool include_plain_cliques = true, bool include_exception_cliques = true,
                       const std::vector<InputRange> *ranges = nullptr)
                : views_(views), next_clique_(views.size(), 0u), certificate_(certificate),
                  include_plain_cliques_(include_plain_cliques),
                  include_exception_cliques_(include_exception_cliques)
            {
                if (ranges && (ranges->size() != views_.size() || include_plain_cliques_ ||
                               include_exception_cliques_))
                    fail("base stream range binding");
                for (std::size_t shard = 0u; shard < views_.size(); ++shard)
                {
                    const auto &view = views_[shard];
                    if (!ranges)
                        count_base_catalogue(view, certificate_,
                                             include_plain_cliques_ || include_exception_cliques_);
                    else
                        next_clique_[shard] = view.cliques().size;
                    const auto range =
                        ranges ? ranges->at(shard) : InputRange{0u, view.pair_factors().size};
                    BaseFactorCursor cursor =
                        BaseFactorCursor::pairs(view, range.first, range.second);
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                    if (include_plain_cliques_ || include_exception_cliques_)
                        enqueue_next_clique(shard);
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

            bool should_admit_clique(std::size_t shard, std::uint64_t clique_index) const
            {
                const auto cliques = views_[shard].cliques();
                if (clique_index >= cliques.size)
                    return false;
                const auto &clique = cliques.at(clique_index);
                return clique.exceptions_count == 0u ? include_plain_cliques_
                                                     : include_exception_cliques_;
            }

            struct CliqueFrontier
            {
                std::size_t shard;
                PartitionAllOrientedKey key;
            };
            struct FrontierCompare
            {
                bool operator()(const CliqueFrontier &a, const CliqueFrontier &b) const
                {
                    if (a.key == b.key)
                        return a.shard > b.shard;
                    return b.key < a.key;
                }
            };

            void enqueue_next_clique(std::size_t shard)
            {
                const auto cliques = views_[shard].cliques();
                while (next_clique_[shard] != cliques.size &&
                       !should_admit_clique(shard, next_clique_[shard]))
                {
                    ++next_clique_[shard];
                }
                if (next_clique_[shard] != cliques.size)
                {
                    frontiers_.push(
                        {shard, clique_lower_bound(views_[shard], next_clique_[shard])});
                }
            }

            void admit_cliques()
            {
                // Cliques go to their own stream in this mode, so there is nothing to add here
                if (!include_plain_cliques_ && !include_exception_cliques_)
                    return;
                while (!frontiers_.empty())
                {
                    const auto pending = frontiers_.top();
                    const std::size_t shard = pending.shard;
                    const auto frontier = pending.key;
                    if (!heap_.empty() && heap_.top().value().key < frontier)
                        return;
                    frontiers_.pop();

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
                    enqueue_next_clique(shard);
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                    update_peak();
                }
            }

            const std::vector<tv::TopViewRef> &views_;
            std::vector<std::uint64_t> next_clique_;
            PartitionTopViewMergeCertificate &certificate_;
            bool include_plain_cliques_ = true;
            bool include_exception_cliques_ = true;
            std::priority_queue<CliqueFrontier, std::vector<CliqueFrontier>, FrontierCompare>
                frontiers_;
            std::priority_queue<BaseFactorCursor, std::vector<BaseFactorCursor>, CursorCompare>
                heap_;
            StructuralRow current_{};
            bool empty_ = true;
        };

        class OrientedStream
        {
          public:
            OrientedStream(const std::vector<tv::TopViewRef> &views,
                           PartitionTopViewMergeCertificate &certificate,
                           const std::vector<InputRange> *ranges = nullptr)
                : views_(views), positions_(views.size(), 0u), ends_(views.size()),
                  certificate_(certificate), heap_(Compare{this})
            {
                if (ranges && ranges->size() != views_.size())
                    fail("oriented stream range binding");
                for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                {
                    if (!ranges)
                        add(certificate_.oriented_relations,
                            views_[shard].oriented_relations().size,
                            "TOPVIEW relation count overflow");
                    const auto range =
                        ranges ? ranges->at(shard)
                               : InputRange{0u, views_[shard].oriented_relations().size};
                    if (range.first > range.second ||
                        range.second > views_[shard].oriented_relations().size)
                        fail("oriented stream range");
                    positions_[shard] = range.first;
                    ends_[shard] = range.second;
                    if (range.first < range.second)
                    {
                        if (range.first && !(row_at(shard, range.first - 1u).key < row(shard).key))
                            fail("oriented order at range boundary");
                        heap_.push(shard);
                    }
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
                    if (positions_[shard] < ends_[shard])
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
            StructuralRow row(std::size_t shard) const { return row_at(shard, positions_[shard]); }

            StructuralRow row_at(std::size_t shard, std::uint64_t position) const
            {
                const auto &view = views_.at(shard);
                const auto &relation = view.oriented_relations().at(position);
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
            const std::vector<tv::TopViewRef> &views_;
            std::vector<std::uint64_t> positions_;
            std::vector<std::uint64_t> ends_;
            PartitionTopViewMergeCertificate &certificate_;
            std::priority_queue<std::size_t, std::vector<std::size_t>, Compare> heap_;
            StructuralRow current_{};
            bool empty_ = true;
        };

        void add_strength(PartitionTopViewMergeCertificate &certificate, StrengthClass strength,
                          std::uint64_t amount = 1u)
        {
            if (strength == StrengthClass::Iso)
            {
                add(certificate.iso_rows, amount, "TOPVIEW isobubble count overflow");
            }
            else if (strength == StrengthClass::Allo)
            {
                add(certificate.allo_rows, amount, "TOPVIEW allobubble count overflow");
            }
            else
            {
                add(certificate.unknown_rows, amount, "TOPVIEW unknown count overflow");
            }
        }

        std::uint64_t choose_two(std::uint64_t n)
        {
            if (n < 2u)
                return 0u;
            if (n > std::numeric_limits<std::uint64_t>::max() / (n - 1u))
            {
                fail("TOPVIEW clique represented count overflow");
            }
            return (n * (n - 1u)) / 2u;
        }

        std::uint64_t multiply_groups(std::uint64_t left, std::uint64_t right)
        {
            if (left != 0u && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail("TOPVIEW bipartite represented count overflow");
            }
            return left * right;
        }

        struct ProfileEndpointGroup
        {
            std::vector<NameId> names;
            bool empty = false;
        };

        NameId clique_atom_rank(const tv::TopViewRef &view, std::uint32_t atom)
        {
            const auto atoms = view.atoms();
            if (atom >= atoms.size)
                fail("TOPVIEW clique factor atom");
            return atoms.at(atom).canonical_name_rank;
        }

        void validated_plain_clique_names(const tv::TopViewRef &view, std::uint64_t clique_index,
                                          std::vector<NameId> &names)
        {
            const auto cliques = view.cliques();
            const auto endpoints = view.clique_endpoints();
            const auto exceptions = view.clique_exceptions();
            if (clique_index >= cliques.size)
                fail("TOPVIEW plain clique index");
            const auto &clique = cliques.at(clique_index);
            if (clique.endpoints_count < 2u || clique.flags != 0u || clique.reserved != 0u ||
                clique.endpoints_begin > endpoints.size ||
                clique.endpoints_count > endpoints.size - clique.endpoints_begin ||
                clique.exceptions_begin > exceptions.size ||
                clique.exceptions_count > exceptions.size - clique.exceptions_begin ||
                !tv::valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & tv::predicate_two_sep) == 0u)
            {
                fail("TOPVIEW plain clique factor");
            }
            names.clear();
            names.reserve(clique.endpoints_count);
            for (std::uint32_t index = 0u; index != clique.endpoints_count; ++index)
            {
                const NameId rank =
                    clique_atom_rank(view, endpoints.at(clique.endpoints_begin + index));
                if (!names.empty() && names.back() >= rank)
                {
                    fail("TOPVIEW plain clique endpoint order");
                }
                names.push_back(rank);
            }
        }

        struct ProfileEndpointGroups
        {
            std::vector<ProfileEndpointGroup> groups;
            std::vector<std::size_t> group_by_input_index;
            std::size_t active_groups = 0u;
        };

        void group_by_profile(const std::vector<NameId> &names_in, TopViewNamespace &names,
                              ProfileEndpointGroups &result)
        {
            for (std::size_t group = 0u; group != result.active_groups; ++group)
            {
                result.groups[group].names.clear();
            }
            result.active_groups = 0u;
            result.group_by_input_index.resize(names_in.size());
            for (std::size_t input_index = 0u; input_index != names_in.size(); ++input_index)
            {
                const NameId id = names_in[input_index];
                bool placed = false;
                for (std::size_t group_index = 0u; group_index != result.active_groups;
                     ++group_index)
                {
                    auto &group = result.groups[group_index];
                    if (names.same_profile(id, group.names.front()))
                    {
                        group.names.push_back(id);
                        result.group_by_input_index[input_index] = group_index;
                        placed = true;
                        break;
                    }
                }
                if (!placed)
                {
                    if (result.active_groups == result.groups.size())
                    {
                        result.groups.emplace_back();
                    }
                    auto &group = result.groups[result.active_groups];
                    group.empty = names.empty_profile(id);
                    group.names.push_back(id);
                    result.group_by_input_index[input_index] = result.active_groups++;
                }
            }
        }

        struct SparseGroupPairCount
        {
            std::uint64_t key = 0u;
            std::uint64_t count = 0u;
        };

        struct CliqueFactorWorkspace
        {
            struct ExceptionOutput
            {
                NameId first = 0u;
                NameId second = 0u;
                std::uint8_t topology = 0u;
                std::uint8_t nontrivial = 0u;
                StrengthClass strength = StrengthClass::Unknown;
            };
            std::vector<NameId> clique_names;
            ProfileEndpointGroups grouped;
            std::vector<std::uint64_t> same_group_exception_counts;
            std::vector<ExceptionOutput> exception_outputs;
            std::vector<NameId> nonempty_names;
            std::vector<NameId> empty_names;
            PartitionAllFactorRow row;
        };

        // Fast path for small cliques. Keep the clique as is and don't expand it into pairs
        void emit_small_clique_factor(tv::MappedColumn<tv::CliqueExceptionRecord> column,
                                      const tv::CliqueFactorRecord &clique, std::uint8_t topology,
                                      std::uint8_t nontrivial, TopViewNamespace &names,
                                      PartitionAllStreamWriter &writer,
                                      PartitionTopViewMergeCertificate &certificate,
                                      CliqueFactorWorkspace &workspace)
        {
            constexpr auto oriented = tv::predicate_superbubble | tv::predicate_ultrabubble;
            const auto &ids = workspace.clique_names; // sorted, unique
            const unsigned n = static_cast<unsigned>(ids.size());
            const unsigned maximum = n * (n - 1u) / 2u;
            if (clique.exceptions_count > maximum)
                fail("small clique exception count");
            std::array<tv::CliqueExceptionRecord, 3> exceptions{};
            unsigned excluded = 0u;
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
            {
                auto e = column.at(clique.exceptions_begin + i);
                const auto inherited = e.topology_override == tv::topology_mask_inherit
                                           ? clique.topology_mask
                                           : e.topology_override;
                const auto effective = static_cast<std::uint8_t>(inherited & ~oriented);
                const auto nt = static_cast<std::uint8_t>(e.nontrivial_mask & ~oriented);
                if (e.first_index >= e.second_index || e.second_index >= n || e.flags != 0u ||
                    (inherited & ~clique.topology_mask) != 0u || (nt & ~effective) != 0u ||
                    (i &&
                     std::pair{exceptions[i - 1u].first_index, exceptions[i - 1u].second_index} >=
                         std::pair{e.first_index, e.second_index}))
                {
                    fail("TOPVIEW clique exception factor");
                }
                e.topology_override = effective;
                e.nontrivial_mask = nt;
                exceptions[i] = e;
                excluded += effective == 0u;
            }
            // All pairs are excluded. Nothing to write
            if (excluded == maximum)
                return;

            std::array<unsigned, 3> group{}, members{}, first{}, group_size{}, group_exceptions{};
            std::array<bool, 3> empty{};
            unsigned groups = 0u, empty_mask = 0u, nonempty_mask = 0u;
            for (unsigned i = 0; i != n; ++i)
            {
                unsigned g = 0;
                while (g != groups && !names.same_profile(ids[i], ids[first[g]]))
                    ++g;
                if (g == groups)
                {
                    first[g] = i;
                    empty[g] = names.empty_profile(ids[i]);
                    ++groups;
                }
                group[i] = g;
                members[g] |= 1u << i;
                ++group_size[g];
                (empty[g] ? empty_mask : nonempty_mask) |= 1u << i;
            }
            unsigned empty_exceptions = 0u, bipartite_exceptions = 0u, allo_exceptions = 0u;
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
            {
                const auto &e = exceptions[i];
                const auto a = group[e.first_index], b = group[e.second_index];
                if (empty[a] && empty[b])
                    ++empty_exceptions;
                else if (empty[a] || empty[b])
                    ++bipartite_exceptions;
                else if (a == b)
                    ++group_exceptions[a];
                else
                    ++allo_exceptions;
            }
            const auto size = [](unsigned mask) {
                return unsigned((mask & 1u) != 0u) + unsigned((mask & 2u) != 0u) +
                       unsigned((mask & 4u) != 0u);
            };
            const auto choose = [](unsigned n) { return n < 2u ? 0u : n * (n - 1u) / 2u; };
            const auto push = [&](PartitionAllFactorKind kind, unsigned left, unsigned right,
                                  StrengthClass strength, unsigned count, std::uint8_t tm,
                                  std::uint8_t nm)
            {
                auto &row = workspace.row;
                row.left.clear();
                row.right.clear();
                for (unsigned i = 0; i != n; ++i)
                {
                    if (left & (1u << i))
                        row.left.push_back(ids[i]);
                    if (right & (1u << i))
                        row.right.push_back(ids[i]);
                }
                row.kind = kind;
                row.strength = strength;
                row.topology_mask = tm;
                row.nontrivial_topology_mask = nm;
                row.represented_pairs = count;
                writer.push_factor(row);
                add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                add_strength(certificate, strength, count);
            };
            unsigned same_profile_pairs = 0;
            for (unsigned g = 0; g != groups; ++g)
            {
                if (empty[g])
                    continue;
                const auto total = choose(group_size[g]);
                same_profile_pairs += total;
                if (group_exceptions[g] > total)
                    fail("small clique same-profile exceptions");
                const auto count = total - group_exceptions[g];
                if (count)
                    push(group_exceptions[g] ? PartitionAllFactorKind::CliqueExcept
                                             : PartitionAllFactorKind::Clique,
                         members[g], 0u, StrengthClass::Iso, count, topology, nontrivial);
            }
            const auto empty_total = choose(size(empty_mask));
            const auto bipartite_total = size(empty_mask) * size(nonempty_mask);
            const auto nonempty_total = choose(size(nonempty_mask));
            if (empty_exceptions > empty_total || bipartite_exceptions > bipartite_total ||
                same_profile_pairs > nonempty_total ||
                allo_exceptions > nonempty_total - same_profile_pairs)
                fail("small clique cross-profile exceptions");
            if (empty_total > empty_exceptions)
                push(empty_exceptions ? PartitionAllFactorKind::CliqueExcept
                                      : PartitionAllFactorKind::Clique,
                     empty_mask, 0u, StrengthClass::Unknown, empty_total - empty_exceptions,
                     topology, nontrivial);
            if (bipartite_total > bipartite_exceptions)
                push(bipartite_exceptions ? PartitionAllFactorKind::BipartiteExcept
                                          : PartitionAllFactorKind::Bipartite,
                     empty_mask, nonempty_mask, StrengthClass::Unknown,
                     bipartite_total - bipartite_exceptions, topology, nontrivial);
            const auto allo_count = nonempty_total - same_profile_pairs - allo_exceptions;
            if (allo_count)
                push(allo_count == nonempty_total ? PartitionAllFactorKind::Clique
                                                  : PartitionAllFactorKind::CliqueExcept,
                     nonempty_mask, 0u, StrengthClass::Allo, allo_count, topology, nontrivial);
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
            {
                const auto &e = exceptions[i];
                if (!e.topology_override)
                    continue; // no output row, so no strength to set
                const auto a = group[e.first_index], b = group[e.second_index];
                const auto strength = empty[a] || empty[b] ? StrengthClass::Unknown
                                      : a == b             ? StrengthClass::Iso
                                                           : StrengthClass::Allo;
                push(PartitionAllFactorKind::Exception, 1u << e.first_index, 1u << e.second_index,
                     strength, 1u, e.topology_override, e.nontrivial_mask);
            }
        }

        void emit_plain_clique_factor(const tv::TopViewRef &view, std::uint64_t clique_index,
                                      TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                      PartitionTopViewMergeCertificate &certificate,
                                      CliqueFactorWorkspace &workspace, bool local_factors)
        {
            constexpr std::uint8_t oriented_only =
                static_cast<std::uint8_t>(tv::predicate_superbubble | tv::predicate_ultrabubble);
            const auto cliques = view.cliques();
            const auto exceptions = view.clique_exceptions();
            const auto &clique = cliques.at(clique_index);
            std::uint8_t topology = static_cast<std::uint8_t>(
                clique.topology_mask & static_cast<std::uint8_t>(~oriented_only));
            std::uint8_t nontrivial = static_cast<std::uint8_t>(
                clique.nontrivial_mask & static_cast<std::uint8_t>(~oriented_only));
            if (topology == 0u || (nontrivial & static_cast<std::uint8_t>(~topology)) != 0u)
            {
                fail("TOPVIEW plain clique topology after orientation split");
            }

            auto &clique_names = workspace.clique_names;
            validated_plain_clique_names(view, clique_index, clique_names);
            const std::uint64_t all_pairs = choose_two(clique_names.size());
            add(certificate.base_factor_occurrences, all_pairs,
                "TOPVIEW base occurrence count overflow");
            add(certificate.base_unique_pairs, all_pairs, "TOPVIEW base unique count overflow");

            if (local_factors && clique_names.size() <= 3u)
            {
                emit_small_clique_factor(view.clique_exceptions(), clique, topology, nontrivial,
                                         names, writer, certificate, workspace);
                return;
            }

            auto &grouped = workspace.grouped;
            group_by_profile(clique_names, names, grouped);
            auto &groups = grouped.groups;

            auto &same_group_exception_counts = workspace.same_group_exception_counts;
            same_group_exception_counts.assign(grouped.active_groups, 0u);
            std::uint64_t allo_cross_exception_count = 0u;
            std::uint64_t empty_empty_exception_count = 0u;
            std::uint64_t empty_nonempty_exception_count = 0u;

            auto &exception_outputs = workspace.exception_outputs;
            exception_outputs.clear();
            exception_outputs.reserve(clique.exceptions_count);

            tv::CliqueExceptionRecord previous_exception{};
            for (std::uint32_t index = 0u; index != clique.exceptions_count; ++index)
            {
                const auto &exception = exceptions.at(clique.exceptions_begin + index);
                const std::uint8_t inherited =
                    exception.topology_override == tv::topology_mask_inherit
                        ? clique.topology_mask
                        : exception.topology_override;
                std::uint8_t effective = static_cast<std::uint8_t>(
                    inherited & static_cast<std::uint8_t>(~oriented_only));
                std::uint8_t effective_nontrivial = static_cast<std::uint8_t>(
                    exception.nontrivial_mask & static_cast<std::uint8_t>(~oriented_only));
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count || exception.flags != 0u ||
                    (inherited & static_cast<std::uint8_t>(~clique.topology_mask)) != 0u ||
                    (effective_nontrivial & static_cast<std::uint8_t>(~effective)) != 0u ||
                    (index != 0u &&
                     std::pair{previous_exception.first_index, previous_exception.second_index} >=
                         std::pair{exception.first_index, exception.second_index}))
                {
                    fail("TOPVIEW clique exception factor");
                }
                previous_exception = exception;

                const NameId first = clique_names.at(exception.first_index);
                const NameId second = clique_names.at(exception.second_index);
                const std::size_t first_group =
                    grouped.group_by_input_index.at(exception.first_index);
                const std::size_t second_group =
                    grouped.group_by_input_index.at(exception.second_index);
                const bool first_empty = groups[first_group].empty;
                const bool second_empty = groups[second_group].empty;
                if (first_empty || second_empty)
                {
                    if (first_empty && second_empty)
                    {
                        add(empty_empty_exception_count, 1u,
                            "TOPVIEW empty clique exception count overflow");
                    }
                    else
                    {
                        add(empty_nonempty_exception_count, 1u,
                            "TOPVIEW empty bipartite exception count overflow");
                    }
                }
                else if (first_group == second_group)
                {
                    add(same_group_exception_counts[first_group], 1u,
                        "TOPVIEW same-profile exception count overflow");
                }
                else
                {
                    add(allo_cross_exception_count, 1u,
                        "TOPVIEW allobubble cross exception count overflow");
                }
                if (local_factors && effective == 0u)
                    continue;
                exception_outputs.push_back({first, second, effective, effective_nontrivial,
                                             names.classify(first, second)});
            }

            auto push_clique_factor =
                [&](PartitionAllFactorKind kind, const std::vector<NameId> &left,
                    const std::vector<NameId> &right, StrengthClass strength, std::uint64_t count)
            {
                auto &row = workspace.row;
                row.kind = kind;
                row.left = left;
                row.right = right;
                row.strength = strength;
                row.topology_mask = topology;
                row.nontrivial_topology_mask = nontrivial;
                row.represented_pairs = count;
                writer.push_factor(row);
                add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                add_strength(certificate, strength, count);
            };

            auto &nonempty_names = workspace.nonempty_names;
            auto &empty_names = workspace.empty_names;
            nonempty_names.clear();
            empty_names.clear();
            nonempty_names.reserve(clique_names.size());
            for (std::size_t input_index = 0u; input_index != clique_names.size(); ++input_index)
            {
                const std::size_t group = grouped.group_by_input_index[input_index];
                if (groups[group].empty)
                    empty_names.push_back(clique_names[input_index]);
                else
                    nonempty_names.push_back(clique_names[input_index]);
            }

            std::uint64_t same_profile_pair_count = 0u;
            for (std::size_t group = 0u; group != grouped.active_groups; ++group)
            {
                if (groups[group].empty)
                    continue;
                const std::uint64_t maximum = choose_two(groups[group].names.size());
                add(same_profile_pair_count, maximum, "TOPVIEW same-profile pair count overflow");
                const std::uint64_t exceptions_in_group = same_group_exception_counts[group];
                if (exceptions_in_group > maximum)
                {
                    fail("TOPVIEW same-profile exception count exceeds group size");
                }
                const std::uint64_t count = maximum - exceptions_in_group;
                if (count == 0u)
                    continue;
                const PartitionAllFactorKind kind = exceptions_in_group == 0u
                                                        ? PartitionAllFactorKind::Clique
                                                        : PartitionAllFactorKind::CliqueExcept;
                static const std::vector<NameId> empty_group;
                push_clique_factor(kind, groups[group].names, empty_group, StrengthClass::Iso,
                                   count);
            }

            if (empty_names.size() >= 2u)
            {
                const std::uint64_t maximum = choose_two(empty_names.size());
                if (empty_empty_exception_count > maximum)
                {
                    fail("TOPVIEW empty clique exception count exceeds group size");
                }
                const std::uint64_t count = maximum - empty_empty_exception_count;
                if (count != 0u)
                {
                    const PartitionAllFactorKind kind = empty_empty_exception_count == 0u
                                                            ? PartitionAllFactorKind::Clique
                                                            : PartitionAllFactorKind::CliqueExcept;
                    static const std::vector<NameId> empty_group;
                    push_clique_factor(kind, empty_names, empty_group, StrengthClass::Unknown,
                                       count);
                }
            }

            if (!empty_names.empty() && !nonempty_names.empty())
            {
                const std::uint64_t maximum =
                    multiply_groups(empty_names.size(), nonempty_names.size());
                if (empty_nonempty_exception_count > maximum)
                {
                    fail("TOPVIEW empty/nonempty exception count exceeds group size");
                }
                const std::uint64_t count = maximum - empty_nonempty_exception_count;
                if (count != 0u)
                {
                    const PartitionAllFactorKind kind =
                        empty_nonempty_exception_count == 0u
                            ? PartitionAllFactorKind::Bipartite
                            : PartitionAllFactorKind::BipartiteExcept;
                    push_clique_factor(kind, empty_names, nonempty_names, StrengthClass::Unknown,
                                       count);
                }
            }

            if (nonempty_names.size() >= 2u)
            {
                const std::uint64_t all_nonempty_pairs = choose_two(nonempty_names.size());
                if (same_profile_pair_count > all_nonempty_pairs ||
                    allo_cross_exception_count > all_nonempty_pairs - same_profile_pair_count)
                {
                    fail("TOPVIEW allobubble cross exception count exceeds group size");
                }
                const std::uint64_t allo_cross_pairs = all_nonempty_pairs - same_profile_pair_count;
                const std::uint64_t count = allo_cross_pairs - allo_cross_exception_count;
                if (count != 0u)
                {
                    const PartitionAllFactorKind kind = count == all_nonempty_pairs
                                                            ? PartitionAllFactorKind::Clique
                                                            : PartitionAllFactorKind::CliqueExcept;
                    static const std::vector<NameId> empty_group;
                    push_clique_factor(kind, nonempty_names, empty_group, StrengthClass::Allo,
                                       count);
                }
            }

            for (const auto &exception : exception_outputs)
            {
                auto &row = workspace.row;
                row.kind = exception.topology == 0u ? PartitionAllFactorKind::Exclude
                                                    : PartitionAllFactorKind::Exception;
                row.left.assign(1u, exception.first);
                row.right.assign(1u, exception.second);
                row.strength = exception.strength;
                row.topology_mask = exception.topology;
                row.nontrivial_topology_mask = exception.nontrivial;
                row.represented_pairs = exception.topology == 0u ? 0u : 1u;
                writer.push_factor(row);
                if (exception.topology != 0u)
                {
                    add(certificate.final_rows, 1u, "TOPVIEW final row count overflow");
                    add_strength(certificate, exception.strength);
                }
            }
        }

        void emit_clique_range(const tv::TopViewRef &view, std::uint64_t general_begin,
                               std::uint64_t general_end, std::uint64_t small_begin,
                               std::uint64_t small_end, TopViewNamespace &names,
                               PartitionAllStreamWriter &writer,
                               PartitionTopViewMergeCertificate &certificate)
        {
            // Keep reused scratch small. Bigger cliques use a temporary buffer
            constexpr std::uint32_t reusable_endpoint_limit = 64u;
            const bool local_factors = std::getenv("BF_DISABLE_LOCAL_CLIQUE_EMISSION") == nullptr;
            CliqueFactorWorkspace workspace;
            const auto cliques = view.cliques();
            const auto smalls = view.query_small_s3();
            std::uint64_t small_index = small_begin;
            const auto emit_query_s3 = [&]
            {
                const auto small = smalls.at(small_index++);
                std::array<tv::CliqueExceptionRecord, 3> ex{};
                tv::CliqueFactorRecord c;
                c.endpoints_count = 3u;
                c.topology_mask = small.mask(0) & 15u;
                c.nontrivial_mask = small.mask(0) >> 4u;
                for (unsigned q = 0; q < 3u; ++q)
                    if (small.mask(q + 1u) != small.mask(0))
                    {
                        ex[c.exceptions_count++] = {
                            q == 2u ? 1u : 0u, q == 0u ? 1u : 2u,
                            static_cast<std::uint8_t>(small.mask(q + 1u) & 15u),
                            static_cast<std::uint8_t>(small.mask(q + 1u) >> 4u), 0u};
                    }
                workspace.clique_names.assign(small.ranks.begin(), small.ranks.end());
                add(certificate.base_factor_occurrences, 3u, "query S3 base occurrences");
                add(certificate.base_unique_pairs, 3u, "query S3 base pairs");
                emit_small_clique_factor({ex.data(), c.exceptions_count}, c, c.topology_mask,
                                         c.nontrivial_mask, names, writer, certificate, workspace);
            };
            for (std::uint64_t index = general_begin; index != general_end; ++index)
            {
                // Merge the small and general clique lists in factor order, per index part
                const auto c = cliques.at(index);
                while (small_index < small_end)
                {
                    const auto ranks = smalls.at(small_index).ranks;
                    int comparison = 0;
                    for (unsigned v = 0; v < std::min(3u, c.endpoints_count); ++v)
                    {
                        const auto rank = clique_atom_rank(
                            view, view.clique_endpoints().at(c.endpoints_begin + v));
                        if (ranks[v] != rank)
                        {
                            comparison = ranks[v] < rank ? -1 : 1;
                            break;
                        }
                    }
                    if (!comparison)
                        comparison = c.endpoints_count == 3u ? 0 : c.endpoints_count > 3u ? -1 : 1;
                    if (!comparison)
                        fail("query S3 overlaps a general factor without reduction");
                    if (comparison > 0)
                        break;
                    emit_query_s3();
                }
                if (cliques.at(index).endpoints_count <= reusable_endpoint_limit)
                {
                    emit_plain_clique_factor(view, index, names, writer, certificate, workspace,
                                             local_factors);
                }
                else
                {
                    CliqueFactorWorkspace large_workspace;
                    emit_plain_clique_factor(view, index, names, writer, certificate,
                                             large_workspace, local_factors);
                }
            }
            while (small_index < small_end)
                emit_query_s3();
        }

        void emit_plain_clique_factors(const std::vector<tv::TopViewRef> &views,
                                       TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                       PartitionTopViewMergeCertificate &certificate,
                                       std::uint32_t workers)
        {
            const std::uint64_t batch_size =
                std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") ? 4u : 4096u;
            std::uint64_t total = 0u;
            for (const auto &view : views)
            {
                add(total, view.cliques().size, "factor batch count overflow");
                add(total, view.query_small_s3().size, "factor batch count overflow");
            }
            if (workers < 2u || total < batch_size * 2u ||
                std::getenv("BF_DISABLE_PARALLEL_FACTOR_OUTPUT"))
            {
                for (const auto &view : views)
                    emit_clique_range(view, 0u, view.cliques().size, 0u, view.query_small_s3().size,
                                      names, writer, certificate);
                return;
            }
            struct Batch
            {
                std::size_t shard;
                std::uint64_t g0, g1, s0, s1;
            };
            std::vector<Batch> batches;
            for (std::size_t shard = 0; shard < views.size(); ++shard)
            {
                const auto &view = views[shard];
                const auto general = view.cliques();
                const auto smalls = view.query_small_s3();
                // Find each split point by binary search, with no need to build a huge sorted list
                const auto compare = [&](std::uint64_t g, std::uint64_t s)
                {
                    const auto c = general.at(g);
                    const auto ranks = smalls.at(s).ranks;
                    for (unsigned v = 0; v < std::min(3u, c.endpoints_count); ++v)
                    {
                        const auto rank = clique_atom_rank(
                            view, view.clique_endpoints().at(c.endpoints_begin + v));
                        if (rank != ranks[v])
                            return rank < ranks[v] ? -1 : 1;
                    }
                    if (c.endpoints_count == 3u)
                        fail("query S3 overlaps general factor");
                    return c.endpoints_count < 3u ? -1 : 1;
                };
                const auto split = [&](std::uint64_t diagonal)
                {
                    std::uint64_t lo = diagonal > smalls.size ? diagonal - smalls.size : 0u;
                    std::uint64_t hi = std::min(diagonal, general.size);
                    while (lo <= hi)
                    {
                        const auto g = lo + (hi - lo) / 2u, s = diagonal - g;
                        if (g != 0u && s < smalls.size && compare(g - 1u, s) > 0)
                            hi = g - 1u;
                        else if (s != 0u && g < general.size && compare(g, s - 1u) < 0)
                            lo = g + 1u;
                        else
                            return std::pair<std::uint64_t, std::uint64_t>{g, s};
                    }
                    fail("factor merge partition");
                };
                std::uint64_t g = 0u, s = 0u;
                const auto count = general.size + smalls.size;
                for (std::uint64_t begin = 0u; begin < count;)
                {
                    const auto end = begin + std::min(batch_size, count - begin);
                    const auto boundary = split(end);
                    batches.push_back({shard, g, boundary.first, s, boundary.second});
                    g = boundary.first;
                    s = boundary.second;
                    begin = end;
                }
            }
            names.prepare_parallel_profiles();
            std::vector<PartitionTopViewMergeCertificate> partial(batches.size());
            writer.factor_batches(batches.size(), workers,
                                  [&](std::uint64_t index, PartitionAllStreamWriter &output)
                                  {
                                      const auto &b = batches[index];
                                      emit_clique_range(views[b.shard], b.g0, b.g1, b.s0, b.s1,
                                                        names, output, partial[index]);
                                  });
            for (const auto &c : partial)
            {
                for (auto field : {&PartitionTopViewMergeCertificate::base_factor_occurrences,
                                   &PartitionTopViewMergeCertificate::base_unique_pairs,
                                   &PartitionTopViewMergeCertificate::final_rows,
                                   &PartitionTopViewMergeCertificate::iso_rows,
                                   &PartitionTopViewMergeCertificate::allo_rows,
                                   &PartitionTopViewMergeCertificate::unknown_rows})
                    add(certificate.*field, c.*field, "factor batch merge counter overflow");
            }
        }

        class PairRunFactorizer
        {
          public:
            void push(const StructuralRow &row, StrengthClass strength,
                      PartitionAllStreamWriter &writer,
                      PartitionTopViewMergeCertificate &certificate)
            {
                if (!active_ || row.key.first != first_ ||
                    row.key.first_reverse != first_reverse_ ||
                    row.key.second_reverse != second_reverse_ ||
                    row.topology_mask != topology_mask_ ||
                    row.nontrivial_mask != nontrivial_mask_ || strength != strength_)
                {
                    flush(writer, certificate);
                    active_ = true;
                    first_ = row.key.first;
                    first_reverse_ = row.key.first_reverse;
                    second_reverse_ = row.key.second_reverse;
                    topology_mask_ = row.topology_mask;
                    nontrivial_mask_ = row.nontrivial_mask;
                    strength_ = strength;
                    seconds_.clear();
                }
                if (!seconds_.empty() && seconds_.back() >= row.key.second)
                {
                    fail("TOPVIEW pair-run order");
                }
                seconds_.push_back(row.key.second);
            }

            void flush(PartitionAllStreamWriter &writer,
                       PartitionTopViewMergeCertificate &certificate)
            {
                if (!active_)
                    return;
                if (seconds_.empty())
                    fail("empty TOPVIEW pair run");
                if (seconds_.size() == 1u)
                {
                    writer.push({first_, seconds_.front(), strength_, topology_mask_,
                                 nontrivial_mask_, invalid_partition_profile_id,
                                 invalid_partition_profile_id, first_reverse_, second_reverse_});
                }
                else
                {
                    PartitionAllFactorRow factor;
                    factor.kind = PartitionAllFactorKind::Bipartite;
                    factor.left = std::vector<NameId>{first_};
                    factor.right = seconds_;
                    factor.strength = strength_;
                    factor.topology_mask = topology_mask_;
                    factor.nontrivial_topology_mask = nontrivial_mask_;
                    factor.represented_pairs = static_cast<std::uint64_t>(seconds_.size());
                    factor.left_reverse = first_reverse_;
                    factor.right_reverse = second_reverse_;
                    writer.push_factor(factor);
                }
                add(certificate.final_rows, seconds_.size(), "TOPVIEW final row count overflow");
                add_strength(certificate, strength_, seconds_.size());
                active_ = false;
                seconds_.clear();
            }

          private:
            bool active_ = false;
            NameId first_ = 0u;
            bool first_reverse_ = false;
            bool second_reverse_ = false;
            std::uint8_t topology_mask_ = 0u;
            std::uint8_t nontrivial_mask_ = 0u;
            StrengthClass strength_ = StrengthClass::Unknown;
            std::vector<NameId> seconds_;
        };

        template <bool Expanded = false, class Sink = PartitionAllStreamWriter>
        void stream_final_rows(BaseStream &base, OrientedStream &oriented, TopViewNamespace &names,
                               Sink &writer, PartitionTopViewMergeCertificate &certificate,
                               std::uint64_t first_begin = 0u,
                               std::uint64_t first_end = std::uint64_t{1} << 32u)
        {
            constexpr std::uint8_t oriented_only =
                static_cast<std::uint8_t>(tv::predicate_superbubble | tv::predicate_ultrabubble);
            PairRunFactorizer pair_runs;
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
                if (row.key.first < first_begin || row.key.first >= first_end)
                    fail("TOPVIEW row outside first-endpoint partition");
                if (!tv::valid_topology_masks(row.topology_mask, row.nontrivial_mask))
                {
                    fail("TOPVIEW final topology masks");
                }
                const StrengthClass strength = names.classify(row.key.first, row.key.second);
                if constexpr (Expanded)
                {
                    writer.push({row.key.first, row.key.second, strength, row.topology_mask,
                                 row.nontrivial_mask, invalid_partition_profile_id,
                                 invalid_partition_profile_id, row.key.first_reverse,
                                 row.key.second_reverse});
                    add(certificate.final_rows, 1u, "expanded final row count overflow");
                    add_strength(certificate, strength);
                }
                else
                {
                    pair_runs.push(row, strength, writer, certificate);
                }
                previous = row.key;
                have_previous = true;
            }
            if constexpr (!Expanded)
                pair_runs.flush(writer, certificate);
        }

        void emit_partitioned_pair_rows(const std::vector<tv::TopViewRef> &views,
                                        TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                        PartitionTopViewMergeCertificate &certificate,
                                        std::uint32_t workers)
        {
            std::uint64_t rows = 0u;
            for (const auto &view : views)
            {
                add(rows, view.pair_factors().size, "pair partition count");
                add(rows, view.oriented_relations().size, "pair partition count");
            }
            const std::uint64_t width = std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") ? 4u : 4096u;
            if (workers < 2u || rows < width * 2u || std::getenv("BF_DISABLE_PARALLEL_PAIR_OUTPUT"))
            {
                BaseStream base(views, certificate, false, false);
                OrientedStream oriented(views, certificate);
                stream_final_rows(base, oriented, names, writer, certificate);
                return;
            }
            // Never split a batch in the middle of a factor run (same first endpoint).
            // Keep range data under 8 MiB, and avoid many empty batches for index parts with few rows
            constexpr std::uint64_t range_budget = 8u << 20u;
            const auto range_slots = range_budget / (2u * sizeof(InputRange));
            const auto shard_limited_batches =
                views.size() > range_slots ? 0u
                                           : range_slots / std::max<std::size_t>(1u, views.size());
            if (shard_limited_batches < 2u)
            {
                BaseStream base(views, certificate, false, false);
                OrientedStream oriented(views, certificate);
                stream_final_rows(base, oriented, names, writer, certificate);
                return;
            }
            const auto count = std::max<std::uint64_t>(
                1u,
                std::min<std::uint64_t>(std::min<std::uint64_t>((names.size() + width - 1u) / width,
                                                                std::uint64_t{workers} * 512u),
                                        shard_limited_batches));
            struct Batch
            {
                std::uint64_t begin, end;
                std::vector<InputRange> pairs, oriented;
            };
            std::vector<Batch> batches;
            batches.reserve(count);
            for (const auto &view : views)
            {
                count_base_catalogue(view, certificate, false);
                add(certificate.oriented_relations, view.oriented_relations().size,
                    "TOPVIEW relation count overflow");
            }
            for (std::uint64_t i = 0u; i < count; ++i)
            {
                Batch batch{names.size() * i / count, names.size() * (i + 1u) / count, {}, {}};
                for (std::size_t shard = 0u; shard < views.size(); ++shard)
                {
                    const auto &view = views[shard];
                    const auto split = [&](const auto &values)
                    {
                        if (i + 1u == count)
                            return values.size;
                        std::uint64_t low = 0u, high = values.size;
                        while (low < high)
                        {
                            const auto mid = low + (high - low) / 2u;
                            const auto rank =
                                view.atoms().at(values.at(mid).first_atom).canonical_name_rank;
                            if (rank < batch.end)
                                low = mid + 1u;
                            else
                                high = mid;
                        }
                        return low;
                    };
                    const auto pb = i ? batches.back().pairs[shard].second : 0u;
                    const auto ob = i ? batches.back().oriented[shard].second : 0u;
                    batch.pairs.emplace_back(pb, split(view.pair_factors()));
                    batch.oriented.emplace_back(ob, split(view.oriented_relations()));
                }
                batches.push_back(std::move(batch));
            }
            names.prepare_parallel_profiles();
            std::vector<PartitionTopViewMergeCertificate> partial(count);
            writer.ordered_row_batches(count, workers,
                                       [&](std::uint64_t index, PartitionAllStreamWriter &output)
                                       {
                                           const auto &batch = batches[index];
                                           auto &c = partial[index];
                                           BaseStream base(views, c, false, false, &batch.pairs);
                                           OrientedStream oriented(views, c, &batch.oriented);
                                           stream_final_rows(base, oriented, names, output, c,
                                                             batch.begin, batch.end);
                                       });
            for (const auto &c : partial)
            {
                for (auto field : {&PartitionTopViewMergeCertificate::base_factor_occurrences,
                                   &PartitionTopViewMergeCertificate::base_unique_pairs,
                                   &PartitionTopViewMergeCertificate::oriented_unique_rows,
                                   &PartitionTopViewMergeCertificate::exact_key_merges,
                                   &PartitionTopViewMergeCertificate::final_rows,
                                   &PartitionTopViewMergeCertificate::iso_rows,
                                   &PartitionTopViewMergeCertificate::allo_rows,
                                   &PartitionTopViewMergeCertificate::unknown_rows})
                    add(certificate.*field, c.*field, "pair partition merge counter overflow");
                certificate.peak_factor_heap_entries =
                    std::max(certificate.peak_factor_heap_entries, c.peak_factor_heap_entries);
            }
        }

        void stream_factorized_rows(const std::vector<tv::TopViewRef> &views,
                                    TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                    PartitionTopViewMergeCertificate &certificate,
                                    std::uint32_t workers)
        {
            ReloadPhaseTimer timer;
            if (bubblefinder::stats::query_expanded_pairs)
            {
                BaseStream base(views, certificate, true, true);
                OrientedStream oriented(views, certificate);
                stream_final_rows<true>(base, oriented, names, writer, certificate);
                bubblefinder::stats::query_expanded_pair_output_completed = true;
                timer.mark("explicit_pair_rows");
                return;
            }
            emit_partitioned_pair_rows(views, names, writer, certificate, workers);
            timer.mark("pair_and_oriented_rows");
            emit_plain_clique_factors(views, names, writer, certificate, workers);
            timer.mark("clique_rows");
        }

        // Same merge as the pair list export, but only counts pairs
        struct UniquePairCounter
        {
            CompactSelection selection;
            bool include_trivial;
            std::uint64_t count = 0;
            void push(const PartitionAllRow &row)
            {
                if ((include_trivial ? row.topology_mask : row.nontrivial_topology_mask) == 0)
                    return;
                if (selection == CompactSelection::Iso && row.strength != StrengthClass::Iso)
                    return;
                if (selection == CompactSelection::Allo && row.strength != StrengthClass::Allo)
                    return;
                add(count, 1, "unique pair count overflow");
            }
        };

        void export_count_factors(const std::vector<tv::TopViewRef> &views, TopViewNamespace *names)
        {
            using namespace bubblefinder::stats;
            if (query_factors_output.empty())
                return;
            if (query_factors_completed)
                fail("factor exporter invoked twice");
            const auto begin = std::chrono::steady_clock::now();
            std::uint64_t cliques = 0, pairs = 0, oriented = 0;
            for (const auto &view : views)
            {
                add(cliques, view.cliques().size, "factor export clique count");
                add(cliques, view.query_small_s3().size, "factor export S3 count");
                add(pairs, view.pair_factors().size, "factor export pair count");
                add(oriented, view.oriented_relations().size, "factor export relation count");
            }
            atomic_output::write_stream(
                query_factors_output, "transient count factors",
                [&](std::ostream &stream)
                {
                    FactorExportOutput out(stream);
                    if (names)
                        names->export_factor_namespace(out, cliques, pairs, oriented);
                    else
                        out.header(0, 1, 0, 0, 0, 0);
                    const auto rank = [](const tv::TopViewRef &view, std::uint32_t atom)
                    { return view.atoms().at(atom).canonical_name_rank; };
                    const auto exception = [&](const tv::CliqueExceptionRecord &ex)
                    {
                        out.u32(ex.first_index);
                        out.u32(ex.second_index);
                        out.byte(ex.topology_override);
                        out.byte(ex.nontrivial_mask);
                        out.u16(0);
                    };
                    for (const auto &view : views)
                    {
                        for (std::uint64_t i = 0; i < view.cliques().size; ++i)
                        {
                            const auto c = view.cliques().at(i);
                            out.u32(c.endpoints_count);
                            out.byte(c.topology_mask);
                            out.byte(c.nontrivial_mask);
                            out.u16(0);
                            out.u64(c.exceptions_count);
                            for (std::uint32_t j = 0; j < c.endpoints_count; ++j)
                                out.u32(
                                    rank(view, view.clique_endpoints().at(c.endpoints_begin + j)));
                            for (std::uint64_t j = 0; j < c.exceptions_count; ++j)
                                exception(view.clique_exceptions().at(c.exceptions_begin + j));
                        }
                        for (std::uint64_t i = 0; i < view.query_small_s3().size; ++i)
                        {
                            const auto s = view.query_small_s3().at(i);
                            out.u32(3);
                            out.byte(s.mask(0) & 15u);
                            out.byte(s.mask(0) >> 4u);
                            out.u16(0);
                            out.u64(s.exception_count());
                            for (auto r : s.ranks)
                                out.u32(r);
                            for (unsigned j = 0; j < 3; ++j)
                                if (s.mask(j + 1) != s.mask(0))
                                {
                                    out.u32(j == 2 ? 1 : 0);
                                    out.u32(j == 0 ? 1 : 2);
                                    out.byte(s.mask(j + 1) & 15u);
                                    out.byte(s.mask(j + 1) >> 4u);
                                    out.u16(0);
                                }
                        }
                    }
                    for (const auto &view : views)
                        for (std::uint64_t i = 0; i < view.pair_factors().size; ++i)
                        {
                            const auto p = view.pair_factors().at(i);
                            out.u32(rank(view, p.first_atom));
                            out.u32(rank(view, p.second_atom));
                            out.byte(p.topology_mask);
                            out.byte(p.nontrivial_mask);
                            out.u16(0);
                        }
                    for (const auto &view : views)
                        for (std::uint64_t i = 0; i < view.oriented_relations().size; ++i)
                        {
                            const auto r = view.oriented_relations().at(i);
                            out.u32(rank(view, r.first_atom));
                            out.u32(rank(view, r.second_atom));
                            out.byte(r.first_reverse);
                            out.byte(r.second_reverse);
                            out.byte(r.topology_mask);
                            out.byte(r.nontrivial_mask);
                            if (r.kind == tv::OrientedRelationKind::directed_superbubble)
                                out.byte(1);
                            else if (r.kind == tv::OrientedRelationKind::signed_ultrabubble)
                                out.byte(2);
                            else
                                fail("factor export relation kind");
                            out.byte(0);
                            out.u16(0);
                        }
                    out.magic("BFUCFEND");
                    out.flush();
                });
            query_factors_export_ns =
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - begin)
                                               .count());
            query_factors_completed = true;
        }

        PartitionTopViewStreamResult
        stream_bound_top_views_to_tsv(const std::vector<tv::TopViewRef> &views,
                                      GlobalNamesRef names, ProfileRef postings,
                                      const std::string &output_path, CompactSelection selection,
                                      bool include_trivial, std::uint32_t workers = 1u)
        {
            validate_selection(selection);
            if (output_path.empty())
                fail("empty output path");
            if (names.count() == 0u || postings.counts().graph_nodes != names.count())
            {
                fail("in-memory TOPVIEW owner binding");
            }

            PartitionTopViewStreamResult result;
            if (views.empty())
            {
                std::vector<std::uint64_t> order(names.count());
                std::iota(order.begin(), order.end(), std::uint64_t{0});
                std::sort(order.begin(), order.end(), [&](auto a, auto b)
                          { return rendered_less(names.name(a), names.name(b)); });
                std::uint64_t count = 0u;
                for (std::size_t i = 0u; i != order.size(); ++i)
                    if (i == 0u || names.name(order[i]) != names.name(order[i - 1u]))
                        ++count;
                result.merge.canonical_names = count;
                result.writer = write_partition_all_streams_atomic_mapped(
                    {{selection, output_path}}, count,
                    [](NameId, std::string &) { fail("empty graph requested an endpoint"); },
                    include_trivial, [](PartitionAllStreamWriter &) {});
                validate_partition_top_view_merge_certificate(result.merge, result.writer);
                if (bubblefinder::stats::query_expanded_pairs)
                    bubblefinder::stats::query_expanded_pair_output_completed = true;
                if (bubblefinder::stats::query_count_unique_pairs)
                    bubblefinder::stats::query_unique_pairs_completed = true;
                export_count_factors(views, nullptr);
                return result;
            }
            result.merge.shards = views.size();
            ReloadPhaseTimer timer;
            TopViewNamespace namespace_view(views, names, postings, result.merge);
            timer.mark("namespace");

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
                    timer.mark("stream_prepare");
                    stream_factorized_rows(views, namespace_view, writer, result.merge, workers);
                    timer.mark("stream_rows_total");
                });
            timer.mark("writer_finish");
            if (!producer_called)
                fail("TOPVIEW stream producer not called");
            validate_partition_top_view_merge_certificate(result.merge, result.writer);
            if (bubblefinder::stats::query_count_unique_pairs)
            {
                const auto count_begin = std::chrono::steady_clock::now();
                PartitionTopViewMergeCertificate counted;
                BaseStream base(views, counted, true, true);
                OrientedStream oriented(views, counted);
                UniquePairCounter sink{selection, include_trivial};
                stream_final_rows<true>(base, oriented, namespace_view, sink, counted);
                bubblefinder::stats::query_unique_pairs = sink.count;
                bubblefinder::stats::query_unique_count_ns =
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   std::chrono::steady_clock::now() - count_begin)
                                                   .count());
                bubblefinder::stats::query_unique_pairs_completed = true;
            }
            export_count_factors(views, &namespace_view);
            return result;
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
        if (certificate.reader_version != 1u ||
            (certificate.shards == 0u && certificate.atom_records != 0u) ||
            certificate.canonical_names == 0u || inconsistent_zero_atoms ||
            certificate.alias_raws < certificate.atom_records ||
            certificate.base_unique_pairs > certificate.base_factor_occurrences ||
            certificate.exact_key_merges > certificate.base_unique_pairs ||
            certificate.exact_key_merges > certificate.oriented_unique_rows ||
            certificate.iso_rows > certificate.final_rows ||
            certificate.allo_rows > certificate.final_rows - certificate.iso_rows ||
            certificate.unknown_rows !=
                certificate.final_rows - certificate.iso_rows - certificate.allo_rows ||
            certificate.profile_cache_misses > certificate.canonical_names ||
            certificate.union_profiles > certificate.profile_cache_misses ||
            writer.writer_version != 3u || writer.canonical_names != certificate.canonical_names ||
            writer.input_pairs != certificate.final_rows ||
            writer.iso_pairs != certificate.iso_rows ||
            writer.allo_pairs != certificate.allo_rows ||
            writer.unknown_pairs != certificate.unknown_rows)
        {
            fail("TOPVIEW merge certificate");
        }
    }

    namespace
    {

        struct NativeQueryShard
        {
            const spqr_index::NativeStructuralReady *owner;
            std::size_t ordinal;
            spqr_partition_index::topology_view::MappedTopologyView topology;
        };

        struct NativeQuerySource
        {
            const spqr_index::NativeStructuralReady &owner;
            std::size_t shard_count() const { return owner.shard_count(); }
            NativeQueryShard bind_shard(std::size_t ordinal) const
            {
                return {&owner, ordinal, owner.topology(ordinal)};
            }
        };

        bool query_logical_source(const spqr_partition_index::MappedPartitionViews &)
        {
            return false;
        }
        bool query_logical_source(const NativeQuerySource &)
        {
            return true;
        }

        spqr_partition_index::ShardDescriptor
        query_shard_descriptor(const spqr_partition_index::MappedPartitionViews::ShardViews &shard)
        {
            return shard.shard->descriptor;
        }

        spqr_partition_index::ShardDescriptor query_shard_descriptor(const NativeQueryShard &shard)
        {
            return {0u, 0u, shard.topology.counts()};
        }

        std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree>
        query_raw_tree(const spqr_partition_index::MappedPartitionViews::ShardViews &shard,
                       std::uint32_t block)
        {
            const auto stored = shard.spqr.find_block(block);
            if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                stored.traversal_preorder().empty())
                return std::nullopt;
            return spqr_partition_index::spqr_view::BorrowedSpqrTree::bind(stored);
        }

        std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree>
        query_raw_tree(const NativeQueryShard &shard, std::uint32_t block)
        {
            auto tree = shard.owner->raw_tree(shard.ordinal, block);
            if (!tree.valid())
                return std::nullopt;
            return tree;
        }

        template <class Source>
        PartitionTopViewStreamResult compute_structural_partition_spqr_to_tsv(
            const Source &, GlobalNamesRef, ProfileRef,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView &,
            const std::string &, CompactSelection, bool, std::uint32_t,
            std::chrono::steady_clock::time_point);

    }

    static PartitionTopViewStreamResult
    compute_bound_partition_spqr_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                        const std::string &output_path, CompactSelection selection,
                                        bool include_trivial, std::uint32_t workers,
                                        std::chrono::steady_clock::time_point begin)
    {
        namespace spi = spqr_partition_index;
        namespace tw = spi::top_view::writer;
        namespace sv = spi::spqr_view;
        const auto &outer = mapped.index();
        const auto *names_section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!names_section)
            fail("generic SPQR reload requires GLOBNAME");
        const auto postings = hp::bind_unique(outer);
        const auto names = bind_partition_strict_global_names(
            outer.section_payload(*names_section), postings, outer.global_counts().nodes);
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            fail("generic raw SPQR query cannot consume oriented shards");
        if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto profile = outer.section_payload(*section);
            if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                fail("generic raw SPQR query requires the raw graph profile");
        }
        if (names.count() != outer.global_counts().nodes ||
            postings.counts().graph_nodes != names.count() ||
            !postings.has_exact_payload_fingerprints() || !postings.has_canonical_name_union() ||
            !postings.topology_validated())
            fail("generic SPQR names/profiles binding");
        const auto node_count = names.count();
        if (node_count == 0u || node_count > std::numeric_limits<std::uint32_t>::max())
            fail("canonical namespace exceeds u32");

        const auto namespace_begin = std::chrono::steady_clock::now();
        std::unique_ptr<tw::CanonicalNameNamespaceStorage> authority;
        bool mapped_namespace = false;
        if (const auto *section = outer.find_unique_section(tw::canonical_names_section_type))
        {
            const auto payload = outer.section_payload(*section);
            authority = std::make_unique<tw::CanonicalNameNamespaceStorage>(
                payload.data, payload.size, node_count, postings.header().globname_fingerprint);
            mapped_namespace = true;
        }
        else
        {
            // Builds only the name order. Numeric names are sorted as text, stored names are read in place
            std::vector<std::uint64_t> order;
            order.reserve(node_count);
            if (names.trash_begin() == node_count &&
                (names.mode() == gfa_wide::NodeNameMode::dense_zero_based ||
                 names.mode() == gfa_wide::NodeNameMode::dense_one_based))
            {
                const auto base = names.numeric_base();
                if (base > std::numeric_limits<std::uint64_t>::max() - (node_count - 1u))
                    fail("numeric namespace overflow");
                const auto last = base + node_count - 1u;
                if (base == 0u)
                    order.push_back(0u);
                const auto prefix = [&](const auto &self, std::uint64_t value) -> void
                {
                    if (value > last)
                        return;
                    if (value >= base)
                        order.push_back(value - base);
                    if (value > last / 10u)
                        return;
                    for (std::uint64_t digit = 0u; digit != 10u; ++digit)
                    {
                        if (value * 10u + digit > last)
                            break;
                        self(self, value * 10u + digit);
                    }
                };
                for (std::uint64_t first = 1u; first != 10u; ++first)
                    prefix(prefix, first);
            }
            else
            {
                order.resize(node_count);
                std::iota(order.begin(), order.end(), std::uint64_t{0});
                std::sort(order.begin(), order.end(),
                          [&](auto a, auto b)
                          {
                              const auto x = names.name(a), y = names.name(b);
                              if (rendered_less(x, y))
                                  return true;
                              if (rendered_less(y, x))
                                  return false;
                              return a < b;
                          });
            }
            if (order.size() != node_count)
                fail("canonical namespace coverage");
            std::vector<std::uint32_t> ranks(node_count);
            std::vector<std::uint64_t> offsets;
            offsets.reserve(node_count + 1u);
            for (std::uint64_t i = 0u; i != node_count; ++i)
            {
                if (i == 0u || names.name(order[i]) != names.name(order[i - 1u]))
                    offsets.push_back(i);
                ranks[order[i]] = static_cast<std::uint32_t>(offsets.size() - 1u);
            }
            const auto canonical_count = offsets.size();
            offsets.push_back(node_count);
            authority = std::make_unique<tw::CanonicalNameNamespaceStorage>(
                node_count, canonical_count, postings.header().globname_fingerprint,
                std::move(ranks), std::move(offsets), std::move(order));
        }
        const auto namespace_view = authority->view();
        const auto namespace_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - namespace_begin)
                .count();
        std::cerr << "[spqri-generic] names=" << (mapped_namespace ? "mapped" : "legacy-built")
                  << " seconds=" << namespace_seconds << '\n';
        return compute_structural_partition_spqr_to_tsv(
            mapped, GlobalNamesRef::borrow(names), ProfileRef::borrow(postings), namespace_view,
            output_path, selection, include_trivial, workers, begin);
    }

    namespace
    {
        template <class Source>
        PartitionTopViewStreamResult compute_structural_partition_spqr_to_tsv(
            const Source &mapped, GlobalNamesRef names, ProfileRef postings,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                &namespace_view,
            const std::string &output_path, CompactSelection selection, bool include_trivial,
            std::uint32_t workers, std::chrono::steady_clock::time_point begin)
        {
            namespace spi = spqr_partition_index;
            namespace tw = spi::top_view::writer;
            namespace sv = spi::spqr_view;
            const auto node_count = names.count();
            std::vector<tv::TopViewData> products;
            std::vector<spi::ShardDescriptor> descriptors;
            products.reserve(mapped.shard_count());
            std::uint64_t visited_blocks = 0u, visited_tree_nodes = 0u;
            std::uint64_t global_component_base = 0u;
            double bind_seconds = 0.0;
            for (std::uint64_t shard = 0u; shard != mapped.shard_count(); ++shard)
            {
                const auto bind_begin = std::chrono::steady_clock::now();
                const auto bound = mapped.bind_shard(shard);
                bind_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - bind_begin)
                        .count();
                const auto &topology = bound.topology;
                descriptors.push_back(query_shard_descriptor(bound));
                const auto blocks = topology.blocks();
                const bool parallel_policies = workers >= 3u;
                // With -j1, the same kernels as with many workers run here, and state is freed between steps
                const bool sequential_phased =
                    workers == 1u && std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr;
                const bool intra_enabled = (workers >= 5u || sequential_phased) &&
                                           std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr;
                const auto intra_workers = intra_enabled ? std::max(1u, (workers - 1u) / 2u) : 0u;
                const auto policy_lane_count = intra_enabled ? 1u + 2u * intra_workers : 3u;
                const bool parallel_two_sep_factors =
                    intra_enabled && workers > 1u && workers > policy_lane_count &&
                    std::getenv("BF_DISABLE_PARALLEL_TWOSEP_FACTORS") == nullptr;
                const auto lane_count = policy_lane_count + (parallel_two_sep_factors ? 1u : 0u);
                const auto cells = std::max<std::uint32_t>(
                    1u,
                    std::min<std::uint64_t>(
                        blocks.size, intra_enabled ? workers / lane_count
                                                   : (parallel_policies ? workers / 3u : workers)));
                tw::ShardWorkerBuffers facts(namespace_view, cells, lane_count);
                std::vector<spqr_topology::OwnedRawTopologyWorkspace> workspaces(cells);
                const auto components = topology.components();
                for (std::uint64_t c = 0u; c != components.size; ++c)
                    spqr_topology::emit_owned_cut_snarl_component(topology, components.at(c),
                                                                  global_component_base + c,
                                                                  workspaces[0], facts.at(0));
                add(global_component_base, components.size, "global component count");
                std::atomic<std::uint64_t> next{0u}, tree_nodes{0u};
                std::atomic<bool> failed{false};
                std::exception_ptr error;
                std::mutex error_mutex;
                const auto run = [&](std::uint32_t worker)
                {
                    try
                    {
                        while (!failed.load(std::memory_order_relaxed))
                        {
                            const auto b = next.fetch_add(1u, std::memory_order_relaxed);
                            if (b >= blocks.size)
                                break;
                            const auto block = blocks.at(b);
                            std::optional<sv::BorrowedSpqrTree> tree;
                            if (block.node_end - block.node_begin >= 3u &&
                                block.input_edge_end - block.input_edge_begin >= 2u)
                            {
                                tree = query_raw_tree(bound, block.block);
                                if (!tree)
                                    fail("index has snapshot-only SPQR; recreate it with "
                                         "the direct-navigation writer (no hidden reload rebuild)");
                                tree_nodes.fetch_add(tree->tree_node_count(),
                                                     std::memory_order_relaxed);
                            }
                            auto &sink = facts.at(worker);
                            // All separation pair cliques go into one array, so the last step never copies a huge array
                            auto &factor_sink = parallel_two_sep_factors
                                                    ? facts.at_lane(worker, policy_lane_count)
                                                    : sink;
                            const auto global_block = (shard << 32u) | block.block;
                            std::unique_ptr<tw::QueryKnownPPairs> known_p;
                            if (tree &&
                                ((sequential_phased &&
                                  std::getenv("BF_EXPERIMENTAL_J1_PIPELINE")) ||
                                 (parallel_policies &&
                                  !std::getenv("BF_DISABLE_PARALLEL_LOCAL_FACTORS"))) &&
                                !std::getenv("BF_DISABLE_KNOWN_P_PAIRS"))
                            {
                                known_p = std::make_unique<tw::QueryKnownPPairs>();
                                known_p->block = global_block;
                                known_p->concurrent = parallel_policies;
                                known_p->slot_by_tree_node.assign(tree->tree_node_count(),
                                                                  tv::invalid_id);
                                const auto block_nodes = topology.block_nodes();
                                const auto preparation_workers =
                                    parallel_policies && tree->tree_node_count() >= 100000u
                                        ? workers
                                        : 1u;
                                const auto parallel_ranges = [&](auto &&visit)
                                {
                                    std::vector<std::exception_ptr> failures(preparation_workers);
                                    const auto task = [&](unsigned lane)
                                    {
                                        try
                                        {
                                            const std::uint64_t n = tree->tree_node_count();
                                            visit(lane, n * lane / preparation_workers,
                                                  n * (lane + 1u) / preparation_workers);
                                        }
                                        catch (...)
                                        {
                                            failures[lane] = std::current_exception();
                                        }
                                    };
                                    std::vector<std::thread> threads;
                                    try
                                    {
                                        for (unsigned lane = 1; lane < preparation_workers; ++lane)
                                            threads.emplace_back(task, lane);
                                        task(0u);
                                    }
                                    catch (...)
                                    {
                                        for (auto &thread : threads)
                                            thread.join();
                                        throw;
                                    }
                                    for (auto &thread : threads)
                                        thread.join();
                                    for (const auto &failure : failures)
                                        if (failure)
                                            std::rethrow_exception(failure);
                                };
                                using LocatedPole =
                                    std::pair<std::uint32_t, haplobubble::CanonicalTwoSepKey>;
                                std::vector<std::vector<LocatedPole>> located(preparation_workers);
                                known_p->raw_poles.reserve(tree->tree_node_count() / 3u);
                                parallel_ranges(
                                    [&](unsigned lane, std::uint64_t begin, std::uint64_t end)
                                    {
                                        auto &output = located[lane];
                                        if (preparation_workers > 1u)
                                            output.reserve((end - begin) / 3u);
                                        for (std::uint32_t p = begin; p < end; ++p)
                                        {
                                            if (tree->node_type(p) != 1u)
                                                continue;
                                            const auto sk = tree->skeleton(p);
                                            if (sk.node_count() != 2u)
                                                fail("known P requires exactly two poles");
                                            const auto a = sk.original(0), b = sk.original(1);
                                            if (a >= block.node_end - block.node_begin ||
                                                b >= block.node_end - block.node_begin)
                                                fail("known P block-local poles");
                                            auto x = topology.global_node(
                                                block_nodes.at(block.node_begin + a));
                                            auto y = topology.global_node(
                                                block_nodes.at(block.node_begin + b));
                                            if (x == y || x >= names.trash_begin() ||
                                                y >= names.trash_begin())
                                                continue; // not supported here, leave it to the general path
                                            if (y < x)
                                                std::swap(x, y);
                                            if (preparation_workers > 1u)
                                                output.push_back({p, {x, y}});
                                            else
                                            {
                                                if (known_p->raw_poles.size() >= tv::invalid_id)
                                                    fail("known P count exceeds u32");
                                                known_p->slot_by_tree_node[p] =
                                                    known_p->raw_poles.size();
                                                known_p->raw_poles.push_back({x, y});
                                            }
                                        }
                                    });
                                // merge chunks in order so P ids match a serial run
                                for (auto &chunk : located)
                                {
                                    for (const auto &item : chunk)
                                    {
                                        if (known_p->raw_poles.size() >= tv::invalid_id)
                                            fail("known P count exceeds u32");
                                        known_p->slot_by_tree_node[item.first] =
                                            known_p->raw_poles.size();
                                        known_p->raw_poles.push_back(item.second);
                                    }
                                    std::vector<LocatedPole>().swap(chunk);
                                }
                                known_p->masks.resize(known_p->raw_poles.size());
                                if (namespace_view.canonical_names() == node_count &&
                                    !std::getenv("BF_DISABLE_QUERY_S3") &&
                                    !bubblefinder::stats::query_expanded_pairs &&
                                    !bubblefinder::stats::query_count_unique_pairs)
                                {
                                    known_p->eligible_s3.resize(tree->tree_node_count());
                                    const auto offsets = topology.csr_offsets();
                                    parallel_ranges(
                                        [&](unsigned, std::uint64_t begin, std::uint64_t end)
                                        {
                                            for (std::uint32_t p = begin; p < end; ++p)
                                            {
                                                if (known_p->slot_by_tree_node[p] == tv::invalid_id)
                                                    continue;
                                                const auto parent_sk = tree->skeleton(p);
                                                const auto x = parent_sk.original(0),
                                                           y = parent_sk.original(1);
                                                for (auto child : tree->children(p))
                                                {
                                                    if (tree->node_type(child) != 0u ||
                                                        !tree->children(child).empty())
                                                        continue;
                                                    const auto sk = tree->skeleton(child);
                                                    if (sk.node_count() != 3u ||
                                                        sk.edge_count() != 3u)
                                                        continue;
                                                    unsigned real = 0u, virt = 0u;
                                                    for (unsigned e = 0; e < 3u; ++e)
                                                    {
                                                        if (!sk.is_virtual(e))
                                                            ++real;
                                                        else if (sk.twin(e).tree_node == p)
                                                            ++virt;
                                                    }
                                                    if (real != 2u || virt != 1u)
                                                        continue;
                                                    unsigned inner = 0u;
                                                    bool eligible = true;
                                                    for (unsigned v = 0; v < 3u; ++v)
                                                    {
                                                        const auto local = sk.original(v);
                                                        if (local == x || local == y)
                                                            continue;
                                                        ++inner;
                                                        const auto node = block_nodes.at(
                                                            block.node_begin + local);
                                                        // the inner node must belong only to this leaf, even across blocks
                                                        eligible &= offsets.at(node + 1u) -
                                                                        offsets.at(node) ==
                                                                    2u;
                                                    }
                                                    if (eligible && inner == 1u)
                                                        known_p->eligible_s3[child] = 1u;
                                                }
                                            }
                                        });
                                }
                                for (unsigned lane = 0; lane < lane_count; ++lane)
                                    facts.at_lane(worker, lane).bind_known_p(known_p.get());
                            }
                            if ((parallel_policies || sequential_phased) && tree)
                            {
                                auto &snarl = facts.at_lane(worker, 1u);
                                auto &ultra =
                                    facts.at_lane(worker, intra_enabled ? 1u + intra_workers : 2u);
                                spqr_topology::IntraRawOutputs outputs;
                                const bool use_intra =
                                    intra_enabled &&
                                    (sequential_phased || tree->tree_node_count() >= 100000u ||
                                     std::getenv("BF_TEST_INTRA_SPQR_SMALL") != nullptr);
                                if (use_intra)
                                {
                                    if (parallel_two_sep_factors)
                                        outputs.two_sep_factors =
                                            &facts.at_lane(worker, policy_lane_count);
                                    for (std::uint32_t i = 0; i < intra_workers; ++i)
                                    {
                                        outputs.snarls.push_back(&facts.at_lane(worker, 1u + i));
                                        auto &ub = facts.at_lane(worker, 1u + intra_workers + i);
                                        outputs.ultrabubbles.push_back(&ub);
                                        outputs.signed_ultrabubbles.push_back(&ub);
                                    }
                                }
                                spqr_topology::run_owned_parallel_raw_block(
                                    &*tree, topology, block, node_count, global_block,
                                    workspaces[worker], use_intra ? sink : factor_sink, snarl,
                                    ultra, &ultra, use_intra ? &outputs : nullptr);
                            }
                            else
                            {
                                spqr_topology::run_owned_combined_raw_block(
                                    tree ? &*tree : nullptr, topology, block, node_count,
                                    global_block, workspaces[worker], factor_sink, sink, &sink);
                            }
                            if (known_p)
                            {
                                sink.finish_known_p(*known_p);
                                if (tree->tree_node_count() >= 100000u)
                                    std::cerr << "[query-known-p] block=" << global_block
                                              << " owners=" << known_p->raw_poles.size()
                                              << " logical_pairs="
                                              << sink.counts().pair_factors +
                                                     (parallel_two_sep_factors
                                                          ? facts.at_lane(worker, policy_lane_count)
                                                                .counts()
                                                                .pair_factors
                                                          : 0u)
                                              << '\n';
                                for (unsigned lane = 0; lane < lane_count; ++lane)
                                    facts.at_lane(worker, lane).bind_known_p(nullptr);
                            }
                        }
                    }
                    catch (...)
                    {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error)
                            error = std::current_exception();
                    }
                };
                std::vector<std::thread> pool;
                try
                {
                    for (std::uint32_t worker = 1u; worker != cells; ++worker)
                        pool.emplace_back(run, worker);
                }
                catch (...)
                {
                    failed.store(true, std::memory_order_relaxed);
                    for (auto &thread : pool)
                        thread.join();
                    throw;
                }
                run(0u);
                for (auto &thread : pool)
                    thread.join();
                if (error)
                    std::rethrow_exception(error);
                visited_blocks += blocks.size;
                visited_tree_nodes += tree_nodes.load();
                // All producers are joined and the next index part makes new workspaces, so free these now
                workspaces.clear();
                facts.prepare_directed_join();
                tw::ShardBinding binding;
                binding.shard_index = shard;
                binding.shard_node_count = topology.counts().nodes;
                products.push_back(
                    tw::finalize_shard(namespace_view, binding, std::move(facts).release()));
            }
            const bool logical_unbound = query_logical_source(mapped);
            auto finalized =
                logical_unbound
                    ? tw::finalize_logical_top_view_catalogue(descriptors, std::move(products))
                    : tw::finalize_top_view_catalogue(descriptors, std::move(products));
            const auto topology_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            std::cerr << "[spqr-query] source="
                      << (logical_unbound ? "native-SPQRVIEW+TOPOLOGY" : "SPQRVIEW+TOPOLOGY")
                      << " persisted_bubble_sections_read=0 spqr_builds=0"
                      << " snapshot_reconstructions=0 skeleton_materializations=0"
                      << " traversal_plan_builds=0"
                      << " bind_seconds=" << bind_seconds << " blocks=" << visited_blocks
                      << " tree_nodes=" << visited_tree_nodes
                      << " topology_seconds=" << topology_seconds << '\n';
            std::vector<tv::TopViewRef> views;
            for (const auto &data : finalized)
                views.push_back(logical_unbound ? tv::TopViewRef::borrow_logical(data)
                                                : tv::TopViewRef::borrow(data));
            return stream_bound_top_views_to_tsv(views, names, postings, output_path, selection,
                                                 include_trivial, workers);
        }
    }

    PartitionTopViewStreamResult compute_partition_spqr_to_tsv(const std::string &path,
                                                               const std::string &output_path,
                                                               CompactSelection selection,
                                                               bool include_trivial,
                                                               std::uint32_t workers)
    {
        if (path.empty() || path == output_path || workers == 0u)
            fail("generic SPQR input/output/workers");
        const auto begin = std::chrono::steady_clock::now();
        spqr_partition_index::MappedPartitionViews mapped(path);
        return compute_bound_partition_spqr_to_tsv(mapped, output_path, selection, include_trivial,
                                                   workers, begin);
    }

    PartitionTopViewStreamResult
    compute_partition_spqr_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                  const std::string &output_path, CompactSelection selection,
                                  bool include_trivial, std::uint32_t workers)
    {
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path || workers == 0u)
            fail("generic SPQR input/output/workers");
        const auto begin = std::chrono::steady_clock::now();
        return compute_bound_partition_spqr_to_tsv(mapped, output_path, selection, include_trivial,
                                                   workers, begin);
    }

    PartitionTopViewStreamResult
    compute_partition_spqr_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                  const std::string &output_path, CompactSelection selection,
                                  bool include_trivial, std::uint32_t workers)
    {
        if (!ready.valid() || workers == 0u)
            fail("native SPQR owner/workers");
        if (!ready.certificate().include_haplotypes)
            fail("native all/isobubbles/allobubbles requires prepared haplotype profiles");
        validate_selection(selection);
        const auto begin = std::chrono::steady_clock::now();
        return compute_structural_partition_spqr_to_tsv(
            NativeQuerySource{ready}, GlobalNamesRef::borrow(ready.graph_names()),
            ProfileRef::borrow(ready.profiles()), ready.canonical_names().view(), output_path,
            selection, include_trivial, workers, begin);
    }

    namespace
    {
        std::vector<tv::TopViewRef> borrow_prepared_top_views(
            const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
            const gfa_wide::Graph &names,
            const spqr_partition_index::haplotype_postings::PreparedProfileView &postings)
        {
            if (names.node_count() == 0u || postings.counts().graph_nodes != names.node_count())
            {
                fail("direct TOPVIEW owner binding");
            }
            if (top_views.empty())
                return {};
            const std::uint64_t canonical_names = top_views.front().canonical_name_count;
            const auto namespace_fingerprint = top_views.front().node_namespace_fingerprint;
            std::vector<tv::TopViewRef> views;
            views.reserve(top_views.size());
            for (std::uint64_t shard = 0u; shard != top_views.size(); ++shard)
            {
                const auto &data = top_views[static_cast<std::size_t>(shard)];
                if (data.shard_index != shard || data.global_node_count != names.node_count() ||
                    data.canonical_name_count != canonical_names ||
                    data.node_namespace_fingerprint != namespace_fingerprint)
                {
                    fail("direct TOPVIEW shard binding");
                }
                views.push_back(tv::TopViewRef::borrow(data));
            }
            return views;
        }
    }

    PartitionTopViewStreamResult stream_prepared_top_view_to_tsv(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        const std::string &output_path, CompactSelection selection, bool include_trivial,
        std::uint32_t workers)
    {
        validate_selection(selection);
        if (workers == 0u)
            fail("direct TOPVIEW worker count");
        const auto views = borrow_prepared_top_views(top_views, names, postings);
        return stream_bound_top_views_to_tsv(views, GlobalNamesRef::borrow(names),
                                             ProfileRef::borrow(postings), output_path, selection,
                                             include_trivial, workers);
    }

    void visit_prepared_top_view_pairs(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        const PreparedPairConsumer &consume)
    {
        if (!consume)
            fail("empty prepared pair consumer");
        const auto views = borrow_prepared_top_views(top_views, graph, postings);
        if (views.empty())
            return;
        PartitionTopViewMergeCertificate certificate;
        certificate.shards = views.size();
        TopViewNamespace names(views, GlobalNamesRef::borrow(graph), ProfileRef::borrow(postings),
                               certificate);
        struct Sink
        {
            TopViewNamespace &names;
            const PreparedPairConsumer &consume;
            void push(const PartitionAllRow &row)
            {
                if (row.first >= names.size() || row.second >= names.size() ||
                    (row.first == row.second && row.first_reverse == row.second_reverse))
                    fail("prepared pair endpoint domain");
                if (!row.nontrivial_topology_mask)
                    return;
                std::array<char, 20> first_storage{}, second_storage{};
                consume(row, names.name(row.first, first_storage),
                        names.name(row.second, second_storage));
            }
        } sink{names, consume};
        BaseStream base(views, certificate, true, true);
        OrientedStream oriented(views, certificate);
        stream_final_rows<true>(base, oriented, names, sink, certificate);
    }

    void export_prepared_top_view_query_factors(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output)
    {
        if (!output)
            fail("stats factor output absent");
        const auto views = borrow_prepared_top_views(top_views, graph, postings);
        const auto put = [&](std::string_view s)
        {
            if (std::fwrite(s.data(), 1, s.size(), output) != s.size())
                fail("stats factor output write");
        };
        const auto number = [&](std::uint64_t n)
        {
            std::array<char, 20> buf{};
            const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), n);
            if (r.ec != std::errc{})
                fail("stats factor number");
            put({buf.data(), static_cast<std::size_t>(r.ptr - buf.data())});
        };
        const auto json_string = [&](std::string_view s)
        {
            put("\"");
            constexpr char hex[] = "0123456789abcdef";
            for (const unsigned char c : s)
            {
                if (c == '"' || c == '\\')
                {
                    const char x[2] = {'\\', static_cast<char>(c)};
                    put({x, 2});
                }
                else if (c < 32)
                {
                    const char x[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                    put({x, 6});
                }
                else
                {
                    const char x = static_cast<char>(c);
                    put({&x, 1});
                }
            }
            put("\"");
        };
        put("[\"header\",\"BFQF1\",false,{\"within_nonempty\":\"isobubbles\",\"between_nonempty\":\"allobubbles\",\"empty_incident\":\"unknown\"},{\"snarl\":1,\"superbubble\":2,\"ultrabubble\":4,\"2sep\":8}]\n");
        std::uint64_t vertices = 0, cliques = 0, pairs = 0, relations = 0;
        if (!views.empty())
        {
            PartitionTopViewMergeCertificate cert;
            cert.shards = views.size();
            TopViewNamespace names(views, GlobalNamesRef::borrow(graph),
                                   ProfileRef::borrow(postings), cert);
            names.visit_classified_vertices(
                [&](NameId rank, std::string_view name, std::uint32_t group)
                {
                    put("[\"vertex\",");
                    number(rank);
                    put(",");
                    json_string(name);
                    put(",");
                    number(group);
                    put("]\n");
                    ++vertices;
                });
            constexpr unsigned base_mask = tv::predicate_two_sep | tv::predicate_snarl;
            std::vector<NameId> ids;
            for (const auto &view : views)
            {
                for (std::uint64_t i = 0; i < view.cliques().size; ++i)
                {
                    const auto c = view.cliques().at(i);
                    validated_plain_clique_names(view, i, ids);
                    // Building a cursor checks all exceptions (even zero ones) but doesn't list pairs
                    (void)BaseFactorCursor::clique(view, i);
                    put("[\"clique\",");
                    number(c.nontrivial_mask & base_mask);
                    put(",[");
                    for (std::size_t j = 0; j < ids.size(); ++j)
                    {
                        if (j)
                            put(",");
                        number(ids[j]);
                    }
                    put("],[");
                    for (std::uint64_t j = 0; j < c.exceptions_count; ++j)
                    {
                        const auto e = view.clique_exceptions().at(c.exceptions_begin + j);
                        if (j)
                            put(",");
                        put("[");
                        number(e.first_index);
                        put(",");
                        number(e.second_index);
                        put(",");
                        number(e.nontrivial_mask & base_mask);
                        put("]");
                    }
                    put("]]\n");
                    ++cliques;
                }
                for (std::uint64_t i = 0; i < view.query_small_s3().size; ++i)
                {
                    const auto s = view.query_small_s3().at(i);
                    put("[\"clique\",");
                    number((s.mask(0) >> 4) & base_mask);
                    put(",[");
                    for (unsigned j = 0; j < 3; ++j)
                    {
                        if (j)
                            put(",");
                        number(s.ranks[j]);
                    }
                    put("],[");
                    for (unsigned j = 0; j < 3; ++j)
                    {
                        if (j)
                            put(",");
                        put("[");
                        number(j == 2 ? 1 : 0);
                        put(",");
                        number(j == 0 ? 1 : 2);
                        put(",");
                        number((s.mask(j + 1) >> 4) & base_mask);
                        put("]");
                    }
                    put("]]\n");
                    ++cliques;
                }
                auto cursor = BaseFactorCursor::pairs(view);
                while (!cursor.empty())
                {
                    const auto row = cursor.value();
                    put("[\"pair\",");
                    number(row.key.first);
                    put(",");
                    number(row.key.second);
                    put(",");
                    number(row.nontrivial_mask & base_mask);
                    put("]\n");
                    ++pairs;
                    cursor.advance();
                }
            }
            OrientedStream oriented(views, cert);
            while (!oriented.empty())
            {
                const auto row = oriented.value();
                put("[\"oriented\",");
                number(row.key.first);
                put(",");
                number(row.key.second);
                put(",");
                number(row.key.first_reverse);
                put(",");
                number(row.key.second_reverse);
                put(",");
                number(row.nontrivial_mask);
                put("]\n");
                ++relations;
                oriented.advance();
            }
        }
        put("[\"footer\",");
        number(vertices);
        put(",");
        number(cliques);
        put(",");
        number(pairs);
        put(",");
        number(relations);
        put("]\n");
    }

    void export_prepared_top_view_query_sites(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output)
    {
        if (!output)
            fail("stats site output absent");
        const auto views = borrow_prepared_top_views(top_views, graph, postings);
        const auto write = [&](std::string_view s)
        {
            if (std::fwrite(s.data(), 1, s.size(), output) != s.size())
                fail("stats site output write");
        };
        // Buffer output in 64 KiB chunks. The caller does the final flush and atomic write
        std::string buffer;
        buffer.reserve(65536);
        const auto put = [&](std::string_view s)
        {
            if (s.size() >= 65536)
            {
                if (!buffer.empty())
                {
                    write(buffer);
                    buffer.clear();
                }
                write(s);
            }
            else
            {
                if (buffer.size() + s.size() > 65536)
                {
                    write(buffer);
                    buffer.clear();
                }
                buffer.append(s.data(), s.size());
            }
        };
        const auto number = [&](std::uint64_t n)
        {
            std::array<char, 20> buf{};
            const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), n);
            if (r.ec != std::errc{})
                fail("stats site number");
            put({buf.data(), static_cast<std::size_t>(r.ptr - buf.data())});
        };
        const auto json_string = [&](std::string_view s)
        {
            put("\"");
            constexpr char hex[] = "0123456789abcdef";
            for (const unsigned char c : s)
            {
                if (c == '"' || c == '\\')
                {
                    const char x[2] = {'\\', static_cast<char>(c)};
                    put({x, 2});
                }
                else if (c < 32)
                {
                    const char x[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                    put({x, 6});
                }
                else
                {
                    const char x = static_cast<char>(c);
                    put({&x, 1});
                }
            }
            put("\"");
        };
        put("[\"header\",\"BFQS1\",false]\n");
        std::uint64_t sites = 0, oriented_rows = 0;
        if (!views.empty())
        {
            PartitionTopViewMergeCertificate cert;
            cert.shards = views.size();
            TopViewNamespace names(views, GlobalNamesRef::borrow(graph),
                                   ProfileRef::borrow(postings), cert);
            struct Vertex
            {
                NameId rank;
                std::string name;
                std::uint32_t group;
            };
            std::vector<Vertex> vertices;
            names.visit_classified_vertices(
                [&](NameId rank, std::string_view name, std::uint32_t group)
                {
                    // Numeric names live in a temporary buffer, so copy them now
                    vertices.push_back({rank, std::string(name), group});
                });
            std::sort(vertices.begin(), vertices.end(),
                      [](const auto &a, const auto &b) { return a.name < b.name; });
            std::unordered_map<NameId, std::uint32_t> lex_rank;
            lex_rank.reserve(vertices.size());
            for (std::size_t i = 0; i < vertices.size(); ++i)
            {
                if (i > std::numeric_limits<std::uint32_t>::max())
                    fail("stats site namespace width");
                if (vertices[i].name.empty() || (i && vertices[i - 1].name == vertices[i].name) ||
                    !lex_rank.emplace(vertices[i].rank, static_cast<std::uint32_t>(i)).second)
                    fail("stats site duplicate/empty namespace name");
            }
            const auto lex = [&](NameId rank)
            {
                const auto it = lex_rank.find(rank);
                if (it == lex_rank.end())
                    fail("stats site unknown endpoint");
                return it->second;
            };
            using Key = std::pair<std::uint32_t, std::uint32_t>;
            struct Contribution
            {
                Key key;
                std::uint32_t packed;
            };
            struct Exception
            {
                Key key;
                std::uint8_t mask;
            };
            struct Clique
            {
                std::vector<std::uint32_t> endpoints;
                std::vector<Exception> exceptions;
                std::size_t first = 0, second = 1, exception = 0;
                std::uint8_t mask = 0;
                Contribution current{};

                bool advance()
                {
                    // If the clique's default mask is zero, only its stored exceptions matter
                    if (!mask)
                    {
                        while (exception < exceptions.size())
                        {
                            const auto e = exceptions[exception++];
                            if (e.mask)
                            {
                                current = {e.key, e.mask};
                                return true;
                            }
                        }
                        return false;
                    }
                    while (first + 1 < endpoints.size())
                    {
                        const Key key{endpoints[first], endpoints[second]};
                        auto effective = mask;
                        if (exception < exceptions.size())
                        {
                            const auto &e = exceptions[exception];
                            if (e.key < key)
                                fail("stats site exception cursor");
                            if (e.key == key)
                            {
                                effective = e.mask;
                                ++exception;
                            }
                        }
                        if (++second == endpoints.size())
                        {
                            ++first;
                            second = first + 1;
                        }
                        if (effective)
                        {
                            current = {key, effective};
                            return true;
                        }
                    }
                    if (exception != exceptions.size())
                        fail("stats site unconsumed exception");
                    return false;
                }
            };
            constexpr unsigned base_mask = tv::predicate_snarl | tv::predicate_two_sep;
            std::vector<Clique> cliques;
            std::vector<Contribution> explicit_rows;
            const auto explicit_row = [&](const StructuralRow &row, unsigned mask)
            {
                if (!mask)
                    return;
                const auto a = lex(row.key.first), b = lex(row.key.second);
                if (a == b)
                    fail("stats site self-collapsed native pair");
                // Keep the original order and strands in the state, because after sorting by name
                // a ++ pair looks the same either way
                const unsigned state = (row.key.first > row.key.second ? 4u : 0u) |
                                       (unsigned(row.key.first_reverse) << 1u) |
                                       unsigned(row.key.second_reverse);
                explicit_rows.push_back(
                    {{std::min(a, b), std::max(a, b)}, std::uint32_t(mask) << (4u * state)});
            };
            std::vector<NameId> ids;
            for (const auto &view : views)
            {
                for (std::uint64_t i = 0; i < view.cliques().size; ++i)
                {
                    const auto c = view.cliques().at(i);
                    validated_plain_clique_names(view, i, ids);
                    // Checks every local exception, even zero ones, without expanding the clique
                    (void)BaseFactorCursor::clique(view, i);
                    Clique cursor;
                    cursor.mask = c.nontrivial_mask & base_mask;
                    cursor.endpoints.reserve(ids.size());
                    for (const auto id : ids)
                        cursor.endpoints.push_back(lex(id));
                    cursor.exceptions.reserve(c.exceptions_count);
                    for (std::uint64_t j = 0; j < c.exceptions_count; ++j)
                    {
                        const auto e = view.clique_exceptions().at(c.exceptions_begin + j);
                        const auto a = cursor.endpoints.at(e.first_index);
                        const auto b = cursor.endpoints.at(e.second_index);
                        cursor.exceptions.push_back(
                            {{std::min(a, b), std::max(a, b)},
                             static_cast<std::uint8_t>(e.nontrivial_mask & base_mask)});
                    }
                    std::sort(cursor.endpoints.begin(), cursor.endpoints.end());
                    std::sort(cursor.exceptions.begin(), cursor.exceptions.end(),
                              [](const auto &a, const auto &b) { return a.key < b.key; });
                    cliques.push_back(std::move(cursor));
                }
                // S nodes with three vertices give only three pairs, so expanding them is cheap
                for (std::uint64_t i = 0; i < view.query_small_s3().size; ++i)
                {
                    const auto s = view.query_small_s3().at(i);
                    if (!(s.ranks[0] < s.ranks[1] && s.ranks[1] < s.ranks[2]))
                        fail("stats site S3 endpoint order");
                    for (unsigned j = 0; j < 3; ++j)
                        (void)lex(s.ranks[j]);
                    for (unsigned j = 0; j < 4; ++j)
                    {
                        const auto mask = s.mask(j);
                        const unsigned topology = mask & 15u, nontrivial = mask >> 4u;
                        if ((!j && !topology) || (nontrivial & ~topology) ||
                            (topology && (!tv::valid_topology_masks(topology, nontrivial) ||
                                          !(topology & tv::predicate_two_sep))) ||
                            (j && (topology & ~(s.mask(0) & 15u))))
                            fail("stats site S3 masks");
                        if (!j)
                            continue;
                        const auto a = j == 3 ? 1u : 0u, b = j == 1 ? 1u : 2u;
                        explicit_row({{s.ranks[a], s.ranks[b], false, false},
                                      static_cast<std::uint8_t>(topology),
                                      static_cast<std::uint8_t>(nontrivial)},
                                     nontrivial & base_mask);
                    }
                }
                auto pairs = BaseFactorCursor::pairs(view);
                while (!pairs.empty())
                {
                    const auto row = pairs.value();
                    explicit_row(row, row.nontrivial_mask & base_mask);
                    pairs.advance();
                }
            }
            OrientedStream oriented(views, cert);
            while (!oriented.empty())
            {
                const auto row = oriented.value();
                explicit_row(row, row.nontrivial_mask);
                oriented.advance();
            }
            std::sort(explicit_rows.begin(), explicit_rows.end(),
                      [](const auto &a, const auto &b) { return a.key < b.key; });
            struct HeapEntry
            {
                Key key;
                std::size_t cursor;
            };
            const auto greater = [](const HeapEntry &a, const HeapEntry &b)
            { return a.key > b.key; };
            std::priority_queue<HeapEntry, std::vector<HeapEntry>, decltype(greater)> heap(greater);
            for (std::size_t i = 0; i < cliques.size(); ++i)
                if (cliques[i].advance())
                    heap.push({cliques[i].current.key, i});
            std::size_t position = 0;
            const auto explicit_cursor = cliques.size();
            if (!explicit_rows.empty())
                heap.push({explicit_rows[0].key, explicit_cursor});
            while (!heap.empty())
            {
                const auto key = heap.top().key;
                std::uint32_t packed = 0;
                do
                {
                    const auto index = heap.top().cursor;
                    heap.pop();
                    if (index == explicit_cursor)
                    {
                        packed |= explicit_rows[position++].packed;
                        if (position < explicit_rows.size())
                            heap.push({explicit_rows[position].key, explicit_cursor});
                    }
                    else
                    {
                        auto &cursor = cliques[index];
                        packed |= cursor.current.packed;
                        if (cursor.advance())
                            heap.push({cursor.current.key, index});
                    }
                } while (!heap.empty() && heap.top().key == key);
                unsigned mask = 0, orientations = 0, occurrences = 0;
                for (unsigned state = 0; state < 8; ++state)
                {
                    const auto m = (packed >> (4u * state)) & 15u;
                    if (!m)
                        continue;
                    const auto ar = (state >> 1u) & 1u, br = state & 1u;
                    const auto orientation = state & 4u ? 2u * br + ar : 2u * ar + br;
                    if (orientations & (1u << orientation))
                        fail("duplicate native oriented pair");
                    orientations |= 1u << orientation;
                    mask |= m;
                    ++occurrences;
                }
                if (!occurrences)
                    fail("stats site empty merged pair");
                const auto &a = vertices.at(key.first);
                const auto &b = vertices.at(key.second);
                const auto hap = !a.group || !b.group ? "unknown"
                                 : a.group == b.group ? "isobubbles"
                                                      : "allobubbles";
                put("[\"site\",");
                json_string(a.name);
                put(",");
                json_string(b.name);
                put(",");
                number(mask);
                put(",");
                json_string(hap);
                put(",");
                number(occurrences);
                put("]\n");
                add(sites, 1u, "stats site count overflow");
                add(oriented_rows, occurrences, "stats site oriented row count overflow");
            }
        }
        put("[\"footer\",");
        number(sites);
        put(",");
        number(oriented_rows);
        put("]\n");
        if (!buffer.empty())
            write(buffer);
    }

    namespace
    {
        // Keep signs on endpoints until the shared output step. Numeric names remove duplicates early
        struct RawSuperbubblePair
        {
            std::uint64_t first, second;
            bool operator<(const RawSuperbubblePair &other) const
            {
                return std::pair{first, second} < std::pair{other.first, other.second};
            }
            bool operator==(const RawSuperbubblePair &other) const
            {
                return first == other.first && second == other.second;
            }
        };

        struct RawSuperbubbleSink final : spqr_topology::DirectedRawSuperbubbleSink
        {
            explicit RawSuperbubbleSink(bool trivial) : include_trivial(trivial) {}
            bool include_trivial;
            std::vector<RawSuperbubblePair> pairs;
            void push(const spqr_topology::DirectedRawSuperbubbleEvent &event) override
            {
                // commit() already made the selection, so apply -T before projecting or removing duplicates
                if (!include_trivial && !event.nontrivial)
                    return;
                if (event.source_global_raw_ordinal > (UINT64_MAX >> 1u) ||
                    event.target_global_raw_ordinal > (UINT64_MAX >> 1u))
                    fail("standalone signed endpoint width");
                auto a = (event.source_global_raw_ordinal << 1u) | event.source_reverse;
                auto b = (event.target_global_raw_ordinal << 1u) | event.target_reverse;
                if (std::pair{b ^ 1u, a ^ 1u} < std::pair{a, b})
                {
                    const auto source = b ^ 1u;
                    b = a ^ 1u;
                    a = source;
                }
                pairs.push_back({a, b});
            }
        };

        // Development probe only and not a superbubble finder, so it can miss cases
        bool experimental_four_port_superbubbles(std::uint32_t threads)
        {
            const char *value = std::getenv("BF_EXPERIMENTAL_FOUR_PORT_SUPERBUBBLES");
            if (value == nullptr)
                return false;
            if (std::string_view(value) != "1" || threads != 1u)
                fail("four-port superbubble probe requires value=1 and -j1");
            if (std::getenv("BF_TOPVIEW_DISABLE_FOUR_PORT_DIRECTED") != nullptr)
                fail("four-port superbubble probe requires directed details enabled");
            std::cerr << "[four-port-superbubble-probe] experimental_only=1 "
                         "commit_reproduced=0 complete_candidate_coverage=0 "
                         "persisted_bubble_sections_read=0\n";
            return true;
        }

        class SuperbubbleEventReport final : public spqr_topology::DirectedRawSuperbubbleSink
        {
            spqr_topology::DirectedRawSuperbubbleSink &output_;
            std::FILE *report_ = nullptr;

          public:
            SuperbubbleEventReport(spqr_topology::DirectedRawSuperbubbleSink &output,
                                   const std::string &path)
                : output_(output)
            {
                // new file only (O_EXCL), so an input is never overwritten, even via a hard link
                const int fd = path.empty() ? -1
                                            : ::open(path.c_str(),
                                                     O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                if (fd < 0)
                    fail("superbubble event report must be a new writable file");
                report_ = ::fdopen(fd, "wb");
                if (!report_)
                {
                    ::close(fd);
                    fail("cannot open superbubble event stream");
                }
                if (std::fputs("source_global target_global source_reverse target_reverse "
                               "nontrivial origin kind\n",
                               report_) < 0)
                {
                    std::fclose(report_);
                    report_ = nullptr;
                    fail("cannot write superbubble event header");
                }
            }
            ~SuperbubbleEventReport() override
            {
                if (report_)
                    std::fclose(report_);
            }
            void push(const spqr_topology::DirectedRawSuperbubbleEvent &e) override
            {
                if (std::fprintf(report_, "%llu %llu %u %u %u %u %u\n",
                                 static_cast<unsigned long long>(e.source_global_raw_ordinal),
                                 static_cast<unsigned long long>(e.target_global_raw_ordinal),
                                 unsigned(e.source_reverse), unsigned(e.target_reverse),
                                 unsigned(e.nontrivial), unsigned(e.origin), unsigned(e.kind)) < 0)
                    fail("cannot write superbubble event report");
                output_.push(e);
            }
            void finish()
            {
                if (report_ == nullptr)
                    fail("superbubble report already closed");
                const int result = std::fclose(report_);
                report_ = nullptr;
                if (result != 0)
                    fail("cannot close superbubble event report");
            }
        };

        std::unique_ptr<SuperbubbleEventReport>
        make_superbubble_event_report(spqr_topology::DirectedRawSuperbubbleSink &sink,
                                      const std::string &input, const std::string &output)
        {
            const char *path = std::getenv("BF_SUPERBUBBLE_EVENT_REPORT");
            if (path == nullptr)
                return {};
            const auto report = std::filesystem::weakly_canonical(path);
            if (report == std::filesystem::weakly_canonical(input) ||
                (!output.empty() && report == std::filesystem::weakly_canonical(output)))
                fail("superbubble event report must differ from input and output");
            return std::make_unique<SuperbubbleEventReport>(sink, path);
        }

        void report_four_port_probe(const spqr_topology::FourPortSuperbubbleProbeSink &probe)
        {
            const auto &c = probe.counters();
            std::cerr << "[four-port-superbubble-probe] occurrences=" << c.total.occurrences
                      << " rejected=" << c.total.rejected
                      << " accepted_witnesses=" << c.total.accepted_witnesses
                      << " predicted_events=" << c.total.predicted_events
                      << " superseded_trivial=" << c.superseded_trivial
                      << " directed_mini_pairs=" << c.directed_mini_accepted
                      << " directed_mini_events=" << c.directed_mini_events << '\n';
            for (std::size_t i = 0; i < c.by_origin.size(); ++i)
            {
                const auto &origin = c.by_origin[i];
                std::cerr << "[four-port-superbubble-probe] origin=" << i
                          << " occurrences=" << origin.occurrences
                          << " rejected=" << origin.rejected
                          << " accepted_witnesses=" << origin.accepted_witnesses << '\n';
            }
            for (const auto &item : c.rejection_mask_histogram)
                std::cerr << "[four-port-superbubble-probe] rejection_mask=" << item.first
                          << " occurrences=" << item.second << '\n';
        }

        int compare_rendered_with_tail(
            const spqr_partition_index::BorrowedGlobalNodeName &left_name, char left_tail,
            const spqr_partition_index::BorrowedGlobalNodeName &right_name, char right_tail)
        {
            std::array<char, 20> left_storage{}, right_storage{};
            const auto left = rendered_name(left_name, left_storage);
            const auto right = rendered_name(right_name, right_storage);
            const auto shared = std::min(left.size(), right.size());
            const int prefix = left.substr(0u, shared).compare(right.substr(0u, shared));
            if (prefix != 0)
                return prefix;
            const auto compare_char = [](char a, char b)
            {
                if (std::char_traits<char>::lt(a, b))
                    return -1;
                if (std::char_traits<char>::lt(b, a))
                    return 1;
                return 0;
            };
            if (left.size() == right.size())
                return compare_char(left_tail, right_tail);
            if (left.size() < right.size())
            {
                const int next = compare_char(left_tail, right[left.size()]);
                // Same next byte. The left string plus tail ends first, while the right still has its tail
                return next != 0 ? next : -1;
            }
            const int next = compare_char(left[right.size()], right_tail);
            return next != 0 ? next : 1;
        }

        struct RankedSuperbubbleSink final : spqr_topology::DirectedRawSuperbubbleSink
        {
            using CanonicalNames =
                spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView;

            RankedSuperbubbleSink(GlobalNamesRef name_source, CanonicalNames canonical_names,
                                  bool numeric_names, bool trivial)
                : names(name_source), canonical(canonical_names), all_numeric(numeric_names),
                  include_trivial(trivial)
            {
            }

            GlobalNamesRef names;
            CanonicalNames canonical;
            bool all_numeric;
            bool include_trivial;
            std::vector<std::uint64_t> pairs;

            void push(const spqr_topology::DirectedRawSuperbubbleEvent &event) override
            {
                if (!include_trivial && !event.nontrivial)
                    return;
                if (event.source_global_raw_ordinal > (UINT64_MAX >> 1u) ||
                    event.target_global_raw_ordinal > (UINT64_MAX >> 1u))
                    fail("standalone signed endpoint width");
                auto first = canonical.rank(event.source_global_raw_ordinal);
                auto second = canonical.rank(event.target_global_raw_ordinal);
                // Signs are removed later, so aliases and same node pairs drop out of the output
                if (first == second)
                    return;
                if (all_numeric)
                {
                    // Ranks follow the decimal text and '+'/'-' sort before digits, so order matches
                    if (second < first)
                        std::swap(first, second);
                }
                else
                {
                    // Both reverse complement cases give sorted(flip(source), target). Compare without building new strings
                    const char first_tail = event.source_reverse ? '+' : '-';
                    const char second_tail = event.target_reverse ? '-' : '+';
                    if (compare_rendered_with_tail(
                            names.name(event.target_global_raw_ordinal), second_tail,
                            names.name(event.source_global_raw_ordinal), first_tail) < 0)
                        std::swap(first, second);
                }
                pairs.push_back((static_cast<std::uint64_t>(first) << 32u) | second);
            }
        };

        // Packs up to 15 digits as nibbles, so key order matches text order (1 < 10 < 100 < 2)
        std::uint64_t numeric_superbubble_name_key(std::uint64_t value)
        {
            std::array<char, 15> digits{};
            const auto converted =
                std::to_chars(digits.data(), digits.data() + digits.size(), value);
            if (converted.ec != std::errc{})
                fail("superbubble numeric key width");
            std::uint64_t key = 0u;
            for (const char *digit = digits.data(); digit != converted.ptr; ++digit)
            {
                key = (key << 4u) | static_cast<std::uint64_t>(*digit - '0' + 1);
            }
            const auto length = static_cast<unsigned>(converted.ptr - digits.data());
            return key << (4u * (16u - length));
        }

        void append_numeric_superbubble_name(std::string &buffer, std::uint64_t key)
        {
            while (key != 0u)
            {
                buffer.push_back(static_cast<char>('0' + (key >> 60u) - 1u));
                key <<= 4u;
            }
        }

        std::optional<std::uint64_t>
        try_write_dense_numeric_superbubble_pairs(std::vector<RawSuperbubblePair> &pairs,
                                                  GlobalNamesRef names, const std::string &output)
        {
            constexpr std::uint64_t largest_name = 999999999999999ull;
            std::uint64_t base = 0u;
            std::uint64_t count = 0u;
            if (!names.dense_numeric_range(base, count) || count == 0u || base > largest_name ||
                count - 1u > largest_name - base)
            {
                return std::nullopt;
            }
            // Check everything before changing the vector, so a failure never half changes it
            std::size_t kept = 0u;
            for (const auto pair : pairs)
            {
                const std::uint64_t source = pair.first >> 1u;
                const std::uint64_t target = pair.second >> 1u;
                if (source >= count || target >= count)
                {
                    fail("superbubble numeric endpoint ordinal");
                }
                if (source == target)
                    continue;
                auto first = numeric_superbubble_name_key(base + source);
                auto second = numeric_superbubble_name_key(base + target);
                // Sign characters sort before digits, so sorting the bare numbers gives the same order
                if (second < first)
                    std::swap(first, second);
                pairs[kept++] = {first, second};
            }
            pairs.resize(kept);
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            const auto write = [&](std::ostream &stream)
            {
                constexpr std::size_t chunk_size = 1u << 20u;
                std::string buffer;
                buffer.reserve(chunk_size + 64u);
                buffer.append(std::to_string(pairs.size()));
                buffer.push_back('\n');
                for (const auto &pair : pairs)
                {
                    append_numeric_superbubble_name(buffer, pair.first);
                    buffer.push_back(' ');
                    append_numeric_superbubble_name(buffer, pair.second);
                    buffer.push_back('\n');
                    if (buffer.size() >= chunk_size)
                    {
                        stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                    }
                }
                stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                if (!stream)
                    fail("standalone superbubble output");
            };
            if (output.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output, "standalone shared SPQR superbubbles", write);
            return pairs.size();
        }

        std::uint64_t write_raw_superbubble_pairs(std::vector<RawSuperbubblePair> pairs,
                                                  GlobalNamesRef names, const std::string &output)
        {
            if (const auto count = try_write_dense_numeric_superbubble_pairs(pairs, names, output))
            {
                return *count;
            }
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            std::vector<std::pair<std::string, std::string>> named;
            named.reserve(pairs.size());
            for (const auto &pair : pairs)
            {
                std::array<char, 20> sa{}, sb{};
                std::string a(rendered_name(names.name(pair.first >> 1u), sa));
                std::string b(rendered_name(names.name(pair.second >> 1u), sb));
                a.push_back((pair.first & 1u) ? '-' : '+');
                b.push_back((pair.second & 1u) ? '-' : '+');
                auto projected = GraphIO::canonicalBidirectedBubblePair(std::move(a), std::move(b));
                if (projected.first != projected.second)
                    named.push_back(std::move(projected));
            }
            std::vector<RawSuperbubblePair>().swap(pairs);
            std::sort(named.begin(), named.end());
            named.erase(std::unique(named.begin(), named.end()), named.end());
            const auto write = [&](std::ostream &stream)
            {
                stream << named.size() << '\n';
                for (const auto &pair : named)
                    stream << pair.first << ' ' << pair.second << '\n';
                if (!stream)
                    fail("standalone superbubble output");
            };
            if (output.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output, "standalone shared SPQR superbubbles", write);
            return named.size();
        }

        std::uint64_t write_ranked_superbubble_pairs(
            std::vector<std::uint64_t> pairs, GlobalNamesRef names,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                &canonical,
            const std::string &output)
        {
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            const auto write = [&](std::ostream &stream)
            {
                std::string buffer;
                buffer.reserve(1u << 20u);
                buffer.append(std::to_string(pairs.size()));
                buffer.push_back('\n');
                for (const auto packed : pairs)
                {
                    const auto first = static_cast<std::uint32_t>(packed >> 32u);
                    const auto second = static_cast<std::uint32_t>(packed);
                    const auto first_raw = canonical.aliases(first).at(0u);
                    const auto second_raw = canonical.aliases(second).at(0u);
                    std::array<char, 20> first_storage{}, second_storage{};
                    const auto first_name = rendered_name(names.name(first_raw), first_storage);
                    const auto second_name = rendered_name(names.name(second_raw), second_storage);
                    buffer.append(first_name.data(), first_name.size());
                    buffer.push_back(' ');
                    buffer.append(second_name.data(), second_name.size());
                    buffer.push_back('\n');
                    if (buffer.size() >= (1u << 20u))
                    {
                        stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                    }
                }
                stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                if (!stream)
                    fail("standalone superbubble output");
            };
            if (output.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output, "standalone shared SPQR superbubbles", write);
            return pairs.size();
        }
    }

    std::optional<std::uint64_t> compute_gfa_superbubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial)
    {
        if (path == output_path)
            fail("superbubble input/output path");
        const bool four_port = experimental_four_port_superbubbles(threads);
        RawSuperbubbleSink sink(include_trivial);
        auto report = make_superbubble_event_report(sink, path, output_path);
        spqr_topology::DirectedRawSuperbubbleSink &output =
            report ? static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(*report) : sink;
        std::uint64_t count = 0u;
        const auto consume_names = [&](const gfa_wide::Graph &graph)
        {
            count = write_raw_superbubble_pairs(std::move(sink.pairs),
                                                GlobalNamesRef::borrow(graph), output_path);
        };
        bool consumed = false;
        if (four_port)
        {
            spqr_topology::FourPortSuperbubbleProbeSink probe(output);
            probe.enable_experimental_directed_mini_channel();
            consumed =
                spqr_index::compute_gfa_ultrabubbles(path, threads, probe, consume_names, true);
            report_four_port_probe(probe);
        }
        else
        {
            consumed = spqr_index::compute_gfa_superbubbles(path, threads, output, consume_names);
        }
        if (report)
            report->finish();
        if (four_port && !consumed)
            fail("four-port probe does not support this input width");
        return consumed ? std::optional<std::uint64_t>(count) : std::nullopt;
    }

    namespace
    {
        std::uint64_t write_raw_ultrabubble_pairs(std::vector<RawSuperbubblePair> pairs,
                                                  GlobalNamesRef names,
                                                  const std::string &output_path)
        {
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            const auto write = [&](std::ostream &stream)
            {
                stream << pairs.size() << '\n';
                for (const auto &pair : pairs)
                {
                    std::array<char, 20> sa{}, sb{};
                    stream << rendered_name(names.name(pair.first >> 1u), sa)
                           << ((pair.first & 1u) ? '+' : '-') << ' '
                           << rendered_name(names.name(pair.second >> 1u), sb)
                           << ((pair.second & 1u) ? '+' : '-') << '\n';
                }
                if (!stream)
                    fail("standalone ultrabubble output");
            };
            if (output_path.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output_path, "shared SPQR ultrabubbles", write);
            return pairs.size();
        }
        struct RawUltrabubbleSink final : spqr_topology::SignedRawUltrabubbleSink
        {
            explicit RawUltrabubbleSink(bool trivial, bool bounded = false)
                : include_trivial(trivial), bounded_pages(bounded)
            {
            }
            bool include_trivial;
            bool bounded_pages;
            std::vector<RawSuperbubblePair> pairs;
            // Use small pages so no worker keeps a big growing vector
            // (under 512 KiB extra each)
            std::vector<std::vector<RawSuperbubblePair>> pages;
            void push(const spqr_topology::SignedRawUltrabubbleEvent &event) override
            {
                if (!(event.topology_mask & TopologyUltrabubble) ||
                    (!include_trivial && !(event.nontrivial_topology_mask & TopologyUltrabubble)))
                    return;
                if (event.first_raw_ordinal > (UINT64_MAX >> 1u) ||
                    event.second_raw_ordinal > (UINT64_MAX >> 1u) || event.first_sign > 1u ||
                    event.second_sign > 1u)
                    fail("standalone ultrabubble endpoint width/sign");
                auto a = (event.first_raw_ordinal << 1u) | (event.first_sign == 0u);
                auto b = (event.second_raw_ordinal << 1u) | (event.second_sign == 0u);
                if (a > b)
                    std::swap(a, b);
                if (std::pair{a ^ 1u, b ^ 1u} < std::pair{a, b})
                {
                    a ^= 1u;
                    b ^= 1u;
                }
                if (!bounded_pages)
                {
                    pairs.push_back({a, b});
                }
                else
                {
                    constexpr std::size_t page_pairs = 32768u;
                    if (pages.empty() || pages.back().size() == page_pairs)
                    {
                        pages.emplace_back();
                        pages.back().reserve(page_pairs);
                    }
                    pages.back().push_back({a, b});
                }
            }
        };
    }

    std::optional<std::uint64_t> compute_gfa_ultrabubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial)
    {
        if (path == output_path)
            fail("ultrabubble input/output path");
        RawUltrabubbleSink sink(include_trivial);
        std::uint64_t count = 0;
        const bool consumed = spqr_index::compute_gfa_ultrabubbles(
            path, threads, sink,
            [&](const gfa_wide::Graph &graph)
            {
                count = write_raw_ultrabubble_pairs(std::move(sink.pairs),
                                                    GlobalNamesRef::borrow(graph), output_path);
            });
        return consumed ? std::optional<std::uint64_t>(count) : std::nullopt;
    }

    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const std::string &path,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads)
    {
        if (path.empty() || path == output_path)
            fail("ultrabubble input/output path");
        spqr_partition_index::MappedPartitionViews mapped(path);
        return reload_spqr_ultrabubbles_to_tsv(mapped, output_path, include_trivial, threads);
    }

    template <class Source>
    static std::uint64_t query_structural_ultrabubbles(const Source &mapped, GlobalNamesRef names,
                                                       const std::string &output_path,
                                                       bool include_trivial, std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        RawUltrabubbleSink sink(include_trivial);
        struct DiscardFactors final : spqr_topology::RawTopologySink
        {
            void push_pair(const spqr_topology::RawTopologyPair &) override {}
            void push_clique(const spqr_topology::RawTopologyCliqueView &) override {}
        } unused;
        spqr_topology::UltrabubbleBlockWorkspace workspace;
        std::uint64_t tree_nodes = 0u;
        for (std::uint64_t shard = 0u; shard != mapped.shard_count(); ++shard)
        {
            const auto bound = mapped.bind_shard(shard);
            const auto blocks = bound.topology.blocks();
            for (std::uint64_t i = 0u; i != blocks.size; ++i)
            {
                const auto block = blocks.at(i);
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                {
                    spqr_topology::run_non_tree_ultrabubble_kernel(bound.topology, block, workspace,
                                                                   unused, &sink);
                }
                else
                {
                    const auto borrowed = query_raw_tree(bound, block.block);
                    if (!borrowed)
                        fail("ultrabubbles requires direct-navigation SPQR; recreate the index");
                    const auto &tree = *borrowed;
                    const auto plan = spqr_topology::build_spqr_traversal_plan(tree);
                    if (threads >= 2u && std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr &&
                        (tree.tree_node_count() >= 100000u ||
                         std::getenv("BF_TEST_INTRA_SPQR_SMALL") != nullptr))
                    {
                        const spqr_topology::SpqrSubtreeSchedule schedule(tree, plan, threads);
                        std::vector<RawUltrabubbleSink> lanes;
                        lanes.reserve(threads);
                        for (std::uint32_t w = 0; w < threads; ++w)
                            lanes.emplace_back(include_trivial, true);
                        // DiscardFactors has no state, so threads can share it. The rest is per thread
                        std::vector<spqr_topology::RawTopologySink *> factors(threads, &unused);
                        std::vector<spqr_topology::SignedRawUltrabubbleSink *> outputs;
                        for (auto &lane : lanes)
                            outputs.push_back(&lane);
                        spqr_topology::run_parallel_spqr_ultrabubble_kernel(
                            tree, bound.topology, block, plan, schedule, workspace, factors,
                            outputs);
                        std::size_t count = sink.pairs.size();
                        for (const auto &lane : lanes)
                            for (const auto &page : lane.pages)
                                count += page.size();
                        sink.pairs.reserve(count);
                        for (auto &lane : lanes)
                        {
                            for (auto &page : lane.pages)
                            {
                                sink.pairs.insert(sink.pairs.end(), page.begin(), page.end());
                                std::vector<RawSuperbubblePair>().swap(page);
                            }
                        }
                    }
                    else
                    {
                        spqr_topology::run_spqr_ultrabubble_kernel(tree, bound.topology, block,
                                                                   plan, workspace, unused, &sink);
                    }
                    tree_nodes += tree.tree_node_count();
                }
            }
        }
        std::cerr << "[ultrabubbles-spqr] source=SPQRVIEW+TOPOLOGY"
                  << " persisted_bubble_sections_read=0 spqr_builds=0"
                  << " snapshot_reconstructions=0 skeleton_materializations=0"
                  << " traversal_plan_builds=0 tree_nodes=" << tree_nodes << '\n';
        return write_raw_ultrabubble_pairs(std::move(sink.pairs), names, output_path);
    }

    std::uint64_t
    reload_spqr_ultrabubbles_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                    const std::string &output_path, bool include_trivial,
                                    std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path)
            fail("ultrabubble input/output path");
        const auto &outer = mapped.index();
        const auto *section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!section)
            fail("ultrabubble reload requires GLOBNAME");
        const auto names =
            spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*section));
        return query_structural_ultrabubbles(mapped, GlobalNamesRef::borrow(names), output_path,
                                             include_trivial, threads);
    }

    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads)
    {
        if (!ready.valid() || threads == 0u)
            fail("native ultrabubble owner/workers");
        return query_structural_ultrabubbles(NativeQuerySource{ready},
                                             GlobalNamesRef::borrow(ready.graph_names()),
                                             output_path, include_trivial, threads);
    }

    std::optional<std::uint64_t> try_reload_spqr_snarls(const std::string &path,
                                                        const std::string &output_path,
                                                        bool include_trivial, std::uint32_t threads)
    {
        if (path.empty() || path == output_path || threads == 0u)
            fail("standalone snarl paths/workers");
        spqr_partition_index::MappedPartitionViews mapped(path);
        return try_reload_spqr_snarls(mapped, output_path, include_trivial, threads);
    }

    template <class Source>
    static std::optional<std::uint64_t>
    query_structural_snarls(const Source &mapped, GlobalNamesRef names,
                            const std::string &output_path, bool include_trivial,
                            std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        namespace st = spqr_topology;
        // Check that every block is compatible before writing anything
        for (std::uint64_t shard = 0; shard < mapped.shard_count(); ++shard)
        {
            const auto bound = mapped.bind_shard(shard);
            const auto blocks = bound.topology.blocks();
            for (std::uint64_t i = 0; i < blocks.size; ++i)
            {
                const auto block = blocks.at(i);
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                    continue;
                const auto borrowed = query_raw_tree(bound, block.block);
                if (!borrowed)
                    return std::nullopt;
                const auto &tree = *borrowed;
                if (!tree.has_transient_parent_edges() || !tree.has_s_memberships())
                    return std::nullopt;
            }
        }
        bubblefinder::stats::query_endpoint_read_ready(
            "dispatch-open-map-name-binding-and-existing-structural-compatibility-preflight");
        struct Sink final : st::RawTopologySink, st::SignedRawSnarlSink
        {
            bool include_trivial;
            std::uint64_t node_count;
            std::uint64_t local_count;
            std::vector<RawSuperbubblePair> pairs;
            std::vector<std::vector<std::uint64_t>> cliques;
            Sink(bool trivial, std::uint64_t count, std::uint64_t local)
                : include_trivial(trivial), node_count(count), local_count(local)
            {
            }
            void push_pair(const st::RawTopologyPair &) override {}
            void push_clique(const st::RawTopologyCliqueView &) override {}
            // Signed callbacks run first. They reuse the cached P node results and the small S node code
            bool accepts_known_p() const noexcept override { return true; }
            bool legacy_loop_triviality() const noexcept override { return true; }
            bool wants_clique_occurrences() const noexcept override { return true; }
            void push_snarl_clique(const st::SignedRawSnarlSide *sides, std::uint64_t size) override
            {
                for (std::uint64_t i = 0; i < size; ++i)
                    if (sides[i].raw_node >= node_count || sides[i].local_node >= local_count)
                        fail("signed snarl clique endpoint");
                bubblefinder::io_detail::emit_signed_snarl_clique(
                    sides, size, include_trivial,
                    [&](auto factor) { cliques.push_back(std::move(factor)); });
            }
            st::SignedRawSnarlSink *signed_snarl_sink() noexcept override { return this; }
            void push_snarl(std::uint64_t a, std::uint8_t sa, std::uint64_t b, std::uint8_t sb,
                            bool nontrivial, std::uint32_t local_a, std::uint32_t local_b) override
            {
                if (a >= node_count || b >= node_count || sa > 1u || sb > 1u ||
                    local_a >= local_count || local_b >= local_count)
                    fail("signed snarl endpoint");
                if ((!include_trivial && !nontrivial) || (a == b && sa == sb))
                    return;
                // Pairs are ordered by their local ids in this section, not by global name
                a = (std::uint64_t{local_a} << 1u) | sa;
                b = (std::uint64_t{local_b} << 1u) | sb;
                if (b < a)
                    std::swap(a, b);
                pairs.push_back({a, b});
            }
        };
        struct ShardSnarls
        {
            std::vector<RawSuperbubblePair> pairs;
            std::vector<std::vector<std::uint64_t>> cliques;
        };
        std::vector<ShardSnarls> results;
        results.reserve(mapped.shard_count());
        std::uint64_t count = 0u, tree_nodes = 0u;
        for (std::uint64_t shard = 0; shard < mapped.shard_count(); ++shard)
        {
            const auto bound = mapped.bind_shard(shard);
            Sink sink(include_trivial, names.count(), bound.topology.counts().nodes);
            st::SnarlWorkspace workspace;
            const auto components = bound.topology.components();
            for (std::uint64_t c = 0; c < components.size; ++c)
                st::emit_cut_snarl_factors(bound.topology, components.at(c), c, workspace, sink);
            const auto blocks = bound.topology.blocks();
            for (std::uint64_t i = 0; i < blocks.size; ++i)
            {
                const auto block = blocks.at(i);
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                    continue;
                const auto borrowed = query_raw_tree(bound, block.block);
                if (!borrowed)
                    fail("standalone snarl tree changed after preflight");
                const auto &tree = *borrowed;
                const auto plan = st::build_spqr_traversal_plan(tree);
                const auto workers = tree.tree_node_count() >= 100000u ? threads : 1u;
                const st::SpqrSubtreeSchedule schedule(tree, plan, workers);
                std::vector<Sink> lanes;
                lanes.reserve(workers);
                std::vector<st::RawTopologySink *> outputs;
                outputs.reserve(workers);
                outputs.push_back(&sink);
                for (std::uint32_t w = 1; w < workers; ++w)
                {
                    lanes.emplace_back(include_trivial, names.count(),
                                       bound.topology.counts().nodes);
                    outputs.push_back(&lanes.back());
                }
                st::run_parallel_spqr_snarl_kernel(tree, bound.topology, block, plan, schedule,
                                                   workspace, outputs);
                for (auto &lane : lanes)
                {
                    sink.pairs.insert(sink.pairs.end(), lane.pairs.begin(), lane.pairs.end());
                    std::vector<RawSuperbubblePair>().swap(lane.pairs);
                    for (auto &clique : lane.cliques)
                        sink.cliques.push_back(std::move(clique));
                }
                add(tree_nodes, tree.tree_node_count(), "snarl tree node count");
            }
            std::sort(sink.pairs.begin(), sink.pairs.end());
            sink.pairs.erase(std::unique(sink.pairs.begin(), sink.pairs.end()), sink.pairs.end());
            add(count, sink.pairs.size(), "snarl output count");
            for (auto &clique : sink.cliques)
                std::sort(clique.begin(), clique.end());
            std::sort(sink.cliques.begin(), sink.cliques.end());
            sink.cliques.erase(std::unique(sink.cliques.begin(), sink.cliques.end()),
                               sink.cliques.end());
            add(count, sink.cliques.size(), "snarl clique output count");
            results.push_back({std::move(sink.pairs), std::move(sink.cliques)});
        }
        const auto global_names = names;
        const auto write = [&](std::ostream &out)
        {
            std::string buffer;
            buffer.reserve(1u << 20u);
            buffer.append(std::to_string(count));
            buffer.push_back('\n');
            for (std::size_t shard = 0; shard < results.size(); ++shard)
            {
                const auto topology = mapped.bind_shard(shard).topology;
                for (const auto &clique : results[shard].cliques)
                {
                    for (std::size_t i = 0; i < clique.size(); ++i)
                    {
                        if (i)
                            buffer.push_back(' ');
                        std::array<char, 20> scratch{};
                        const auto name =
                            rendered_name(global_names.name(clique[i] >> 1u), scratch);
                        buffer.append(name.data(), name.size());
                        buffer.push_back((clique[i] & 1u) ? '-' : '+');
                        if (buffer.size() >= (1u << 20u))
                        {
                            out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                            buffer.clear();
                        }
                    }
                    buffer.push_back('\n');
                }
                for (const auto &pair : results[shard].pairs)
                {
                    std::array<char, 20> sa{}, sb{};
                    auto a = rendered_name(
                        global_names.name(topology.global_node(pair.first >> 1u)), sa);
                    auto b = rendered_name(
                        global_names.name(topology.global_node(pair.second >> 1u)), sb);
                    char sign_a = (pair.first & 1u) ? '-' : '+';
                    char sign_b = (pair.second & 1u) ? '-' : '+';
                    // Order by name first, then by sign on a tie (same as fastEndpointLess)
                    const auto order = a.compare(b);
                    if (order > 0 || (order == 0 && sign_b < sign_a))
                    {
                        std::swap(a, b);
                        std::swap(sign_a, sign_b);
                    }
                    buffer.append(a.data(), a.size());
                    buffer.push_back(sign_a);
                    buffer.push_back(' ');
                    buffer.append(b.data(), b.size());
                    buffer.push_back(sign_b);
                    buffer.push_back('\n');
                    if (buffer.size() >= (1u << 20u))
                    {
                        out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                    }
                }
            }
            out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            if (!out)
                fail("standalone snarl output");
        };
        {
            bubblefinder::stats::QueryEndpointOutputScope endpoint_output(
                output_path, "structural-spqr-snarls",
                "final-tsv-rendering-lazy-name-topology-binding-atomic-private-output-close",
                false);
            if (output_path.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output_path, "native mapped SPQR snarls", write);
        }
        std::cerr << "[snarls-spqr] source=SPQRVIEW+TOPOLOGY persisted_bubble_sections_read=0"
                  << " spqr_builds=0 snapshot_reconstructions=0 skeleton_materializations=0"
                  << " traversal_plan_builds=0 legacy_auxiliary_builds=0 tree_nodes=" << tree_nodes
                  << '\n';
        return count;
    }

    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_partition_index::MappedPartitionViews &mapped,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path || threads == 0u)
            fail("standalone snarl paths/workers");
        const auto &outer = mapped.index();
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            return std::nullopt;
        if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto profile = outer.section_payload(*section);
            if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                return std::nullopt;
        }
        const auto *names_section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!names_section)
            fail("standalone snarl GLOBNAME");
        const auto names =
            spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*names_section));
        if (names.count() != outer.global_counts().nodes)
            fail("standalone snarl name count");
        return query_structural_snarls(mapped, GlobalNamesRef::borrow(names), output_path,
                                       include_trivial, threads);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_index::NativeStructuralReady &ready,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads)
    {
        if (!ready.valid() || threads == 0u)
            fail("native snarl owner/workers");
        return query_structural_snarls(NativeQuerySource{ready},
                                       GlobalNamesRef::borrow(ready.graph_names()), output_path,
                                       include_trivial, threads);
    }

    namespace
    {
        std::uint64_t reload_four_port_superbubble_probe(const std::string &path,
                                                         const std::string &output_path,
                                                         bool include_trivial)
        {
            namespace spi = spqr_partition_index;
            namespace st = spqr_topology;
            spi::MappedPartitionViews mapped(path);
            const auto &outer = mapped.index();
            if (outer.find_unique_section(spi::oriented_shards_section_type))
                fail("four-port probe requires raw unoriented shards");
            if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
            {
                const auto profile = outer.section_payload(*section);
                if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                    fail("four-port probe requires raw graph profile");
            }
            const auto *section = outer.find_unique_section(spi::global_node_names_section_type);
            if (!section)
                fail("four-port probe requires GLOBNAME");
            const auto names =
                spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*section));
            if (names.count() != outer.global_counts().nodes)
                fail("four-port GLOBNAME count");
            // Check all needed sections before writing. If one is missing the run fails, nothing is rebuilt
            for (std::uint64_t shard = 0; shard < outer.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                if (bound.topology.csr_offsets().size != bound.topology.counts().nodes + 1u ||
                    bound.topology.csr_arcs().size != bound.topology.counts().edges * 2u)
                    fail("four-port probe requires complete raw CSR");
                for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                {
                    const auto block = bound.topology.blocks().at(i);
                    if (block.node_end - block.node_begin < 3u ||
                        block.input_edge_end - block.input_edge_begin < 2u)
                        continue;
                    const auto stored = bound.spqr.find_block(block.block);
                    if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                        stored.traversal_preorder().empty())
                        fail("four-port probe requires direct-navigation SPQR");
                }
            }
            RawSuperbubbleSink sink(include_trivial);
            auto report = make_superbubble_event_report(sink, path, output_path);
            st::DirectedRawSuperbubbleSink &output =
                report ? static_cast<st::DirectedRawSuperbubbleSink &>(*report) : sink;
            st::FourPortSuperbubbleProbeSink probe(output);
            probe.enable_experimental_directed_mini_channel();
            struct Discard final : st::RawTopologySink
            {
                void push_pair(const st::RawTopologyPair &) override {}
                void push_clique(const st::RawTopologyCliqueView &) override {}
            } discard;
            st::UltrabubbleBlockWorkspace workspace;
            std::uint64_t tree_nodes = 0u;
            for (std::uint64_t shard = 0; shard < outer.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                {
                    const auto block = bound.topology.blocks().at(i);
                    if (block.node_end - block.node_begin < 3u ||
                        block.input_edge_end - block.input_edge_begin < 2u)
                    {
                        st::run_non_tree_ultrabubble_kernel(bound.topology, block, workspace,
                                                            discard, &probe);
                    }
                    else
                    {
                        const auto tree = spi::spqr_view::BorrowedSpqrTree::bind(
                            bound.spqr.find_block(block.block));
                        const auto plan = st::build_spqr_traversal_plan(tree);
                        st::run_spqr_ultrabubble_kernel(tree, bound.topology, block, plan,
                                                        workspace, discard, &probe);
                        add(tree_nodes, tree.tree_node_count(), "four-port tree count");
                    }
                }
            }
            workspace = st::UltrabubbleBlockWorkspace{};
            if (report)
                report->finish();
            report_four_port_probe(probe);
            std::cerr << "[four-port-superbubble-probe] source=SPQRVIEW+TOPOLOGY "
                         "spqr_builds=0 snapshot_reconstructions=0 tree_nodes="
                      << tree_nodes << '\n';
            return write_raw_superbubble_pairs(std::move(sink.pairs), GlobalNamesRef::borrow(names),
                                               output_path);
        }
    }

    template <class Visit>
    static std::optional<std::uint64_t> query_structural_superbubbles(
        GlobalNamesRef global_names,
        const spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage *ranked_names,
        RankedSuperbubbleSink *ranked_sink, const std::string &path, const std::string &output_path,
        bool include_trivial, ReloadPhaseTimer &timer, const Visit &visit)
    {
        RawSuperbubbleSink raw_sink(include_trivial);
        timer.mark("superbubble_namespace");
        spqr_topology::DirectedRawSuperbubbleSink &selected_sink =
            ranked_sink ? static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(*ranked_sink)
                        : static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(raw_sink);
        auto report = make_superbubble_event_report(selected_sink, path, output_path);
        spqr_topology::DirectedRawSuperbubbleSink &sink =
            report ? static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(*report)
                   : selected_sink;
        visit(sink);
        if (report)
            report->finish();
        timer.mark("superbubble_compute");
        const auto count =
            ranked_sink != nullptr
                ? write_ranked_superbubble_pairs(std::move(ranked_sink->pairs), global_names,
                                                 ranked_names->view(), output_path)
                : write_raw_superbubble_pairs(std::move(raw_sink.pairs), global_names, output_path);
        timer.mark("superbubble_output");
        return count;
    }

    static std::optional<std::uint64_t>
    try_reload_bound_spqr_superbubbles(const spqr_partition_index::MappedOuterV4Index &outer,
                                       const std::string &path, const std::string &output_path,
                                       std::uint32_t threads, bool include_trivial,
                                       ReloadPhaseTimer &timer)
    {
        struct Binding
        {
            const spqr_partition_index::MappedOuterV4Index &outer;
            spqr_partition_index::MappedGlobalNodeNamesView names;
        } bound{outer, {}};
        namespace split = spqr_partition_index::split_view;
        for (std::uint64_t shard = 0; shard != bound.outer.shard_count(); ++shard)
            if (!split::find_dir_spqr_section(bound.outer, shard))
                return std::nullopt;
        const auto *names =
            bound.outer.find_unique_section(spqr_partition_index::global_node_names_section_type);
        if (!names)
            fail("missing standalone GLOBNAME");
        bound.names = spqr_partition_index::MappedGlobalNodeNamesView::bind_shallow(
            bound.outer.section_payload(*names));
        if (bound.names.count() != bound.outer.global_counts().nodes)
            fail("standalone GLOBNAME count");
        using CanonicalNamesStorage =
            spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage;
        std::unique_ptr<CanonicalNamesStorage> ranked_names;
        std::unique_ptr<RankedSuperbubbleSink> ranked_sink;
        const auto global_names = GlobalNamesRef::borrow(bound.names);
        if (std::getenv("BF_LEGACY_SUPERBUBBLE_OUTPUT") == nullptr)
        {
            const auto *names_index = bound.outer.find_unique_section(
                spqr_partition_index::top_view::writer::canonical_names_section_type);
            const auto *postings_section = bound.outer.find_unique_section(
                spqr_partition_index::haplotype_postings_section_type);
            if (names_index != nullptr && postings_section != nullptr)
            {
                const auto postings =
                    spqr_partition_index::haplotype_postings::bind_unique(bound.outer);
                if (postings.valid() && postings.counts().graph_nodes == bound.names.count() &&
                    postings.has_exact_payload_fingerprints() &&
                    postings.has_canonical_name_union() && postings.topology_validated())
                {
                    const auto payload = bound.outer.section_payload(*names_index);
                    ranked_names = std::make_unique<CanonicalNamesStorage>(
                        payload.data, payload.size, bound.names.count(),
                        postings.header().globname_fingerprint);
                    const bool all_numeric = !bound.names.has_stored_names() &&
                                             bound.names.trash_begin() == bound.names.count();
                    ranked_sink = std::make_unique<RankedSuperbubbleSink>(
                        global_names, ranked_names->view(), all_numeric, include_trivial);
                    std::cerr << "[superbubbles-spqr] source=DIRSPQR+TOPOLOGY "
                                 "output=ranked persisted_bubble_sections_read=0\n";
                }
            }
        }
        return query_structural_superbubbles(
            global_names, ranked_names.get(), ranked_sink.get(), path, output_path, include_trivial,
            timer,
            [&](spqr_topology::DirectedRawSuperbubbleSink &sink)
            {
                namespace topology = spqr_partition_index::topology_view;
                const auto bytes = bound.outer.mapped_bytes();
                std::vector<bool> seen(bound.outer.shard_count(), false);
                for (const auto &section : bound.outer.sections())
                {
                    if (section.descriptor.type != topology::topology_section_type)
                        continue;
                    const auto payload = bound.outer.section_payload(section);
                    const auto header_offset = spqr_partition_index::MappedOuterV4Index::read_u32(
                        payload, 12u, "TOPOLOGY preamble");
                    const auto shard = spqr_partition_index::MappedOuterV4Index::read_u64(
                        payload,
                        header_offset + offsetof(topology::TopologyViewHeaderDisk, shard_index),
                        "TOPOLOGY shard");
                    if (shard >= seen.size() || seen[shard])
                        fail("standalone TOPOLOGY shard");
                    seen[shard] = true;
                    const auto view = topology::MappedTopologyView::bind(
                        bytes.data, bytes.size, section.descriptor,
                        bound.outer.shard(shard).descriptor, shard);
                    namespace split = spqr_partition_index::split_view;
                    const auto directed = split::bind_dir_spqr_tree_for_shard(
                        bound.outer, shard, view, split::GraphProfile::oriented_bidirected);
                    spqr_topology::SuperbubbleWorkspace workspace;
                    for (std::uint64_t c = 0; c != directed.components().size; ++c)
                        spqr_topology::run_tree_only_split_superbubble_component(
                            directed, view, c, workspace, sink, threads);
                }
                if (std::find(seen.begin(), seen.end(), false) != seen.end())
                    fail("missing standalone TOPOLOGY");
            });
    }

    std::optional<std::uint64_t> try_reload_spqr_superbubbles(const std::string &path,
                                                              const std::string &output_path,
                                                              std::uint32_t threads,
                                                              bool include_trivial)
    {
        ReloadPhaseTimer timer;
        if (path == output_path)
            fail("superbubble input/output path");
        if (experimental_four_port_superbubbles(threads))
            return reload_four_port_superbubble_probe(path, output_path, include_trivial);
        spqr_partition_index::MappedOuterV4Index outer(path);
        return try_reload_bound_spqr_superbubbles(outer, path, output_path, threads,
                                                  include_trivial, timer);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_partition_index::MappedPartitionViews &mapped,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial)
    {
        ReloadPhaseTimer timer;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path)
            fail("superbubble input/output path");
        if (experimental_four_port_superbubbles(threads))
            fail("retained superbubbles do not support the experimental four-port route");
        return try_reload_bound_spqr_superbubbles(mapped.index(), mapped.index().path(),
                                                  output_path, threads, include_trivial, timer);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_index::NativeStructuralReady &ready,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial)
    {
        ReloadPhaseTimer timer;
        if (!ready.valid() || threads == 0u)
            fail("native superbubble owner/workers");
        if (experimental_four_port_superbubbles(threads))
            fail("retained superbubbles do not support the experimental four-port route");
        if (!ready.certificate().include_directed)
            return std::nullopt;
        const auto &names = ready.graph_names();
        const auto global_names = GlobalNamesRef::borrow(names);
        const auto &canonical = ready.canonical_names();
        std::unique_ptr<RankedSuperbubbleSink> ranked_sink;
        if (std::getenv("BF_LEGACY_SUPERBUBBLE_OUTPUT") == nullptr)
        {
            const bool all_numeric =
                !names.has_stored_node_names() &&
                std::min(names.trash_node_begin, names.node_count()) == names.node_count();
            ranked_sink = std::make_unique<RankedSuperbubbleSink>(global_names, canonical.view(),
                                                                  all_numeric, include_trivial);
            std::cerr << "[superbubbles-spqr] source=native-DIRSPQR+TOPOLOGY "
                         "output=ranked persisted_bubble_sections_read=0\n";
        }
        return query_structural_superbubbles(
            global_names, &canonical, ranked_sink.get(), {}, output_path, include_trivial, timer,
            [&](spqr_topology::DirectedRawSuperbubbleSink &sink)
            {
                for (std::size_t shard = 0; shard < ready.shard_count(); ++shard)
                {
                    const auto &topology = ready.topology(shard);
                    const auto directed = ready.directed(shard);
                    spqr_topology::SuperbubbleWorkspace workspace;
                    for (std::uint64_t c = 0; c < directed.components().size; ++c)
                        spqr_topology::run_tree_only_split_superbubble_component(
                            directed, topology, c, workspace, sink, threads);
                }
            });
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
