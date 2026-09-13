#include "unique_factor_count.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unordered_map>
#include <unistd.h>
#include <utility>

namespace bfuc
{
    namespace
    {
        using U128 = unsigned __int128;
        constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
        [[noreturn]] void fail(const char *s)
        {
            throw std::runtime_error(s);
        }
        void require(bool condition, const char *s)
        {
            if (!condition)
                fail(s);
        }
        std::uint64_t narrow(U128 n)
        {
            require(n <= std::numeric_limits<std::uint64_t>::max(), "uint64 overflow");
            return static_cast<std::uint64_t>(n);
        }
        std::uint64_t plus(std::uint64_t a, std::uint64_t b)
        {
            return narrow(U128(a) + b);
        }
        std::uint64_t times(std::uint64_t a, std::uint64_t b)
        {
            return narrow(U128(a) * b);
        }
        std::uint64_t choose2(std::uint64_t n)
        {
            return n < 2 ? 0 : narrow(U128(n) * (n - 1) / 2);
        }
        std::size_t size_checked(std::uint64_t n, std::size_t width)
        {
            require(U128(n) * width <= std::numeric_limits<std::size_t>::max(), "size overflow");
            return static_cast<std::size_t>(n);
        }
        Mask combine(Mask a, Mask b)
        {
            return {std::uint8_t(a.topology | b.topology),
                    std::uint8_t(a.nontrivial | b.nontrivial)};
        }
        Mask base_mask(Mask m)
        {
            return {std::uint8_t(m.topology & 9u), std::uint8_t(m.nontrivial & 9u)};
        }
        void valid_mask(Mask m, bool allow_empty = false)
        {
            require((allow_empty || m.topology != 0) && (m.topology & ~15u) == 0 &&
                        (m.nontrivial & ~m.topology) == 0,
                    "invalid predicate mask");
            require(!(m.topology & ultrabubble) || (m.topology & snarl),
                    "ultrabubble topology requires snarl");
            require(!(m.nontrivial & ultrabubble) || (m.nontrivial & snarl),
                    "nontrivial ultrabubble requires snarl");
        }
        void valid_base(Mask m)
        {
            valid_mask(m);
            require(m.topology & two_sep, "base missing two_sep");
        }
        std::uint64_t mix(std::uint64_t x)
        {
            x ^= x >> 30;
            x *= UINT64_C(0xbf58476d1ce4e5b9);
            x ^= x >> 27;
            x *= UINT64_C(0x94d049bb133111eb);
            return x ^ (x >> 31);
        }

        class MappedFile
        {
          public:
            explicit MappedFile(const std::string &path)
            {
                const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                require(fd >= 0, "cannot open input");
                struct stat st
                {
                };
                if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
                    U128(st.st_size) > std::numeric_limits<std::size_t>::max())
                {
                    ::close(fd);
                    fail("input must be a nonempty addressable regular file");
                }
                length_ = static_cast<std::size_t>(st.st_size);
                void *p = ::mmap(nullptr, length_, PROT_READ, MAP_PRIVATE, fd, 0);
                ::close(fd);
                require(p != MAP_FAILED, "cannot map input");
                data_ = static_cast<const unsigned char *>(p);
            }
            ~MappedFile()
            {
                if (data_)
                    ::munmap(const_cast<unsigned char *>(data_), length_);
            }
            MappedFile(const MappedFile &) = delete;
            MappedFile &operator=(const MappedFile &) = delete;
            std::uint64_t remaining() const { return length_ - position_; }
            void need(std::uint64_t n, std::uint64_t width = 1) const
            {
                require(U128(n) * width <= remaining(), "truncated input or oversized section");
            }
            void magic(const char *value)
            {
                need(8);
                require(std::memcmp(data_ + position_, value, 8) == 0, "invalid file magic/footer");
                position_ += 8;
            }
            std::uint8_t u8()
            {
                need(1);
                return data_[position_++];
            }
            std::uint16_t u16()
            {
                const auto a = u8();
                const auto b = u8();
                return std::uint16_t(a | (b << 8));
            }
            std::uint32_t u32()
            {
                need(4);
                std::uint32_t v = 0;
                for (unsigned i = 0; i != 4; ++i)
                    v |= std::uint32_t(data_[position_++]) << (8 * i);
                return v;
            }
            std::uint64_t u64()
            {
                need(8);
                std::uint64_t v = 0;
                for (unsigned i = 0; i != 8; ++i)
                    v |= std::uint64_t(data_[position_++]) << (8 * i);
                return v;
            }

          private:
            const unsigned char *data_ = nullptr;
            std::size_t length_ = 0, position_ = 0;
        };

        struct Key
        {
            std::uint32_t a = 0, b = 0;
            std::uint8_t ar = 0, br = 0;
            auto tuple() const { return std::tuple{a, ar, b, br}; }
            bool operator<(const Key &r) const { return tuple() < r.tuple(); }
            bool operator==(const Key &r) const { return tuple() == r.tuple(); }
        };
        Key rc(Key k)
        {
            return {k.b, k.a, std::uint8_t(!k.br), std::uint8_t(!k.ar)};
        }
        bool is_base(Key k)
        {
            return k.a < k.b && !k.ar && !k.br;
        }

        void validate(const Input &in)
        {
            require(in.vertices.size() < none && in.cliques.size() < none,
                    "too many vertices/cliques");
            require(in.profile_count && in.profile_count <= U128(none) + 1,
                    "invalid profile count");
            require(U128(in.profile_count) * in.words_per_profile == in.profile_words.size(),
                    "profile shape");
            // the hash is only a quick filter, and the words themselves decide
            std::unordered_multimap<std::uint64_t, std::uint32_t> profile_hashes;
            for (std::uint64_t p = 0; p != in.profile_count; ++p)
            {
                const auto start = p * in.words_per_profile;
                bool empty = true;
                std::uint64_t hash = mix(in.words_per_profile);
                for (std::uint64_t w = 0; w != in.words_per_profile; ++w)
                {
                    const auto value = in.profile_words[start + w];
                    empty = empty && value == 0;
                    hash = mix(hash ^ mix(value));
                }
                require(empty == (p == 0), "profile 0 must be the only empty profile");
                const auto range = profile_hashes.equal_range(hash);
                for (auto it = range.first; it != range.second; ++it)
                {
                    const auto other = std::uint64_t(it->second) * in.words_per_profile;
                    require(!std::equal(in.profile_words.begin() + start,
                                        in.profile_words.begin() + start + in.words_per_profile,
                                        in.profile_words.begin() + other),
                            "profile dictionary is not exactly interned");
                }
                profile_hashes.emplace(hash, static_cast<std::uint32_t>(p));
            }
            for (std::size_t v = 0; v != in.vertices.size(); ++v)
            {
                require(in.vertices[v].profile < in.profile_count, "vertex profile out of range");
                require(v == 0 || in.vertices[v - 1].rank < in.vertices[v].rank,
                        "vertex rank order");
            }
            std::uint64_t next_endpoint = 0, next_exception = 0;
            for (const auto &c : in.cliques)
            {
                valid_base(c.mask);
                require(c.endpoints_count >= 2 && c.endpoints_begin == next_endpoint &&
                            c.exceptions_begin == next_exception,
                        "clique arena layout");
                next_endpoint = plus(next_endpoint, c.endpoints_count);
                next_exception = plus(next_exception, c.exceptions_count);
                require(next_endpoint <= in.clique_endpoints.size() &&
                            next_exception <= in.clique_exceptions.size(),
                        "clique arena bounds");
                for (std::uint64_t j = c.endpoints_begin; j != next_endpoint; ++j)
                {
                    require(in.clique_endpoints[j] < in.vertices.size(),
                            "clique vertex out of range");
                    require(j == c.endpoints_begin ||
                                in.clique_endpoints[j - 1] < in.clique_endpoints[j],
                            "clique endpoint order");
                }
                std::pair<std::uint32_t, std::uint32_t> previous{};
                for (std::uint64_t j = c.exceptions_begin; j != next_exception; ++j)
                {
                    const auto &e = in.clique_exceptions[j];
                    require(e.first < e.second && e.second < c.endpoints_count,
                            "exception indices");
                    const auto key = std::pair{e.first, e.second};
                    require(j == c.exceptions_begin || previous < key, "exception order/duplicate");
                    previous = key;
                    const auto t =
                        e.mask.topology == inherit_topology ? c.mask.topology : e.mask.topology;
                    valid_mask({t, e.mask.nontrivial}, true);
                    require((t & ~c.mask.topology) == 0 && (!t || (t & two_sep)),
                            "exception topology override");
                }
            }
            require(next_endpoint == in.clique_endpoints.size() &&
                        next_exception == in.clique_exceptions.size(),
                    "unused clique arena data");
            for (const auto &p : in.pairs)
            {
                require(p.first < p.second && p.second < in.vertices.size(), "base pair endpoints");
                valid_base(p.mask);
            }
            for (const auto &o : in.oriented)
            {
                require(o.first < in.vertices.size() && o.second < in.vertices.size() &&
                            o.first_reverse <= 1 && o.second_reverse <= 1,
                        "oriented endpoints");
                require(o.first != o.second || o.first_reverse != o.second_reverse,
                        "oriented self relation");
                valid_mask(o.mask);
                if (o.kind == 1)
                {
                    require((o.mask.topology & superbubble) && !(o.mask.topology & ultrabubble),
                            "directed superbubble mask");
                }
                else if (o.kind == 2)
                {
                    require((o.mask.topology & (snarl | ultrabubble)) == (snarl | ultrabubble),
                            "signed ultrabubble mask");
                    const Key k{o.first, o.second, o.first_reverse, o.second_reverse};
                    require(!(rc(k) < k), "signed ultrabubble must already be RC-canonical");
                }
                else
                    fail("unknown oriented relation kind");
            }
        }

        struct Group
        {
            std::uint32_t representative = 0, next_collision = none;
            std::uint64_t size = 0, empty = 0, hist_begin = 0, hist_end = 0;
        };
        struct Event
        {
            Key key;
            std::uint32_t clique = none;
            Mask mask;
            std::uint8_t source = 0; // 0 exception, 1 explicit base, 2 oriented
        };
        template <class Emit> void for_each_small_pair(const Input &in, const Clique &c, Emit emit)
        {
            require(c.endpoints_count <= small_clique_max_endpoints,
                    "large clique in tiny normalizer");
            auto ex = c.exceptions_begin;
            const auto ex_end = c.exceptions_begin + c.exceptions_count;
            for (std::uint32_t a = 0; a + 1 < c.endpoints_count; ++a)
            {
                for (std::uint32_t b = a + 1; b < c.endpoints_count; ++b)
                {
                    Mask mask = c.mask;
                    if (ex != ex_end)
                    {
                        const auto &e = in.clique_exceptions[ex];
                        if (e.first == a && e.second == b)
                        {
                            mask = {e.mask.topology == inherit_topology ? c.mask.topology
                                                                        : e.mask.topology,
                                    e.mask.nontrivial};
                            ++ex;
                        }
                    }
                    mask = base_mask(mask);
                    // apply masks before merging, so an exclusion cannot remove another factor's pair
                    if (mask.topology)
                        emit(Key{in.clique_endpoints[c.endpoints_begin + a],
                                 in.clique_endpoints[c.endpoints_begin + b], 0, 0},
                             mask);
                }
            }
            require(ex == ex_end, "unconsumed tiny clique exception");
        }
        void add_counts(Counts &to, Counts value)
        {
            to.all = plus(to.all, value.all);
            to.iso = plus(to.iso, value.iso);
            to.allo = plus(to.allo, value.allo);
            to.unknown = plus(to.unknown, value.unknown);
        }
        void subtract_counts(Counts &to, Counts value)
        {
            require(to.all >= value.all && to.iso >= value.iso && to.allo >= value.allo &&
                        to.unknown >= value.unknown,
                    "correction underflow");
            to.all -= value.all;
            to.iso -= value.iso;
            to.allo -= value.allo;
            to.unknown -= value.unknown;
        }
        Counts singleton(const Input &in, Key key)
        {
            Counts c;
            c.all = 1;
            const auto a = in.vertices[key.a].profile, b = in.vertices[key.b].profile;
            if (!a || !b)
                c.unknown = 1;
            else if (a == b)
                c.iso = 1;
            else
                c.allo = 1;
            return c;
        }
        void apply(Result &result, Mask m, Counts c, bool subtract = false)
        {
            auto f = subtract ? subtract_counts : add_counts;
            if (m.topology)
                f(result.include_trivial, c);
            if (m.nontrivial)
                f(result.nontrivial, c);
        }
    }

    Input read_binary(const std::string &path)
    {
        MappedFile r(path);
        r.magic(file_magic);
        require(r.u32() == format_version, "unsupported format version");
        require(r.u32() == 0, "unsupported format flags");
        const auto nv = r.u64(), np = r.u64(), nw = r.u64();
        const auto nc = r.u64(), npa = r.u64(), no = r.u64();
        require(nv < none && nc < none && np && np <= U128(none) + 1, "header dimensions");
        const auto words = times(np, nw);
        const U128 lower_bound =
            U128(words) * 8 + U128(nv) * 8 + U128(nc) * 16 + U128(npa) * 12 + U128(no) * 16 + 8;
        require(lower_bound <= r.remaining(), "header dimensions exceed file");
        Input in;
        in.profile_count = np;
        in.words_per_profile = nw;
        in.profile_words.resize(size_checked(words, sizeof(std::uint64_t)));
        for (auto &word : in.profile_words)
            word = r.u64();
        in.vertices.resize(size_checked(nv, sizeof(Vertex)));
        for (std::size_t i = 0; i != in.vertices.size(); ++i)
        {
            auto &v = in.vertices[i];
            v.rank = r.u32();
            v.profile = r.u32();
            require(v.profile < np && (!i || in.vertices[i - 1].rank < v.rank),
                    "vertex profile/rank");
        }
        const bool dense =
            !in.vertices.empty() &&
            std::uint64_t(in.vertices.back().rank) - in.vertices.front().rank + 1 == nv;
        const auto vertex_index = [&](std::uint32_t rank) -> std::uint32_t
        {
            if (dense && rank >= in.vertices.front().rank && rank <= in.vertices.back().rank)
                return rank - in.vertices.front().rank;
            const auto it = std::lower_bound(in.vertices.begin(), in.vertices.end(), rank,
                                             [](const Vertex &v, std::uint32_t wanted)
                                             { return v.rank < wanted; });
            require(it != in.vertices.end() && it->rank == rank, "unknown canonical endpoint rank");
            return static_cast<std::uint32_t>(it - in.vertices.begin());
        };
        in.cliques.reserve(size_checked(nc, sizeof(Clique)));
        for (std::uint64_t j = 0; j != nc; ++j)
        {
            Clique c;
            c.endpoints_count = r.u32();
            c.mask = {r.u8(), r.u8()};
            require(r.u16() == 0, "nonzero clique reserved");
            c.exceptions_count = r.u64();
            require(c.endpoints_count >= 2, "clique too small");
            require(U128(c.endpoints_count) * 4 + U128(c.exceptions_count) * 12 <= r.remaining(),
                    "clique section exceeds input");
            c.endpoints_begin = in.clique_endpoints.size();
            c.exceptions_begin = in.clique_exceptions.size();
            const auto end = plus(c.endpoints_begin, c.endpoints_count);
            in.clique_endpoints.resize(size_checked(end, sizeof(std::uint32_t)));
            for (auto k = c.endpoints_begin; k != end; ++k)
                in.clique_endpoints[k] = vertex_index(r.u32());
            const auto ex_end = plus(c.exceptions_begin, c.exceptions_count);
            in.clique_exceptions.resize(size_checked(ex_end, sizeof(Exception)));
            for (auto k = c.exceptions_begin; k != ex_end; ++k)
            {
                auto &e = in.clique_exceptions[k];
                e.first = r.u32();
                e.second = r.u32();
                e.mask = {r.u8(), r.u8()};
                require(r.u16() == 0, "nonzero exception reserved");
            }
            in.cliques.push_back(c);
        }
        r.need(npa, pair_bytes);
        in.pairs.resize(size_checked(npa, sizeof(Pair)));
        for (auto &p : in.pairs)
        {
            p.first = vertex_index(r.u32());
            p.second = vertex_index(r.u32());
            p.mask = {r.u8(), r.u8()};
            require(r.u16() == 0, "nonzero pair reserved");
        }
        r.need(no, oriented_bytes);
        in.oriented.resize(size_checked(no, sizeof(Oriented)));
        for (auto &o : in.oriented)
        {
            o.first = vertex_index(r.u32());
            o.second = vertex_index(r.u32());
            o.first_reverse = r.u8();
            o.second_reverse = r.u8();
            o.mask = {r.u8(), r.u8()};
            o.kind = r.u8();
            require(r.u8() == 0, "nonzero oriented reserved");
            require(r.u8() == 0, "nonzero oriented reserved");
            require(r.u8() == 0, "nonzero oriented reserved");
        }
        r.magic(footer_magic);
        require(r.remaining() == 0, "trailing input bytes");
        return in;
    }

    Result count_exact(const Input &in)
    {
        validate(in);
        Result result;
        result.vertices = in.vertices.size();
        result.cliques = in.cliques.size();
        result.explicit_pairs = in.pairs.size();
        result.oriented_rows = in.oriented.size();
        const auto n = in.vertices.size();
        // only large cliques are grouped. Tiny ones would make one group per vertex
        std::vector<std::uint32_t> large_cliques;
        std::vector<std::uint64_t> offsets(n + 1, 0);
        std::uint64_t large_exception_count = 0;
        for (std::uint32_t c = 0; c != in.cliques.size(); ++c)
        {
            const auto &clique = in.cliques[c];
            if (clique.endpoints_count <= small_clique_max_endpoints)
            {
                result.small_cliques = plus(result.small_cliques, 1);
                for_each_small_pair(
                    in, clique, [&](Key, Mask)
                    { result.small_pair_events = plus(result.small_pair_events, 1); });
            }
            else
            {
                large_cliques.push_back(c);
                large_exception_count = plus(large_exception_count, clique.exceptions_count);
                for (auto i = clique.endpoints_begin;
                     i != clique.endpoints_begin + clique.endpoints_count; ++i)
                    offsets[in.clique_endpoints[i] + 1] =
                        plus(offsets[in.clique_endpoints[i] + 1], 1);
            }
        }
        result.large_cliques = large_cliques.size();
        for (std::size_t i = 1; i != offsets.size(); ++i)
            offsets[i] = plus(offsets[i], offsets[i - 1]);
        result.incidences = offsets.back();
        std::vector<std::uint32_t> incidence(
            size_checked(result.incidences, sizeof(std::uint32_t)));
        auto cursor = offsets;
        for (std::uint32_t c = 0; c != large_cliques.size(); ++c)
        {
            const auto &clique = in.cliques[large_cliques[c]];
            for (auto i = clique.endpoints_begin;
                 i != clique.endpoints_begin + clique.endpoints_count; ++i)
                incidence[cursor[in.clique_endpoints[i]]++] = c;
        }
        std::vector<std::uint64_t>().swap(cursor);
        std::vector<Group> groups;
        std::vector<std::uint32_t> group_of(n);
        std::unordered_map<std::uint64_t, std::uint32_t> signatures;
        for (std::uint32_t v = 0; v != n; ++v)
        {
            const auto begin = offsets[v], end = offsets[v + 1];
            std::uint64_t hash = mix(end - begin);
            for (auto i = begin; i != end; ++i)
                hash = mix(hash ^ mix(incidence[i]));
            const auto found = signatures.find(hash);
            std::uint32_t g = found == signatures.end() ? none : found->second;
            for (; g != none; g = groups[g].next_collision)
            {
                const auto rep = groups[g].representative;
                if (end - begin == offsets[rep + 1] - offsets[rep] &&
                    std::equal(incidence.begin() + begin, incidence.begin() + end,
                               incidence.begin() + offsets[rep]))
                    break;
            }
            if (g == none)
            {
                require(groups.size() < none, "signature ID overflow");
                g = static_cast<std::uint32_t>(groups.size());
                Group group;
                group.representative = v;
                group.next_collision = found == signatures.end() ? none : found->second;
                groups.push_back(group);
                signatures[hash] = g;
            }
            group_of[v] = g;
            ++groups[g].size;
            if (in.vertices[v].profile == 0)
                ++groups[g].empty;
        }
        std::unordered_map<std::uint64_t, std::uint32_t>().swap(signatures);
        result.signature_groups = groups.size();
        std::vector<std::uint64_t> grouped_profiles;
        grouped_profiles.reserve(
            static_cast<std::size_t>(std::min<std::uint64_t>(n, result.incidences)));
        for (std::size_t v = 0; v != n; ++v)
            if (in.vertices[v].profile && offsets[v] != offsets[v + 1])
                grouped_profiles.push_back((std::uint64_t(group_of[v]) << 32) |
                                           in.vertices[v].profile);
        std::sort(grouped_profiles.begin(), grouped_profiles.end());
        std::vector<std::pair<std::uint32_t, std::uint64_t>> histogram;
        for (std::size_t i = 0; i != grouped_profiles.size();)
        {
            std::size_t end = i + 1;
            while (end != grouped_profiles.size() && grouped_profiles[end] == grouped_profiles[i])
                ++end;
            auto &group = groups[grouped_profiles[i] >> 32];
            if (group.hist_begin == group.hist_end)
                group.hist_begin = histogram.size();
            histogram.emplace_back(std::uint32_t(grouped_profiles[i]), end - i);
            group.hist_end = histogram.size();
            i = end;
        }
        std::vector<std::uint64_t>().swap(grouped_profiles);
        // For each clique, list only the groups it touches, so there is no quadratic scan
        std::vector<std::uint64_t> clique_group_offsets(large_cliques.size() + 1, 0);
        std::vector<std::uint32_t> clique_groups;
        std::vector<std::uint32_t> scratch;
        for (std::size_t c = 0; c != large_cliques.size(); ++c)
        {
            const auto &clique = in.cliques[large_cliques[c]];
            scratch.clear();
            scratch.reserve(clique.endpoints_count);
            for (auto i = clique.endpoints_begin;
                 i != clique.endpoints_begin + clique.endpoints_count; ++i)
                scratch.push_back(group_of[in.clique_endpoints[i]]);
            std::sort(scratch.begin(), scratch.end());
            scratch.erase(std::unique(scratch.begin(), scratch.end()), scratch.end());
            clique_groups.insert(clique_groups.end(), scratch.begin(), scratch.end());
            clique_group_offsets[c + 1] = clique_groups.size();
        }
        std::vector<std::uint32_t>().swap(scratch);
        const auto group_counts = [&](std::uint32_t a, std::uint32_t b)
        {
            const auto &x = groups[a];
            const auto &y = groups[b];
            Counts out;
            out.all = a == b ? choose2(x.size) : times(x.size, y.size);
            const auto known =
                a == b ? choose2(x.size - x.empty) : times(x.size - x.empty, y.size - y.empty);
            out.unknown = out.all - known;
            if (a == b)
            {
                for (auto i = x.hist_begin; i != x.hist_end; ++i)
                    out.iso = plus(out.iso, choose2(histogram[i].second));
            }
            else
            {
                auto i = x.hist_begin, j = y.hist_begin;
                while (i != x.hist_end && j != y.hist_end)
                {
                    if (histogram[i].first < histogram[j].first)
                        ++i;
                    else if (histogram[j].first < histogram[i].first)
                        ++j;
                    else
                    {
                        out.iso = plus(out.iso, times(histogram[i].second, histogram[j].second));
                        ++i;
                        ++j;
                    }
                }
            }
            require(out.iso <= known, "histogram count exceeds known pairs");
            out.allo = known - out.iso;
            return out;
        };
        std::vector<std::uint32_t> seen(groups.size(), none), touched;
        std::vector<Mask> masks(groups.size());
        for (std::uint32_t g = 0; g != groups.size(); ++g)
        {
            touched.clear();
            const auto v = groups[g].representative;
            for (auto i = offsets[v]; i != offsets[v + 1]; ++i)
            {
                const auto c = incidence[i];
                const auto mask = base_mask(in.cliques[large_cliques[c]].mask);
                const auto first = clique_groups.begin() + clique_group_offsets[c];
                const auto last = clique_groups.begin() + clique_group_offsets[c + 1];
                for (auto it = std::lower_bound(first, last, g); it != last; ++it)
                {
                    result.adjacency_visits = plus(result.adjacency_visits, 1);
                    const auto h = *it;
                    if (seen[h] != g)
                    {
                        seen[h] = g;
                        masks[h] = mask;
                        touched.push_back(h);
                    }
                    else
                        masks[h] = combine(masks[h], mask);
                }
            }
            for (const auto h : touched)
            {
                result.group_pairs = plus(result.group_pairs, 1);
                apply(result, masks[h], group_counts(g, h));
            }
        }
        std::vector<std::uint64_t>().swap(clique_group_offsets);
        std::vector<std::uint32_t>().swap(clique_groups);
        std::vector<std::uint32_t>().swap(group_of);
        std::vector<std::uint32_t>().swap(seen);
        std::vector<std::uint32_t>().swap(touched);
        std::vector<Mask>().swap(masks);
        std::vector<Group>().swap(groups);
        std::vector<std::pair<std::uint32_t, std::uint64_t>>().swap(histogram);
        std::vector<Event> events;
        const auto event_count =
            plus(plus(plus(large_exception_count, result.small_pair_events), in.pairs.size()),
                 in.oriented.size());
        events.reserve(size_checked(event_count, sizeof(Event)));
        for (const auto &clique : in.cliques)
        {
            if (clique.endpoints_count <= small_clique_max_endpoints)
            {
                for_each_small_pair(in, clique, [&](Key key, Mask mask)
                                    { events.push_back({key, none, mask, 1}); });
            }
        }
        for (std::uint32_t c = 0; c != large_cliques.size(); ++c)
        {
            const auto &clique = in.cliques[large_cliques[c]];
            for (auto i = clique.exceptions_begin;
                 i != clique.exceptions_begin + clique.exceptions_count; ++i)
            {
                const auto &e = in.clique_exceptions[i];
                const Key k{in.clique_endpoints[clique.endpoints_begin + e.first],
                            in.clique_endpoints[clique.endpoints_begin + e.second], 0, 0};
                const Mask m{e.mask.topology == inherit_topology ? clique.mask.topology
                                                                 : e.mask.topology,
                             e.mask.nontrivial};
                events.push_back({k, c, base_mask(m), 0});
            }
        }
        for (const auto &p : in.pairs)
            events.push_back({{p.first, p.second, 0, 0}, none, base_mask(p.mask), 1});
        for (const auto &o : in.oriented)
            events.push_back(
                {{o.first, o.second, o.first_reverse, o.second_reverse}, none, o.mask, 2});
        result.special_events = events.size();
        require(result.special_events == event_count, "hybrid event coverage mismatch");
        std::sort(events.begin(), events.end(),
                  [](const Event &a, const Event &b)
                  {
                      if (!(a.key == b.key))
                          return a.key < b.key;
                      return std::tie(a.source, a.clique) < std::tie(b.source, b.clique);
                  });
        for (std::size_t begin = 0; begin != events.size();)
        {
            std::size_t end = begin + 1;
            while (end != events.size() && events[end].key == events[begin].key)
                ++end;
            const auto key = events[begin].key;
            Mask baseline{}, actual{};
            std::size_t ex = begin;
            if (is_base(key))
            {
                auto i = offsets[key.a], j = offsets[key.b];
                while (i != offsets[key.a + 1] && j != offsets[key.b + 1])
                {
                    if (incidence[i] < incidence[j])
                        ++i;
                    else if (incidence[j] < incidence[i])
                        ++j;
                    else
                    {
                        const auto c = incidence[i];
                        const auto m = base_mask(in.cliques[large_cliques[c]].mask);
                        baseline = combine(baseline, m);
                        if (ex != end && events[ex].source == 0)
                        {
                            require(events[ex].clique >= c, "unconsumed exception contributor");
                            if (events[ex].clique == c)
                            {
                                actual = combine(actual, events[ex].mask);
                                ++ex;
                            }
                            else
                                actual = combine(actual, m);
                        }
                        else
                            actual = combine(actual, m);
                        ++i;
                        ++j;
                    }
                }
            }
            require(ex == end || events[ex].source != 0,
                    "exception does not belong to both endpoints");
            for (; ex != end; ++ex)
                actual = combine(actual, events[ex].mask);
            const auto one = singleton(in, key);
            apply(result, baseline, one, true);
            apply(result, actual, one);
            ++result.special_keys;
            begin = end;
        }
        require(result.include_trivial.all ==
                    plus(plus(result.include_trivial.iso, result.include_trivial.allo),
                         result.include_trivial.unknown),
                "all partition mismatch");
        require(result.nontrivial.all == plus(plus(result.nontrivial.iso, result.nontrivial.allo),
                                              result.nontrivial.unknown),
                "nontrivial partition mismatch");
        require(result.nontrivial.all <= result.include_trivial.all &&
                    result.nontrivial.iso <= result.include_trivial.iso &&
                    result.nontrivial.allo <= result.include_trivial.allo &&
                    result.nontrivial.unknown <= result.include_trivial.unknown,
                "nontrivial subset mismatch");
        return result;
    }

    std::string result_json(const Result &r)
    {
        std::ostringstream s;
        const auto counts = [&](Counts c)
        {
            s << "{\"all\":" << c.all << ",\"isobubbles\":" << c.iso
              << ",\"allobubbles\":" << c.allo << ",\"unknown\":" << c.unknown << '}';
        };
        s << "{\"schema\":\"bfuc-count-v1\",\"status\":\"PASS\",\"exact\":true,\"counts\":{\"include_trivial\":";
        counts(r.include_trivial);
        s << ",\"nontrivial\":";
        counts(r.nontrivial);
        s << "},\"operations\":{\"vertices\":" << r.vertices << ",\"cliques\":" << r.cliques
          << ",\"explicit_pairs\":" << r.explicit_pairs << ",\"oriented_rows\":" << r.oriented_rows
          << ",\"incidences\":" << r.incidences << ",\"signature_groups\":" << r.signature_groups
          << ",\"large_cliques\":" << r.large_cliques << ",\"small_cliques\":" << r.small_cliques
          << ",\"small_pair_events\":" << r.small_pair_events
          << ",\"group_pairs\":" << r.group_pairs << ",\"adjacency_visits\":" << r.adjacency_visits
          << ",\"special_events\":" << r.special_events << ",\"special_keys\":" << r.special_keys
          << "}}\n";
        return s.str();
    }
}
