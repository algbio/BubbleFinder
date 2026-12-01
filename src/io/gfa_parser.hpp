#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <thread>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#if defined(__linux__) && !defined(F_SETPIPE_SZ)
#define F_SETPIPE_SZ 1031
#endif

struct BiLink {
    uint32_t src;
    uint32_t dst;
    char orient_src;
    char orient_dst;
};

struct BiHaplotypeStep
{
    uint32_t node = 0;
    uint8_t is_reverse = 0;
};

struct BiHaplotypePath
{
    std::string name;
    std::string sample;
    std::string locus;
    uint64_t haplotype = std::numeric_limits<uint64_t>::max();
    uint64_t phase_block = std::numeric_limits<uint64_t>::max();
    uint8_t sense = 0;
    uint64_t step_begin = 0;
    uint64_t step_end = 0;
};

struct BiGraph {
    uint32_t                 n_nodes = 0;
    std::vector<std::string> node_names;
    std::vector<uint64_t>    numeric_node_names;
    std::vector<uint8_t>     numeric_node_name_valid;
    std::vector<std::pair<uint32_t, std::string>> string_node_names;
    std::vector<BiLink>      links;
    std::vector<BiHaplotypePath> haplotype_paths;
    std::vector<BiHaplotypeStep> haplotype_steps;
};

static_assert(sizeof(BiLink) == sizeof(uint32_t) * 3, "u32 GFA link layout must stay compact");

namespace gfa_detail {

inline void throw_gfa_u32_limit(const char* what) {
    throw std::runtime_error(std::string("GFA exceeds current 32-bit backend limit while ") +
                             what + "; a true u64 SPQR backend is required");
}

struct StringView {
    const char* ptr;
    uint32_t    len;
};

inline uint64_t sv_hash(StringView s) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < s.len; ++i) {
        h ^= (uint8_t)s.ptr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct NameMap {
    struct Slot {
        uint64_t hash       = 0;
        uint32_t id         = UINT32_MAX;
        size_t   name_off   = 0;
        uint32_t name_len   = 0;
        bool     used       = false;
    };

    std::vector<Slot> slots;
    size_t            mask  = 0;
    uint32_t          count = 0;
    std::vector<char> store;

    void init(size_t cap) {
        size_t sz = 1;
        while (sz < cap * 2) sz <<= 1;
        slots.resize(sz);
        mask = sz - 1;
        store.reserve(cap * 8);
    }

    std::pair<uint32_t, bool> get_or_insert(StringView sv, uint32_t next_id) {
        uint64_t h = sv_hash(sv);
        size_t idx = static_cast<size_t>(h & mask);
        while (true) {
            auto& s = slots[idx];
            if (!s.used) {
                if (next_id == UINT32_MAX) {
                    throw_gfa_u32_limit("assigning segment ids");
                }
                s.hash = h; s.id = next_id;
                s.name_off = store.size();
                s.name_len = sv.len;
                store.insert(store.end(), sv.ptr, sv.ptr + sv.len);
                s.used = true;
                count++;
                if (count * 2 > slots.size()) rehash();
                return {next_id, true};
            }
            if (s.hash == h && s.name_len == sv.len &&
                memcmp(&store[s.name_off], sv.ptr, sv.len) == 0)
                return {s.id, false};
            idx = (idx + 1) & mask;
        }
    }

    uint32_t find(StringView sv) const {
        if (slots.empty()) return UINT32_MAX;
        uint64_t h = sv_hash(sv);
        size_t idx = static_cast<size_t>(h & mask);
        while (true) {
            const auto& s = slots[idx];
            if (!s.used) return UINT32_MAX;
            if (s.hash == h && s.name_len == sv.len &&
                memcmp(&store[s.name_off], sv.ptr, sv.len) == 0)
                return s.id;
            idx = (idx + 1) & mask;
        }
    }

    void rehash() {
        if (slots.size() > std::numeric_limits<size_t>::max() / 2) {
            throw std::runtime_error("GFA name map too large to rehash");
        }
        size_t nc = slots.size() * 2;
        std::vector<Slot> old = std::move(slots);
        slots.resize(nc); mask = nc - 1;
        for (auto& s : old) {
            if (!s.used) continue;
            size_t idx = static_cast<size_t>(s.hash & mask);
            while (slots[idx].used) idx = (idx + 1) & mask;
            slots[idx] = s;
        }
    }

    std::vector<std::string> to_names() const {
        std::vector<std::string> result;
        result.reserve(names_by_id.size());
        for (const StoredName &name : names_by_id)
        {
            result.emplace_back(store.data() + name.off, name.len);
        }
        return result;
    }

  private:
    size_t find_child(size_t parent, unsigned char first) const
    {
        const Node &node = nodes[parent];
        if (node.dense_children != no_index)
        {
            return dense_tables[node.dense_children][first];
        }
        size_t child = node.first_child;
        while (child != no_index)
        {
            if (static_cast<unsigned char>(store[nodes[child].name_off]) == first)
            {
                return child;
            }
            child = nodes[child].next_sibling;
        }
        return no_index;
    }

    void add_child(size_t parent, size_t child)
    {
        const unsigned char first = static_cast<unsigned char>(store[nodes[child].name_off]);
        if (nodes[parent].dense_children != no_index)
        {
            DenseChildren &table = dense_tables[nodes[parent].dense_children];
            table[first] = child;
            ++nodes[parent].child_count;
            nodes[child].next_sibling = no_index;
            return;
        }

        nodes[child].next_sibling = nodes[parent].first_child;
        nodes[parent].first_child = child;
        ++nodes[parent].child_count;
        if (nodes[parent].child_count <= small_child_limit)
            return;

        DenseChildren table;
        table.fill(no_index);
        size_t current = nodes[parent].first_child;
        while (current != no_index)
        {
            table[static_cast<unsigned char>(store[nodes[current].name_off])] = current;
            current = nodes[current].next_sibling;
        }
        const size_t table_index = dense_tables.size();
        dense_tables.push_back(std::move(table));
        nodes[parent].dense_children = table_index;
        nodes[parent].first_child = no_index;
    }

    size_t remember_name(StringView sv, uint32_t next_id)
    {
        if (gfa_wide::needs_wide_ids(static_cast<std::uint64_t>(next_id) + 1u, 0))
        {
            throw_gfa_u32_limit("assigning segment ids");
        }
        const size_t offset = store.size();
        if (sv.len != 0)
        {
            store.insert(store.end(), sv.ptr, sv.ptr + sv.len);
        }
        names_by_id.push_back({offset, sv.len});
        ++count;
        return offset;
    }

    Lookup split_and_insert(size_t child, uint32_t common, StringView sv, uint32_t input_offset,
                            uint32_t next_id, bool mark_declared)
    {
        const size_t stored = remember_name(sv, next_id);
        Node suffix = nodes[child];
        suffix.name_off += common;
        suffix.name_len -= common;
        suffix.next_sibling = no_index;
        const size_t suffix_index = nodes.size();
        nodes.push_back(suffix);

        nodes[child].name_len = common;
        nodes[child].first_child = no_index;
        nodes[child].dense_children = no_index;
        nodes[child].child_count = 0;
        nodes[child].id = 0;
        nodes[child].terminal = false;
        nodes[child].declared = false;
        add_child(child, suffix_index);

        const uint32_t consumed = input_offset + common;
        if (consumed == sv.len)
        {
            nodes[child].id = next_id;
            nodes[child].terminal = true;
            nodes[child].declared = mark_declared;
        }
        else
        {
            const size_t leaf = nodes.size();
            Node node;
            node.name_off = stored + consumed;
            node.name_len = sv.len - consumed;
            node.id = next_id;
            node.terminal = true;
            node.declared = mark_declared;
            nodes.push_back(node);
            add_child(child, leaf);
        }
        return {next_id, true, false};
    }
};

inline void require_more_gfa_links_fit_u32(size_t current_size) {
    if (current_size >= static_cast<size_t>(UINT32_MAX)) {
        throw_gfa_u32_limit("storing links");
    }
}

struct SegmentRef {
    const char* ptr = nullptr;
    uint32_t len = 0;
};

struct NumericScan {
    bool ok = true;
    uint32_t n_nodes = 0;
    std::vector<uint32_t> id_map;
    std::vector<SegmentRef> name_refs;
    std::vector<size_t> link_offsets;
};

inline const char* next_tab(const char* p, const char* end) {
    while (p < end && *p != '\t' && *p != '\n' && *p != '\r') ++p;
    return p;
}
inline const char* skip_line(const char* p, const char* end) {
    while (p < end && *p != '\n')
        ++p;
    return (p < end) ? p + 1 : p;
}

inline bool parse_u32_token(const char*& p, const char* end, uint32_t& out) {
    if (p >= end || *p < '0' || *p > '9') return false;
    uint32_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        uint32_t digit = static_cast<uint32_t>(*p - '0');
        if (v > (std::numeric_limits<uint32_t>::max() - digit) / 10u)
            return false;
        v = static_cast<uint32_t>(v * 10u + digit);
        ++p;
    }
    out = v;
    return true;
}

inline bool ensure_numeric_name(NumericScan& scan,
                                uint32_t numeric_id,
                                const char* name,
                                uint32_t name_len) {
    if (numeric_id == 0) return false;
    if (numeric_id == UINT32_MAX)
        return false;
    if (numeric_id >= scan.id_map.size()) {
        size_t next_size = std::max<size_t>(numeric_id + 1, scan.id_map.size() * 2);
        scan.id_map.resize(next_size, UINT32_MAX);
    }

    uint32_t& mapped = scan.id_map[numeric_id];
    if (mapped == UINT32_MAX) {
        if (scan.n_nodes == UINT32_MAX) return false;
        mapped = scan.n_nodes++;
        scan.name_refs.push_back({name, name_len});
        return true;
    }

    const SegmentRef& ref = scan.name_refs[mapped];
    return ref.len == name_len && std::memcmp(ref.ptr, name, name_len) == 0;
}

inline NumericScan scan_numeric_gfa_in_serial_order(const char* data, size_t size) {
    NumericScan scan;
    scan.id_map.assign(1 << 20, UINT32_MAX);
    const char* p = data;
    const char* end = data + size;

    while (p < end) {
        const char* line = p;
        if (*p == 'S' && p + 1 < end && p[1] == '\t') {
            p += 2;
            const char* name = p;
            uint32_t id = 0;
            if (!parse_u32_token(p, end, id) || p >= end || *p != '\t') {
                scan.ok = false;
                return scan;
            }
            uint32_t name_len = static_cast<uint32_t>(p - name);
            if (!ensure_numeric_name(scan, id, name, name_len)) {
                scan.ok = false;
                return scan;
            }
            p = skip_line(p, end);
        } else if (*p == 'L' && p + 1 < end && p[1] == '\t') {
            scan.link_offsets.push_back(static_cast<size_t>(line - data));
            p += 2;

            const char* src_name = p;
            uint32_t src = 0;
            if (!parse_u32_token(p, end, src) || p >= end || *p != '\t') {
                scan.ok = false;
                return scan;
            }
            uint32_t src_len = static_cast<uint32_t>(p - src_name);
            if (!ensure_numeric_name(scan, src, src_name, src_len)) {
                scan.ok = false;
                return scan;
            }
            ++p;
            if (p >= end || (*p != '+' && *p != '-')) {
                scan.ok = false;
                return scan;
            }
            ++p;
            if (p >= end || *p != '\t') {
                scan.ok = false;
                return scan;
            }
            ++p;

            const char* dst_name = p;
            uint32_t dst = 0;
            if (!parse_u32_token(p, end, dst) || p >= end || *p != '\t') {
                scan.ok = false;
                return scan;
            }
            uint32_t dst_len = static_cast<uint32_t>(p - dst_name);
            if (!ensure_numeric_name(scan, dst, dst_name, dst_len)) {
                scan.ok = false;
                return scan;
            }
            ++p;
            if (p >= end || (*p != '+' && *p != '-')) {
                scan.ok = false;
                return scan;
            }
            p = skip_line(p, end);
        } else {
            p = skip_line(p, end);
        }
    }

    return scan;
}

inline bool parse_numeric_link_at(const char* base,
                                  const char* end,
                                  size_t offset,
                                  const std::vector<uint32_t>& id_map,
                                  BiLink& out) {
    const char* p = base + offset;
    if (p >= end || *p != 'L' || p + 1 >= end || p[1] != '\t') return false;
    p += 2;

    uint32_t src = 0;
    if (!parse_u32_token(p, end, src) || p >= end || *p != '\t') return false;
    ++p;
    if (p >= end || (*p != '+' && *p != '-')) return false;
    char o1 = *p++;
    if (p >= end || *p != '\t') return false;
    ++p;

    uint32_t dst = 0;
    if (!parse_u32_token(p, end, dst) || p >= end || *p != '\t') return false;
    ++p;
    if (p >= end || (*p != '+' && *p != '-')) return false;
    char o2 = *p;

    if (src >= id_map.size() || dst >= id_map.size()) return false;
    uint32_t src_id = id_map[src];
    uint32_t dst_id = id_map[dst];
    if (src_id == UINT32_MAX || dst_id == UINT32_MAX) return false;
    out = {src_id, dst_id, o1, o2};
    return true;
}

struct ParseState {
    NameMap  names;
    uint32_t next_id = 0;
    std::vector<BiLink> links;
    std::vector<std::uint64_t> node_bp_lengths;
    std::vector<std::uint8_t> node_bp_length_known;
    std::vector<BiHaplotypePath> haplotype_paths;
    std::vector<BiHaplotypeStep> haplotype_steps;
    std::uint64_t next_path_ordinal = 0;

    ParseState() { names.init(1 << 20); }

    void feed(const char* data, size_t size) {
        const char* p   = data;
        const char* end = data + size;

        while (p < end) {
            if (*p == 'S' && p+1 < end && p[1] == '\t') {
                p += 2;
                const char* s = p;
                p = next_tab(p, end);
                if ((uint32_t)(p - s) > 0) {
                    auto [id, nw] = names.get_or_insert({s, (uint32_t)(p-s)}, next_id);
                    if (nw) next_id++;
                }
                p = skip_line(p, end);
            }
            else if (*p == 'L' && p+1 < end && p[1] == '\t') {
                p += 2;
                const char* fs = p; p = next_tab(p, end);
                uint32_t fl = (uint32_t)(p - fs);
                if (p >= end || *p != '\t') { p = skip_line(p, end); continue; }
                p++;
                char o1 = *p; p++;
                if (p >= end || *p != '\t') { p = skip_line(p, end); continue; }
                p++;
                const char* ts = p; p = next_tab(p, end);
                uint32_t tl = (uint32_t)(p - ts);
                if (p >= end || *p != '\t') { p = skip_line(p, end); continue; }
                p++;
                char o2 = *p;

                auto [uid, un] = names.get_or_insert({fs, fl}, next_id);
                if (un) next_id++;
                auto [vid, vn] = names.get_or_insert({ts, tl}, next_id);
                if (vn) next_id++;

                require_more_gfa_links_fit_u32(links.size());
                links.push_back({uid, vid, o1, o2});
                p = skip_line(p, end);
            }
            else if (*p == 'P' && p + 1 < end && p[1] == '\t')
            {
                p += 2;
                const StringView name = take_field(p, end, true);
                const StringView segments = take_field(p, end, true);
                const StringView overlaps = take_field(p, end, false);
                if (!valid_gfa_segment_name(name) || segments.len == 0 ||
                    (overlaps.len == 0 && p < end && *p == '\t'))
                {
                    throw std::runtime_error("invalid GFA P path record");
                }
                BiHaplotypePath path;
                path.kind = 'P';
                path.input_ordinal = next_path_ordinal++;
                path.name.assign(name.ptr, name.len);
                path.metadata.assign(overlaps.ptr, overlaps.len);
                path.eligible = haplotype_tags_eligible(p, end);
                path.step_begin = haplotype_steps.size();
                append_oriented_list(segments);
                path.step_end = haplotype_steps.size();
                if (path.step_begin == path.step_end)
                    throw std::runtime_error("GFA P path has no steps");
                haplotype_paths.push_back(std::move(path));
                p = skip_line(p, end);
            }
            else if (*p == 'W' && p + 1 < end && p[1] == '\t')
            {
                p += 2;
                const StringView sample = take_field(p, end, true);
                const StringView haplotype = take_field(p, end, true);
                const StringView seqid = take_field(p, end, true);
                const StringView start = take_field(p, end, true);
                const StringView end_position = take_field(p, end, true);
                const StringView walk = take_field(p, end, false);
                if (!valid_gfa_segment_name(sample) || !valid_gfa_segment_name(seqid) ||
                    walk.len == 0)
                {
                    throw std::runtime_error("invalid GFA W path record");
                }
                BiHaplotypePath path;
                path.kind = 'W';
                path.input_ordinal = next_path_ordinal++;
                path.sample.assign(sample.ptr, sample.len);
                path.locus.assign(seqid.ptr, seqid.len);
                path.name = path.sample + ":" + path.locus;
                path.haplotype = parse_optional_u64(haplotype, "W haplotype");
                path.range_begin = parse_optional_u64(start, "W start");
                path.range_end = parse_optional_u64(end_position, "W end");
                path.step_begin = haplotype_steps.size();
                append_walk(walk);
                path.step_end = haplotype_steps.size();
                path.metadata.assign(walk.ptr, walk.len);
                path.eligible = haplotype_tags_eligible(p, end);
                if (path.step_begin == path.step_end)
                    throw std::runtime_error("GFA W path has no steps");
                haplotype_paths.push_back(std::move(path));
                p = skip_line(p, end);
            }
            else if (*p == 'S' || *p == 'L' || *p == 'P' || *p == 'W')
            {
                throw std::runtime_error("invalid GFA record delimiter");
            }
            else {
                p = skip_line(p, end);
            }
        }
    }

    BiGraph finish() {
        BiGraph bg;
        bg.n_nodes    = next_id;
        bg.node_names = names.to_names();
        bg.links      = std::move(links);
        bg.haplotype_paths = std::move(haplotype_paths);
        bg.haplotype_steps = std::move(haplotype_steps);
        return bg;
    }
};


inline bool has_pigz() {
    static int cached = -1;
    if (cached < 0)
        cached = (system("pigz --version >/dev/null 2>&1") == 0) ? 1 : 0;
    return cached == 1;
}

inline std::string decompress_cmd(const std::string& path, int threads) {
    int decomp_threads = std::max(1, threads - 1);  // reserve 1 for parser
    if (decomp_threads > 1 && has_pigz())
        return "pigz -dc -p " + std::to_string(decomp_threads) + " '" + path + "'";
    return "gzip -dc '" + path + "'";
}


inline void enlarge_pipe(FILE* pipe, size_t target = 1 << 20) {
#ifdef F_SETPIPE_SZ
    int fd = fileno(pipe);
    if (fd >= 0)
        fcntl(fd, F_SETPIPE_SZ, (int)target);
#else
    (void)pipe; (void)target;
#endif
}

}

class GFAParser {
public:
    static BiGraph parse_file(const std::string& path, int threads = 1) {
        const auto ends_with_case_insensitive = [](const std::string &value, const char *suffix)
        {
            const std::size_t length = std::strlen(suffix);
            if (value.size() < length)
                return false;
            for (std::size_t i = 0; i < length; ++i)
            {
                const auto left = static_cast<unsigned char>(value[value.size() - length + i]);
                const auto right = static_cast<unsigned char>(suffix[i]);
                if (std::tolower(left) != std::tolower(right))
                    return false;
            }
            return true;
        };
        bool gz =
            ends_with_case_insensitive(path, ".gz") || ends_with_case_insensitive(path, ".bgz");
        return gz ? parse_gz(path, threads) : parse_mmap(path, threads);
    }

private:
    static BiGraph parse_buffer_serial(const char* data, size_t size) {
        gfa_detail::ParseState state;
        state.feed(data, size);
        return state.finish();
    }

    static BiGraph parse_buffer_numeric_dense(const char* data,
                                              size_t size,
                                              int threads) {
        gfa_detail::NumericScan scan = gfa_detail::scan_numeric_gfa_in_serial_order(data, size);
        if (!scan.ok) {
            std::vector<size_t>().swap(scan.link_offsets);
            std::vector<uint32_t>().swap(scan.id_map);
            std::vector<gfa_detail::SegmentRef>().swap(scan.name_refs);
            return parse_buffer_serial(data, size);
        }

        std::vector<BiLink> links(scan.link_offsets.size());
        const char* end = data + size;
        std::atomic<bool> ok{true};
        size_t workers = (threads > 1) ? static_cast<size_t>(threads) : 1;
        workers = std::min(workers, std::max<size_t>(1, links.size() / (1 << 20)));

        if (workers <= 1) {
            for (size_t i = 0; i < scan.link_offsets.size(); ++i) {
                if (!gfa_detail::parse_numeric_link_at(
                        data, end, scan.link_offsets[i], scan.id_map, links[i])) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve(workers);
            for (size_t w = 0; w < workers; ++w) {
                size_t begin = (scan.link_offsets.size() * w) / workers;
                size_t finish = (scan.link_offsets.size() * (w + 1)) / workers;
                pool.emplace_back([&, begin, finish]() {
                    for (size_t i = begin; i < finish; ++i) {
                        if (!gfa_detail::parse_numeric_link_at(
                                data, end, scan.link_offsets[i], scan.id_map, links[i])) {
                            ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        std::vector<size_t>().swap(scan.link_offsets);
        if (!ok.load(std::memory_order_relaxed)) {
            std::vector<BiLink>().swap(links);
            std::vector<uint32_t>().swap(scan.id_map);
            std::vector<gfa_detail::SegmentRef>().swap(scan.name_refs);
            return parse_buffer_serial(data, size);
        }

        BiGraph bg;
        bg.n_nodes = scan.n_nodes;
        bg.node_names.resize(scan.n_nodes);
        for (uint32_t i = 0; i < scan.n_nodes; ++i)
        {
            const auto &ref = scan.name_refs[i];
            bg.node_names[i] = std::string(ref.ptr, ref.len);
        }
        std::vector<uint32_t>().swap(scan.id_map);
        std::vector<gfa_detail::SegmentRef>().swap(scan.name_refs);
        bg.links = std::move(links);
        return bg;
    }

    static BiGraph parse_mmap(const std::string& path, int threads) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open " + path);
        struct stat st;
        if (fstat(fd, &st) < 0) { close(fd); throw std::runtime_error("fstat failed"); }
        size_t sz = (size_t)st.st_size;
        if (sz == 0) { close(fd); return {}; }
        void* m = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed"); }
        madvise(m, sz, MADV_SEQUENTIAL);

        const char* data = (const char*)m;
        BiGraph bg = parse_buffer_numeric_dense(data, sz, threads);

        munmap(m, sz);
        close(fd);
        return bg;
    }

    static constexpr size_t CHUNK = 4 << 20;

    static BiGraph parse_gz(const std::string& path, int threads) {
        std::string cmd = gfa_detail::decompress_cmd(path, threads);
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) throw std::runtime_error("Cannot decompress " + path);

        gfa_detail::enlarge_pipe(pipe, 1 << 20);

        gfa_detail::ParseState state;

        std::vector<char> buf(CHUNK + (1 << 20));
        size_t leftover = 0;

        while (true) {
            size_t space = buf.size() - leftover;
            if (space < CHUNK) {
                buf.resize(leftover + CHUNK);
                space = CHUNK;
            }

            size_t nread = fread(buf.data() + leftover, 1, CHUNK, pipe);
            size_t total = leftover + nread;

            if (total == 0) break;

            bool eof = (nread < CHUNK);

            if (eof) {
                state.feed(buf.data(), total);
                leftover = 0;
            } else {
                size_t last_nl = total;
                while (last_nl > 0 && buf[last_nl - 1] != '\n') --last_nl;

                if (last_nl > 0) {
                    state.feed(buf.data(), last_nl);
                    leftover = total - last_nl;
                    if (leftover > 0)
                        memmove(buf.data(), buf.data() + last_nl, leftover);
                } else {
                    leftover = total;
                }
            }
        }

        pclose(pipe);
        return state.finish();
    }
};
