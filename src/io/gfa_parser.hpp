#pragma once

#include "io/partitioned_input.hpp"
#include "util/safe_files.hpp"

#include <array>
#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <limits>
#include <stdexcept>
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

struct BiHaplotypeStep {
    uint32_t node = 0;
    uint8_t is_reverse = 0;
};

struct BiHaplotypePath {
    char kind = 'P';
    std::uint64_t input_ordinal = 0;
    std::string name;
    std::string sample;
    std::string locus;
    std::string metadata;
    uint64_t haplotype = std::numeric_limits<uint64_t>::max();
    uint64_t phase_block = std::numeric_limits<uint64_t>::max();
    uint8_t sense = 0;
    uint64_t range_begin = std::numeric_limits<uint64_t>::max();
    uint64_t range_end = std::numeric_limits<uint64_t>::max();
    uint64_t step_begin = 0;
    uint64_t step_end = 0;
    bool eligible = true;
};

struct BiGraph {
    uint32_t                 n_nodes = 0;
    std::vector<std::string> node_names;
    std::vector<std::uint64_t> node_bp_lengths;
    std::vector<std::uint8_t> node_bp_length_known;
    std::vector<uint64_t>    numeric_node_names;
    std::vector<uint8_t>     numeric_node_name_valid;
    std::vector<std::pair<uint32_t, std::string>> string_node_names;
    std::vector<BiLink>      links;
    std::vector<BiHaplotypePath> haplotype_paths;
    std::vector<BiHaplotypeStep> haplotype_steps;
};

static_assert(sizeof(BiLink) == sizeof(uint32_t) * 3,
              "u32 GFA link layout must stay compact");

namespace gfa_detail {

class GfaU32Limit final : public std::runtime_error {
public:
    explicit GfaU32Limit(const std::string& message)
        : std::runtime_error(message) {}
};

inline void throw_gfa_u32_limit(const char* what) {
    throw GfaU32Limit(
        std::string("GFA exceeds the legacy 32-bit backend limit while ") + what);
}

inline void require_gfa_legacy_capacity(std::uint64_t nodes,
                                        std::uint64_t edges,
                                        const char* what) {
    if (gfa_wide::needs_wide_ids(nodes, edges)) {
        throw_gfa_u32_limit(what);
    }
}

struct StringView {
    const char* ptr;
    uint32_t    len;
};

inline bool is_ascii_horizontal_space(char value) noexcept {
    return value == ' ' || value == '\t';
}

inline bool is_ascii_control(char value) noexcept {
    const unsigned char byte = static_cast<unsigned char>(value);
    return byte < 0x20u || byte == 0x7fu;
}

inline bool valid_gfa_segment_name(StringView value) noexcept {
    if (value.len == 0) return false;
    for (uint32_t i = 0; i < value.len; ++i) {
        if (is_ascii_horizontal_space(value.ptr[i]) ||
            is_ascii_control(value.ptr[i])) {
            return false;
        }
    }
    return true;
}

inline bool looks_like_relaxed_endpoint_field(StringView value) noexcept {
    if (value.len < 3 ||
        (value.ptr[value.len - 1u] != '+' && value.ptr[value.len - 1u] != '-')) {
        return false;
    }
    uint32_t name_length = value.len - 1u;
    while (name_length != 0 &&
           is_ascii_horizontal_space(value.ptr[name_length - 1u])) {
        --name_length;
    }
    return name_length != value.len - 1u &&
           valid_gfa_segment_name({value.ptr, name_length});
}

struct RelaxedLinkFields {
    StringView source{nullptr, 0};
    char source_orientation = 0;
    StringView target{nullptr, 0};
    char target_orientation = 0;
    StringView overlap{nullptr, 0};
};

// Some GFA files use spaces in L lines. The tab parser falls back to this one
inline bool parse_space_separated_link(const char* line,
                                       const char* end,
                                       RelaxedLinkFields& fields) noexcept {
    if (line == nullptr || end == nullptr || line >= end || *line != 'L' ||
        end - line < 2 || line[1] != '\t') {
        return false;
    }

    const char* record_end = line;
    while (record_end < end && *record_end != '\n' && *record_end != '\r') {
        ++record_end;
    }
    const char* current = line + 2;
    uint32_t tab_count = 1;
    StringView tokens[5];
    for (uint32_t token_index = 0; token_index < 5; ++token_index) {
        uint32_t separators = 0;
        while (current < record_end &&
               is_ascii_horizontal_space(*current)) {
            separators += *current == '\t';
            ++current;
        }
        if ((token_index == 0 && separators != 0) || separators > 1) {
            return false;
        }
        tab_count += separators;
        const char* begin = current;
        while (current < record_end &&
               !is_ascii_horizontal_space(*current)) {
            if (is_ascii_control(*current)) return false;
            ++current;
        }
        const std::ptrdiff_t length = current - begin;
        if (length <= 0 ||
            static_cast<std::uintmax_t>(length) >
                std::numeric_limits<std::uint32_t>::max()) {
            return false;
        }
        tokens[token_index] = {begin, static_cast<std::uint32_t>(length)};
    }
    if (tab_count < 4 ||
        (current < record_end && *current != '\t')) {
        return false;
    }

    if (!valid_gfa_segment_name(tokens[0]) ||
        !valid_gfa_segment_name(tokens[2]) ||
        tokens[1].len != 1 ||
        (tokens[1].ptr[0] != '+' && tokens[1].ptr[0] != '-') ||
        tokens[3].len != 1 ||
        (tokens[3].ptr[0] != '+' && tokens[3].ptr[0] != '-') ||
        tokens[4].len == 0) {
        return false;
    }

    fields.source = tokens[0];
    fields.source_orientation = tokens[1].ptr[0];
    fields.target = tokens[2];
    fields.target_orientation = tokens[3].ptr[0];
    fields.overlap = tokens[4];
    return true;
}

// Bit 31 marks an ID as declared, so no extra vector is needed
constexpr uint32_t gfa_declared_id_bit = uint32_t{1} << 31u;
constexpr uint32_t gfa_id_value_mask = gfa_declared_id_bit - 1u;
static_assert(gfa_id_value_mask ==
                  (std::numeric_limits<uint32_t>::max() >> 1u),
              "the declared-id tag must match the legacy id boundary");

inline uint32_t gfa_id_value(uint32_t tagged_id) noexcept {
    return tagged_id & gfa_id_value_mask;
}

struct NameMap {
    struct Lookup {
        uint32_t id = 0;
        bool inserted = false;
        bool already_declared = false;
    };

    static constexpr size_t no_index = std::numeric_limits<size_t>::max();
    static constexpr uint16_t small_child_limit = 8;

    struct Node {
        size_t name_off = 0;
        size_t first_child = no_index;
        size_t next_sibling = no_index;
        size_t dense_children = no_index;
        uint32_t name_len = 0;
        uint32_t id = 0;
        uint16_t child_count = 0;
        bool terminal = false;
        bool declared = false;
    };

    struct StoredName {
        size_t off = 0;
        uint32_t len = 0;
    };

    using DenseChildren = std::array<size_t, 256>;

    std::vector<Node> nodes;
    std::vector<DenseChildren> dense_tables;
    std::vector<StoredName> names_by_id;
    uint32_t count = 0;
    std::vector<char> store;

    void init(size_t cap) {
        nodes.reserve(cap);
        nodes.push_back(Node{});
        names_by_id.reserve(cap);
        store.reserve(cap * 8);
    }

    Lookup get_or_insert(StringView sv, uint32_t next_id,
                         bool mark_declared = false) {
        size_t parent = 0;
        uint32_t offset = 0;
        while (offset < sv.len) {
            const unsigned char first =
                static_cast<unsigned char>(sv.ptr[offset]);
            const size_t child = find_child(parent, first);
            if (child == no_index) {
                const size_t stored = remember_name(sv, next_id);
                const size_t leaf = nodes.size();
                Node node;
                node.name_off = stored + offset;
                node.name_len = sv.len - offset;
                node.id = next_id;
                node.terminal = true;
                node.declared = mark_declared;
                nodes.push_back(node);
                add_child(parent, leaf);
                return {next_id, true, false};
            }

            const size_t edge_off = nodes[child].name_off;
            const uint32_t edge_len = nodes[child].name_len;
            uint32_t common = 0;
            while (common < edge_len && offset + common < sv.len &&
                   store[edge_off + common] == sv.ptr[offset + common]) {
                ++common;
            }
            if (common != edge_len) {
                return split_and_insert(
                    child, common, sv, offset, next_id, mark_declared);
            }

            offset += edge_len;
            if (offset == sv.len) {
                if (nodes[child].terminal) {
                    const bool already_declared = nodes[child].declared;
                    if (mark_declared && !already_declared) {
                        nodes[child].declared = true;
                    }
                    return {nodes[child].id, false, already_declared};
                }
                (void)remember_name(sv, next_id);
                nodes[child].id = next_id;
                nodes[child].terminal = true;
                nodes[child].declared = mark_declared;
                return {next_id, true, false};
            }
            parent = child;
        }

        if (nodes[0].terminal) {
            const bool already_declared = nodes[0].declared;
            if (mark_declared && !already_declared) nodes[0].declared = true;
            return {nodes[0].id, false, already_declared};
        }
        (void)remember_name(sv, next_id);
        nodes[0].id = next_id;
        nodes[0].terminal = true;
        nodes[0].declared = mark_declared;
        return {next_id, true, false};
    }

    uint32_t find(StringView sv) const {
        if (nodes.empty()) return UINT32_MAX;
        size_t parent = 0;
        uint32_t offset = 0;
        while (offset < sv.len) {
            const size_t child = find_child(
                parent, static_cast<unsigned char>(sv.ptr[offset]));
            if (child == no_index) return UINT32_MAX;
            const Node& node = nodes[child];
            if (node.name_len > sv.len - offset ||
                std::memcmp(store.data() + node.name_off,
                            sv.ptr + offset, node.name_len) != 0) {
                return UINT32_MAX;
            }
            offset += node.name_len;
            parent = child;
        }
        return nodes[parent].terminal ? nodes[parent].id : UINT32_MAX;
    }

    bool is_declared(StringView sv) const {
        if (nodes.empty()) return false;
        size_t parent = 0;
        uint32_t offset = 0;
        while (offset < sv.len) {
            const size_t child = find_child(
                parent, static_cast<unsigned char>(sv.ptr[offset]));
            if (child == no_index) return false;
            const Node& node = nodes[child];
            if (node.name_len > sv.len - offset ||
                std::memcmp(store.data() + node.name_off,
                            sv.ptr + offset, node.name_len) != 0) {
                return false;
            }
            offset += node.name_len;
            parent = child;
        }
        return nodes[parent].terminal && nodes[parent].declared;
    }

    std::vector<std::string> to_names() const {
        std::vector<std::string> result;
        result.reserve(names_by_id.size());
        for (const StoredName& name : names_by_id) {
            result.emplace_back(store.data() + name.off, name.len);
        }
        return result;
    }

private:
    size_t find_child(size_t parent, unsigned char first) const {
        const Node& node = nodes[parent];
        if (node.dense_children != no_index) {
            return dense_tables[node.dense_children][first];
        }
        size_t child = node.first_child;
        while (child != no_index) {
            if (static_cast<unsigned char>(store[nodes[child].name_off]) == first) {
                return child;
            }
            child = nodes[child].next_sibling;
        }
        return no_index;
    }

    void add_child(size_t parent, size_t child) {
        const unsigned char first =
            static_cast<unsigned char>(store[nodes[child].name_off]);
        if (nodes[parent].dense_children != no_index) {
            DenseChildren& table = dense_tables[nodes[parent].dense_children];
            table[first] = child;
            ++nodes[parent].child_count;
            nodes[child].next_sibling = no_index;
            return;
        }

        nodes[child].next_sibling = nodes[parent].first_child;
        nodes[parent].first_child = child;
        ++nodes[parent].child_count;
        if (nodes[parent].child_count <= small_child_limit) return;

        DenseChildren table;
        table.fill(no_index);
        size_t current = nodes[parent].first_child;
        while (current != no_index) {
            table[static_cast<unsigned char>(
                store[nodes[current].name_off])] = current;
            current = nodes[current].next_sibling;
        }
        const size_t table_index = dense_tables.size();
        dense_tables.push_back(std::move(table));
        nodes[parent].dense_children = table_index;
        nodes[parent].first_child = no_index;
    }

    size_t remember_name(StringView sv, uint32_t next_id) {
        if (gfa_wide::needs_wide_ids(
                static_cast<std::uint64_t>(next_id) + 1u, 0)) {
            throw_gfa_u32_limit("assigning segment ids");
        }
        const size_t offset = store.size();
        if (sv.len != 0) {
            store.insert(store.end(), sv.ptr, sv.ptr + sv.len);
        }
        names_by_id.push_back({offset, sv.len});
        ++count;
        return offset;
    }

    Lookup split_and_insert(size_t child,
                            uint32_t common,
                            StringView sv,
                            uint32_t input_offset,
                            uint32_t next_id,
                            bool mark_declared) {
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
        if (consumed == sv.len) {
            nodes[child].id = next_id;
            nodes[child].terminal = true;
            nodes[child].declared = mark_declared;
        } else {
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

inline void require_more_gfa_links_fit_legacy(std::uint64_t nodes,
                                              size_t current_size) {
    if (current_size == std::numeric_limits<size_t>::max()) {
        throw_gfa_u32_limit("storing links");
    }
    require_gfa_legacy_capacity(
        nodes, static_cast<std::uint64_t>(current_size) + 1u, "storing links");
}

struct SegmentRef {
    const char* ptr = nullptr;
    uint32_t len = 0;
};

struct NumericScan {
    bool ok = true;
    uint32_t n_nodes = 0;
    size_t undeclared = 0;
    std::vector<uint32_t> id_map;
    std::vector<SegmentRef> name_refs;
    std::vector<std::uint64_t> numeric_names;
    std::vector<std::uint64_t> node_bp_lengths;
    std::vector<std::uint8_t> node_bp_length_known;
    std::vector<BiLink> links;
    std::vector<size_t> link_offsets;
};

inline const char* next_tab(const char* p, const char* end) {
    while (p < end && *p != '\t' && *p != '\n' && *p != '\r') ++p;
    return p;
}
// Release scanned file pages to limit memory use.
struct MappedScanWindow;
inline thread_local MappedScanWindow* active_mapped_scan = nullptr;

struct MappedScanWindow {
    static constexpr size_t batch_bytes = 16u << 20;
    MappedScanWindow* previous;
    uintptr_t released;
    uintptr_t limit;
    size_t page_bytes;
    bool enabled;

    MappedScanWindow(const char* data, size_t size, bool mapped)
        : previous(active_mapped_scan), released(reinterpret_cast<uintptr_t>(data)),
          limit(released + size), page_bytes(system_page_bytes()), enabled(mapped) {
        // Release only whole pages inside this thread range.
        released += (page_bytes - released % page_bytes) % page_bytes;
        if (enabled) active_mapped_scan = this;
    }

    ~MappedScanWindow() {
        if (enabled) active_mapped_scan = previous;
    }

    MappedScanWindow(const MappedScanWindow&) = delete;
    MappedScanWindow& operator=(const MappedScanWindow&) = delete;

    static size_t system_page_bytes() {
        static const size_t value = [] {
            const long n = sysconf(_SC_PAGESIZE);
            return n > 0 ? static_cast<size_t>(n) : size_t(4096);
        }();
        return value;
    }

    void advance(const char* consumed) noexcept {
        if (!enabled) return;
        uintptr_t end = std::min(reinterpret_cast<uintptr_t>(consumed), limit);
        if (end <= released || end - released < batch_bytes) return;
        end -= end % page_bytes;
        const int saved_errno = errno;
        (void)madvise(reinterpret_cast<void*>(released), end - released, MADV_DONTNEED);
        errno = saved_errno;
        released = end;
    }
};

inline const char* skip_line(const char* p, const char* end) {
    if (p >= end) return p;

    if (!active_mapped_scan) {
        const void* newline = std::memchr(p, '\n', static_cast<size_t>(end - p));
        return newline ? static_cast<const char*>(newline) + 1 : end;
    }
    // Release pages even on long path lines.
    while (p < end) {
        const size_t n = std::min(static_cast<size_t>(end - p), MappedScanWindow::batch_bytes);
        const void* newline = std::memchr(p, '\n', n);
        p = newline ? static_cast<const char*>(newline) + 1 : p + n;
        active_mapped_scan->advance(p);
        if (newline) break;
    }
    return p;
}

inline bool parse_u32_token(const char*& p, const char* end, uint32_t& out) {
    if (p >= end || *p < '0' || *p > '9') return false;
    uint32_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        uint32_t digit = static_cast<uint32_t>(*p - '0');
        if (v > (std::numeric_limits<uint32_t>::max() - digit) / 10u) return false;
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
    if (numeric_id == UINT32_MAX) return false;
    // Names like "001" must keep their spelling, so use the string parser
    if (name_len > 1 && name[0] == '0') return false;
    // Use numeric IDs only when they have few gaps, to avoid huge allocations
    constexpr std::uint64_t initial_map_size = std::uint64_t{1} << 20;
    const std::uint64_t density_limit =
        initial_map_size + 4 * (static_cast<std::uint64_t>(scan.n_nodes) + 1);
    if (static_cast<std::uint64_t>(numeric_id) > density_limit) return false;
    if (numeric_id >= scan.id_map.size()) {
        size_t next_size = std::max<size_t>(numeric_id + 1, scan.id_map.size() * 2);
        scan.id_map.resize(next_size, UINT32_MAX);
    }

    uint32_t& mapped = scan.id_map[numeric_id];
    if (mapped == UINT32_MAX) {
        if (gfa_wide::needs_wide_ids(
                static_cast<std::uint64_t>(scan.n_nodes) + 1u,
                scan.links.size())) {
            throw_gfa_u32_limit("assigning segment ids");
        }
        if (scan.n_nodes == UINT32_MAX) return false;
        mapped = scan.n_nodes++;
        scan.name_refs.push_back({name, name_len});
        scan.numeric_names.push_back(numeric_id);
        scan.node_bp_lengths.push_back(0);
        scan.node_bp_length_known.push_back(0);
        ++scan.undeclared;
        return true;
    }

    const SegmentRef& ref = scan.name_refs[gfa_id_value(mapped)];
    return ref.len == name_len && std::memcmp(ref.ptr, name, name_len) == 0;
}

inline NumericScan scan_numeric_gfa_in_serial_order(const char* data, size_t size) {
    NumericScan scan;
    scan.id_map.assign(1 << 20, UINT32_MAX);
    const char* p = data;
    const char* end = data + size;

    while (p < end) {
        const char* line = p;
        if ((*p == 'S' || *p == 'L') && (p + 1 >= end || p[1] != '\t')) {
            scan.ok = false;
            return scan;
        } else if (*p == 'S' && p + 1 < end && p[1] == '\t') {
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
            std::uint32_t& mapped = scan.id_map[id];
            if (mapped == UINT32_MAX ||
                (mapped & gfa_declared_id_bit) != 0) {
                scan.ok = false;
                return scan;
            }
            mapped |= gfa_declared_id_bit;
            --scan.undeclared;
            const char* sequence = p;
            std::uint64_t sequence_length = 0;
            bool sequence_known = false;
            if (sequence < end && *sequence == '\t') {
                ++sequence;
                const char* sequence_end = next_tab(sequence, end);
                if (sequence_end != sequence && *sequence != '*') {
                    sequence_length =
                        static_cast<std::uint64_t>(sequence_end - sequence);
                    sequence_known = true;
                }
            }
            const std::uint32_t ordinal = gfa_id_value(mapped);
            if (ordinal >= scan.node_bp_lengths.size())
                scan.node_bp_lengths.resize(static_cast<std::size_t>(ordinal) + 1u, 0);
            if (ordinal >= scan.node_bp_length_known.size())
                scan.node_bp_length_known.resize(static_cast<std::size_t>(ordinal) + 1u, 0);
            scan.node_bp_lengths[ordinal] = sequence_length;
            scan.node_bp_length_known[ordinal] = sequence_known ? 1u : 0u;
            p = skip_line(p, end);
        } else if (*p == 'L' && p + 1 < end && p[1] == '\t') {
            const size_t link_offset = static_cast<size_t>(line - data);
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
            const char o1 = *p++;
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
            const char o2 = *p++;
            if (p >= end || *p != '\t') {
                scan.ok = false;
                return scan;
            }
            ++p;
            const char* overlap = p;
            p = next_tab(p, end);
            if (p == overlap) {
                scan.ok = false;
                return scan;
            }
            p = skip_line(p, end);
            require_more_gfa_links_fit_legacy(scan.n_nodes, scan.links.size());
            const uint32_t src_id = scan.id_map[src];
            const uint32_t dst_id = scan.id_map[dst];
            if (src_id == UINT32_MAX || dst_id == UINT32_MAX) {
                scan.ok = false;
                return scan;
            }
            scan.links.push_back({gfa_id_value(src_id), gfa_id_value(dst_id),
                                  o1, o2});
        } else if (*p == 'P' || *p == 'W') {
            // Paths need the serial parser, so stop this fast scan instead of skipping them
            scan.ok = false;
            return scan;
        } else {
            p = skip_line(p, end);
        }
    }

    if (scan.undeclared != 0) {
        scan.ok = false;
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
    char o2 = *p++;
    if (p >= end || *p != '\t') return false;
    ++p;
    const char* overlap = p;
    p = next_tab(p, end);
    if (p == overlap) return false;

    if (src >= id_map.size() || dst >= id_map.size()) return false;
    uint32_t src_id = id_map[src];
    uint32_t dst_id = id_map[dst];
    if (src_id == UINT32_MAX || dst_id == UINT32_MAX) return false;
    out = {gfa_id_value(src_id), gfa_id_value(dst_id), o1, o2};
    return true;
}

struct ParseState {
    NameMap  names;
    uint32_t next_id = 0;
    size_t undeclared = 0;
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
                const StringView name{s, static_cast<std::uint32_t>(p - s)};
                if (!valid_gfa_segment_name(name)) {
                    throw std::runtime_error("GFA segment record has an empty name");
                }
                const auto entry = names.get_or_insert(
                    name, next_id, true);
                if (entry.already_declared) {
                    throw std::runtime_error("duplicate GFA segment name");
                }
                if (entry.inserted) {
                    ++next_id;
                    node_bp_lengths.push_back(0);
                    node_bp_length_known.push_back(0);
                    require_gfa_legacy_capacity(
                        next_id, links.size(), "assigning segment ids");
                } else {
                    --undeclared;
                }
                const char* sequence = p;
                std::uint64_t sequence_length = 0;
                bool sequence_known = false;
                if (sequence < end && *sequence == '\t') {
                    ++sequence;
                    const char* sequence_end = next_tab(sequence, end);
                    if (sequence_end != sequence && *sequence != '*') {
                        sequence_length =
                            static_cast<std::uint64_t>(sequence_end - sequence);
                        sequence_known = true;
                    }
                }
                if (entry.id >= node_bp_lengths.size())
                    node_bp_lengths.resize(static_cast<std::size_t>(entry.id) + 1u, 0);
                if (entry.id >= node_bp_length_known.size())
                    node_bp_length_known.resize(static_cast<std::size_t>(entry.id) + 1u, 0);
                node_bp_lengths[entry.id] = sequence_length;
                node_bp_length_known[entry.id] = sequence_known ? 1u : 0u;
                p = skip_line(p, end);
            }
            else if (*p == 'L' && p+1 < end && p[1] == '\t') {
                const char* record = p;
                p += 2;
                const auto append_relaxed_link = [&]() {
                    RelaxedLinkFields fields;
                    if (!parse_space_separated_link(record, end, fields)) {
                        throw std::runtime_error("invalid GFA link record");
                    }

                    const auto source = intern_link_endpoint(fields.source);
                    const auto target = intern_link_endpoint(fields.target);
                    require_more_gfa_links_fit_legacy(next_id, links.size());
                    links.push_back({source.id, target.id,
                                     fields.source_orientation,
                                     fields.target_orientation});
                    p = skip_line(p, end);
                };

                const char* fs = p; p = next_tab(p, end);
                uint32_t fl = (uint32_t)(p - fs);
                if (fl == 0 || p >= end || *p != '\t') {
                    throw std::runtime_error("incomplete GFA link record");
                }
                p++;
                if (p >= end || (*p != '+' && *p != '-')) {
                    if (looks_like_relaxed_endpoint_field({fs, fl})) {
                        append_relaxed_link();
                        continue;
                    }
                    throw std::runtime_error("invalid GFA link orientation");
                }
                char o1 = *p; p++;
                if (p >= end || *p != '\t') {
                    throw std::runtime_error("incomplete GFA link record");
                }
                p++;
                const char* ts = p; p = next_tab(p, end);
                uint32_t tl = (uint32_t)(p - ts);
                if (tl == 0 || p >= end || *p != '\t') {
                    throw std::runtime_error("incomplete GFA link record");
                }
                if (!valid_gfa_segment_name({fs, fl}) ||
                    !valid_gfa_segment_name({ts, tl})) {
                    if (looks_like_relaxed_endpoint_field({fs, fl}) ||
                        looks_like_relaxed_endpoint_field({ts, tl})) {
                        append_relaxed_link();
                        continue;
                    }
                    throw std::runtime_error("invalid GFA segment name");
                }
                p++;
                if (p >= end || (*p != '+' && *p != '-')) {
                    if (looks_like_relaxed_endpoint_field({ts, tl})) {
                        append_relaxed_link();
                        continue;
                    }
                    throw std::runtime_error("invalid GFA link orientation");
                }
                char o2 = *p++;
                if (p >= end || *p != '\t') {
                    throw std::runtime_error("incomplete GFA link record");
                }
                ++p;
                const char* overlap = p;
                p = next_tab(p, end);
                if (p == overlap) {
                    throw std::runtime_error("incomplete GFA link record");
                }

                const auto source = intern_link_endpoint({fs, fl});
                const auto target = intern_link_endpoint({ts, tl});

                require_more_gfa_links_fit_legacy(next_id, links.size());
                links.push_back({source.id, target.id, o1, o2});
                p = skip_line(p, end);
            }
            else if (*p == 'P' && p+1 < end && p[1] == '\t') {
                p += 2;
                const StringView name = take_field(p, end, true);
                const StringView segments = take_field(p, end, true);
                const StringView overlaps = take_field(p, end, false);
                if (!valid_gfa_segment_name(name) || segments.len == 0 ||
                    (overlaps.len == 0 && p < end && *p == '\t')) {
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
            else if (*p == 'W' && p+1 < end && p[1] == '\t') {
                p += 2;
                const StringView sample = take_field(p, end, true);
                const StringView haplotype = take_field(p, end, true);
                const StringView seqid = take_field(p, end, true);
                const StringView start = take_field(p, end, true);
                const StringView end_position = take_field(p, end, true);
                const StringView walk = take_field(p, end, false);
                if (!valid_gfa_segment_name(sample) ||
                    !valid_gfa_segment_name(seqid) || walk.len == 0) {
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
            else if (*p == 'S' || *p == 'L' || *p == 'P' || *p == 'W') {
                throw std::runtime_error("invalid GFA record delimiter");
            }
            else {
                p = skip_line(p, end);
            }
        }
    }

    BiGraph finish() {
        if (undeclared != 0) {
            throw std::runtime_error("GFA link references an undefined segment");
        }
        require_gfa_legacy_capacity(next_id, links.size(), "finalizing graph");
        BiGraph bg;
        bg.n_nodes    = next_id;
        bg.node_names = names.to_names();
        bg.node_bp_lengths = std::move(node_bp_lengths);
        bg.node_bp_length_known = std::move(node_bp_length_known);
        bg.links      = std::move(links);
        bg.haplotype_paths = std::move(haplotype_paths);
        bg.haplotype_steps = std::move(haplotype_steps);
        return bg;
    }

private:
    static StringView take_field(const char*& p, const char* end, bool required)
    {
        const char* begin = p;
        p = next_tab(p, end);
        const StringView result{begin, static_cast<std::uint32_t>(p - begin)};
        if (required && (result.len == 0 || p >= end || *p != '\t'))
            throw std::runtime_error("incomplete GFA path record");
        if (p < end && *p == '\t') ++p;
        return result;
    }

    static bool ascii_equal_ci(const char* begin, const char* end,
                               const char* literal)
    {
        for (const char* p = begin; p != end; ++p, ++literal) {
            if (*literal == '\0') return false;
            if (std::tolower(static_cast<unsigned char>(*p)) !=
                std::tolower(static_cast<unsigned char>(*literal))) {
                return false;
            }
        }
        return *literal == '\0';
    }

    static bool haplotype_tags_eligible(const char* p, const char* end)
    {
        while (p < end && (*p == '\t' || *p == '\r' || *p == '\n')) {
            if (*p == '\r' || *p == '\n') return true;
            ++p;
        }
        while (p < end && *p != '\r' && *p != '\n') {
            const char* field = p;
            while (p < end && *p != '\t' && *p != '\r' && *p != '\n') ++p;
            const char* field_end = p;
            if (field_end - field >= 5 && field[0] == 'H' &&
                field[2] == ':' && field[4] == ':') {
                const char* value = field + 5;
                if (field[1] == 'Q') {
                    if (value != field_end &&
                        !ascii_equal_ci(value, field_end, "pass")) {
                        return false;
                    }
                } else if (field[1] == 'C') {
                    if (ascii_equal_ci(value, field_end, "incomplete") ||
                        ascii_equal_ci(value, field_end, "partial") ||
                        ascii_equal_ci(value, field_end, "failed") ||
                        ascii_equal_ci(value, field_end, "fail")) {
                        return false;
                    }
                }
            }
            if (p < end && *p == '\t') ++p;
        }
        return true;
    }

    static std::uint64_t parse_optional_u64(StringView value, const char* what)
    {
        if (value.len == 1 && value.ptr[0] == '*')
            return std::numeric_limits<std::uint64_t>::max();
        if (value.len == 0) throw std::runtime_error(std::string("empty ") + what);
        std::uint64_t result = 0;
        for (std::uint32_t i = 0; i < value.len; ++i) {
            if (value.ptr[i] < '0' || value.ptr[i] > '9' ||
                result > (std::numeric_limits<std::uint64_t>::max() -
                         static_cast<std::uint64_t>(value.ptr[i] - '0')) / 10u)
                throw std::runtime_error(std::string("invalid ") + what);
            result = result * 10u + static_cast<std::uint64_t>(value.ptr[i] - '0');
        }
        return result;
    }

    void append_step(StringView name, bool reverse)
    {
        if (!valid_gfa_segment_name(name) || !names.is_declared(name))
            throw std::runtime_error("GFA path references an undefined segment");
        const std::uint32_t id = names.find(name);
        if (id == UINT32_MAX)
            throw std::runtime_error("GFA path segment lookup failed");
        haplotype_steps.push_back({id, static_cast<std::uint8_t>(reverse)});
    }

    void append_oriented_list(StringView list)
    {
        const char* p = list.ptr;
        const char* end = list.ptr + list.len;
        while (p < end) {
            const char* token = p;
            while (p < end && *p != ',') ++p;
            const std::uint32_t length = static_cast<std::uint32_t>(p - token);
            if (length < 2u || (token[length - 1u] != '+' && token[length - 1u] != '-'))
                throw std::runtime_error("invalid GFA P oriented step");
            append_step({token, length - 1u}, token[length - 1u] == '-');
            if (p < end) ++p;
        }
    }

    void append_walk(StringView walk)
    {
        const char* p = walk.ptr;
        const char* end = walk.ptr + walk.len;
        if (*p == '>' || *p == '<') {
            while (p < end) {
                const bool reverse = *p++ == '<';
                const char* token = p;
                while (p < end && *p != '>' && *p != '<') ++p;
                if (token == p) throw std::runtime_error("invalid GFA W walk step");
                append_step({token, static_cast<std::uint32_t>(p - token)}, reverse);
            }
            return;
        }
        append_oriented_list(walk);
    }

    NameMap::Lookup intern_link_endpoint(StringView name) {
        const auto entry = names.get_or_insert(name, next_id);
        if (entry.inserted) {
            ++next_id;
            require_gfa_legacy_capacity(
                next_id, links.size(), "assigning segment ids");
            ++undeclared;
        }
        return entry;
    }
};


inline bool has_pigz() {
    // Static init is thread safe, so parallel gzip reads are fine
    static const bool available =
        std::system("pigz --version >/dev/null 2>&1") == 0;
    return available;
}

inline std::string shell_quote(const std::string& value) {
    std::string quoted;
    quoted.reserve(value.size() + 2);
    quoted.push_back('\'');
    for (char c : value) {
        if (c == '\'') quoted += "'\\''";
        else quoted.push_back(c);
    }
    quoted.push_back('\'');
    return quoted;
}

inline std::string decompress_cmd(const std::string& path, int threads) {
    int decomp_threads = std::max(1, threads - 1);  // reserve 1 for parser
    if (decomp_threads > 1 && has_pigz())
        return "pigz -dc -p " + std::to_string(decomp_threads) + " -- " +
               shell_quote(path);
    return "gzip -dc -- " + shell_quote(path);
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
        const auto ends_with_case_insensitive = [](const std::string& value,
                                                   const char* suffix) {
            const std::size_t length = std::strlen(suffix);
            if (value.size() < length) return false;
            for (std::size_t i = 0; i < length; ++i) {
                const auto left = static_cast<unsigned char>(
                    value[value.size() - length + i]);
                const auto right = static_cast<unsigned char>(suffix[i]);
                if (std::tolower(left) != std::tolower(right)) return false;
            }
            return true;
        };
        bool gz = ends_with_case_insensitive(path, ".gz") ||
                  ends_with_case_insensitive(path, ".bgz");
        return gz ? parse_gz(path, threads) : parse_mmap(path, threads);
    }

private:
    static BiGraph parse_buffer_serial(const char* data, size_t size) {
        gfa_detail::MappedScanWindow window(data, size, gfa_detail::active_mapped_scan != nullptr);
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
            std::vector<BiLink>().swap(scan.links);
            std::vector<uint32_t>().swap(scan.id_map);
            std::vector<gfa_detail::SegmentRef>().swap(scan.name_refs);
            std::vector<std::uint64_t>().swap(scan.numeric_names);
            return parse_buffer_serial(data, size);
        }

        std::vector<BiLink> links = std::move(scan.links);
        std::vector<size_t>().swap(scan.link_offsets);

        BiGraph bg;
        bg.n_nodes = scan.n_nodes;
        bg.node_bp_lengths = std::move(scan.node_bp_lengths);
        bg.node_bp_length_known = std::move(scan.node_bp_length_known);
        if (scan.numeric_names.size() == scan.n_nodes) {
            bg.numeric_node_names = std::move(scan.numeric_names);
            bg.numeric_node_name_valid.assign(scan.n_nodes, 1u);
        } else {
            bg.node_names.resize(scan.n_nodes);
            for (uint32_t i = 0; i < scan.n_nodes; ++i) {
                const auto& ref = scan.name_refs[i];
                bg.node_names[i] = std::string(ref.ptr, ref.len);
            }
        }
        std::vector<uint32_t>().swap(scan.id_map);
        std::vector<gfa_detail::SegmentRef>().swap(scan.name_refs);
        std::vector<std::uint64_t>().swap(scan.numeric_names);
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
        gfa_detail::MappedScanWindow window(data, sz, true);
        try {
        BiGraph bg = parse_buffer_numeric_dense(data, sz, threads);
        munmap(m, sz);
        close(fd);
        return bg;
        } catch (...) {
            munmap(m, sz);
            close(fd);
            throw;
        }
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

        try {
        while (true) {
            size_t space = buf.size() - leftover;
            if (space < CHUNK) {
                buf.resize(leftover + CHUNK);
                space = CHUNK;
            }

            size_t nread = fread(buf.data() + leftover, 1, CHUNK, pipe);
            size_t total = leftover + nread;

                if (total == 0) {
                    if (std::ferror(pipe)) {
                        throw std::runtime_error("Cannot read decompressed GFA input");
                    }
                    break;
                }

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
        } catch (...) {
        pclose(pipe);
            throw;
        }

        const int status = pclose(pipe);
        if (status != 0) {
            throw std::runtime_error("Cannot decompress " + path);
        }
        return state.finish();
    }
};
