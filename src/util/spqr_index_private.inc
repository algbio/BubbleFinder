// Private members of the SPQR index class. File formats, compression, records and the code that reads and
// writes the stored columns.

// Code for the SPQR index class that gives access to nodes, names and lookup tables.
bool runtime_indices_ready = false;
bool block_node_hash_lookup_ready = false;
bool graph_node_name_lookup_ready = false;
bool graph_node_numeric_lookup_ready = false;
bool graph_node_numeric_lookup_dense = false;
bool graph_node_numeric_lookup_dense_domain = false;
std::uint64_t graph_node_numeric_lookup_base = 0;

struct SectionLoadPlan
{
    bool graph_node_degrees = true;
    bool tree_node_original_nodes = true;
    bool tree_nodes = true;
    bool tree_node_types = true;
    bool virtual_edges = true;
    bool real_edges = true;
    bool block_to_tree_nodes = true;
    bool tree_node_real_edges = true;
    bool block_input_edges = true;
    bool tree_node_virtual_edges = true;
    bool real_edge_types = true;
    bool block_hashes = true;
    bool macro_tree_cache = true;
    bool graph_edge_tables = true;
    bool graph_components = false;
    bool haplotypes = false;
    bool snarl_ready = false;
    bool eager_graph_node_name_lookup = false;
    bool eager_block_hash_lookup = false;
};

static constexpr std::uint16_t compact_tree_node_count_sentinel =
    std::numeric_limits<std::uint16_t>::max();

bool compact_tree_node_ranges_active() const
{
    return !compact_tree_node_node_begins.empty() || !compact_tree_node_real_edge_begins.empty() ||
           !compact_tree_node_virtual_edge_begins.empty();
}

static std::uint32_t checked_range_end(std::uint32_t begin, std::uint32_t count, const char *what)
{
    if (begin > std::numeric_limits<std::uint32_t>::max() - count)
    {
        throw std::out_of_range(std::string("SPQR index ") + what + " overflows");
    }
    return begin + count;
}

static std::uint32_t compact_tree_node_count_at(const std::vector<std::uint16_t> &counts16,
                                                const std::vector<std::uint32_t> &overflow_nodes,
                                                const std::vector<std::uint32_t> &overflow_values,
                                                std::uint32_t i, const char *what)
{
    if (i >= counts16.size())
    {
        throw std::out_of_range(std::string("SPQR index compact ") + what + " table is truncated");
    }
    const std::uint16_t small = counts16[i];
    if (small != compact_tree_node_count_sentinel)
    {
        return static_cast<std::uint32_t>(small);
    }
    const auto it = std::lower_bound(overflow_nodes.begin(), overflow_nodes.end(), i);
    if (it == overflow_nodes.end() || *it != i)
    {
        throw std::out_of_range(std::string("SPQR index compact ") + what + " overflow is missing");
    }
    const std::size_t pos = static_cast<std::size_t>(it - overflow_nodes.begin());
    if (pos >= overflow_values.size())
    {
        throw std::out_of_range(std::string("SPQR index compact ") + what +
                                " overflow value is missing");
    }
    return overflow_values[pos];
}

void clear_compact_tree_node_ranges()
{
    drop_storage(compact_tree_node_node_begins);
    drop_storage(compact_tree_node_real_edge_begins);
    drop_storage(compact_tree_node_virtual_edge_begins);
    drop_storage(compact_tree_node_node_counts16);
    drop_storage(compact_tree_node_real_edge_counts16);
    drop_storage(compact_tree_node_virtual_edge_counts16);
    drop_storage(compact_tree_node_node_count_overflow_nodes);
    drop_storage(compact_tree_node_node_count_overflow_values);
    drop_storage(compact_tree_node_real_edge_count_overflow_nodes);
    drop_storage(compact_tree_node_real_edge_count_overflow_values);
    drop_storage(compact_tree_node_virtual_edge_count_overflow_nodes);
    drop_storage(compact_tree_node_virtual_edge_count_overflow_values);
}

static std::uint16_t encode_compact_tree_node_count(std::vector<std::uint32_t> &overflow_nodes,
                                                    std::vector<std::uint32_t> &overflow_values,
                                                    std::uint32_t i, std::uint32_t count)
{
    if (count < compact_tree_node_count_sentinel)
    {
        return static_cast<std::uint16_t>(count);
    }
    overflow_nodes.push_back(i);
    overflow_values.push_back(count);
    return compact_tree_node_count_sentinel;
}

static std::uint32_t checked_u32_range_length(std::uint32_t begin, std::uint32_t end,
                                              const char *what)
{
    if (end < begin)
    {
        throw std::out_of_range(std::string("SPQR index invalid ") + what);
    }
    return end - begin;
}

template <typename ValueFn>
void write_tree_node_u32_column(std::ostream &out, std::uint32_t count, ValueFn value) const
{
    detail::write_scalar<std::uint64_t>(out, count);
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t values_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(std::uint32_t));
    std::vector<std::uint32_t> buffer;
    buffer.reserve(values_per_chunk);
    for (std::uint32_t base = 0; base < count;)
    {
        const std::size_t n = std::min<std::size_t>(values_per_chunk, count - base);
        buffer.clear();
        for (std::size_t j = 0; j < n; ++j)
        {
            buffer.push_back(value(base + static_cast<std::uint32_t>(j)));
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(std::uint32_t));
        base += static_cast<std::uint32_t>(n);
    }
}

template <typename CountFn>
void write_tree_node_count_column(std::ostream &out, std::uint32_t count, CountFn value) const
{
    std::uint64_t overflow_count = 0;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        if (value(i) >= compact_tree_node_count_sentinel)
        {
            ++overflow_count;
        }
    }
    const std::uint64_t compact_bytes = static_cast<std::uint64_t>(count) * sizeof(std::uint16_t) +
                                        overflow_count * 2u * sizeof(std::uint32_t);
    const std::uint64_t raw_bytes = static_cast<std::uint64_t>(count) * sizeof(std::uint32_t);
    if (raw_bytes <= compact_bytes)
    {
        detail::write_scalar<std::uint8_t>(out, 2u);
        detail::write_scalar<std::uint64_t>(out, count);
        constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
        const std::size_t values_per_chunk =
            std::max<std::size_t>(1, target_bytes / sizeof(std::uint32_t));
        std::vector<std::uint32_t> buffer;
        buffer.reserve(values_per_chunk);
        for (std::uint32_t base = 0; base < count;)
        {
            const std::size_t n = std::min<std::size_t>(values_per_chunk, count - base);
            buffer.clear();
            for (std::size_t j = 0; j < n; ++j)
            {
                buffer.push_back(value(base + static_cast<std::uint32_t>(j)));
            }
            write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(std::uint32_t));
            base += static_cast<std::uint32_t>(n);
        }
        return;
    }

    detail::write_scalar<std::uint8_t>(out, 1u);
    detail::write_scalar<std::uint64_t>(out, count);
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t values_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(std::uint16_t));
    std::vector<std::uint16_t> buffer;
    buffer.reserve(values_per_chunk);
    std::vector<std::uint32_t> overflow_nodes;
    std::vector<std::uint32_t> overflow_values;
    overflow_nodes.reserve(static_cast<std::size_t>(overflow_count));
    overflow_values.reserve(static_cast<std::size_t>(overflow_count));
    for (std::uint32_t base = 0; base < count;)
    {
        const std::size_t n = std::min<std::size_t>(values_per_chunk, count - base);
        buffer.clear();
        for (std::size_t j = 0; j < n; ++j)
        {
            const std::uint32_t node = base + static_cast<std::uint32_t>(j);
            const std::uint32_t v = value(node);
            if (v < compact_tree_node_count_sentinel)
            {
                buffer.push_back(static_cast<std::uint16_t>(v));
            }
            else
            {
                buffer.push_back(compact_tree_node_count_sentinel);
                overflow_nodes.push_back(node);
                overflow_values.push_back(v);
            }
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(std::uint16_t));
        base += static_cast<std::uint32_t>(n);
    }
    write_u32_vector(out, overflow_nodes);
    write_u32_vector(out, overflow_values);
}

void write_tree_node_node_begins_column(std::ostream &out) const
{
    write_tree_node_u32_column(out, tree_node_count(),
                               [&](std::uint32_t i) { return tree_node_at(i).node_begin; });
}

void write_tree_node_real_edge_begins_column(std::ostream &out) const
{
    write_tree_node_u32_column(out, tree_node_count(),
                               [&](std::uint32_t i) { return tree_node_at(i).real_edge_begin; });
}

void write_tree_node_virtual_edge_begins_column(std::ostream &out) const
{
    write_tree_node_u32_column(out, tree_node_count(),
                               [&](std::uint32_t i) { return tree_node_at(i).virtual_edge_begin; });
}

void write_tree_node_node_counts_column(std::ostream &out) const
{
    write_tree_node_count_column(out, tree_node_count(),
                                 [&](std::uint32_t i)
                                 {
                                     const auto tn = tree_node_at(i);
                                     return checked_u32_range_length(
                                         tn.node_begin, tn.node_end,
                                         "tree-node skeleton-node range");
                                 });
}

void write_tree_node_real_edge_counts_column(std::ostream &out) const
{
    write_tree_node_count_column(out, tree_node_count(),
                                 [&](std::uint32_t i)
                                 {
                                     const auto tn = tree_node_at(i);
                                     return checked_u32_range_length(tn.real_edge_begin,
                                                                     tn.real_edge_end,
                                                                     "tree-node real-edge range");
                                 });
}

void write_tree_node_virtual_edge_counts_column(std::ostream &out) const
{
    write_tree_node_count_column(out, tree_node_count(),
                                 [&](std::uint32_t i)
                                 {
                                     const auto tn = tree_node_at(i);
                                     return checked_u32_range_length(
                                         tn.virtual_edge_begin, tn.virtual_edge_end,
                                         "tree-node virtual-edge range");
                                 });
}

static void validate_compact_tree_node_count_column(
    std::uint32_t expected_count, const std::vector<std::uint16_t> &counts16,
    const std::vector<std::uint32_t> &overflow_nodes,
    const std::vector<std::uint32_t> &overflow_values, const char *what, const std::string &path)
{
    if (counts16.size() != expected_count || overflow_nodes.size() != overflow_values.size())
    {
        throw std::runtime_error(
            std::string("binary SPQR compact tree-node column has wrong size for ") + what +
            " in " + path);
    }
    std::uint32_t previous = invalid_id;
    for (std::uint32_t i = 0; i < overflow_nodes.size(); ++i)
    {
        const std::uint32_t node = overflow_nodes[i];
        if (node >= expected_count || (i != 0 && node <= previous) ||
            counts16[node] != compact_tree_node_count_sentinel ||
            overflow_values[i] < compact_tree_node_count_sentinel)
        {
            throw std::runtime_error(
                std::string(
                    "binary SPQR compact tree-node column has invalid overflow table for ") +
                what + " in " + path);
        }
        previous = node;
    }
}

static void read_tree_node_count_column(std::istream &in, std::uint32_t expected_count,
                                        std::vector<std::uint16_t> &counts16,
                                        std::vector<std::uint32_t> &overflow_nodes,
                                        std::vector<std::uint32_t> &overflow_values,
                                        const char *what, const std::string &path)
{
    const std::uint8_t encoding =
        detail::read_scalar<std::uint8_t>(in, "compact tree-node count-column encoding");
    if (encoding == 1u)
    {
        read_u16_vector(in, counts16, what);
        read_u32_vector(in, overflow_nodes, what);
        read_u32_vector(in, overflow_values, what);
        validate_compact_tree_node_count_column(expected_count, counts16, overflow_nodes,
                                                overflow_values, what, path);
        return;
    }
    if (encoding == 2u)
    {
        const std::uint32_t count = read_count(in, what);
        if (count != expected_count)
        {
            throw std::runtime_error(
                std::string("binary SPQR compact tree-node count-column has wrong count for ") +
                what + " in " + path);
        }
        counts16.resize(count);
        constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
        const std::size_t values_per_chunk =
            std::max<std::size_t>(1, target_bytes / sizeof(std::uint32_t));
        std::vector<std::uint32_t> buffer(values_per_chunk);
        for (std::uint32_t base = 0; base < count;)
        {
            const std::size_t n = std::min<std::size_t>(values_per_chunk, count - base);
            read_raw_bytes(in, buffer.data(), n * sizeof(std::uint32_t), what);
            for (std::size_t j = 0; j < n; ++j)
            {
                const std::uint32_t i = base + static_cast<std::uint32_t>(j);
                counts16[i] =
                    encode_compact_tree_node_count(overflow_nodes, overflow_values, i, buffer[j]);
            }
            base += static_cast<std::uint32_t>(n);
        }
        validate_compact_tree_node_count_column(expected_count, counts16, overflow_nodes,
                                                overflow_values, what, path);
        return;
    }
    throw std::runtime_error(
        std::string("unsupported compact tree-node count-column encoding for ") + what + " in " +
        path);
}

static void require_compact_tree_node_vector_size(std::size_t actual, std::uint32_t expected,
                                                  const char *what, const std::string &path)
{
    if (actual != expected)
    {
        throw std::runtime_error(
            std::string("binary SPQR compact tree-node column has wrong size for ") + what +
            " in " + path);
    }
}

bool eager_lookup_view_matches(EagerLookupViewFilter filter) const
{
    const std::string_view view =
        graph_view.empty() ? graph_profile_raw : std::string_view(graph_view);
    switch (filter)
    {
    case EagerLookupViewFilter::Any:
        return true;
    case EagerLookupViewFilter::OrientedBidirected:
        return graph_profile_is_oriented_bidirected(view);
    case EagerLookupViewFilter::OrientedDirected:
        return graph_profile_is_oriented_directed(view);
    case EagerLookupViewFilter::RawOrParallelSubdivided:
        return graph_profile_is_raw_or_parallel_subdivided(view);
    }
    return false;
}

SectionLoadPlan build_section_load_plan(const LoadOptions &options) const
{
    SectionLoadPlan plan;
    const bool load_graph_edge_tables =
        !options.skip_graph_edge_tables && !(options.skip_graph_edge_tables_for_oriented_views &&
                                             graph_profile_is_oriented_double(graph_view));
    plan.graph_node_degrees = !options.skip_graph_node_degrees;
    plan.real_edge_types = !options.skip_real_edge_types;
    plan.macro_tree_cache = !options.skip_macro_tree_cache;
    plan.graph_edge_tables = load_graph_edge_tables;
    plan.graph_components = options.load_graph_components;
    plan.haplotypes = options.load_haplotypes;
    plan.snarl_ready = options.load_snarl_ready;
    const bool eager_lookup_allowed = eager_lookup_view_matches(options.eager_lookup_view_filter);
    plan.eager_graph_node_name_lookup =
        options.eager_graph_node_name_lookup && eager_lookup_allowed;
    plan.eager_block_hash_lookup = options.eager_block_hash_lookup && eager_lookup_allowed;

    if (options.graph_only)
    {
        plan.tree_node_original_nodes = false;
        plan.tree_nodes = false;
        plan.tree_node_types = false;
        plan.virtual_edges = false;
        plan.real_edges = false;
        plan.block_to_tree_nodes = false;
        plan.tree_node_real_edges = false;
        plan.block_input_edges = false;
        plan.tree_node_virtual_edges = false;
        plan.real_edge_types = false;
        plan.block_hashes = false;
        plan.macro_tree_cache = false;
        plan.graph_edge_tables = load_graph_edge_tables;
        plan.eager_block_hash_lookup = false;
        return plan;
    }

    if (options.skip_spqr_tree_tables)
    {
        plan.tree_node_original_nodes = false;
        plan.tree_nodes = false;
        plan.tree_node_types = false;
        plan.virtual_edges = false;
        plan.real_edges = false;
        plan.block_to_tree_nodes = false;
        plan.tree_node_real_edges = false;
        plan.tree_node_virtual_edges = false;
        plan.real_edge_types = false;
        plan.eager_block_hash_lookup = false;
    }
    if (options.skip_block_input_edges)
    {
        plan.block_input_edges = false;
    }

    return plan;
}

void apply_eager_load_plan_indexes(const SectionLoadPlan &plan)
{
    if (plan.eager_graph_node_name_lookup)
    {
        prepare_graph_node_name_lookup();
    }
    if (plan.eager_block_hash_lookup)
    {
        prepare_block_hash_lookup();
    }
}

bool graph_node_numeric_name_valid_at(std::uint32_t i) const
{
    if (!graph_node_numeric_name_valid.empty())
    {
        if (i >= graph_node_numeric_name_valid.size())
        {
            throw std::runtime_error("SPQR index numeric graph node validity table is truncated");
        }
        return graph_node_numeric_name_valid[i] != 0;
    }
    if (graph_node_string_names.empty())
        return true;
    auto it = std::lower_bound(graph_node_string_names.begin(), graph_node_string_names.end(), i,
                               [](const std::pair<std::uint32_t, std::string> &item,
                                  std::uint32_t value) { return item.first < value; });
    return it == graph_node_string_names.end() || it->first != i;
}

bool detect_dense_numeric_graph_node_lookup(std::uint64_t &base) const
{
    if (!has_compact_numeric_graph_node_names())
        return false;
    if (graph_node_numeric_names_dense)
    {
        base = graph_node_numeric_name_base;
        return true;
    }
    const std::uint32_t n = graph_node_count();
    auto sparse_it = graph_node_string_names.begin();
    auto valid_at = [&](std::uint32_t i)
    {
        if (!graph_node_numeric_name_valid.empty())
        {
            if (i >= graph_node_numeric_name_valid.size())
            {
                throw std::runtime_error(
                    "SPQR index numeric graph node validity table is truncated");
            }
            return graph_node_numeric_name_valid[i] != 0;
        }
        while (sparse_it != graph_node_string_names.end() && sparse_it->first < i)
        {
            ++sparse_it;
        }
        return sparse_it == graph_node_string_names.end() || sparse_it->first != i;
    };

    std::uint32_t first_valid = 0;
    while (first_valid < n && !valid_at(first_valid))
        ++first_valid;
    if (first_valid == n)
        return false;

    const std::uint64_t first_name = graph_node_numeric_name_at(first_valid);
    if (first_name < first_valid)
        return false;
    base = first_name - first_valid;
    for (std::uint32_t i = first_valid + 1u; i < n; ++i)
    {
        if (!valid_at(i))
            continue;
        if (base > std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(i))
        {
            return false;
        }
        if (graph_node_numeric_name_at(i) != base + static_cast<std::uint64_t>(i))
        {
            return false;
        }
    }
    return true;
}

bool build_dense_numeric_graph_node_domain_lookup()
{
    if (!has_compact_numeric_graph_node_names())
        return false;
    const std::uint32_t n = graph_node_count();
    bool any = false;
    std::uint64_t min_value = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t max_value = 0;
    std::uint64_t valid_count = 0;

    for (std::uint32_t i = 0; i < n; ++i)
    {
        if (!graph_node_numeric_name_valid_at(i))
            continue;
        const std::uint64_t value = graph_node_numeric_name_at(i);
        min_value = std::min(min_value, value);
        max_value = std::max(max_value, value);
        ++valid_count;
        any = true;
    }
    if (!any || max_value < min_value)
        return false;

    const std::uint64_t range64 = max_value - min_value + 1u;
    if (range64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
    {
        return false;
    }
    const std::uint64_t max_reasonable_range = std::max<std::uint64_t>(1024u, valid_count * 2u);
    if (range64 > max_reasonable_range)
        return false;

    std::vector<std::uint32_t> dense(static_cast<std::size_t>(range64), invalid_id);
    for (std::uint32_t i = 0; i < n; ++i)
    {
        if (!graph_node_numeric_name_valid_at(i))
            continue;
        const std::uint64_t value = graph_node_numeric_name_at(i);
        const std::uint64_t offset64 = value - min_value;
        const std::size_t offset = static_cast<std::size_t>(offset64);
        if (dense[offset] != invalid_id)
        {
            drop_storage(graph_node_by_dense_numeric_name);
            graph_node_numeric_lookup_dense_domain = false;
            return false;
        }
        dense[offset] = i;
    }

    graph_node_by_dense_numeric_name = std::move(dense);
    graph_node_numeric_lookup_base = min_value;
    graph_node_numeric_lookup_dense_domain = true;
    return true;
}

bool find_prepared_graph_node_numeric_name_id(std::uint64_t value, std::uint32_t &out) const
{
    if (graph_node_numeric_lookup_dense)
    {
        if (value < graph_node_numeric_lookup_base)
            return false;
        const std::uint64_t offset64 = value - graph_node_numeric_lookup_base;
        if (offset64 > std::numeric_limits<std::uint32_t>::max())
        {
            return false;
        }
        const std::uint32_t offset = static_cast<std::uint32_t>(offset64);
        if (offset >= graph_node_count())
            return false;
        if (graph_node_numeric_names.empty() && graph_node_numeric_names32.empty() &&
            graph_node_numeric_name_valid.empty() && graph_node_string_names.empty())
        {
            out = offset;
            return true;
        }
        if (!graph_node_numeric_name_valid_at(offset))
            return false;
        if (graph_node_numeric_name_at(offset) != value)
            return false;
        out = offset;
        return true;
    }
    if (graph_node_numeric_lookup_dense_domain)
    {
        if (value < graph_node_numeric_lookup_base)
            return false;
        const std::uint64_t offset64 = value - graph_node_numeric_lookup_base;
        if (offset64 >= graph_node_by_dense_numeric_name.size())
            return false;
        const std::uint32_t candidate =
            graph_node_by_dense_numeric_name[static_cast<std::size_t>(offset64)];
        if (candidate == invalid_id)
            return false;
        out = candidate;
        return true;
    }
    auto it = graph_node_by_numeric_name.find(value);
    if (it == graph_node_by_numeric_name.end())
        return false;
    out = it->second;
    return true;
}

std::pair<std::uint32_t, std::uint32_t>
compute_block_tree_edge_counts(const BlockRecord &block) const
{
    std::uint64_t real_count = 0;
    std::uint64_t virtual_count = 0;
    if (block.spqr_begin > block.spqr_end)
    {
        throw std::out_of_range("SPQR index block SPQR range is invalid");
    }
    for (std::uint32_t p = block.spqr_begin; p < block.spqr_end; ++p)
    {
        const std::uint32_t tree_node_index = block_tree_node_at(p);
        const auto tn = tree_node_at(tree_node_index);
        if (tn.real_edge_end < tn.real_edge_begin || tn.virtual_edge_end < tn.virtual_edge_begin)
        {
            throw std::out_of_range("SPQR index tree-node edge range is invalid");
        }
        real_count += static_cast<std::uint64_t>(tn.real_edge_end - tn.real_edge_begin);
        virtual_count += static_cast<std::uint64_t>(tn.virtual_edge_end - tn.virtual_edge_begin);
    }
    return {
        graph_index::require_spqr_count(real_count, "SPQR index block tree real-edge count"),
        graph_index::require_spqr_count(virtual_count, "SPQR index block tree virtual-edge count")};
}

void populate_block_tree_edge_counts()
{
    for (auto &block : blocks)
    {
        const auto counts = compute_block_tree_edge_counts(block);
        block.tree_real_edge_count = counts.first;
        block.tree_virtual_edge_count = counts.second;
    }
    block_tree_edge_counts_ready = true;
}

// IDs and small records used in the .spqri file.
//
// The file is laid out in this order
//
//   [magic + version + format info]
//   [section header + table pointer]
//   [SPQR sections]
//   [graph edges and components]
//   [haplotype paths, optional]
//   [chunk directory, optional]
//   [section table]

static constexpr char binary_magic[8] = {'B', 'F', 'S', 'Q', 'R', 'I', '\1', '\0'};

enum Magic : std::uint32_t
{
    sectioned_runtime_magic = 0x31544353u,
    section_table_magic = 0x314c4254u,
    columnar_section_magic = 0x314c4f43u,
    zstd_chunked_section_magic = 0x314b435au,
    zstd_chunk_table_magic = 0x3154435au,
    zstd_chunk_directory_magic = 0x3144435au,
    graph_edge_tables_magic = 0x31544747u,
    graph_components_magic = 0x31504347u,
    haplotypes_magic = 0x31504148u
};

enum SectionId : std::uint32_t
{
    section_id_graph_edge_tables = 2u,
    section_id_zstd_chunk_directory = 3u,
    section_id_runtime_header = 100u,
    section_id_graph_node_names = 101u,
    section_id_graph_node_degrees = 102u,
    section_id_block_nodes = 103u,
    section_id_blocks = 104u,
    section_id_tree_node_original_nodes = 105u,
    section_id_tree_node_types = 107u,
    section_id_virtual_edges = 108u,
    section_id_real_edges = 109u,
    section_id_block_to_tree_nodes = 110u,
    section_id_tree_node_real_edges = 111u,
    section_id_tree_node_virtual_edges = 112u,
    section_id_real_edge_types = 113u,
    section_id_block_hashes = 114u,
    section_id_graph_node_numeric_lookup = 115u,
    section_id_tree_node_node_begins = 118u,
    section_id_tree_node_real_edge_begins = 119u,
    section_id_tree_node_virtual_edge_begins = 120u,
    section_id_tree_node_node_counts = 121u,
    section_id_tree_node_real_edge_counts = 122u,
    section_id_tree_node_virtual_edge_counts = 123u,
    section_id_macro_tree_cache = 125u,
    section_id_graph_components = 128u,
    section_id_block_input_edges = 129u,
    section_id_block_input_edge_orientations = 130u,
    section_id_block_input_edge_local_endpoints = 131u,
    section_id_haplotypes = 132u,
    section_id_snarl_ready = 133u
};

enum GraphComponentFlag : std::uint32_t
{
    graph_component_nodes_identity_flag = 1u << 0u,
    graph_component_edges_identity_flag = 1u << 1u
};

enum class SectionCodec : std::uint8_t
{
    Raw = 0,
    Zstd = 1,
    ZstdChunked = 2
};

struct SectionEntryDisk
{
    std::uint32_t id = 0;
    std::uint8_t codec = 0;
    std::uint64_t offset = 0;
    std::uint64_t encoded_size = 0;
    std::uint64_t decoded_size = 0;
};

struct ZstdChunkEntryDisk
{
    std::uint64_t offset = 0;
    std::uint64_t encoded_size = 0;
    std::uint64_t decoded_offset = 0;
    std::uint64_t decoded_size = 0;
};

struct ZstdChunkTableData
{
    std::uint64_t target_chunk_bytes = 0;
    std::vector<ZstdChunkEntryDisk> chunks;
};

struct SectionChunkDirectoryRecord
{
    std::uint32_t section_id = 0;
    std::uint64_t section_offset = 0;
    std::uint64_t section_encoded_size = 0;
    std::uint64_t section_decoded_size = 0;
    std::uint64_t target_chunk_bytes = 0;
    std::vector<ZstdChunkEntryDisk> chunks;
};

struct ColumnarRuntimeHeaderDisk
{
    std::uint64_t original_string_count = 0;
    std::uint64_t cut_count = 0;
    std::uint64_t component_count = 0;
    std::uint64_t graph_node_count = 0;
    std::uint64_t block_count = 0;
    std::uint64_t tree_node_count = 0;
    std::uint64_t virtual_edge_count = 0;
    std::uint64_t real_edge_count = 0;
    std::uint64_t graph_edge_count = 0;
    std::uint64_t bubble_edge_type_count = 0;
};

// Memory mapping, zstd compression and worker threads for the compressed sections of the .spqri file

class TaskPool
{
  public:
    explicit TaskPool(std::size_t workers)
    {
        workers = std::max<std::size_t>(1, workers);
        threads_.reserve(workers);
        try
        {
            for (std::size_t i = 0; i < workers; ++i)
            {
                threads_.emplace_back([this]() { worker_loop(); });
            }
        }
        catch (...)
        {
            stop();
            throw;
        }
    }

    ~TaskPool() { stop(); }

    TaskPool(const TaskPool &) = delete;
    TaskPool &operator=(const TaskPool &) = delete;

    template <typename Fn> auto submit(Fn &&fn) -> std::future<std::invoke_result_t<Fn>>
    {
        using Result = std::invoke_result_t<Fn>;
        auto task = std::make_shared<std::packaged_task<Result()>>(std::forward<Fn>(fn));
        std::future<Result> future = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_)
            {
                throw std::runtime_error("SPQRI task pool is shutting down");
            }
            tasks_.emplace([task]() { (*task)(); });
        }
        cv_.notify_one();
        return future;
    }

  private:
    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        for (std::thread &thread : threads_)
        {
            if (thread.joinable())
                thread.join();
        }
    }

    void worker_loop()
    {
        for (;;)
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this]() { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty())
                    return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            task();
        }
    }

    std::vector<std::thread> threads_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;
};

static std::size_t default_worker_count(std::size_t cap)
{
    const unsigned hw = std::thread::hardware_concurrency();
    return std::max<std::size_t>(1, std::min<std::size_t>(cap, hw == 0 ? 1 : hw));
}

static std::uint64_t selected_unsigned_env(const char *name, std::uint64_t fallback,
                                           std::uint64_t min_value, std::uint64_t max_value)
{
    const char *value = std::getenv(name);
    if (value == nullptr || *value == '\0')
        return fallback;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || parsed < min_value || parsed > max_value)
    {
        throw std::runtime_error(std::string(name) + " must be an integer in [" +
                                 std::to_string(min_value) + ", " + std::to_string(max_value) +
                                 "]");
    }
    return static_cast<std::uint64_t>(parsed);
}

static std::size_t selected_worker_count(const char *env_name, std::size_t fallback,
                                         std::size_t hard_max)
{
    return static_cast<std::size_t>(selected_unsigned_env(env_name, fallback, 1, hard_max));
}

static std::size_t spqri_section_worker_count()
{
    static const std::size_t workers =
        selected_worker_count("BF_SPQRI_SECTION_WORKERS", default_worker_count(16), 256);
    return workers;
}

static std::size_t spqri_chunk_worker_count()
{
    static const std::size_t workers =
        selected_worker_count("BF_SPQRI_IO_WORKERS", default_worker_count(32), 512);
    return workers;
}

static TaskPool &spqri_section_pool()
{
    static TaskPool pool(spqri_section_worker_count());
    return pool;
}

static TaskPool &spqri_chunk_pool()
{
    static TaskPool pool(spqri_chunk_worker_count());
    return pool;
}

template <typename Fn>
static void for_each_spqri_chunk(std::uint64_t count, std::uint64_t min_per_task, Fn &&fn)
{
    if (count == 0)
        return;
    min_per_task = std::max<std::uint64_t>(1, min_per_task);
    const std::uint64_t wanted = count / min_per_task + (count % min_per_task != 0 ? 1u : 0u);
    const std::size_t jobs = static_cast<std::size_t>(std::max<std::uint64_t>(
        1,
        std::min<std::uint64_t>(static_cast<std::uint64_t>(spqri_chunk_worker_count()), wanted)));
    if (jobs == 1)
    {
        fn(0, 0, count);
        return;
    }

    std::vector<std::future<void>> futures;
    futures.reserve(jobs);
    const std::uint64_t base = count / jobs;
    const std::uint64_t extra = count % jobs;
    std::uint64_t begin = 0;
    for (std::size_t job = 0; job < jobs; ++job)
    {
        const std::uint64_t end = begin + base + (job < extra ? 1u : 0u);
        futures.push_back(
            spqri_chunk_pool().submit([job, begin, end, &fn]() { fn(job, begin, end); }));
        begin = end;
    }

    std::exception_ptr first_error;
    for (auto &future : futures)
    {
        try
        {
            future.get();
        }
        catch (...)
        {
            if (!first_error)
                first_error = std::current_exception();
        }
    }
    if (first_error)
        std::rethrow_exception(first_error);
}

static std::size_t checked_size(std::uint64_t value, const char *what)
{
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
    {
        throw std::runtime_error(std::string(what) + " does not fit in size_t");
    }
    return static_cast<std::size_t>(value);
}

class MemoryInputBuf : public std::streambuf
{
  public:
    MemoryInputBuf(const char *data, std::size_t size)
    {
        char *begin = size == 0 ? empty_ : const_cast<char *>(data);
        setg(begin, begin, begin + size);
    }

  private:
    char empty_[1] = {};
};

class PreadFile
{
  public:
    explicit PreadFile(std::string path) : path_(std::move(path))
    {
#if defined(__unix__) || defined(__APPLE__)
        fd_ = ::open(path_.c_str(), O_RDONLY);
        if (fd_ < 0)
        {
            throw std::runtime_error("cannot open binary SPQR index: " + path_ + ": " +
                                     std::strerror(errno));
        }
#endif
    }

    ~PreadFile()
    {
#if defined(__unix__) || defined(__APPLE__)
        if (fd_ >= 0)
            ::close(fd_);
#endif
    }

    PreadFile(const PreadFile &) = delete;
    PreadFile &operator=(const PreadFile &) = delete;

    void read_exact(std::uint64_t offset, void *data, std::size_t bytes, const char *what) const
    {
        char *p = static_cast<char *>(data);
#if defined(__unix__) || defined(__APPLE__)
        while (bytes != 0)
        {
            const std::size_t chunk =
                std::min<std::size_t>(bytes, static_cast<std::size_t>(1ull << 30));
            const ssize_t got = ::pread(fd_, p, chunk, static_cast<off_t>(offset));
            if (got < 0)
            {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error(std::string("failed while reading ") + what + " from " +
                                         path_ + ": " + std::strerror(errno));
            }
            if (got == 0)
            {
                throw std::runtime_error(std::string("truncated binary SPQR index data: ") + what);
            }
            p += got;
            offset += static_cast<std::uint64_t>(got);
            bytes -= static_cast<std::size_t>(got);
        }
#else
        std::ifstream in(path_, std::ios::in | std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open binary SPQR index: " + path_);
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in)
        {
            throw std::runtime_error(std::string("cannot seek input while reading ") + what);
        }
        while (bytes != 0)
        {
            const std::size_t chunk =
                std::min<std::size_t>(bytes, static_cast<std::size_t>(1ull << 30));
            in.read(p, static_cast<std::streamsize>(chunk));
            if (!in)
            {
                throw std::runtime_error(std::string("truncated binary SPQR index data: ") + what);
            }
            p += chunk;
            bytes -= chunk;
        }
#endif
    }

  private:
    std::string path_;
#if defined(__unix__) || defined(__APPLE__)
    int fd_ = -1;
#endif
};

class RawSectionInputBuf : public std::streambuf
{
  public:
    RawSectionInputBuf(std::string path, std::uint64_t offset, std::uint64_t bytes,
                       const char *what)
        : path_(std::move(path)), next_offset_(offset), remaining_(bytes), what_(what)
    {
        setg(single_, single_, single_);
        try_mmap(offset, bytes);
        if (mapped_data_ == nullptr)
        {
            file_ = std::make_shared<PreadFile>(path_);
        }
    }

    ~RawSectionInputBuf() override
    {
#if defined(__unix__) || defined(__APPLE__)
        if (mapped_base_ != nullptr && mapped_base_ != MAP_FAILED)
        {
            ::munmap(mapped_base_, mapped_size_);
        }
        if (fd_ >= 0)
        {
            ::close(fd_);
        }
#endif
    }

    RawSectionInputBuf(const RawSectionInputBuf &) = delete;
    RawSectionInputBuf &operator=(const RawSectionInputBuf &) = delete;

    std::uint64_t consumed() const
    {
        if (mapped_data_ != nullptr)
        {
            return static_cast<std::uint64_t>(gptr() - eback());
        }
        return consumed_;
    }

  protected:
    std::streamsize xsgetn(char *s, std::streamsize n) override
    {
        if (n <= 0)
            return 0;
        if (mapped_data_ != nullptr)
        {
            return std::streambuf::xsgetn(s, n);
        }

        const std::uint64_t want =
            std::min<std::uint64_t>(static_cast<std::uint64_t>(n), remaining_);
        if (want == 0)
            return 0;
        const std::size_t bytes = checked_size(want, what_);
        file_->read_exact(next_offset_, s, bytes, what_);
        next_offset_ += want;
        remaining_ -= want;
        consumed_ += want;
        return static_cast<std::streamsize>(bytes);
    }

    int underflow() override
    {
        if (mapped_data_ != nullptr)
        {
            if (gptr() < egptr())
                return traits_type::to_int_type(*gptr());
            return traits_type::eof();
        }
        if (remaining_ == 0)
            return traits_type::eof();
        file_->read_exact(next_offset_, single_, 1, what_);
        ++next_offset_;
        --remaining_;
        ++consumed_;
        setg(single_, single_, single_ + 1);
        return traits_type::to_int_type(*gptr());
    }

  private:
    void try_mmap(std::uint64_t offset, std::uint64_t bytes)
    {
#if defined(__unix__) || defined(__APPLE__)
        if (bytes == 0 ||
            bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            return;
        }

        const long page_size_long = ::sysconf(_SC_PAGESIZE);
        if (page_size_long <= 0)
            return;
        const std::uint64_t page_size = static_cast<std::uint64_t>(page_size_long);
        const std::uint64_t map_offset = offset - (offset % page_size);
        const std::uint64_t delta = offset - map_offset;
        if (bytes > std::numeric_limits<std::uint64_t>::max() - delta)
            return;
        const std::uint64_t map_size64 = bytes + delta;
        if (map_size64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            return;
        }

        fd_ = ::open(path_.c_str(), O_RDONLY);
        if (fd_ < 0)
            return;
        mapped_size_ = static_cast<std::size_t>(map_size64);
        mapped_base_ = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_,
                              static_cast<off_t>(map_offset));
        if (mapped_base_ == MAP_FAILED)
        {
            mapped_base_ = nullptr;
            mapped_size_ = 0;
            ::close(fd_);
            fd_ = -1;
            return;
        }
        mapped_data_ = static_cast<char *>(mapped_base_) + delta;
        setg(mapped_data_, mapped_data_, mapped_data_ + static_cast<std::size_t>(bytes));
#else
        (void)offset;
        (void)bytes;
#endif
    }

    std::string path_;
    std::shared_ptr<PreadFile> file_;
    std::uint64_t next_offset_ = 0;
    std::uint64_t remaining_ = 0;
    std::uint64_t consumed_ = 0;
    const char *what_ = "raw SPQR section";
    char single_[1] = {};
    char *mapped_data_ = nullptr;
#if defined(__unix__) || defined(__APPLE__)
    int fd_ = -1;
    void *mapped_base_ = nullptr;
    std::size_t mapped_size_ = 0;
#endif
};

class CountingRawOutputBuf : public std::streambuf
{
  public:
    explicit CountingRawOutputBuf(std::ostream &sink) : sink_(sink) {}

    std::uint64_t bytes() const { return bytes_; }

  protected:
    std::streamsize xsputn(const char *s, std::streamsize n) override
    {
        sink_.write(s, n);
        if (!sink_)
            return 0;
        bytes_ += static_cast<std::uint64_t>(n);
        return n;
    }

    int overflow(int ch) override
    {
        if (ch == traits_type::eof())
            return traits_type::not_eof(ch);
        const char c = static_cast<char>(ch);
        sink_.write(&c, 1);
        if (!sink_)
            return traits_type::eof();
        ++bytes_;
        return ch;
    }

    int sync() override
    {
        sink_.flush();
        return sink_ ? 0 : -1;
    }

  private:
    std::ostream &sink_;
    std::uint64_t bytes_ = 0;
};

static std::size_t selected_zstd_chunk_write_pipeline()
{
    return selected_worker_count("BF_SPQRI_ZSTD_CHUNK_WRITE_PIPELINE", default_worker_count(4), 64);
}

#if BF_HAVE_ZSTD
struct ThreadLocalZstdDCtx
{
    ThreadLocalZstdDCtx()
    {
        ptr = ZSTD_createDCtx();
        if (ptr == nullptr)
        {
            throw std::runtime_error("failed to create reusable zstd decompressor");
        }
    }

    ~ThreadLocalZstdDCtx()
    {
        if (ptr != nullptr)
            ZSTD_freeDCtx(ptr);
    }

    ZSTD_DCtx *ptr = nullptr;
};

struct ThreadLocalZstdCCtx
{
    ThreadLocalZstdCCtx()
    {
        ptr = ZSTD_createCCtx();
        if (ptr == nullptr)
        {
            throw std::runtime_error("failed to create reusable zstd compressor");
        }
    }

    ~ThreadLocalZstdCCtx()
    {
        if (ptr != nullptr)
            ZSTD_freeCCtx(ptr);
    }

    ZSTD_CCtx *ptr = nullptr;
};

static ZSTD_DCtx *reusable_zstd_dctx()
{
    thread_local ThreadLocalZstdDCtx dctx;
    return dctx.ptr;
}

static ZSTD_CCtx *reusable_zstd_cctx()
{
    thread_local ThreadLocalZstdCCtx cctx;
    return cctx.ptr;
}

class ZstdOutputBuf : public std::streambuf
{
  public:
    ZstdOutputBuf(std::ostream &sink, int level, int workers) : sink_(sink), outbuf_(1u << 20)
    {
        stream_ = ZSTD_createCStream();
        if (stream_ == nullptr)
        {
            throw std::runtime_error("failed to create zstd compression stream");
        }
        const std::size_t rc_reset = ZSTD_CCtx_reset(stream_, ZSTD_reset_session_and_parameters);
        if (ZSTD_isError(rc_reset))
        {
            throw std::runtime_error(std::string("failed to reset zstd compression stream: ") +
                                     ZSTD_getErrorName(rc_reset));
        }
        const std::size_t rc_level =
            ZSTD_CCtx_setParameter(stream_, ZSTD_c_compressionLevel, level);
        if (ZSTD_isError(rc_level))
        {
            throw std::runtime_error(std::string("failed to set zstd compression level: ") +
                                     ZSTD_getErrorName(rc_level));
        }
        if (workers > 0)
        {
            const std::size_t rc_workers =
                ZSTD_CCtx_setParameter(stream_, ZSTD_c_nbWorkers, workers);
            if (ZSTD_isError(rc_workers))
            {
                throw std::runtime_error(std::string("failed to enable zstd worker threads: ") +
                                         ZSTD_getErrorName(rc_workers));
            }
        }
    }

    ~ZstdOutputBuf() override
    {
        if (stream_ != nullptr)
            ZSTD_freeCStream(stream_);
    }

    std::uint64_t encoded_bytes() const { return encoded_bytes_; }
    std::uint64_t decoded_bytes() const { return decoded_bytes_; }

    void finish()
    {
        if (finished_)
            return;
        std::size_t remaining = 0;
        do
        {
            ZSTD_outBuffer output{outbuf_.data(), outbuf_.size(), 0};
            ZSTD_inBuffer input{nullptr, 0, 0};
            remaining = ZSTD_compressStream2(stream_, &output, &input, ZSTD_e_end);
            if (ZSTD_isError(remaining))
            {
                throw std::runtime_error(std::string("failed while finishing zstd section: ") +
                                         ZSTD_getErrorName(remaining));
            }
            write_output(output);
        } while (remaining != 0);
        finished_ = true;
    }

  protected:
    std::streamsize xsputn(const char *s, std::streamsize n) override
    {
        compress_bytes(s, static_cast<std::size_t>(n));
        return n;
    }

    int overflow(int ch) override
    {
        if (ch == traits_type::eof())
            return traits_type::not_eof(ch);
        const char c = static_cast<char>(ch);
        compress_bytes(&c, 1);
        return ch;
    }

    int sync() override
    {
        sink_.flush();
        return sink_ ? 0 : -1;
    }

  private:
    void write_output(const ZSTD_outBuffer &output)
    {
        if (output.pos == 0)
            return;
        sink_.write(static_cast<const char *>(output.dst),
                    static_cast<std::streamsize>(output.pos));
        if (!sink_)
            throw std::runtime_error("failed while writing zstd section");
        encoded_bytes_ += static_cast<std::uint64_t>(output.pos);
    }

    void compress_bytes(const char *data, std::size_t size)
    {
        if (finished_)
        {
            throw std::runtime_error("attempted to write after finishing zstd section");
        }
        decoded_bytes_ += static_cast<std::uint64_t>(size);
        ZSTD_inBuffer input{data, size, 0};
        while (input.pos < input.size)
        {
            ZSTD_outBuffer output{outbuf_.data(), outbuf_.size(), 0};
            const std::size_t rc = ZSTD_compressStream2(stream_, &output, &input, ZSTD_e_continue);
            if (ZSTD_isError(rc))
            {
                throw std::runtime_error(std::string("failed while compressing zstd section: ") +
                                         ZSTD_getErrorName(rc));
            }
            write_output(output);
        }
    }

    std::ostream &sink_;
    ZSTD_CStream *stream_ = nullptr;
    std::vector<char> outbuf_;
    std::uint64_t encoded_bytes_ = 0;
    std::uint64_t decoded_bytes_ = 0;
    bool finished_ = false;
};

class ZstdInputBuf : public std::streambuf
{
  public:
    ZstdInputBuf(std::istream &source, std::uint64_t encoded_size, std::uint64_t decoded_size)
        : source_(source), remaining_encoded_(encoded_size), expected_decoded_(decoded_size),
          inbuf_(1u << 20), outbuf_(1u << 20)
    {
        stream_ = ZSTD_createDStream();
        if (stream_ == nullptr)
        {
            throw std::runtime_error("failed to create zstd decompression stream");
        }
        const std::size_t rc = ZSTD_initDStream(stream_);
        if (ZSTD_isError(rc))
        {
            throw std::runtime_error(
                std::string("failed to initialize zstd decompression stream: ") +
                ZSTD_getErrorName(rc));
        }
        setg(outbuf_.data(), outbuf_.data(), outbuf_.data());
    }

    ~ZstdInputBuf() override
    {
        if (stream_ != nullptr)
            ZSTD_freeDStream(stream_);
    }

    std::uint64_t decoded_bytes() const { return decoded_bytes_; }

  protected:
    std::streamsize xsgetn(char *s, std::streamsize n) override
    {
        if (n <= 0)
            return 0;

        std::streamsize copied = 0;
        while (copied < n)
        {
            if (gptr() < egptr())
            {
                const std::streamsize buffered =
                    std::min<std::streamsize>(egptr() - gptr(), n - copied);
                std::memcpy(s + copied, gptr(), static_cast<std::size_t>(buffered));
                gbump(static_cast<int>(buffered));
                copied += buffered;
                continue;
            }

            setg(outbuf_.data(), outbuf_.data(), outbuf_.data());
            const std::size_t produced =
                decompress_into(s + copied, static_cast<std::size_t>(n - copied));
            if (produced == 0)
                break;
            copied += static_cast<std::streamsize>(produced);
        }
        return copied;
    }

    int underflow() override
    {
        if (gptr() < egptr())
            return traits_type::to_int_type(*gptr());
        const std::size_t produced = decompress_into(outbuf_.data(), outbuf_.size());
        if (produced == 0)
            return traits_type::eof();
        setg(outbuf_.data(), outbuf_.data(), outbuf_.data() + produced);
        return traits_type::to_int_type(*gptr());
    }

  private:
    bool refill_input()
    {
        if (input_.pos < input_.size)
            return true;
        if (remaining_encoded_ == 0)
        {
            if (decoded_bytes_ != expected_decoded_)
            {
                throw std::runtime_error("zstd section decoded size mismatch");
            }
            return false;
        }

        const std::size_t want =
            static_cast<std::size_t>(std::min<std::uint64_t>(inbuf_.size(), remaining_encoded_));
        source_.read(inbuf_.data(), static_cast<std::streamsize>(want));
        const std::streamsize got = source_.gcount();
        if (got <= 0)
        {
            throw std::runtime_error("truncated zstd section");
        }
        remaining_encoded_ -= static_cast<std::uint64_t>(got);
        input_ = ZSTD_inBuffer{inbuf_.data(), static_cast<std::size_t>(got), 0};
        return true;
    }

    std::size_t decompress_into(char *dst, std::size_t capacity)
    {
        if (capacity == 0)
            return 0;
        while (true)
        {
            if (!refill_input())
                return 0;

            ZSTD_outBuffer output{dst, capacity, 0};
            const std::size_t rc = ZSTD_decompressStream(stream_, &output, &input_);
            if (ZSTD_isError(rc))
            {
                throw std::runtime_error(std::string("failed while decompressing zstd section: ") +
                                         ZSTD_getErrorName(rc));
            }
            if (output.pos != 0)
            {
                decoded_bytes_ += static_cast<std::uint64_t>(output.pos);
                if (decoded_bytes_ > expected_decoded_)
                {
                    throw std::runtime_error("zstd section decoded beyond declared size");
                }
                return output.pos;
            }
            if (rc == 0 && remaining_encoded_ == 0 && input_.pos == input_.size)
            {
                if (decoded_bytes_ != expected_decoded_)
                {
                    throw std::runtime_error("zstd section decoded size mismatch");
                }
                return 0;
            }
        }
    }

    std::istream &source_;
    std::uint64_t remaining_encoded_ = 0;
    std::uint64_t expected_decoded_ = 0;
    ZSTD_DStream *stream_ = nullptr;
    std::vector<char> inbuf_;
    std::vector<char> outbuf_;
    ZSTD_inBuffer input_{nullptr, 0, 0};
    std::uint64_t decoded_bytes_ = 0;
};

// chunks are written first, their lookup table last.
//   [small header][chunk 0][chunk 1] ... [chunk table]

class ZstdChunkedOutputBuf : public std::streambuf
{
  public:
    ZstdChunkedOutputBuf(std::ostream &sink, int level, std::uint64_t target_chunk_bytes)
        : sink_(sink), level_(level),
          target_chunk_bytes_(checked_size(target_chunk_bytes, "zstd chunk target size")),
          max_pending_compressed_(selected_zstd_chunk_write_pipeline())
    {
        if (target_chunk_bytes_ == 0)
        {
            throw std::runtime_error("zstd chunk target size must be non-zero");
        }

        section_start_ = tellp_u64(sink_, "zstd chunked section");
        detail::write_scalar<std::uint32_t>(sink_, zstd_chunked_section_magic);
        detail::write_scalar<std::uint32_t>(sink_, 1u);
        detail::write_scalar<std::uint64_t>(sink_, 0u);
        decoded_size_field_ = tellp_u64(sink_, "zstd chunked decoded size field");
        detail::write_scalar<std::uint64_t>(sink_, 0u);
        detail::write_scalar<std::uint64_t>(sink_, static_cast<std::uint64_t>(target_chunk_bytes_));
        chunk_count_field_ = tellp_u64(sink_, "zstd chunked chunk count field");
        detail::write_scalar<std::uint64_t>(sink_, 0u);
        table_offset_field_ = tellp_u64(sink_, "zstd chunked table offset field");
        detail::write_scalar<std::uint64_t>(sink_, 0u);

        pending_.reserve(target_chunk_bytes_);
    }

    ~ZstdChunkedOutputBuf() override = default;

    std::uint64_t encoded_bytes() const { return encoded_bytes_; }
    std::uint64_t decoded_bytes() const { return decoded_bytes_; }
    std::uint64_t target_chunk_bytes() const
    {
        return static_cast<std::uint64_t>(target_chunk_bytes_);
    }
    const std::vector<ZstdChunkEntryDisk> &chunks() const { return chunks_; }

    void finish()
    {
        if (finished_)
            return;
        flush_chunk();
        drain_compressed_chunks(true);

        const std::uint64_t table_offset = tellp_u64(sink_, "zstd chunk table");
        detail::write_scalar<std::uint32_t>(sink_, zstd_chunk_table_magic);
        detail::write_scalar<std::uint32_t>(sink_, 1u);
        detail::write_scalar<std::uint64_t>(sink_, static_cast<std::uint64_t>(chunks_.size()));
        for (const ZstdChunkEntryDisk &chunk : chunks_)
        {
            write_chunk_entry(sink_, chunk);
        }

        const std::uint64_t end_offset = tellp_u64(sink_, "zstd chunked section end");
        seekp_u64(sink_, decoded_size_field_, "zstd chunked decoded size field");
        detail::write_scalar<std::uint64_t>(sink_, decoded_bytes_);
        seekp_u64(sink_, chunk_count_field_, "zstd chunked chunk count field");
        detail::write_scalar<std::uint64_t>(sink_, static_cast<std::uint64_t>(chunks_.size()));
        seekp_u64(sink_, table_offset_field_, "zstd chunked table offset field");
        detail::write_scalar<std::uint64_t>(sink_, table_offset);
        seekp_u64(sink_, end_offset, "zstd chunked section end");

        encoded_bytes_ = end_offset - section_start_;
        finished_ = true;
    }

  protected:
    std::streamsize xsputn(const char *s, std::streamsize n) override
    {
        append_bytes(s, static_cast<std::size_t>(n));
        return n;
    }

    int overflow(int ch) override
    {
        if (ch == traits_type::eof())
            return traits_type::not_eof(ch);
        const char c = static_cast<char>(ch);
        append_bytes(&c, 1);
        return ch;
    }

    int sync() override
    {
        sink_.flush();
        return sink_ ? 0 : -1;
    }

  private:
    static void write_chunk_entry(std::ostream &out, const ZstdChunkEntryDisk &entry)
    {
        detail::write_scalar<std::uint64_t>(out, entry.offset);
        detail::write_scalar<std::uint64_t>(out, entry.encoded_size);
        detail::write_scalar<std::uint64_t>(out, entry.decoded_offset);
        detail::write_scalar<std::uint64_t>(out, entry.decoded_size);
    }

    struct EncodedChunk
    {
        std::vector<char> bytes;
        std::uint64_t decoded_offset = 0;
        std::uint64_t decoded_size = 0;
    };

    struct PendingCompressedChunk
    {
        std::future<EncodedChunk> encoded;
    };

    static EncodedChunk compress_chunk(std::vector<char> decoded, std::uint64_t decoded_offset,
                                       int level)
    {
        const std::size_t bound = ZSTD_compressBound(decoded.size());
        std::vector<char> encoded(bound);
        const std::size_t compressed =
            ZSTD_compressCCtx(reusable_zstd_cctx(), encoded.data(), encoded.size(), decoded.data(),
                              decoded.size(), level);
        if (ZSTD_isError(compressed))
        {
            throw std::runtime_error(std::string("failed while compressing zstd chunk: ") +
                                     ZSTD_getErrorName(compressed));
        }
        encoded.resize(compressed);

        EncodedChunk chunk;
        chunk.bytes = std::move(encoded);
        chunk.decoded_offset = decoded_offset;
        chunk.decoded_size = static_cast<std::uint64_t>(decoded.size());
        return chunk;
    }

    void write_compressed_chunk(EncodedChunk chunk)
    {
        ZstdChunkEntryDisk entry;
        entry.offset = tellp_u64(sink_, "zstd chunk payload");
        entry.encoded_size = static_cast<std::uint64_t>(chunk.bytes.size());
        entry.decoded_offset = chunk.decoded_offset;
        entry.decoded_size = chunk.decoded_size;
        if (!chunk.bytes.empty())
        {
            sink_.write(chunk.bytes.data(), static_cast<std::streamsize>(chunk.bytes.size()));
            if (!sink_)
                throw std::runtime_error("failed while writing zstd chunk");
        }
        chunks_.push_back(entry);
    }

    void drain_compressed_chunks(bool force)
    {
        while (!pending_compressed_.empty() &&
               (force || pending_compressed_.size() >= max_pending_compressed_))
        {
            PendingCompressedChunk pending = std::move(pending_compressed_.front());
            pending_compressed_.pop_front();
            write_compressed_chunk(pending.encoded.get());
        }
    }

    void append_bytes(const char *data, std::size_t size)
    {
        if (finished_)
        {
            throw std::runtime_error("attempted to write after finishing zstd chunked section");
        }
        while (size != 0)
        {
            const std::size_t space = target_chunk_bytes_ - pending_.size();
            const std::size_t n = std::min(space, size);
            pending_.insert(pending_.end(), data, data + n);
            data += n;
            size -= n;
            if (pending_.size() == target_chunk_bytes_)
            {
                flush_chunk();
            }
        }
    }

    void flush_chunk()
    {
        if (pending_.empty())
            return;

        const std::uint64_t decoded_offset = decoded_bytes_;
        decoded_bytes_ += static_cast<std::uint64_t>(pending_.size());
        std::vector<char> decoded = std::move(pending_);
        pending_.clear();
        pending_.reserve(target_chunk_bytes_);
        pending_compressed_.push_back(PendingCompressedChunk{spqri_chunk_pool().submit(
            [decoded = std::move(decoded), decoded_offset, level = level_]() mutable
            { return compress_chunk(std::move(decoded), decoded_offset, level); })});
        drain_compressed_chunks(false);
    }

    std::ostream &sink_;
    int level_ = 1;
    std::size_t target_chunk_bytes_ = 0;
    std::size_t max_pending_compressed_ = 1;
    std::vector<char> pending_;
    std::deque<PendingCompressedChunk> pending_compressed_;
    std::vector<ZstdChunkEntryDisk> chunks_;
    std::uint64_t section_start_ = 0;
    std::uint64_t decoded_size_field_ = 0;
    std::uint64_t chunk_count_field_ = 0;
    std::uint64_t table_offset_field_ = 0;
    std::uint64_t decoded_bytes_ = 0;
    std::uint64_t encoded_bytes_ = 0;
    bool finished_ = false;
};

class ZstdChunkedInputBuf : public std::streambuf
{
  public:
    ZstdChunkedInputBuf(std::string path, const SectionEntryDisk &section,
                        std::size_t prefetch_chunks)
        : path_(std::move(path)), section_(section),
          prefetch_chunks_(std::max<std::size_t>(1, prefetch_chunks))
    {
        const std::shared_ptr<const ZstdChunkTableData> table =
            load_cached_chunk_table(path_, section_);
        target_chunk_bytes_ = table->target_chunk_bytes;
        chunks_ = table->chunks;
        file_ = std::make_shared<PreadFile>(path_);
        setg(empty_, empty_, empty_);
        schedule_more();
    }

    std::uint64_t decoded_bytes() const { return decoded_loaded_; }

    static void cache_chunk_table(const std::string &path, const SectionEntryDisk &section,
                                  ZstdChunkTableData table)
    {
        const std::string key = chunk_table_cache_key(path, section);
        auto shared = std::make_shared<ZstdChunkTableData>(std::move(table));
        std::lock_guard<std::mutex> lock(chunk_table_cache_mutex());
        chunk_table_cache()[key] = std::move(shared);
    }

    static std::shared_ptr<const ZstdChunkTableData>
    load_cached_chunk_table(const std::string &path, const SectionEntryDisk &section)
    {
        const std::string key = chunk_table_cache_key(path, section);
        {
            std::lock_guard<std::mutex> lock(chunk_table_cache_mutex());
            auto it = chunk_table_cache().find(key);
            if (it != chunk_table_cache().end())
            {
                if (it->second)
                    return it->second;
            }
        }

        std::shared_ptr<ZstdChunkTableData> table =
            std::make_shared<ZstdChunkTableData>(load_chunk_table_uncached(path, section));
        {
            std::lock_guard<std::mutex> lock(chunk_table_cache_mutex());
            auto &slot = chunk_table_cache()[key];
            if (slot)
                return slot;
            slot = table;
        }
        return table;
    }

  protected:
    std::streamsize xsgetn(char *s, std::streamsize n) override
    {
        if (n <= 0)
            return 0;

        std::streamsize copied = 0;
        while (copied < n)
        {
            if (gptr() < egptr())
            {
                const std::streamsize buffered =
                    std::min<std::streamsize>(egptr() - gptr(), n - copied);
                std::memcpy(s + copied, gptr(), static_cast<std::size_t>(buffered));
                gbump(static_cast<int>(buffered));
                copied += buffered;
                continue;
            }

            const std::size_t remaining = static_cast<std::size_t>(n - copied);
            const bool prefer_direct =
                remaining >=
                std::max<std::size_t>(
                    1ull << 20, checked_size(target_chunk_bytes_, "zstd chunk target size") / 2);
            if (prefer_direct)
            {
                const std::size_t direct = decode_direct_chunks(s + copied, remaining);
                if (direct != 0)
                {
                    copied += static_cast<std::streamsize>(direct);
                    continue;
                }
            }

            if (!load_next_chunk(!prefer_direct))
                break;
        }
        return copied;
    }

    int underflow() override
    {
        if (gptr() < egptr())
            return traits_type::to_int_type(*gptr());
        if (!load_next_chunk())
            return traits_type::eof();
        return traits_type::to_int_type(*gptr());
    }

  private:
    friend class IndexedSpqrTree;

    struct PendingChunk
    {
        std::uint64_t index = 0;
        std::future<std::vector<char>> bytes;
    };

    static std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char *what)
    {
        if (a > std::numeric_limits<std::uint64_t>::max() - b)
        {
            throw std::runtime_error(std::string("overflow in ") + what);
        }
        return a + b;
    }

    static ZstdChunkEntryDisk read_chunk_entry(std::istream &in)
    {
        ZstdChunkEntryDisk entry;
        entry.offset = detail::read_scalar<std::uint64_t>(in, "zstd chunk offset");
        entry.encoded_size = detail::read_scalar<std::uint64_t>(in, "zstd chunk encoded size");
        entry.decoded_offset = detail::read_scalar<std::uint64_t>(in, "zstd chunk decoded offset");
        entry.decoded_size = detail::read_scalar<std::uint64_t>(in, "zstd chunk decoded size");
        return entry;
    }

    static std::string chunk_table_cache_key(const std::string &path,
                                             const SectionEntryDisk &section)
    {
        std::ostringstream key;
        key << path << ':' << section.id << ':' << static_cast<unsigned>(section.codec) << ':'
            << section.offset << ':' << section.encoded_size << ':' << section.decoded_size;
#if defined(__unix__) || defined(__APPLE__)
        struct stat st;
        if (::stat(path.c_str(), &st) == 0)
        {
            key << ':' << static_cast<unsigned long long>(st.st_dev) << ':'
                << static_cast<unsigned long long>(st.st_ino) << ':'
                << static_cast<unsigned long long>(st.st_size) << ':'
#if defined(__APPLE__)
                << static_cast<long long>(st.st_mtimespec.tv_sec) << ':'
                << static_cast<long long>(st.st_mtimespec.tv_nsec);
#else
                << static_cast<long long>(st.st_mtim.tv_sec) << ':'
                << static_cast<long long>(st.st_mtim.tv_nsec);
#endif
        }
#endif
        return key.str();
    }

    static std::mutex &chunk_table_cache_mutex()
    {
        static std::mutex mutex;
        return mutex;
    }

    static std::unordered_map<std::string, std::shared_ptr<const ZstdChunkTableData>> &
    chunk_table_cache()
    {
        static std::unordered_map<std::string, std::shared_ptr<const ZstdChunkTableData>> cache;
        return cache;
    }

    static ZstdChunkTableData load_chunk_table_uncached(const std::string &path,
                                                        const SectionEntryDisk &section)
    {
        const std::uint64_t section_end =
            checked_add(section.offset, section.encoded_size, "zstd chunked section bounds");
        std::ifstream meta(path, std::ios::in | std::ios::binary);
        if (!meta)
            throw std::runtime_error("cannot open binary SPQR index: " + path);
        seekg_u64(meta, section.offset, "zstd chunked section");

        const std::uint32_t magic =
            detail::read_scalar<std::uint32_t>(meta, "zstd chunked section magic");
        if (magic != zstd_chunked_section_magic)
        {
            throw std::runtime_error("invalid zstd-chunked SPQR section in " + path);
        }
        const std::uint32_t version =
            detail::read_scalar<std::uint32_t>(meta, "zstd chunked section version");
        if (version != 1u)
        {
            throw std::runtime_error("unsupported zstd-chunked SPQR section version in " + path);
        }
        (void)detail::read_scalar<std::uint64_t>(meta, "zstd chunked section flags");
        const std::uint64_t decoded_size =
            detail::read_scalar<std::uint64_t>(meta, "zstd chunked decoded size");
        if (decoded_size != section.decoded_size)
        {
            throw std::runtime_error("zstd-chunked SPQR section decoded size mismatch in " + path);
        }
        ZstdChunkTableData table;
        table.target_chunk_bytes =
            detail::read_scalar<std::uint64_t>(meta, "zstd chunk target size");
        const std::uint64_t chunk_count =
            detail::read_scalar<std::uint64_t>(meta, "zstd chunk count");
        const std::uint64_t table_offset =
            detail::read_scalar<std::uint64_t>(meta, "zstd chunk table offset");

        constexpr std::uint64_t chunk_table_header_size = 16u;
        constexpr std::uint64_t chunk_table_entry_size = 32u;
        if (table_offset < section.offset || table_offset > section_end ||
            section_end - table_offset < chunk_table_header_size)
        {
            throw std::runtime_error("zstd-chunked SPQR section has invalid table offset in " +
                                     path);
        }
        seekg_u64(meta, table_offset, "zstd chunk table");
        const std::uint32_t table_magic =
            detail::read_scalar<std::uint32_t>(meta, "zstd chunk table magic");
        if (table_magic != zstd_chunk_table_magic)
        {
            throw std::runtime_error("invalid zstd chunk table in " + path);
        }
        const std::uint32_t table_version =
            detail::read_scalar<std::uint32_t>(meta, "zstd chunk table version");
        if (table_version != 1u)
        {
            throw std::runtime_error("unsupported zstd chunk table version in " + path);
        }
        const std::uint64_t table_count =
            detail::read_scalar<std::uint64_t>(meta, "zstd chunk table count");
        if (table_count != chunk_count)
        {
            throw std::runtime_error("zstd chunk table count mismatch in " + path);
        }
        const std::uint64_t table_payload = section_end - table_offset - chunk_table_header_size;
        if (chunk_count > table_payload / chunk_table_entry_size)
        {
            throw std::runtime_error("zstd chunk table exceeds its section bounds in " + path);
        }
        const std::uint32_t count =
            graph_index::require_spqr_count(chunk_count, "zstd chunk count");
        table.chunks.reserve(count);
        std::uint64_t expected_decoded_offset = 0;
        for (std::uint32_t i = 0; i < count; ++i)
        {
            ZstdChunkEntryDisk entry = read_chunk_entry(meta);
            const std::uint64_t chunk_end =
                checked_add(entry.offset, entry.encoded_size, "zstd chunk payload bounds");
            if (entry.offset < section.offset || chunk_end > table_offset)
            {
                throw std::runtime_error("zstd chunk payload is outside section bounds in " + path);
            }
            if (entry.decoded_offset != expected_decoded_offset)
            {
                throw std::runtime_error("zstd chunk decoded offsets are not contiguous in " +
                                         path);
            }
            expected_decoded_offset = checked_add(expected_decoded_offset, entry.decoded_size,
                                                  "zstd chunk decoded offsets");
            table.chunks.push_back(entry);
        }
        if (expected_decoded_offset != section.decoded_size)
        {
            throw std::runtime_error("zstd chunk decoded total mismatch in " + path);
        }

        const std::uint64_t table_end = tellg_u64(meta, "zstd chunk table end");
        if (table_end > section_end)
        {
            throw std::runtime_error("zstd chunk table extends beyond section bounds in " + path);
        }
        return table;
    }

    static std::vector<char> decompress_chunk_from_file(std::shared_ptr<const PreadFile> file,
                                                        ZstdChunkEntryDisk entry)
    {
        std::vector<char> encoded(checked_size(entry.encoded_size, "zstd chunk encoded size"));
        if (!encoded.empty())
        {
            file->read_exact(entry.offset, encoded.data(), encoded.size(),
                             "zstd chunk encoded payload");
        }
        std::vector<char> decoded(checked_size(entry.decoded_size, "zstd chunk decoded size"));
        if (!decoded.empty())
        {
            const std::size_t rc =
                ZSTD_decompressDCtx(reusable_zstd_dctx(), decoded.data(), decoded.size(),
                                    encoded.data(), encoded.size());
            if (ZSTD_isError(rc))
            {
                throw std::runtime_error(std::string("failed while decompressing zstd chunk: ") +
                                         ZSTD_getErrorName(rc));
            }
            if (rc != decoded.size())
            {
                throw std::runtime_error("zstd chunk decoded size mismatch");
            }
        }
        return decoded;
    }

    static void decompress_chunk_into_buffer(std::shared_ptr<const PreadFile> file,
                                             ZstdChunkEntryDisk entry, char *out)
    {
        std::vector<char> encoded(checked_size(entry.encoded_size, "zstd chunk encoded size"));
        if (!encoded.empty())
        {
            file->read_exact(entry.offset, encoded.data(), encoded.size(),
                             "zstd chunk encoded payload");
        }
        const std::size_t decoded_size =
            checked_size(entry.decoded_size, "zstd chunk decoded size");
        if (decoded_size != 0)
        {
            const std::size_t rc = ZSTD_decompressDCtx(reusable_zstd_dctx(), out, decoded_size,
                                                       encoded.data(), encoded.size());
            if (ZSTD_isError(rc))
            {
                throw std::runtime_error(std::string("failed while decompressing zstd chunk: ") +
                                         ZSTD_getErrorName(rc));
            }
            if (rc != decoded_size)
            {
                throw std::runtime_error("zstd chunk decoded size mismatch");
            }
        }
    }

    std::size_t decode_direct_chunks(char *out, std::size_t capacity)
    {
        if (!pending_.empty() || next_to_schedule_ != next_to_consume_)
        {
            return 0;
        }
        if (next_to_consume_ >= chunks_.size())
            return 0;

        struct DirectChunk
        {
            std::future<void> done;
            std::uint64_t decoded_size = 0;
        };
        std::vector<DirectChunk> direct;
        direct.reserve(prefetch_chunks_);

        std::size_t bytes = 0;
        std::size_t count = 0;
        while (count < prefetch_chunks_ && next_to_consume_ + count < chunks_.size())
        {
            const ZstdChunkEntryDisk entry =
                chunks_[static_cast<std::size_t>(next_to_consume_) + count];
            const std::size_t decoded_size =
                checked_size(entry.decoded_size, "zstd chunk decoded size");
            if (decoded_size == 0 || decoded_size > capacity - bytes)
                break;
            const std::shared_ptr<const PreadFile> file = file_;
            char *dst = out + bytes;
            direct.push_back(DirectChunk{
                spqri_chunk_pool().submit([file, entry, dst]()
                                          { decompress_chunk_into_buffer(file, entry, dst); }),
                entry.decoded_size});
            bytes += decoded_size;
            ++count;
        }
        if (direct.empty())
            return 0;

        std::uint64_t decoded = 0;
        for (DirectChunk &chunk : direct)
        {
            chunk.done.get();
            decoded += chunk.decoded_size;
        }
        next_to_consume_ += direct.size();
        next_to_schedule_ = static_cast<std::size_t>(next_to_consume_);
        decoded_loaded_ += decoded;
        return bytes;
    }

    void schedule_more()
    {
        while (pending_.size() < prefetch_chunks_ && next_to_schedule_ < chunks_.size())
        {
            const std::uint64_t index = static_cast<std::uint64_t>(next_to_schedule_);
            const ZstdChunkEntryDisk entry = chunks_[next_to_schedule_++];
            const std::shared_ptr<const PreadFile> file = file_;
            pending_.push_back(PendingChunk{
                index, spqri_chunk_pool().submit(
                           [file, entry]() { return decompress_chunk_from_file(file, entry); })});
        }
    }

    bool load_next_chunk(bool refill_prefetch = true)
    {
        if (next_to_consume_ >= chunks_.size())
        {
            if (decoded_loaded_ != section_.decoded_size)
            {
                throw std::runtime_error("zstd-chunked SPQR section decoded size mismatch in " +
                                         path_);
            }
            return false;
        }
        if (pending_.empty())
            schedule_more();
        if (pending_.empty())
            return false;

        PendingChunk pending = std::move(pending_.front());
        pending_.pop_front();
        if (pending.index != next_to_consume_)
        {
            throw std::runtime_error("zstd chunk scheduler order mismatch");
        }
        current_ = pending.bytes.get();
        const ZstdChunkEntryDisk &entry = chunks_[next_to_consume_];
        if (current_.size() != checked_size(entry.decoded_size, "zstd chunk decoded size"))
        {
            throw std::runtime_error("zstd chunk decoded size mismatch");
        }
        ++next_to_consume_;
        decoded_loaded_ += entry.decoded_size;
        setg(current_.data(), current_.data(), current_.data() + current_.size());
        if (refill_prefetch)
            schedule_more();
        return !current_.empty();
    }

    std::string path_;
    SectionEntryDisk section_;
    std::size_t prefetch_chunks_ = 1;
    std::uint64_t target_chunk_bytes_ = 0;
    std::shared_ptr<PreadFile> file_;
    std::vector<ZstdChunkEntryDisk> chunks_;
    std::deque<PendingChunk> pending_;
    std::size_t next_to_schedule_ = 0;
    std::uint64_t next_to_consume_ = 0;
    std::uint64_t decoded_loaded_ = 0;
    std::vector<char> current_;
    char empty_[1] = {};
};
#endif

// Read the line based .spqr text format

void invalidate_graph_node_lookup()
{
    graph_node_by_name.clear();
    graph_node_by_name.rehash(0);
    graph_node_by_numeric_name.clear();
    graph_node_by_numeric_name.rehash(0);
    drop_storage(graph_node_by_dense_numeric_name);
    graph_node_numeric_lookup_dense = false;
    graph_node_numeric_lookup_dense_domain = false;
    graph_node_numeric_lookup_base = 0;
    graph_node_name_lookup_ready = false;
    graph_node_numeric_lookup_ready = false;
}

static std::uint32_t find_or_invalid(const std::unordered_map<std::uint32_t, std::uint32_t> &map,
                                     std::uint32_t key)
{
    auto it = map.find(key);
    return it == map.end() ? invalid_id : it->second;
}

void add_node_name(std::uint32_t name_id)
{
    if (name_id == invalid_id)
        return;
    auto it = node_ordinal_by_name.find(name_id);
    if (it != node_ordinal_by_name.end())
        return;
    const std::uint32_t ordinal =
        graph_index::require_spqr_count_size(node_names.size(), "SPQR index graph node table");
    node_ordinal_by_name.emplace(name_id, ordinal);
    node_names.push_back(name_id);
}

template <typename OwnerFn, typename AssignFn>
static void build_owner_ranges(std::uint32_t owner_count, std::uint32_t item_count,
                               OwnerFn owner_of, AssignFn assign_range)
{
    std::vector<std::uint32_t> offsets(static_cast<std::size_t>(owner_count) + 1u, 0);
    for (std::uint32_t i = 0; i < item_count; ++i)
    {
        const std::uint32_t owner = owner_of(i);
        if (owner != invalid_id && owner < owner_count)
            ++offsets[owner + 1u];
    }
    for (std::uint32_t i = 0; i < owner_count; ++i)
        offsets[i + 1u] += offsets[i];
    for (std::uint32_t owner = 0; owner < owner_count; ++owner)
    {
        assign_range(owner, offsets[owner], offsets[owner + 1u]);
    }
}

template <typename OwnerFn, typename AssignFn>
static void build_owner_index(std::uint32_t owner_count, std::uint32_t item_count, OwnerFn owner_of,
                              std::vector<std::uint32_t> &out, AssignFn assign_range)
{
    std::vector<std::uint32_t> offsets(static_cast<std::size_t>(owner_count) + 1u, 0);
    for (std::uint32_t i = 0; i < item_count; ++i)
    {
        const std::uint32_t owner = owner_of(i);
        if (owner != invalid_id && owner < owner_count)
            ++offsets[owner + 1u];
    }
    for (std::uint32_t i = 0; i < owner_count; ++i)
        offsets[i + 1u] += offsets[i];
    out.assign(offsets.back(), 0);
    std::vector<std::uint32_t> cursor(offsets.begin(), offsets.end());
    for (std::uint32_t i = 0; i < item_count; ++i)
    {
        const std::uint32_t owner = owner_of(i);
        if (owner != invalid_id && owner < owner_count)
            out[cursor[owner]++] = i;
    }
    for (std::uint32_t owner = 0; owner < owner_count; ++owner)
    {
        assign_range(owner, offsets[owner], offsets[owner + 1u]);
    }
}

void build_virtual_index()
{
    for (auto &tn : tree_nodes)
    {
        tn.virtual_edge_begin = tn.virtual_edge_end = 0;
    }
    std::vector<std::uint32_t> offsets(tree_nodes.size() + 1u, 0);
    for (std::uint32_t i = 0; i < virtual_edges.size(); ++i)
    {
        const auto &ve = virtual_edges[i];
        if (ve.node1_index != invalid_id && ve.node1_index < tree_nodes.size())
        {
            ++offsets[ve.node1_index + 1u];
        }
        if (ve.node2_index != invalid_id && ve.node2_index < tree_nodes.size() &&
            ve.node2_index != ve.node1_index)
        {
            ++offsets[ve.node2_index + 1u];
        }
    }
    for (std::uint32_t i = 0; i < tree_nodes.size(); ++i)
        offsets[i + 1u] += offsets[i];
    tree_node_virtual_edges.assign(offsets.back(), 0);
    std::vector<std::uint32_t> cursor(offsets.begin(), offsets.end());
    for (std::uint32_t i = 0; i < virtual_edges.size(); ++i)
    {
        const auto &ve = virtual_edges[i];
        if (ve.node1_index != invalid_id && ve.node1_index < tree_nodes.size())
        {
            tree_node_virtual_edges[cursor[ve.node1_index]++] = i;
        }
        if (ve.node2_index != invalid_id && ve.node2_index < tree_nodes.size() &&
            ve.node2_index != ve.node1_index)
        {
            tree_node_virtual_edges[cursor[ve.node2_index]++] = i;
        }
    }
    for (std::uint32_t i = 0; i < tree_nodes.size(); ++i)
    {
        tree_nodes[i].virtual_edge_begin = offsets[i];
        tree_nodes[i].virtual_edge_end = offsets[i + 1u];
    }
}

void build_block_node_signature_index()
{
    const std::uint32_t count = block_count();
    block_node_hashes.assign(count, 0);
    blocks_by_node_hash.clear();
    blocks_by_node_hash.reserve(count);

    std::vector<std::uint32_t> names;
    for (std::uint32_t bi = 0; bi < count; ++bi)
    {
        const auto block = block_at(bi);
        names.assign(block_nodes.begin() + block.node_begin, block_nodes.begin() + block.node_end);
        std::sort(names.begin(), names.end());
        const std::uint64_t h = hash_sorted_name_set(names);
        block_node_hashes[bi] = h;
        blocks_by_node_hash.push_back(bi);
    }
    sort_block_hash_index();
    block_node_hash_lookup_ready = true;
}

void parse_text_stream(std::istream &in, const std::string &path)
{
    std::string line;
    std::uint64_t line_no = 0;
    while (std::getline(in, line))
    {
        ++line_no;
        parse_text_line(line, path, line_no);
    }
    if (!in.eof())
        throw std::runtime_error("failed while reading SPQR text file: " + path);
}

void parse_text_line(std::string_view line, const std::string &path, std::uint64_t line_no)
{
    const auto toks = detail::split_ws(line);
    if (toks.empty())
        return;
    const std::string_view tag = toks[0];

    if (tag == "H")
    {
        if (toks.size() >= 2)
            format_version.assign(toks[1].data(), toks[1].size());
        if (toks.size() >= 3)
            format_url.assign(toks[2].data(), toks[2].size());
    }
    else if (tag == "G")
    {
        require_tokens(toks, 2, path, line_no);
        ComponentRecord rec;
        rec.name = intern(toks[1]);
        rec.node_begin = append_name_refs(component_nodes, toks, 2);
        rec.node_end = graph_index::require_spqr_count_size(component_nodes.size(),
                                                            "SPQR component node refs");
        components.push_back(rec);
    }
    else if (tag == "B")
    {
        require_tokens(toks, 3, path, line_no);
        BlockRecord rec;
        rec.name = intern(toks[1]);
        rec.node_begin = append_name_refs(block_nodes, toks, 3);
        rec.node_end =
            graph_index::require_spqr_count_size(block_nodes.size(), "SPQR block node refs");
        blocks.push_back(rec);
    }
    else if (tag == "C")
    {
        require_tokens(toks, 2, path, line_no);
        CutRecord rec;
        rec.name = intern(toks[1]);
        rec.block_begin = append_name_refs(cut_blocks, toks, 2);
        rec.block_end =
            graph_index::require_spqr_count_size(cut_blocks.size(), "SPQR cut block refs");
        cuts.push_back(rec);
    }
    else if (tag == "S" || tag == "P" || tag == "R")
    {
        require_tokens(toks, 3, path, line_no);
        TreeNodeRecord rec;
        rec.type = static_cast<std::uint8_t>(tag[0]);
        rec.name = intern(toks[1]);
        rec.block = intern(toks[2]);
        rec.node_begin = append_name_refs(tree_node_original_nodes, toks, 3);
        rec.node_end = graph_index::require_spqr_count_size(tree_node_original_nodes.size(),
                                                            "SPQR tree-node original node refs");
        tree_nodes.push_back(rec);
    }
    else if (tag == "V")
    {
        require_tokens(toks, 6, path, line_no);
        VirtualEdgeRecord rec;
        rec.name = intern(toks[1]);
        rec.node1 = intern(toks[2]);
        rec.node2 = intern(toks[3]);
        rec.pole1 = intern(toks[4]);
        rec.pole2 = intern(toks[5]);
        virtual_edges.push_back(rec);
    }
    else if (tag == "E")
    {
        require_tokens(toks, 5, path, line_no);
        RealEdgeRecord rec;
        rec.name = intern(toks[1]);
        rec.container = intern(toks[2]);
        rec.src = intern(toks[3]);
        rec.dst = intern(toks[4]);
        real_edges.push_back(rec);
    }
    else if (tag == "X" && toks.size() >= 2 && toks[1] == "BF_EDGE_TYPE")
    {
        require_tokens(toks, 5, path, line_no);
        BubbleEdgeTypeRecord rec;
        rec.edge = intern(toks[2]);
        try
        {
            rec.src_type = detail::parse_bubble_edge_type(toks[3]);
            rec.dst_type = detail::parse_bubble_edge_type(toks[4]);
        }
        catch (const std::exception &e)
        {
            std::ostringstream msg;
            msg << "invalid BF_EDGE_TYPE extension in " << path << ":" << line_no << ": "
                << e.what();
            throw std::runtime_error(msg.str());
        }
        bubble_edge_types.push_back(rec);
    }
    else if (tag == "X" && toks.size() >= 2 && toks[1] == "GRAPH_PROFILE")
    {
        require_tokens(toks, 3, path, line_no);
        graph_view = canonical_graph_profile(toks[2]);
    }
}

static void require_tokens(const std::vector<std::string_view> &toks, std::size_t n,
                           const std::string &path, std::uint64_t line_no)
{
    if (toks.size() < n)
    {
        std::ostringstream msg;
        msg << "invalid .spqr line in " << path << ":" << line_no << " (expected at least " << n
            << " tokens)";
        throw std::runtime_error(msg.str());
    }
}

std::uint32_t append_name_refs(std::vector<std::uint32_t> &dst,
                               const std::vector<std::string_view> &toks, std::size_t begin)
{
    const std::uint32_t start =
        graph_index::require_spqr_count_size(dst.size(), "SPQR name ref array");
    dst.reserve(dst.size() + (toks.size() - begin));
    for (std::size_t i = begin; i < toks.size(); ++i)
    {
        dst.push_back(intern(toks[i]));
    }
    return start;
}

// Reads and writes the SPQRI file header, sections and last table.
// Read and write the .spqri header, sections and final table

static std::uint64_t tellp_u64(std::ostream &out, const char *what)
{
    const std::streampos pos = out.tellp();
    if (pos == std::streampos(-1))
    {
        throw std::runtime_error(std::string("cannot determine output position while writing ") +
                                 what);
    }
    return static_cast<std::uint64_t>(pos);
}

static void seekp_u64(std::ostream &out, std::uint64_t pos, const char *what)
{
    out.seekp(static_cast<std::streamoff>(pos), std::ios::beg);
    if (!out)
    {
        throw std::runtime_error(std::string("cannot seek output while writing ") + what);
    }
}

static void seekg_u64(std::istream &in, std::uint64_t pos, const char *what)
{
    in.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
    if (!in)
    {
        throw std::runtime_error(std::string("cannot seek input while reading ") + what);
    }
}

static std::uint64_t tellg_u64(std::istream &in, const char *what)
{
    const std::streampos pos = in.tellg();
    if (pos == std::streampos(-1))
    {
        throw std::runtime_error(std::string("cannot determine input position while reading ") +
                                 what);
    }
    return static_cast<std::uint64_t>(pos);
}

static void drain_stream(std::istream &in, const char *section, const std::string &path,
                         const char *detail = nullptr)
{
    char buffer[4096];
    while (in.read(buffer, sizeof(buffer)))
    {
    }
    if (in.eof())
        return;
    std::string message = "failed while draining ";
    message += section;
    if (detail != nullptr)
    {
        message += ' ';
        message += detail;
    }
    throw std::runtime_error(message + " in " + path);
}

static SectionCodec selected_section_codec()
{
    const char *codec = std::getenv("BF_SPQRI_SECTION_CODEC");
    if (codec != nullptr && *codec != '\0')
    {
        if (std::strcmp(codec, "raw") == 0 || std::strcmp(codec, "none") == 0)
        {
            return SectionCodec::Raw;
        }
#if BF_HAVE_ZSTD
        if (std::strcmp(codec, "zstd") == 0)
        {
            return SectionCodec::Zstd;
        }
        if (std::strcmp(codec, "zstd-chunked") == 0 || std::strcmp(codec, "chunked") == 0)
        {
            return SectionCodec::ZstdChunked;
        }
#endif
        throw std::runtime_error(
            "unsupported BF_SPQRI_SECTION_CODEC; expected raw, zstd, or zstd-chunked");
    }
#if BF_HAVE_ZSTD
    return SectionCodec::ZstdChunked;
#else
    return SectionCodec::Raw;
#endif
}

static SectionCodec selected_columnar_section_codec(SectionCodec default_codec, bool prefer_raw)
{
    const char *codec = std::getenv("BF_SPQRI_SECTION_CODEC");
    if (codec != nullptr && *codec != '\0')
        return default_codec;
    return prefer_raw ? SectionCodec::Raw : default_codec;
}

static int selected_zstd_level()
{
    return static_cast<int>(selected_unsigned_env("BF_SPQRI_ZSTD_LEVEL", 1, 1, 19));
}

static int selected_zstd_workers()
{
    return static_cast<int>(selected_unsigned_env("BF_SPQRI_ZSTD_WORKERS", 0, 0, 256));
}

static std::uint64_t selected_zstd_chunk_bytes()
{
    return selected_unsigned_env("BF_SPQRI_ZSTD_CHUNK_BYTES", 64ull * 1024ull * 1024ull, 1024ull,
                                 1ull * 1024ull * 1024ull * 1024ull);
}

static std::size_t selected_zstd_chunk_prefetch(std::size_t worker_cap = 16)
{
    return static_cast<std::size_t>(selected_unsigned_env("BF_SPQRI_ZSTD_CHUNK_PREFETCH",
                                                          default_worker_count(worker_cap), 1, 64));
}

static void write_section_entry(std::ostream &out, const SectionEntryDisk &entry)
{
    detail::write_scalar<std::uint32_t>(out, entry.id);
    detail::write_scalar<std::uint8_t>(out, entry.codec);
    detail::write_scalar<std::uint8_t>(out, 0u);
    detail::write_scalar<std::uint16_t>(out, 0u);
    detail::write_scalar<std::uint64_t>(out, entry.offset);
    detail::write_scalar<std::uint64_t>(out, entry.encoded_size);
    detail::write_scalar<std::uint64_t>(out, entry.decoded_size);
    detail::write_scalar<std::uint64_t>(out, 0u);
}

static SectionEntryDisk read_section_entry(std::istream &in)
{
    SectionEntryDisk entry;
    entry.id = detail::read_scalar<std::uint32_t>(in, "section id");
    entry.codec = detail::read_scalar<std::uint8_t>(in, "section codec");
    (void)detail::read_scalar<std::uint8_t>(in, "section flags");
    (void)detail::read_scalar<std::uint16_t>(in, "section reserved");
    entry.offset = detail::read_scalar<std::uint64_t>(in, "section offset");
    entry.encoded_size = detail::read_scalar<std::uint64_t>(in, "section encoded size");
    entry.decoded_size = detail::read_scalar<std::uint64_t>(in, "section decoded size");
    (void)detail::read_scalar<std::uint64_t>(in, "section checksum");
    return entry;
}

static void write_column_payload_header(std::ostream &out, std::uint32_t id)
{
    detail::write_scalar<std::uint32_t>(out, columnar_section_magic);
    detail::write_scalar<std::uint32_t>(out, 1u);
    detail::write_scalar<std::uint32_t>(out, id);
    detail::write_scalar<std::uint32_t>(out, 0u);
}

static void read_column_payload_header(std::istream &in, std::uint32_t expected_id,
                                       const std::string &path)
{
    const std::uint32_t magic = detail::read_scalar<std::uint32_t>(in, "columnar section magic");
    if (magic != columnar_section_magic)
    {
        throw std::runtime_error("invalid columnar SPQR section in " + path);
    }
    const std::uint32_t version =
        detail::read_scalar<std::uint32_t>(in, "columnar section version");
    if (version != 1u)
    {
        throw std::runtime_error("unsupported columnar SPQR section version in " + path);
    }
    const std::uint32_t id = detail::read_scalar<std::uint32_t>(in, "columnar section id");
    if (id != expected_id)
    {
        throw std::runtime_error("columnar SPQR section id mismatch in " + path);
    }
    (void)detail::read_scalar<std::uint32_t>(in, "columnar section flags");
}

static const SectionEntryDisk *find_section(const std::vector<SectionEntryDisk> &sections,
                                            std::uint32_t id)
{
    auto it = std::find_if(sections.begin(), sections.end(),
                           [id](const SectionEntryDisk &entry) { return entry.id == id; });
    return it == sections.end() ? nullptr : &*it;
}

static SectionEntryDisk require_section(const std::vector<SectionEntryDisk> &sections,
                                        std::uint32_t id, const std::string &path, const char *what)
{
    const SectionEntryDisk *section = find_section(sections, id);
    if (section == nullptr)
    {
        throw std::runtime_error(std::string("binary SPQR section table is missing ") + what +
                                 " in " + path);
    }
    return *section;
}

static bool is_current_strict_linear_section_id(std::uint32_t id) noexcept
{
    switch (id)
    {
    case section_id_graph_edge_tables:
    case section_id_zstd_chunk_directory:
    case section_id_runtime_header:
    case section_id_graph_node_names:
    case section_id_graph_node_degrees:
    case section_id_block_nodes:
    case section_id_blocks:
    case section_id_tree_node_original_nodes:
    case section_id_tree_node_types:
    case section_id_virtual_edges:
    case section_id_real_edges:
    case section_id_block_to_tree_nodes:
    case section_id_tree_node_real_edges:
    case section_id_tree_node_virtual_edges:
    case section_id_real_edge_types:
    case section_id_block_hashes:
    case section_id_graph_node_numeric_lookup:
    case section_id_tree_node_node_begins:
    case section_id_tree_node_real_edge_begins:
    case section_id_tree_node_virtual_edge_begins:
    case section_id_tree_node_node_counts:
    case section_id_tree_node_real_edge_counts:
    case section_id_tree_node_virtual_edge_counts:
    case section_id_macro_tree_cache:
    case section_id_graph_components:
    case section_id_block_input_edges:
    case section_id_block_input_edge_orientations:
    case section_id_block_input_edge_local_endpoints:
    case section_id_haplotypes:
    case section_id_snarl_ready:
        return true;
    default:
        return false;
    }
}

static constexpr std::uint64_t current_strict_linear_section_count = 30u;

template <typename Fn>
static auto schedule_section_task(Fn &&fn) -> std::future<std::invoke_result_t<Fn>>
{
    return spqri_section_pool().submit(std::forward<Fn>(fn));
}

template <typename WriteFn>
static SectionEntryDisk write_section_payload_with_codec(
    std::ostream &out, std::uint32_t id, const char *what, SectionCodec codec,
    WriteFn &&write_payload, std::vector<SectionChunkDirectoryRecord> *chunk_directory = nullptr)
{
    SectionEntryDisk section;
    section.id = id;
    section.codec = static_cast<std::uint8_t>(codec);
    section.offset = tellp_u64(out, what);
    (void)chunk_directory;

    if (section.codec == static_cast<std::uint8_t>(SectionCodec::Raw))
    {
        CountingRawOutputBuf raw_buf(out);
        std::ostream section_out(&raw_buf);
        write_payload(section_out);
        section_out.flush();
        if (!section_out)
        {
            throw std::runtime_error(std::string("failed while writing raw ") + what);
        }
        section.encoded_size = raw_buf.bytes();
        section.decoded_size = raw_buf.bytes();
    }
    else if (section.codec == static_cast<std::uint8_t>(SectionCodec::Zstd))
    {
#if BF_HAVE_ZSTD
        ZstdOutputBuf zstd_buf(out, selected_zstd_level(), selected_zstd_workers());
        std::ostream section_out(&zstd_buf);
        write_payload(section_out);
        section_out.flush();
        zstd_buf.finish();
        if (!section_out)
        {
            throw std::runtime_error(std::string("failed while writing zstd ") + what);
        }
        section.encoded_size = zstd_buf.encoded_bytes();
        section.decoded_size = zstd_buf.decoded_bytes();
#else
        throw std::runtime_error("zstd SPQR sections requested but zstd support is unavailable");
#endif
    }
    else if (section.codec == static_cast<std::uint8_t>(SectionCodec::ZstdChunked))
    {
#if BF_HAVE_ZSTD
        ZstdChunkedOutputBuf zstd_buf(out, selected_zstd_level(), selected_zstd_chunk_bytes());
        std::ostream section_out(&zstd_buf);
        write_payload(section_out);
        section_out.flush();
        zstd_buf.finish();
        if (!section_out)
        {
            throw std::runtime_error(std::string("failed while writing chunked zstd ") + what);
        }
        section.encoded_size = zstd_buf.encoded_bytes();
        section.decoded_size = zstd_buf.decoded_bytes();
        if (chunk_directory != nullptr)
        {
            SectionChunkDirectoryRecord record;
            record.section_id = id;
            record.section_offset = section.offset;
            record.section_encoded_size = section.encoded_size;
            record.section_decoded_size = section.decoded_size;
            record.target_chunk_bytes = zstd_buf.target_chunk_bytes();
            record.chunks = zstd_buf.chunks();
            chunk_directory->push_back(std::move(record));
        }
#else
        throw std::runtime_error(
            "chunked zstd SPQR sections requested but zstd support is unavailable");
#endif
    }
    else
    {
        throw std::runtime_error("unsupported SPQR section codec selected");
    }

    return section;
}

static SectionEntryDisk physical_section_entry(SectionEntryDisk section, std::uint64_t offset_bias,
                                               const std::string &path, const char *what)
{
    if (offset_bias != 0)
    {
        if (section.offset > std::numeric_limits<std::uint64_t>::max() - offset_bias)
        {
            throw std::runtime_error(
                std::string("SPQR section physical offset overflow while reading ") + what +
                " in " + path);
        }
        section.offset += offset_bias;
    }
    return section;
}

template <typename ReadFn>
static void read_section_payload_from_file(const std::string &path, const SectionEntryDisk &section,
                                           const char *what, std::size_t chunk_prefetch,
                                           ReadFn &&read_payload, std::uint64_t offset_bias = 0)
{
    (void)chunk_prefetch;
    const SectionEntryDisk physical_section =
        physical_section_entry(section, offset_bias, path, what);
    if (section.codec == static_cast<std::uint8_t>(SectionCodec::Raw))
    {
        if (section.encoded_size != section.decoded_size)
        {
            throw std::runtime_error(std::string("raw SPQR section size mismatch while reading ") +
                                     what + " in " + path);
        }
        RawSectionInputBuf raw_buf(path, physical_section.offset, section.encoded_size, what);
        std::istream section_in(&raw_buf);
        read_payload(section_in);
        if (raw_buf.consumed() != section.encoded_size)
        {
            throw std::runtime_error(std::string("raw SPQR section size mismatch while reading ") +
                                     what + " in " + path);
        }
        return;
    }

    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot open binary SPQR index: " + path);
    }
    seekg_u64(in, physical_section.offset, what);

    if (section.codec == static_cast<std::uint8_t>(SectionCodec::Zstd))
    {
#if BF_HAVE_ZSTD
        ZstdInputBuf zstd_buf(in, section.encoded_size, section.decoded_size);
        std::istream section_in(&zstd_buf);
        read_payload(section_in);
        drain_stream(section_in, "zstd SPQR section", path, what);
        if (zstd_buf.decoded_bytes() != section.decoded_size)
        {
            throw std::runtime_error(std::string("zstd SPQR section size mismatch while reading ") +
                                     what + " in " + path);
        }
#else
        throw std::runtime_error("zstd-compressed SPQR sections require zstd support: " + path);
#endif
    }
    else if (section.codec == static_cast<std::uint8_t>(SectionCodec::ZstdChunked))
    {
#if BF_HAVE_ZSTD
        ZstdChunkedInputBuf zstd_buf(path, physical_section, chunk_prefetch);
        std::istream section_in(&zstd_buf);
        read_payload(section_in);
        drain_stream(section_in, "chunked zstd SPQR section", path, what);
        if (zstd_buf.decoded_bytes() != section.decoded_size)
        {
            throw std::runtime_error(
                std::string("chunked zstd SPQR section size mismatch while reading ") + what +
                " in " + path);
        }
#else
        throw std::runtime_error("chunked zstd SPQR sections require zstd support: " + path);
#endif
    }
    else
    {
        throw std::runtime_error(std::string("unsupported SPQR section codec while reading ") +
                                 what + " in " + path);
    }
}

static std::vector<char> read_section_payload_bytes_from_file(const std::string &path,
                                                              const SectionEntryDisk &section,
                                                              const char *what,
                                                              std::size_t chunk_prefetch,
                                                              std::uint64_t offset_bias = 0)
{
    (void)chunk_prefetch;
    if (section.decoded_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
    {
        throw std::runtime_error(std::string("decoded SPQR section is too large for memory: ") +
                                 what + " in " + path);
    }
    std::vector<char> bytes(static_cast<std::size_t>(section.decoded_size));
    const SectionEntryDisk physical_section =
        physical_section_entry(section, offset_bias, path, what);

    if (section.codec == static_cast<std::uint8_t>(SectionCodec::Raw))
    {
        if (section.encoded_size != section.decoded_size)
        {
            throw std::runtime_error(std::string("raw SPQR section size mismatch while reading ") +
                                     what + " in " + path);
        }
        if (!bytes.empty())
        {
            PreadFile file(path);
            file.read_exact(physical_section.offset, bytes.data(), bytes.size(), what);
        }
        return bytes;
    }

    if (section.codec == static_cast<std::uint8_t>(SectionCodec::Zstd))
    {
#if BF_HAVE_ZSTD
        if (section.encoded_size >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            throw std::runtime_error(std::string("encoded SPQR section is too large for memory: ") +
                                     what + " in " + path);
        }
        std::vector<char> encoded(static_cast<std::size_t>(section.encoded_size));
        if (!encoded.empty())
        {
            PreadFile file(path);
            file.read_exact(physical_section.offset, encoded.data(), encoded.size(), what);
        }
        if (!bytes.empty())
        {
            const std::size_t rc = ZSTD_decompressDCtx(
                reusable_zstd_dctx(), bytes.data(), bytes.size(), encoded.data(), encoded.size());
            if (ZSTD_isError(rc))
            {
                throw std::runtime_error(
                    std::string("failed while decompressing zstd SPQR section ") + what + " in " +
                    path + ": " + ZSTD_getErrorName(rc));
            }
            if (rc != bytes.size())
            {
                throw std::runtime_error(
                    std::string("zstd SPQR section size mismatch while reading ") + what + " in " +
                    path);
            }
        }
        return bytes;
#else
        throw std::runtime_error("zstd-compressed SPQR sections require zstd support: " + path);
#endif
    }

    if (section.codec == static_cast<std::uint8_t>(SectionCodec::ZstdChunked))
    {
#if BF_HAVE_ZSTD
        const std::shared_ptr<const ZstdChunkTableData> table =
            ZstdChunkedInputBuf::load_cached_chunk_table(path, physical_section);
        const std::shared_ptr<const PreadFile> file = std::make_shared<PreadFile>(path);
        std::vector<std::future<void>> futures;
        auto chunk_output = [&](const ZstdChunkEntryDisk &chunk)
        {
            if (chunk.decoded_offset > section.decoded_size ||
                chunk.decoded_size > section.decoded_size - chunk.decoded_offset)
            {
                throw std::runtime_error("zstd chunk decoded bounds exceed section size in " +
                                         path);
            }
            return bytes.data() + static_cast<std::size_t>(chunk.decoded_offset);
        };
        if (table->chunks.size() > 1)
        {
            futures.reserve(table->chunks.size());
            for (const ZstdChunkEntryDisk &chunk : table->chunks)
            {
                char *dst = chunk_output(chunk);
                futures.push_back(spqri_chunk_pool().submit(
                    [file, chunk, dst]()
                    { ZstdChunkedInputBuf::decompress_chunk_into_buffer(file, chunk, dst); }));
            }
            for (auto &future : futures)
                future.get();
        }
        else
        {
            for (const ZstdChunkEntryDisk &chunk : table->chunks)
            {
                char *dst = chunk_output(chunk);
                ZstdChunkedInputBuf::decompress_chunk_into_buffer(file, chunk, dst);
            }
        }
        return bytes;
#else
        throw std::runtime_error("chunked zstd SPQR sections require zstd support: " + path);
#endif
    }

    throw std::runtime_error(std::string("unsupported SPQR section codec while reading ") + what +
                             " in " + path);
}

static void
write_zstd_chunk_directory_payload(std::ostream &out,
                                   const std::vector<SectionChunkDirectoryRecord> &records)
{
    detail::write_scalar<std::uint32_t>(out, zstd_chunk_directory_magic);
    detail::write_scalar<std::uint32_t>(out, 1u);
    detail::write_scalar<std::uint64_t>(out, 0u);
    detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(records.size()));
    for (const SectionChunkDirectoryRecord &record : records)
    {
        detail::write_scalar<std::uint32_t>(out, record.section_id);
        detail::write_scalar<std::uint32_t>(out, 0u);
        detail::write_scalar<std::uint64_t>(out, record.section_offset);
        detail::write_scalar<std::uint64_t>(out, record.section_encoded_size);
        detail::write_scalar<std::uint64_t>(out, record.section_decoded_size);
        detail::write_scalar<std::uint64_t>(out, record.target_chunk_bytes);
        detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(record.chunks.size()));
        for (const ZstdChunkEntryDisk &chunk : record.chunks)
        {
            detail::write_scalar<std::uint64_t>(out, chunk.offset);
            detail::write_scalar<std::uint64_t>(out, chunk.encoded_size);
            detail::write_scalar<std::uint64_t>(out, chunk.decoded_offset);
            detail::write_scalar<std::uint64_t>(out, chunk.decoded_size);
        }
    }
}

static void preload_zstd_chunk_directory(const std::string &path,
                                         const std::vector<SectionEntryDisk> &sections,
                                         std::uint64_t offset_bias = 0,
                                         std::uint64_t legacy_offset_bias = 0)
{
#if BF_HAVE_ZSTD
    const SectionEntryDisk *directory = find_section(sections, section_id_zstd_chunk_directory);
    if (directory == nullptr)
        return;
    read_section_payload_from_file(
        path, *directory, "zstd chunk directory section", 1,
        [&](std::istream &in)
        {
            const std::uint32_t magic =
                detail::read_scalar<std::uint32_t>(in, "zstd chunk directory magic");
            if (magic != zstd_chunk_directory_magic)
            {
                throw std::runtime_error("invalid zstd chunk directory in " + path);
            }
            const std::uint32_t version =
                detail::read_scalar<std::uint32_t>(in, "zstd chunk directory version");
            if (version != 1u)
            {
                throw std::runtime_error("unsupported zstd chunk directory version in " + path);
            }
            (void)detail::read_scalar<std::uint64_t>(in, "zstd chunk directory flags");
            const std::uint32_t record_count = read_count(in, "zstd chunk directory records");
            constexpr std::uint64_t directory_header_size = 24u;
            constexpr std::uint64_t directory_record_prefix_size = 48u;
            constexpr std::uint64_t directory_chunk_entry_size = 32u;
            if (directory->decoded_size < directory_header_size ||
                static_cast<std::uint64_t>(record_count) >
                    (directory->decoded_size - directory_header_size) /
                        directory_record_prefix_size)
            {
                throw std::runtime_error(
                    "zstd chunk directory record table exceeds its section bounds in " + path);
            }
            std::uint64_t directory_consumed = directory_header_size;
            for (std::uint32_t i = 0; i < record_count; ++i)
            {
                if (directory_consumed > directory->decoded_size ||
                    directory->decoded_size - directory_consumed < directory_record_prefix_size)
                {
                    throw std::runtime_error(
                        "zstd chunk directory record exceeds its section bounds in " + path);
                }
                SectionEntryDisk section;
                section.id =
                    detail::read_scalar<std::uint32_t>(in, "zstd chunk directory section id");
                (void)detail::read_scalar<std::uint32_t>(in, "zstd chunk directory reserved");
                section.offset =
                    detail::read_scalar<std::uint64_t>(in, "zstd chunk directory section offset");
                if (legacy_offset_bias != 0 && section.offset >= legacy_offset_bias)
                    section.offset -= legacy_offset_bias;
                section.encoded_size = detail::read_scalar<std::uint64_t>(
                    in, "zstd chunk directory section encoded size");
                section.decoded_size = detail::read_scalar<std::uint64_t>(
                    in, "zstd chunk directory section decoded size");
                if (section.encoded_size >
                    std::numeric_limits<std::uint64_t>::max() - section.offset)
                {
                    throw std::runtime_error("zstd chunk directory section bounds overflow in " +
                                             path);
                }
                const std::uint64_t section_end = section.offset + section.encoded_size;
                ZstdChunkTableData table;
                table.target_chunk_bytes = detail::read_scalar<std::uint64_t>(
                    in, "zstd chunk directory target chunk bytes");
                const std::uint32_t chunk_count = read_count(in, "zstd chunk directory chunks");
                directory_consumed += directory_record_prefix_size;
                if (static_cast<std::uint64_t>(chunk_count) >
                    (directory->decoded_size - directory_consumed) / directory_chunk_entry_size)
                {
                    throw std::runtime_error(
                        "zstd chunk directory chunks exceed its section bounds in " + path);
                }
                table.chunks.reserve(chunk_count);

                std::uint64_t decoded_offset = 0;
                for (std::uint32_t j = 0; j < chunk_count; ++j)
                {
                    ZstdChunkEntryDisk chunk;
                    chunk.offset =
                        detail::read_scalar<std::uint64_t>(in, "zstd chunk directory chunk offset");
                    if (legacy_offset_bias != 0 && chunk.offset >= legacy_offset_bias)
                        chunk.offset -= legacy_offset_bias;
                    chunk.encoded_size = detail::read_scalar<std::uint64_t>(
                        in, "zstd chunk directory chunk encoded size");
                    chunk.decoded_offset = detail::read_scalar<std::uint64_t>(
                        in, "zstd chunk directory chunk decoded offset");
                    chunk.decoded_size = detail::read_scalar<std::uint64_t>(
                        in, "zstd chunk directory chunk decoded size");
                    if (chunk.encoded_size >
                        std::numeric_limits<std::uint64_t>::max() - chunk.offset)
                    {
                        throw std::runtime_error("zstd chunk directory chunk bounds overflow in " +
                                                 path);
                    }
                    const std::uint64_t chunk_end = chunk.offset + chunk.encoded_size;
                    if (chunk.offset < section.offset || chunk_end > section_end)
                    {
                        throw std::runtime_error(
                            "zstd chunk directory chunk is outside its section in " + path);
                    }
                    if (chunk.decoded_offset != decoded_offset)
                    {
                        throw std::runtime_error(
                            "zstd chunk directory decoded offsets are not contiguous in " + path);
                    }
                    if (chunk.decoded_size >
                        std::numeric_limits<std::uint64_t>::max() - decoded_offset)
                    {
                        throw std::runtime_error("zstd chunk directory decoded total overflow in " +
                                                 path);
                    }
                    decoded_offset += chunk.decoded_size;
                    table.chunks.push_back(chunk);
                    directory_consumed += directory_chunk_entry_size;
                }
                if (decoded_offset != section.decoded_size)
                {
                    throw std::runtime_error("zstd chunk directory decoded total mismatch in " +
                                             path);
                }

                const SectionEntryDisk *table_section = find_section(sections, section.id);
                if (table_section == nullptr || table_section->offset != section.offset ||
                    table_section->encoded_size != section.encoded_size ||
                    table_section->decoded_size != section.decoded_size ||
                    table_section->codec != static_cast<std::uint8_t>(SectionCodec::ZstdChunked))
                {
                    throw std::runtime_error(
                        "zstd chunk directory references an unknown section in " + path);
                }
                section.codec = table_section->codec;
                SectionEntryDisk physical_section = physical_section_entry(
                    section, offset_bias, path, "zstd chunk directory record");
                for (ZstdChunkEntryDisk &chunk : table.chunks)
                {
                    if (chunk.offset > std::numeric_limits<std::uint64_t>::max() - offset_bias)
                    {
                        throw std::runtime_error("zstd chunk physical offset overflow in " + path);
                    }
                    chunk.offset += offset_bias;
                }
                ZstdChunkedInputBuf::cache_chunk_table(path, physical_section, std::move(table));
            }
        },
        offset_bias);
#else
    (void)path;
    (void)sections;
    (void)offset_bias;
    (void)legacy_offset_bias;
#endif
}

void write_binary(std::ostream &out) const
{
    if (!runtime_indices_ready)
    {
        throw std::runtime_error("cannot write binary SPQR index before runtime indices are built");
    }
    out.write(binary_magic, 8);
    detail::write_scalar<std::uint32_t>(out, current_binary_version);
    detail::write_string(out, format_version);
    detail::write_string(out, format_url);
    detail::write_string(out, canonical_graph_profile(graph_view));
    write_columnar_sectioned_runtime_binary(out);
}

void read_sectioned_runtime_binary(std::istream &in, const std::string &path,
                                   const LoadOptions &options)
{
    const std::uint32_t magic = detail::read_scalar<std::uint32_t>(in, "sectioned runtime magic");
    if (magic != sectioned_runtime_magic)
    {
        throw std::runtime_error("invalid sectioned binary SPQR runtime in " + path);
    }
    const std::uint32_t version =
        detail::read_scalar<std::uint32_t>(in, "sectioned runtime version");
    if (version != 2u)
    {
        throw std::runtime_error("unsupported sectioned binary SPQR runtime version in " + path);
    }
    (void)detail::read_scalar<std::uint64_t>(in, "sectioned runtime flags");
    std::uint64_t table_offset = detail::read_scalar<std::uint64_t>(in, "section table offset");

    const std::uint64_t offset_bias = options.binary_file_offset_bias;
    const std::streampos header_position = in.tellg();
    if (header_position < 0)
    {
        throw std::runtime_error("cannot determine section table position while reading " + path);
    }
    const std::uint64_t header_end = static_cast<std::uint64_t>(header_position);
    std::uint64_t file_size = options.binary_logical_file_size;
    if (file_size == 0)
    {
        in.seekg(0, std::ios::end);
        const std::streampos end_position = in.tellg();
        if (end_position < 0)
        {
            throw std::runtime_error("cannot determine binary SPQR index size while reading " +
                                     path);
        }
        file_size = static_cast<std::uint64_t>(end_position);
    }

    constexpr std::uint64_t table_header_size = 16u;
    constexpr std::uint64_t section_entry_size = 40u;
    const auto table_fits = [&](std::uint64_t candidate)
    {
        return candidate >= header_end && candidate <= file_size &&
               file_size - candidate >= table_header_size &&
               candidate <= static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
    };
    const auto complete_table = [&](std::uint64_t candidate)
    {
        if (!table_fits(candidate))
            return false;
        const auto entry_bytes = file_size - candidate - table_header_size;
        if (entry_bytes % section_entry_size != 0)
            return false;
        seekg_u64(in, candidate, "embedded section table");
        return detail::read_scalar<std::uint32_t>(in, "section table magic") ==
                   section_table_magic &&
               detail::read_scalar<std::uint32_t>(in, "section table version") == 1u &&
               detail::read_scalar<std::uint64_t>(in, "section count") ==
                   entry_bytes / section_entry_size;
    };
    // Some parts of the index store offsets from the file start.
    // Prefer offsets from the section start when that table is complete
    std::uint64_t legacy_offset_bias = 0;
    if (offset_bias != 0 && table_offset >= offset_bias && !complete_table(table_offset) &&
        complete_table(table_offset - offset_bias))
    {
        legacy_offset_bias = offset_bias;
        table_offset -= offset_bias;
    }
    if (!table_fits(table_offset))
    {
        throw std::runtime_error("invalid binary SPQR section table bounds in " + path);
    }

    seekg_u64(in, table_offset, "section table");
    const std::uint32_t table_magic = detail::read_scalar<std::uint32_t>(in, "section table magic");
    if (table_magic != section_table_magic)
    {
        throw std::runtime_error("invalid binary SPQR section table in " + path);
    }
    const std::uint32_t table_version =
        detail::read_scalar<std::uint32_t>(in, "section table version");
    if (table_version != 1u)
    {
        throw std::runtime_error("unsupported binary SPQR section table version in " + path);
    }
    const std::uint64_t section_count64 = detail::read_scalar<std::uint64_t>(in, "section count");
    const std::uint64_t table_payload = file_size - table_offset - table_header_size;
    if (section_count64 > table_payload / section_entry_size)
    {
        throw std::runtime_error("binary SPQR section table exceeds the input file in " + path);
    }
    if (options.strict_linear_direct && section_count64 > current_strict_linear_section_count)
    {
        throw std::runtime_error("strict direct SPQR input has too many section-table entries in " +
                                 path);
    }
    if (options.strict_linear_direct && section_count64 * section_entry_size != table_payload)
    {
        throw std::runtime_error("strict direct SPQR section table has trailing data in " + path);
    }
    const std::uint32_t section_count =
        graph_index::require_spqr_count(section_count64, "binary SPQR section count");
    std::vector<SectionEntryDisk> sections;
    sections.reserve(section_count);
    for (std::uint32_t i = 0; i < section_count; ++i)
    {
        SectionEntryDisk section = read_section_entry(in);
        if (legacy_offset_bias != 0)
        {
            if (section.offset < legacy_offset_bias + header_end ||
                section.offset - legacy_offset_bias > table_offset ||
                section.encoded_size > table_offset - (section.offset - legacy_offset_bias))
            {
                throw std::runtime_error("invalid legacy embedded SPQR section bounds in " + path);
            }
            section.offset -= legacy_offset_bias;
        }
        if (section.offset > file_size || section.encoded_size > file_size - section.offset)
        {
            throw std::runtime_error("binary SPQR section lies outside the input file in " + path);
        }
        if (options.strict_linear_direct)
        {
            if (!is_current_strict_linear_section_id(section.id))
            {
                throw std::runtime_error("strict direct SPQR input has an unknown section id in " +
                                         path);
            }
            if (section.offset < header_end || section.offset > table_offset ||
                section.encoded_size > table_offset - section.offset)
            {
                throw std::runtime_error(
                    "strict direct SPQR section overlaps the header or table in " + path);
            }
            const std::uint64_t section_end = section.offset + section.encoded_size;
            for (const SectionEntryDisk &previous : sections)
            {
                const std::uint64_t previous_end = previous.offset + previous.encoded_size;
                if (previous.id == section.id ||
                    (section.offset < previous_end && previous.offset < section_end))
                {
                    throw std::runtime_error("strict direct SPQR section table has duplicate or "
                                             "overlapping entries in " +
                                             path);
                }
            }
        }
        sections.push_back(section);
    }

    read_columnar_runtime_binary(path, sections, options, legacy_offset_bias);
}

void read_binary(std::istream &in, const std::string &path,
                 const LoadOptions &options = LoadOptions{})
{
    char magic[8] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, binary_magic, sizeof(magic)) != 0)
    {
        throw std::runtime_error("not a BubbleFinder binary SPQR index: " + path);
    }
    const std::uint32_t version = detail::read_scalar<std::uint32_t>(in, "version");
    if (version != current_binary_version)
    {
        throw std::runtime_error("unsupported binary SPQR index version in " + path);
    }
    const auto input_size = options.binary_logical_file_size;
    format_version = detail::read_string(in, "format version", input_size);
    format_url = detail::read_string(in, "format url", input_size);
    graph_view = canonical_graph_profile(detail::read_string(in, "graph view", input_size));
    read_sectioned_runtime_binary(in, path, options);
}

template <typename T, std::size_t Size>
static constexpr bool direct_record_size =
    std::is_standard_layout<T>::value && std::is_trivially_copyable<T>::value && sizeof(T) == Size;

static_assert(direct_record_size<GraphEdgeRecord, 8u>,
              "GraphEdgeRecord must remain an eight-byte direct-readable record");
static_assert(direct_record_size<SnarlReadyComponentEdgeRecord, 16u>,
              "SnarlReadyComponentEdgeRecord must remain a 16-byte direct-readable record");
static_assert(direct_record_size<SnarlReadyBlockRecord, 24u>,
              "SnarlReadyBlockRecord must remain a 24-byte direct-readable record");
static_assert(direct_record_size<SnarlReadyCutRecord, 32u>,
              "SnarlReadyCutRecord must remain a 32-byte direct-readable record");
static_assert(direct_record_size<SnarlReadyCutIncidenceRecord, 8u>,
              "SnarlReadyCutIncidenceRecord must remain an eight-byte direct-readable record");
static_assert(direct_record_size<HaplotypePathRecord, 48u>,
              "HaplotypePathRecord must remain a compact direct-readable record");
static_assert(direct_record_size<HaplotypeStepRecord, 8u>,
              "HaplotypeStepRecord must remain an eight-byte direct-readable record");
static_assert(direct_record_size<SlimBlockRecord, 32u>,
              "SlimBlockRecord must remain a 32-byte direct-readable record");
static_assert(direct_record_size<SlimVirtualEdgeRecord, 16u>,
              "SlimVirtualEdgeRecord must remain a 16-byte direct-readable record");
static_assert(direct_record_size<MacroCacheNodeRecord, 32u>,
              "MacroCacheNodeRecord must match the SP-compress C node layout");
static_assert(direct_record_size<MacroCacheCoreEdgeRecord, 16u>,
              "MacroCacheCoreEdgeRecord must match the SP-compress C core-edge layout");
static_assert(direct_record_size<MacroCacheSkeletonEdgeRecord, 24u>,
              "MacroCacheSkeletonEdgeRecord must match the Rust skeleton-edge C layout");
static_assert(direct_record_size<MacroCacheBlockRecord, 304u>,
              "MacroCacheBlockRecord must remain a 304-byte direct-readable record");

// read and write the flat record arrays in .spqri sections

static void write_raw_bytes(std::ostream &out, const void *data, std::size_t bytes)
{
    const char *p = static_cast<const char *>(data);
    while (bytes != 0)
    {
        const std::size_t chunk =
            std::min<std::size_t>(bytes, static_cast<std::size_t>(1ull << 30));
        out.write(p, static_cast<std::streamsize>(chunk));
        if (!out)
            throw std::runtime_error("failed while writing binary SPQR index data");
        p += chunk;
        bytes -= chunk;
    }
}

static void read_raw_bytes(std::istream &in, void *data, std::size_t bytes, const char *what)
{
    char *p = static_cast<char *>(data);
    while (bytes != 0)
    {
        const std::size_t chunk =
            std::min<std::size_t>(bytes, static_cast<std::size_t>(1ull << 30));
        in.read(p, static_cast<std::streamsize>(chunk));
        if (!in)
            throw std::runtime_error(std::string("truncated binary SPQR index data: ") + what);
        p += chunk;
        bytes -= chunk;
    }
}

template <typename T>
static void write_trivial_vector64(std::ostream &out, const std::vector<T> &values)
{
    static_assert(std::is_trivially_copyable<T>::value,
                  "binary SPQR vectors require trivially-copyable records");
    detail::write_scalar<std::uint64_t>(out, values.size());
    if (!values.empty())
    {
        write_raw_bytes(out, values.data(), values.size() * sizeof(T));
    }
}

template <typename T>
static void read_trivial_vector64(std::istream &in, std::vector<T> &values, const char *what)
{
    static_assert(std::is_trivially_copyable<T>::value,
                  "binary SPQR vectors require trivially-copyable records");
    const std::uint64_t count64 = detail::read_scalar<std::uint64_t>(in, what);
    if (count64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(T)))
    {
        throw std::runtime_error(std::string("binary SPQR vector too large: ") + what);
    }
    values.resize(static_cast<std::size_t>(count64));
    if (!values.empty())
    {
        read_raw_bytes(in, values.data(), values.size() * sizeof(T), what);
    }
}

template <typename Record, typename FillFn>
static void write_compact_records(std::ostream &out, std::uint64_t count, FillFn fill)
{
    detail::write_scalar<std::uint64_t>(out, count);
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t records_per_chunk = std::max<std::size_t>(1, target_bytes / sizeof(Record));
    std::vector<Record> buffer;
    buffer.reserve(records_per_chunk);
    for (std::uint64_t base = 0; base < count;)
    {
        const std::size_t n =
            static_cast<std::size_t>(std::min<std::uint64_t>(records_per_chunk, count - base));
        buffer.clear();
        for (std::size_t i = 0; i < n; ++i)
        {
            buffer.push_back(fill(static_cast<std::uint32_t>(base + i)));
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(Record));
        base += n;
    }
}

struct NodeRemapTable
{
    bool identity = false;
    std::uint32_t identity_size = 0;
    std::vector<std::uint32_t> table;
};

NodeRemapTable build_node_remap_table() const
{
    NodeRemapTable remap;
    const std::uint32_t n = graph_node_count();
    const bool compact_string_names = node_names.empty() && graph_node_string_names.size() == n;
    if (compact_string_names)
    {
        for (std::uint32_t i = 0; i < n; ++i)
        {
            if (graph_node_string_names[i].first != i)
            {
                throw std::runtime_error("SPQR compact index graph node table is not ordered");
            }
        }
    }
    if (has_compact_numeric_graph_node_names() || compact_string_names)
    {
        if (node_names.empty())
        {
            remap.identity = true;
            remap.identity_size = n;
            return remap;
        }

        remap.table.assign(n, invalid_id);
        for (std::uint32_t compact = 0; compact < node_names.size(); ++compact)
        {
            const std::uint32_t old = node_names[compact];
            if (old >= remap.table.size())
            {
                throw std::runtime_error("SPQR compact index graph node id out of range");
            }
            if (remap.table[old] != invalid_id)
            {
                throw std::runtime_error(
                    "SPQR compact index graph node table contains duplicate ids");
            }
            remap.table[old] = compact;
        }
        return remap;
    }

    remap.table.assign(strings.size(), invalid_id);
    for (std::uint32_t compact = 0; compact < node_names.size(); ++compact)
    {
        const std::uint32_t old = node_names[compact];
        if (old >= remap.table.size())
        {
            throw std::runtime_error("SPQR index graph node name id out of range");
        }
        if (remap.table[old] != invalid_id)
        {
            throw std::runtime_error("SPQR index graph node table contains duplicate names");
        }
        remap.table[old] = compact;
    }
    return remap;
}

static std::uint32_t remap_graph_node_id(const NodeRemapTable &node_remap, std::uint32_t old,
                                         const char *what)
{
    if (node_remap.identity)
    {
        if (old == invalid_id || old >= node_remap.identity_size)
        {
            throw std::runtime_error(
                std::string("SPQR compact index cannot remap graph node id: ") + what);
        }
        return old;
    }
    if (old == invalid_id || old >= node_remap.table.size() || node_remap.table[old] == invalid_id)
    {
        throw std::runtime_error(std::string("SPQR compact index cannot remap graph node id ") +
                                 std::to_string(old) + " for " + what);
    }
    return node_remap.table[old];
}

static void increment_graph_node_degree(std::uint32_t &value, const char *what)
{
    if (value == std::numeric_limits<std::uint32_t>::max())
    {
        throw std::runtime_error(std::string("SPQR graph node degree overflow while writing ") +
                                 what);
    }
    ++value;
}

#if defined(__GNUC__) || defined(__clang__)
static bool atomic_increment_graph_node_degree(std::uint32_t &value)
{
    std::uint32_t old = __atomic_load_n(&value, __ATOMIC_RELAXED);
    while (old != std::numeric_limits<std::uint32_t>::max())
    {
        const std::uint32_t next = old + 1u;
        if (__atomic_compare_exchange_n(&value, &old, next, true, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED))
        {
            return true;
        }
    }
    return false;
}
#endif

template <typename EdgeAt>
void count_compact_graph_node_degrees(std::vector<std::uint32_t> &in,
                                      std::vector<std::uint32_t> &out, std::uint64_t edge_count,
                                      EdgeAt &&edge_at, const NodeRemapTable &node_remap,
                                      const char *what) const
{
#if defined(__GNUC__) || defined(__clang__)
    if (edge_count >= (1ull << 20) && spqri_chunk_worker_count() > 1)
    {
        std::atomic<bool> overflow{false};
        for_each_spqri_chunk(edge_count, 1ull << 18,
                             [&](std::size_t, std::uint64_t begin, std::uint64_t end)
                             {
                                 if (overflow.load(std::memory_order_relaxed))
                                     return;
                                 for (std::uint64_t i = begin; i < end; ++i)
                                 {
                                     const auto edge = edge_at(i);
                                     const std::uint32_t src =
                                         remap_graph_node_id(node_remap, edge.src, what);
                                     const std::uint32_t dst =
                                         remap_graph_node_id(node_remap, edge.dst, what);
                                     if (!atomic_increment_graph_node_degree(out[src]) ||
                                         !atomic_increment_graph_node_degree(in[dst]))
                                     {
                                         overflow.store(true, std::memory_order_relaxed);
                                         return;
                                     }
                                 }
                             });
        if (overflow.load(std::memory_order_relaxed))
        {
            throw std::runtime_error("SPQR graph node degree overflow while writing degree table");
        }
        return;
    }
#endif

    for (std::uint64_t i = 0; i < edge_count; ++i)
    {
        const auto edge = edge_at(i);
        const std::uint32_t src = remap_graph_node_id(node_remap, edge.src, what);
        const std::uint32_t dst = remap_graph_node_id(node_remap, edge.dst, what);
        increment_graph_node_degree(out[src], "out-degree");
        increment_graph_node_degree(in[dst], "in-degree");
    }
}

std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>
build_compact_graph_node_degree_vectors(const NodeRemapTable &node_remap) const
{
    const std::uint32_t graph_nodes = graph_node_count();
    if (graph_node_in_degrees.size() == graph_nodes && graph_node_out_degrees.size() == graph_nodes)
    {
        return {graph_node_in_degrees, graph_node_out_degrees};
    }
    if (!graph_node_in_degrees.empty() || !graph_node_out_degrees.empty())
    {
        throw std::runtime_error("SPQR compact index graph node degree table has wrong size");
    }

    std::vector<std::uint32_t> in(graph_nodes, 0);
    std::vector<std::uint32_t> out(graph_nodes, 0);

    if (!graph_edges.empty())
    {
        count_compact_graph_node_degrees(
            in, out, graph_edges.size(), [&](std::uint64_t i) -> GraphEdgeRecord
            { return graph_edges[static_cast<std::size_t>(i)]; }, node_remap,
            "graph-edge endpoint");
        return {std::move(in), std::move(out)};
    }

    const std::uint32_t real_edges_n = real_edge_count();
    if (real_edges_n == 0u && graph_edge_count_hint == 0u)
    {
        return {std::move(in), std::move(out)};
    }
    if (graph_profile_is_oriented_double(graph_view) && graph_edge_count_hint != 0u &&
        static_cast<std::uint64_t>(real_edges_n) == graph_edge_count_hint)
    {
        count_compact_graph_node_degrees(
            in, out, real_edges_n,
            [&](std::uint64_t i) { return real_edge_endpoint_at(static_cast<std::uint32_t>(i)); },
            node_remap, "real-edge endpoint");
        return {std::move(in), std::move(out)};
    }

    return {};
}

template <typename T, typename BuildFn>
static void write_prepared_record_chunks(std::ostream &out, std::size_t total,
                                         std::size_t per_chunk, BuildFn &&build_chunk)
{
    static_assert(std::is_trivially_copyable<T>::value,
                  "prepared SPQR chunks require plain records");
    if (total == 0)
        return;
    per_chunk = std::max<std::size_t>(1, per_chunk);
    const std::size_t window = std::min<std::size_t>(spqri_chunk_worker_count(), 4u);
    if (window <= 1 || total <= per_chunk)
    {
        for (std::size_t base = 0; base < total;)
        {
            const std::size_t n = std::min(per_chunk, total - base);
            std::vector<T> chunk = build_chunk(base, base + n);
            if (!chunk.empty())
            {
                write_raw_bytes(out, chunk.data(), chunk.size() * sizeof(T));
            }
            base += n;
        }
        return;
    }

    std::deque<std::future<std::vector<T>>> pending;
    std::size_t submitted = 0;
    std::exception_ptr first_error;
    auto submit_more = [&]()
    {
        while (submitted < total && pending.size() < window)
        {
            const std::size_t base = submitted;
            const std::size_t n = std::min(per_chunk, total - base);
            pending.push_back(spqri_chunk_pool().submit([base, n, &build_chunk]()
                                                        { return build_chunk(base, base + n); }));
            submitted += n;
        }
    };

    submit_more();
    while (!pending.empty())
    {
        std::future<std::vector<T>> next = std::move(pending.front());
        pending.pop_front();
        try
        {
            std::vector<T> chunk = next.get();
            if (!first_error && !chunk.empty())
            {
                write_raw_bytes(out, chunk.data(), chunk.size() * sizeof(T));
            }
        }
        catch (...)
        {
            if (!first_error)
                first_error = std::current_exception();
        }
        if (!first_error)
            submit_more();
    }
    if (first_error)
        std::rethrow_exception(first_error);
}

static void write_mapped_u32_vector(std::ostream &out, const std::vector<std::uint32_t> &src,
                                    const NodeRemapTable &node_remap, const char *what)
{
    detail::write_scalar<std::uint64_t>(out, src.size());
    if (node_remap.identity)
    {
        if (!src.empty())
        {
            write_raw_bytes(out, src.data(), src.size() * sizeof(std::uint32_t));
        }
        return;
    }
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t values_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(std::uint32_t));
    if (src.size() >= values_per_chunk * 2u && spqri_chunk_worker_count() > 1)
    {
        write_prepared_record_chunks<std::uint32_t>(
            out, src.size(), values_per_chunk,
            [&](std::size_t begin, std::size_t end)
            {
                std::vector<std::uint32_t> buffer;
                buffer.reserve(end - begin);
                for (std::size_t i = begin; i < end; ++i)
                {
                    buffer.push_back(remap_graph_node_id(node_remap, src[i], what));
                }
                return buffer;
            });
        return;
    }
    std::vector<std::uint32_t> buffer;
    buffer.reserve(values_per_chunk);
    for (std::size_t base = 0; base < src.size();)
    {
        const std::size_t n = std::min(values_per_chunk, src.size() - base);
        buffer.clear();
        for (std::size_t i = 0; i < n; ++i)
        {
            buffer.push_back(remap_graph_node_id(node_remap, src[base + i], what));
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(std::uint32_t));
        base += n;
    }
}

static void write_remapped_edge_records(std::ostream &out, const std::vector<GraphEdgeRecord> &src,
                                        const NodeRemapTable &node_remap, const char *what)
{
    detail::write_scalar<std::uint64_t>(out, src.size());
    if (node_remap.identity)
    {
        if (!src.empty())
        {
            write_raw_bytes(out, src.data(), src.size() * sizeof(GraphEdgeRecord));
        }
        return;
    }
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t records_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(GraphEdgeRecord));
    if (src.size() >= records_per_chunk * 2u && spqri_chunk_worker_count() > 1)
    {
        write_prepared_record_chunks<GraphEdgeRecord>(
            out, src.size(), records_per_chunk,
            [&](std::size_t begin, std::size_t end)
            {
                std::vector<GraphEdgeRecord> buffer;
                buffer.reserve(end - begin);
                for (std::size_t i = begin; i < end; ++i)
                {
                    const auto &edge = src[i];
                    buffer.push_back(
                        GraphEdgeRecord{remap_graph_node_id(node_remap, edge.src, what),
                                        remap_graph_node_id(node_remap, edge.dst, what)});
                }
                return buffer;
            });
        return;
    }
    std::vector<GraphEdgeRecord> buffer;
    buffer.reserve(records_per_chunk);
    for (std::size_t base = 0; base < src.size();)
    {
        const std::size_t n = std::min(records_per_chunk, src.size() - base);
        buffer.clear();
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto &edge = src[base + i];
            buffer.push_back(GraphEdgeRecord{remap_graph_node_id(node_remap, edge.src, what),
                                             remap_graph_node_id(node_remap, edge.dst, what)});
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(GraphEdgeRecord));
        base += n;
    }
}

void write_compact_block_hashes(std::ostream &out, const NodeRemapTable &node_remap) const
{
    const std::uint32_t count = block_count();
    if (node_remap.identity && block_node_hashes.size() == count)
    {
        write_u64_vector(out, block_node_hashes);
        return;
    }
    detail::write_scalar<std::uint64_t>(out, count);
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t values_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(std::uint64_t));
    auto build_hash_chunk = [&](std::size_t begin, std::size_t end)
    {
        if (begin > end || end > count)
        {
            throw std::runtime_error("SPQR block-hash chunk range is invalid");
        }
        std::vector<std::uint64_t> hashes;
        hashes.reserve(end - begin);
        std::vector<std::uint32_t> names;
        for (std::size_t ordinal = begin; ordinal < end; ++ordinal)
        {
            const std::uint32_t bi = static_cast<std::uint32_t>(ordinal);
            const auto block = block_at(bi);
            names.clear();
            names.reserve(block.node_end - block.node_begin);
            for (std::uint32_t i = block.node_begin; i < block.node_end; ++i)
            {
                if (i >= block_nodes.size())
                {
                    throw std::runtime_error("SPQR compact index block node range out of bounds");
                }
                names.push_back(remap_graph_node_id(node_remap, block_nodes[i], "block node hash"));
            }
            std::sort(names.begin(), names.end());
            hashes.push_back(hash_sorted_name_set(names));
        }
        return hashes;
    };
    if (count >= values_per_chunk * 2u && spqri_chunk_worker_count() > 1)
    {
        write_prepared_record_chunks<std::uint64_t>(out, count, values_per_chunk, build_hash_chunk);
        return;
    }
    std::vector<std::uint64_t> hashes;
    hashes.reserve(values_per_chunk);
    for (std::uint32_t base = 0; base < count;)
    {
        const std::size_t n = std::min<std::size_t>(values_per_chunk, count - base);
        hashes = build_hash_chunk(base, static_cast<std::size_t>(base) + n);
        write_raw_bytes(out, hashes.data(), hashes.size() * sizeof(std::uint64_t));
        base += static_cast<std::uint32_t>(n);
    }
}

std::vector<GraphEdgeRecord>
build_compact_graph_edge_records(const NodeRemapTable &node_remap) const
{
    std::vector<GraphEdgeRecord> compact(graph_edges.size());
    if (compact.empty())
        return compact;
    auto fill_range = [&](std::uint64_t begin, std::uint64_t end)
    {
        for (std::uint64_t i = begin; i < end; ++i)
        {
            const auto &edge = graph_edges[static_cast<std::size_t>(i)];
            compact[static_cast<std::size_t>(i)] =
                GraphEdgeRecord{remap_graph_node_id(node_remap, edge.src, "graph-edge endpoint"),
                                remap_graph_node_id(node_remap, edge.dst, "graph-edge endpoint")};
        }
    };
    if (compact.size() >= (1ull << 20) && spqri_chunk_worker_count() > 1)
    {
        for_each_spqri_chunk(compact.size(), 1ull << 18,
                             [&](std::size_t, std::uint64_t begin, std::uint64_t end)
                             { fill_range(begin, end); });
    }
    else
    {
        fill_range(0, compact.size());
    }
    return compact;
}

void write_graph_edge_tables_binary(
    std::ostream &out, const NodeRemapTable *precomputed_node_remap = nullptr,
    const std::vector<GraphEdgeRecord> *compact_edges = nullptr) const
{
    detail::write_scalar<std::uint32_t>(out, graph_edge_tables_magic);
    detail::write_scalar<std::uint32_t>(out, 1u);

    NodeRemapTable owned_node_remap;
    if (precomputed_node_remap == nullptr)
    {
        owned_node_remap = build_node_remap_table();
        precomputed_node_remap = &owned_node_remap;
    }
    const auto &node_remap = *precomputed_node_remap;
    if (compact_edges != nullptr)
    {
        write_trivial_vector64(out, *compact_edges);
    }
    else
    {
        write_remapped_edge_records(out, graph_edges, node_remap, "graph-edge endpoints");
    }
    write_u8_vector(out, graph_edge_type_pairs);
    write_u8_vector(out, graph_edge_multi_flags);
}

void read_graph_edge_tables_binary(std::istream &in, const std::string &path,
                                   std::uint32_t expected_count)
{
    const std::uint32_t magic = detail::read_scalar<std::uint32_t>(in, "graph-edge table magic");
    if (magic != graph_edge_tables_magic)
    {
        throw std::runtime_error("invalid binary SPQR graph-edge table section in " + path);
    }
    const std::uint32_t version =
        detail::read_scalar<std::uint32_t>(in, "graph-edge table version");
    if (version != 1u)
    {
        throw std::runtime_error("unsupported binary SPQR graph-edge table version in " + path);
    }

    const std::uint32_t count = read_count(in, "graph-edge table records");
    if (expected_count != 0u && count != expected_count)
    {
        throw std::runtime_error("binary SPQR graph-edge table count mismatch in " + path);
    }
    graph_edges.resize(count);
    if (!graph_edges.empty())
    {
        read_raw_bytes(in, graph_edges.data(), graph_edges.size() * sizeof(GraphEdgeRecord),
                       "graph-edge table records payload");
    }
    graph_edge_count_hint = 0;
    read_u8_vector(in, graph_edge_type_pairs, "graph-edge table endpoint type index");
    read_u8_vector(in, graph_edge_multi_flags, "graph-edge table multi-link flags");

    if (!graph_edge_type_pairs.empty() && graph_edge_type_pairs.size() != graph_edges.size())
    {
        throw std::runtime_error("binary SPQR graph-edge table has wrong endpoint type count in " +
                                 path);
    }
    if (!graph_edge_multi_flags.empty() && graph_edge_multi_flags.size() != graph_edges.size())
    {
        throw std::runtime_error(
            "binary SPQR graph-edge table has wrong multi-link flag count in " + path);
    }
}

void read_graph_edge_tables_section(std::istream &in, const std::string &path,
                                    const SectionEntryDisk &section, std::uint32_t expected_count,
                                    std::uint64_t offset_bias = 0)
{
    (void)in;
    const SectionEntryDisk physical_section =
        physical_section_entry(section, offset_bias, path, "SPQR graph-edge table section");
    if (section.codec == static_cast<std::uint8_t>(SectionCodec::Raw))
    {
        if (section.encoded_size != section.decoded_size)
        {
            throw std::runtime_error("raw SPQR graph-edge table section size mismatch in " + path);
        }
        RawSectionInputBuf raw_buf(path, physical_section.offset, section.encoded_size,
                                   "raw SPQR graph-edge table section");
        std::istream section_in(&raw_buf);
        read_graph_edge_tables_binary(section_in, path, expected_count);
        if (raw_buf.consumed() != section.encoded_size)
        {
            throw std::runtime_error("raw SPQR graph-edge table section size mismatch in " + path);
        }
    }
    else if (section.codec == static_cast<std::uint8_t>(SectionCodec::Zstd))
    {
#if BF_HAVE_ZSTD
        seekg_u64(in, physical_section.offset, "SPQR graph-edge table section");
        ZstdInputBuf zstd_buf(in, section.encoded_size, section.decoded_size);
        std::istream section_in(&zstd_buf);
        read_graph_edge_tables_binary(section_in, path, expected_count);
        drain_stream(section_in, "zstd SPQR graph-edge table section", path);
        if (zstd_buf.decoded_bytes() != section.decoded_size)
        {
            throw std::runtime_error("zstd SPQR graph-edge table section size mismatch in " + path);
        }
#else
        throw std::runtime_error("zstd-compressed SPQR sections require zstd support: " + path);
#endif
    }
    else if (section.codec == static_cast<std::uint8_t>(SectionCodec::ZstdChunked))
    {
#if BF_HAVE_ZSTD
        ZstdChunkedInputBuf zstd_buf(path, physical_section, selected_zstd_chunk_prefetch());
        std::istream section_in(&zstd_buf);
        read_graph_edge_tables_binary(section_in, path, expected_count);
        drain_stream(section_in, "chunked zstd SPQR graph-edge table section", path);
        if (zstd_buf.decoded_bytes() != section.decoded_size)
        {
            throw std::runtime_error(
                "chunked zstd SPQR graph-edge table section size mismatch in " + path);
        }
#else
        throw std::runtime_error("chunked zstd SPQR sections require zstd support: " + path);
#endif
    }
    else
    {
        throw std::runtime_error("unsupported SPQR graph-edge table section codec in " + path);
    }
}

void take_graph_edge_tables(IndexedSpqrTree &src)
{
    graph_edges = std::move(src.graph_edges);
    graph_edge_type_pairs = std::move(src.graph_edge_type_pairs);
    graph_edge_multi_flags = std::move(src.graph_edge_multi_flags);
    graph_edge_count_hint = 0;
}

static IndexedSpqrTree load_graph_edge_tables_section_from_file(const std::string &path,
                                                                const SectionEntryDisk &section,
                                                                std::uint64_t offset_bias = 0)
{
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot open binary SPQR index: " + path);
    }
    IndexedSpqrTree tmp;
    tmp.read_graph_edge_tables_section(in, path, section, 0, offset_bias);
    return tmp;
}

struct GraphComponentsPayload
{
    std::uint32_t node_count = 0;
    std::uint32_t edge_count = 0;
    std::uint32_t flags = 0;
    std::vector<GraphComponentRecord> records;
    std::vector<std::uint32_t> nodes;
    std::vector<std::uint32_t> edges;
};

static std::uint32_t find_component_root_atomic(std::vector<std::uint32_t> &parent,
                                                std::uint32_t node)
{
    std::uint32_t next = __atomic_load_n(&parent[node], __ATOMIC_RELAXED);
    while (next != node)
    {
        const std::uint32_t grandparent = __atomic_load_n(&parent[next], __ATOMIC_RELAXED);
        if (grandparent != next)
        {
            std::uint32_t expected = next;
            __atomic_compare_exchange_n(&parent[node], &expected, grandparent, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        }
        node = next;
        next = grandparent;
    }
    return node;
}

static void unite_components_atomic(std::vector<std::uint32_t> &parent, std::uint32_t a,
                                    std::uint32_t b)
{
    while (true)
    {
        std::uint32_t ra = find_component_root_atomic(parent, a);
        std::uint32_t rb = find_component_root_atomic(parent, b);
        if (ra == rb)
            return;
        if (ra < rb)
            std::swap(ra, rb);
        std::uint32_t expected = ra;
        if (__atomic_compare_exchange_n(&parent[ra], &expected, rb, false, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED))
        {
            return;
        }
    }
}

GraphComponentsPayload
build_graph_components_payload(const NodeRemapTable &node_remap,
                               const std::vector<GraphEdgeRecord> *compact_edges = nullptr) const
{
    const std::uint32_t node_count = graph_node_count();
    const std::uint32_t edge_count =
        graph_index::require_spqr_count_size(graph_edges.size(), "graph component edge count");
    if (compact_edges != nullptr && compact_edges->size() != graph_edges.size())
    {
        throw std::runtime_error("SPQR compact graph-edge table has wrong size");
    }

    const bool parallel_components =
        spqri_chunk_worker_count() > 1u && node_count >= 1000000u && edge_count >= 8000000u;
    std::vector<std::uint32_t> parent(node_count);
    std::vector<std::uint8_t> rank(parallel_components ? 0u : node_count, 0u);
    std::iota(parent.begin(), parent.end(), 0u);

    auto find_root = [&](std::uint32_t v)
    {
        std::uint32_t root = v;
        while (parent[root] != root)
            root = parent[root];
        while (parent[v] != v)
        {
            const std::uint32_t next = parent[v];
            parent[v] = root;
            v = next;
        }
        return root;
    };
    auto unite = [&](std::uint32_t a, std::uint32_t b)
    {
        std::uint32_t ra = find_root(a);
        std::uint32_t rb = find_root(b);
        if (ra == rb)
            return;
        if (rank[ra] < rank[rb])
            std::swap(ra, rb);
        parent[rb] = ra;
        if (rank[ra] == rank[rb])
            ++rank[ra];
    };
    auto compact_edge_at = [&](std::uint32_t edge_id) -> GraphEdgeRecord
    {
        if (compact_edges != nullptr)
            return (*compact_edges)[edge_id];
        const auto &edge = graph_edges[edge_id];
        return GraphEdgeRecord{remap_graph_node_id(node_remap, edge.src, "graph component src"),
                               remap_graph_node_id(node_remap, edge.dst, "graph component dst")};
    };

    if (parallel_components)
    {
        for_each_spqri_chunk(edge_count, 1000000u,
                             [&](std::size_t, std::size_t begin, std::size_t end)
                             {
                                 for (std::size_t edge_id = begin; edge_id < end; ++edge_id)
                                 {
                                     const GraphEdgeRecord edge =
                                         compact_edge_at(static_cast<std::uint32_t>(edge_id));
                                     unite_components_atomic(parent, edge.src, edge.dst);
                                 }
                             });
        for_each_spqri_chunk(node_count, 1000000u,
                             [&](std::size_t, std::size_t begin, std::size_t end)
                             {
                                 for (std::size_t node = begin; node < end; ++node)
                                 {
                                     const std::uint32_t root = find_component_root_atomic(
                                         parent, static_cast<std::uint32_t>(node));
                                     __atomic_store_n(&parent[node], root, __ATOMIC_RELAXED);
                                 }
                             });
    }
    else
    {
        for (std::uint32_t edge_id = 0; edge_id < edge_count; ++edge_id)
        {
            const GraphEdgeRecord edge = compact_edge_at(edge_id);
            unite(edge.src, edge.dst);
        }
    }

    std::vector<std::uint32_t> root_to_component(node_count, invalid_id);
    std::vector<std::uint32_t> node_component(node_count, invalid_id);
    std::uint32_t component_count = 0;
    for (std::uint32_t node = 0; node < node_count; ++node)
    {
        const std::uint32_t root = parallel_components ? parent[node] : find_root(node);
        std::uint32_t &comp = root_to_component[root];
        if (comp == invalid_id)
            comp = component_count++;
        node_component[node] = comp;
    }

    std::vector<GraphComponentRecord> records(component_count);
    for (std::uint32_t node = 0; node < node_count; ++node)
    {
        ++records[node_component[node]].node_end;
    }
    for (std::uint32_t edge_id = 0; edge_id < edge_count; ++edge_id)
    {
        const GraphEdgeRecord edge = compact_edge_at(edge_id);
        ++records[node_component[edge.src]].edge_end;
    }

    std::uint32_t node_begin = 0;
    std::uint32_t edge_begin = 0;
    for (auto &rec : records)
    {
        const std::uint32_t node_count_in_component = rec.node_end;
        const std::uint32_t edge_count_in_component = rec.edge_end;
        rec.node_begin = node_begin;
        rec.node_end = node_begin + node_count_in_component;
        rec.edge_begin = edge_begin;
        rec.edge_end = edge_begin + edge_count_in_component;
        node_begin = rec.node_end;
        edge_begin = rec.edge_end;
    }

    bool nodes_identity = true;
    for (std::uint32_t node = 0; node < node_count; ++node)
    {
        const auto &rec = records[node_component[node]];
        if (node < rec.node_begin || node >= rec.node_end)
        {
            nodes_identity = false;
            break;
        }
    }

    bool edges_identity = true;
    for (std::uint32_t edge_id = 0; edge_id < edge_count; ++edge_id)
    {
        const GraphEdgeRecord edge = compact_edge_at(edge_id);
        const auto &rec = records[node_component[edge.src]];
        if (edge_id < rec.edge_begin || edge_id >= rec.edge_end)
        {
            edges_identity = false;
            break;
        }
    }

    std::vector<std::uint32_t> nodes;
    std::vector<std::uint32_t> edges;
    if (!nodes_identity || !edges_identity)
    {
        std::vector<std::uint32_t> node_cursor(component_count);
        std::vector<std::uint32_t> edge_cursor(component_count);
        for (std::uint32_t comp = 0; comp < component_count; ++comp)
        {
            node_cursor[comp] = records[comp].node_begin;
            edge_cursor[comp] = records[comp].edge_begin;
        }

        if (!nodes_identity)
        {
            nodes.resize(node_count);
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                nodes[node_cursor[node_component[node]]++] = node;
            }
        }

        if (!edges_identity)
        {
            edges.resize(edge_count);
            for (std::uint32_t edge_id = 0; edge_id < edge_count; ++edge_id)
            {
                const GraphEdgeRecord edge = compact_edge_at(edge_id);
                edges[edge_cursor[node_component[edge.src]]++] = edge_id;
            }
        }
    }

    std::uint32_t flags = 0;
    if (nodes_identity)
        flags |= graph_component_nodes_identity_flag;
    if (edges_identity)
        flags |= graph_component_edges_identity_flag;

    GraphComponentsPayload payload;
    payload.node_count = node_count;
    payload.edge_count = edge_count;
    payload.flags = flags;
    payload.records = std::move(records);
    payload.nodes = std::move(nodes);
    payload.edges = std::move(edges);
    return payload;
}

static void write_graph_components_payload(std::ostream &out, const GraphComponentsPayload &payload)
{
    detail::write_scalar<std::uint32_t>(out, graph_components_magic);
    detail::write_scalar<std::uint32_t>(out, 2u);
    detail::write_scalar<std::uint64_t>(out, payload.node_count);
    detail::write_scalar<std::uint64_t>(out, payload.edge_count);
    detail::write_scalar<std::uint32_t>(out, payload.flags);
    detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(payload.records.size()));
    if (!payload.records.empty())
    {
        write_raw_bytes(out, payload.records.data(),
                        payload.records.size() * sizeof(GraphComponentRecord));
    }
    if ((payload.flags & graph_component_nodes_identity_flag) == 0u)
    {
        write_u32_vector(out, payload.nodes);
    }
    if ((payload.flags & graph_component_edges_identity_flag) == 0u)
    {
        write_u32_vector(out, payload.edges);
    }
}

void write_graph_components_binary(
    std::ostream &out, const NodeRemapTable &node_remap,
    const std::vector<GraphEdgeRecord> *compact_edges = nullptr) const
{
    write_graph_components_payload(out, build_graph_components_payload(node_remap, compact_edges));
}

void read_graph_components_binary(std::istream &in, const std::string &path,
                                  std::uint32_t expected_nodes, std::uint32_t expected_edges)
{
    const std::uint32_t magic = detail::read_scalar<std::uint32_t>(in, "graph component magic");
    if (magic != graph_components_magic)
    {
        throw std::runtime_error("invalid binary SPQR graph-component section in " + path);
    }
    const std::uint32_t version = detail::read_scalar<std::uint32_t>(in, "graph component version");
    if (version != 2u)
    {
        throw std::runtime_error("unsupported binary SPQR graph-component version in " + path);
    }
    const std::uint32_t node_count = graph_index::require_spqr_count(
        detail::read_scalar<std::uint64_t>(in, "graph component node count"),
        "graph component node count");
    const std::uint32_t edge_count = graph_index::require_spqr_count(
        detail::read_scalar<std::uint64_t>(in, "graph component edge count"),
        "graph component edge count");
    if (node_count != expected_nodes || edge_count != expected_edges)
    {
        throw std::runtime_error("binary SPQR graph-component count mismatch in " + path);
    }
    const std::uint32_t flags =
        detail::read_scalar<std::uint32_t>(in, "graph component encoding flags");
    const std::uint32_t known_flags =
        graph_component_nodes_identity_flag | graph_component_edges_identity_flag;
    if ((flags & ~known_flags) != 0u)
    {
        throw std::runtime_error("binary SPQR graph-component section has unknown flags in " +
                                 path);
    }
    graph_component_nodes_identity = (flags & graph_component_nodes_identity_flag) != 0u;
    graph_component_edges_identity = (flags & graph_component_edges_identity_flag) != 0u;

    graph_components.resize(read_count(in, "graph component records"));
    if (!graph_components.empty())
    {
        read_raw_bytes(in, graph_components.data(),
                       graph_components.size() * sizeof(GraphComponentRecord),
                       "graph component records payload");
    }
    if (!graph_component_nodes_identity)
    {
        read_u32_vector(in, graph_component_nodes, "graph component nodes");
    }
    if (!graph_component_edges_identity)
    {
        read_u32_vector(in, graph_component_edges, "graph component edges");
    }
    if ((!graph_component_nodes_identity && graph_component_nodes.size() != expected_nodes) ||
        (!graph_component_edges_identity && graph_component_edges.size() != expected_edges))
    {
        throw std::runtime_error("binary SPQR graph-component partition size mismatch in " + path);
    }

    std::uint32_t previous_node_end = 0;
    std::uint32_t previous_edge_end = 0;
    for (const auto &rec : graph_components)
    {
        if (rec.node_begin != previous_node_end || rec.edge_begin != previous_edge_end ||
            rec.node_end < rec.node_begin || rec.edge_end < rec.edge_begin ||
            rec.node_end > expected_nodes || rec.edge_end > expected_edges)
        {
            throw std::runtime_error("binary SPQR graph-component ranges are invalid in " + path);
        }
        previous_node_end = rec.node_end;
        previous_edge_end = rec.edge_end;
    }
    if ((expected_nodes != 0 || expected_edges != 0) &&
        (graph_components.empty() || previous_node_end != expected_nodes ||
         previous_edge_end != expected_edges))
    {
        throw std::runtime_error("binary SPQR graph-component partition is incomplete in " + path);
    }
    if (!graph_component_nodes_identity)
    {
        for (std::uint32_t node : graph_component_nodes)
        {
            if (node >= expected_nodes)
            {
                throw std::runtime_error("binary SPQR graph-component node out of range in " +
                                         path);
            }
        }
    }
    if (!graph_component_edges_identity)
    {
        for (std::uint32_t edge : graph_component_edges)
        {
            if (edge >= expected_edges)
            {
                throw std::runtime_error("binary SPQR graph-component edge out of range in " +
                                         path);
            }
        }
    }
}

static IndexedSpqrTree load_graph_components_section_from_file(const std::string &path,
                                                               const SectionEntryDisk &section,
                                                               std::uint32_t expected_nodes,
                                                               std::uint32_t expected_edges,
                                                               std::uint64_t offset_bias = 0)
{
    IndexedSpqrTree tmp;
    read_section_payload_from_file(
        path, section, "columnar SPQR graph-component section", selected_zstd_chunk_prefetch(4),
        [&](std::istream &section_in)
        { tmp.read_graph_components_binary(section_in, path, expected_nodes, expected_edges); },
        offset_bias);
    return tmp;
}

// haplotype path names use a local string table, and steps stay in one flat list like this
//
//   [small header][local strings][path records][step records]
//
// a path record keeps begin/end offsets into the step records

void write_haplotypes_binary(std::ostream &out, const NodeRemapTable &node_remap) const
{
    detail::write_scalar<std::uint32_t>(out, haplotypes_magic);
    detail::write_scalar<std::uint32_t>(out, 1u);
    detail::write_scalar<std::uint64_t>(out, 0u);
    detail::write_scalar<std::uint64_t>(out, graph_node_count());
    detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(haplotype_paths.size()));
    detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(haplotype_steps.size()));

    std::unordered_map<std::uint32_t, std::uint32_t> local_by_global;
    local_by_global.reserve(
        graph_index::checked_mul_size(haplotype_paths.size(), 3u, "SPQR haplotype string map"));
    std::vector<std::uint32_t> local_global_ids;
    local_global_ids.reserve(local_by_global.bucket_count());
    auto to_local_string = [&](std::uint32_t global) -> std::uint32_t
    {
        if (global == invalid_id)
            return invalid_id;
        if (global >= strings.size())
        {
            throw std::runtime_error("SPQR haplotype metadata string id out of range");
        }
        auto inserted = local_by_global.emplace(
            global, graph_index::require_spqr_count_size(local_global_ids.size(),
                                                         "SPQR haplotype local string table"));
        if (inserted.second)
            local_global_ids.push_back(global);
        return inserted.first->second;
    };

    std::vector<HaplotypePathRecord> local_paths;
    local_paths.reserve(haplotype_paths.size());
    for (const auto &path_rec : haplotype_paths)
    {
        if (path_rec.step_begin > path_rec.step_end || path_rec.step_end > haplotype_steps.size() ||
            path_rec.sense > 2u)
        {
            throw std::runtime_error("SPQR haplotype path record is invalid");
        }
        HaplotypePathRecord out_rec = path_rec;
        out_rec.name = to_local_string(path_rec.name);
        out_rec.sample = to_local_string(path_rec.sample);
        out_rec.locus = to_local_string(path_rec.locus);
        local_paths.push_back(out_rec);
    }

    detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(local_global_ids.size()));
    for (std::uint32_t global : local_global_ids)
    {
        detail::write_string(out, strings[global]);
    }

    write_trivial_vector64(out, local_paths);

    detail::write_scalar<std::uint64_t>(out, static_cast<std::uint64_t>(haplotype_steps.size()));
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t records_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(HaplotypeStepRecord));
    if (!node_remap.identity && haplotype_steps.size() >= records_per_chunk * 2u &&
        spqri_chunk_worker_count() > 1u)
    {
        write_prepared_record_chunks<HaplotypeStepRecord>(
            out, haplotype_steps.size(), records_per_chunk,
            [&](std::size_t begin, std::size_t end)
            {
                std::vector<HaplotypeStepRecord> records;
                records.reserve(end - begin);
                for (std::size_t i = begin; i < end; ++i)
                {
                    HaplotypeStepRecord rec = haplotype_steps[i];
                    if (rec.is_reverse > 1u)
                    {
                        throw std::runtime_error("SPQR haplotype step orientation is invalid");
                    }
                    rec.node =
                        remap_graph_node_id(node_remap, rec.node, "haplotype path step node");
                    records.push_back(rec);
                }
                return records;
            });
        return;
    }
    std::vector<HaplotypeStepRecord> buffer;
    buffer.reserve(records_per_chunk);
    for (std::size_t base = 0; base < haplotype_steps.size();)
    {
        const std::size_t n =
            std::min<std::size_t>(records_per_chunk, haplotype_steps.size() - base);
        buffer.clear();
        for (std::size_t i = 0; i < n; ++i)
        {
            HaplotypeStepRecord rec = haplotype_steps[base + i];
            if (rec.is_reverse > 1u)
            {
                throw std::runtime_error("SPQR haplotype step orientation is invalid");
            }
            rec.node = remap_graph_node_id(node_remap, rec.node, "haplotype path step node");
            buffer.push_back(rec);
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(HaplotypeStepRecord));
        base += n;
    }
}

void read_haplotypes_binary(std::istream &in, const std::string &path, std::uint32_t expected_nodes,
                            bool preserve_local_string_ids = false)
{
    const std::uint32_t magic = detail::read_scalar<std::uint32_t>(in, "haplotype section magic");
    if (magic != haplotypes_magic)
    {
        throw std::runtime_error("invalid binary SPQR haplotype section in " + path);
    }
    const std::uint32_t version =
        detail::read_scalar<std::uint32_t>(in, "haplotype section version");
    if (version != 1u)
    {
        throw std::runtime_error("unsupported binary SPQR haplotype section version in " + path);
    }
    (void)detail::read_scalar<std::uint64_t>(in, "haplotype section flags");
    const std::uint32_t node_count = graph_index::require_spqr_count(
        detail::read_scalar<std::uint64_t>(in, "haplotype graph node count"),
        "haplotype graph node count");
    if (node_count != expected_nodes)
    {
        throw std::runtime_error("binary SPQR haplotype graph node count mismatch in " + path);
    }
    const std::uint64_t expected_paths =
        detail::read_scalar<std::uint64_t>(in, "haplotype path count");
    const std::uint64_t expected_steps =
        detail::read_scalar<std::uint64_t>(in, "haplotype step count");

    const std::uint32_t local_string_count = read_count(in, "haplotype local string count");
    std::vector<std::uint32_t> local_to_global;
    if (preserve_local_string_ids)
    {
        strings.reserve(local_string_count);
    }
    else
    {
        local_to_global.reserve(local_string_count);
    }
    for (std::uint32_t i = 0; i < local_string_count; ++i)
    {
        std::string value = detail::read_string(in, "haplotype metadata string");
        if (preserve_local_string_ids)
        {
            strings.push_back(std::move(value));
        }
        else
        {
            local_to_global.push_back(intern(value));
        }
    }

    read_trivial_vector64(in, haplotype_paths, "haplotype path records");
    if (static_cast<std::uint64_t>(haplotype_paths.size()) != expected_paths)
    {
        throw std::runtime_error("binary SPQR haplotype path count mismatch in " + path);
    }
    auto map_local_string = [&](std::uint32_t local) -> std::uint32_t
    {
        if (local == invalid_id)
            return invalid_id;
        if (local >= local_string_count)
        {
            throw std::runtime_error("binary SPQR haplotype string id out of range in " + path);
        }
        return preserve_local_string_ids ? local : local_to_global[local];
    };
    for (auto &path_rec : haplotype_paths)
    {
        if (path_rec.step_begin > path_rec.step_end || path_rec.step_end > expected_steps ||
            path_rec.sense > 2u || (path_rec.flags & ~haplotype_path_known_flags) != 0u)
        {
            throw std::runtime_error("binary SPQR haplotype path range is invalid in " + path);
        }
        path_rec.name = map_local_string(path_rec.name);
        path_rec.sample = map_local_string(path_rec.sample);
        path_rec.locus = map_local_string(path_rec.locus);
    }

    read_trivial_vector64(in, haplotype_steps, "haplotype step records");
    if (static_cast<std::uint64_t>(haplotype_steps.size()) != expected_steps)
    {
        throw std::runtime_error("binary SPQR haplotype step count mismatch in " + path);
    }
    for (const auto &step : haplotype_steps)
    {
        if (step.node >= expected_nodes || step.is_reverse > 1u)
        {
            throw std::runtime_error("binary SPQR haplotype step is invalid in " + path);
        }
    }
}

static IndexedSpqrTree load_haplotypes_section_from_file(const std::string &path,
                                                         const SectionEntryDisk &section,
                                                         std::uint32_t expected_nodes,
                                                         bool preserve_local_string_ids = false,
                                                         std::uint64_t offset_bias = 0)
{
    IndexedSpqrTree tmp;
    read_section_payload_from_file(
        path, section, "columnar SPQR haplotype path section", selected_zstd_chunk_prefetch(4),
        [&](std::istream &section_in) {
            tmp.read_haplotypes_binary(section_in, path, expected_nodes, preserve_local_string_ids);
        },
        offset_bias);
    return tmp;
}

// Writes the .spqri format, one array per section

void write_runtime_header_payload(std::ostream &out, bool external_graph_edge_tables) const
{
    write_column_payload_header(out, section_id_runtime_header);
    const ColumnarRuntimeHeaderDisk header{
        static_cast<std::uint64_t>(strings.size()),
        cuts.empty() ? cut_count_hint : static_cast<std::uint64_t>(cuts.size()),
        component_count(),
        static_cast<std::uint64_t>(graph_node_count()),
        static_cast<std::uint64_t>(block_count()),
        static_cast<std::uint64_t>(tree_node_count()),
        static_cast<std::uint64_t>(virtual_edge_count()),
        static_cast<std::uint64_t>(real_edge_count()),
        external_graph_edge_tables ? static_cast<std::uint64_t>(graph_edges.size())
                                   : graph_edge_count_hint,
        bubble_edge_type_count_hint != 0 ? bubble_edge_type_count_hint
                                         : static_cast<std::uint64_t>(bubble_edge_types.size())};
    detail::write_scalar<std::uint64_t>(out, header.original_string_count);
    detail::write_scalar<std::uint64_t>(out, header.cut_count);
    detail::write_scalar<std::uint64_t>(out, header.component_count);
    detail::write_scalar<std::uint64_t>(out, header.graph_node_count);
    detail::write_scalar<std::uint64_t>(out, header.block_count);
    detail::write_scalar<std::uint64_t>(out, header.tree_node_count);
    detail::write_scalar<std::uint64_t>(out, header.virtual_edge_count);
    detail::write_scalar<std::uint64_t>(out, header.real_edge_count);
    detail::write_scalar<std::uint64_t>(out, header.graph_edge_count);
    detail::write_scalar<std::uint64_t>(out, header.bubble_edge_type_count);
    detail::write_scalar<std::uint64_t>(out, 0u);
}

static ColumnarRuntimeHeaderDisk read_runtime_header_payload(std::istream &in)
{
    ColumnarRuntimeHeaderDisk header;
    header.original_string_count =
        detail::read_scalar<std::uint64_t>(in, "columnar original string count");
    header.cut_count = detail::read_scalar<std::uint64_t>(in, "columnar cut count");
    header.component_count = detail::read_scalar<std::uint64_t>(in, "columnar component count");
    header.graph_node_count = detail::read_scalar<std::uint64_t>(in, "columnar graph node count");
    header.block_count = detail::read_scalar<std::uint64_t>(in, "columnar block count");
    header.tree_node_count = detail::read_scalar<std::uint64_t>(in, "columnar tree-node count");
    header.virtual_edge_count =
        detail::read_scalar<std::uint64_t>(in, "columnar virtual-edge count");
    header.real_edge_count = detail::read_scalar<std::uint64_t>(in, "columnar real-edge count");
    header.graph_edge_count = detail::read_scalar<std::uint64_t>(in, "columnar graph-edge count");
    header.bubble_edge_type_count =
        detail::read_scalar<std::uint64_t>(in, "columnar BubbleFinder edge type count");
    (void)detail::read_scalar<std::uint64_t>(in, "columnar runtime flags");
    return header;
}

struct NumericLookupWritePlan
{
    std::uint8_t encoding = 0;
    std::uint32_t graph_node_count = 0;
    std::uint64_t base = 0;
    std::vector<std::uint32_t> dense_domain;
};

bool graph_node_numeric_value_for_write(std::uint32_t compact, std::uint64_t &out_numeric) const
{
    if (has_compact_numeric_graph_node_names())
    {
        if (!graph_node_numeric_name_valid_at(compact))
            return false;
        out_numeric = graph_node_numeric_name_at(compact);
        return true;
    }

    if (compact >= node_names.size())
        return false;
    const std::uint32_t old_name = node_names[compact];
    if (old_name >= strings.size())
    {
        throw std::runtime_error("SPQR compact index graph node name out of range");
    }
    if (uses_oriented_numeric_graph_node_names())
    {
        return parse_oriented_canonical_u64(strings[old_name], out_numeric);
    }
    return parse_canonical_u64(strings[old_name], out_numeric);
}

bool build_graph_node_numeric_lookup_write_plan(NumericLookupWritePlan &plan) const
{
    plan = NumericLookupWritePlan{};
    const std::uint32_t n = graph_node_count();
    if (n == 0)
        return false;

    struct ScanSummary
    {
        bool seen = false;
        bool valid = true;
        std::uint64_t min_value = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t max_value = 0;
        bool affine = true;
        bool affine_base_set = false;
        std::uint64_t affine_base = 0;
    };

    auto scan_range = [&](ScanSummary &summary, std::uint64_t begin, std::uint64_t end)
    {
        summary.seen = begin < end;
        for (std::uint64_t pos = begin; pos < end; ++pos)
        {
            const std::uint32_t i = static_cast<std::uint32_t>(pos);
            std::uint64_t value = 0;
            if (!graph_node_numeric_value_for_write(i, value))
            {
                summary.valid = false;
                return;
            }
            summary.min_value = std::min(summary.min_value, value);
            summary.max_value = std::max(summary.max_value, value);
            if (summary.affine)
            {
                if (value < pos)
                {
                    summary.affine = false;
                }
                else if (!summary.affine_base_set)
                {
                    summary.affine_base = value - pos;
                    summary.affine_base_set = true;
                }
                else if (summary.affine_base > std::numeric_limits<std::uint64_t>::max() - pos ||
                         value != summary.affine_base + pos)
                {
                    summary.affine = false;
                }
            }
        }
    };

    std::vector<ScanSummary> summaries(n >= (1u << 20) ? spqri_chunk_worker_count() : 1);
    if (summaries.size() > 1)
    {
        for_each_spqri_chunk(n, 1ull << 18,
                             [&](std::size_t job, std::uint64_t begin, std::uint64_t end)
                             { scan_range(summaries[job], begin, end); });
    }
    else
    {
        scan_range(summaries.front(), 0, n);
    }

    std::uint64_t min_value = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t max_value = 0;
    bool affine = true;
    bool affine_base_set = false;
    std::uint64_t affine_base = 0;
    for (const ScanSummary &summary : summaries)
    {
        if (!summary.seen)
            continue;
        if (!summary.valid)
            return false;
        min_value = std::min(min_value, summary.min_value);
        max_value = std::max(max_value, summary.max_value);
        if (affine)
        {
            if (!summary.affine || !summary.affine_base_set)
            {
                affine = false;
            }
            else if (!affine_base_set)
            {
                affine_base = summary.affine_base;
                affine_base_set = true;
            }
            else if (affine_base != summary.affine_base)
            {
                affine = false;
            }
        }
    }

    plan.graph_node_count = n;
    if (affine && affine_base_set)
    {
        plan.encoding = 1u;
        plan.base = affine_base;
        return true;
    }

    if (max_value < min_value)
        return false;
    const std::uint64_t range64 = max_value - min_value + 1u;
    if (range64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
    {
        return false;
    }
    const std::uint64_t max_reasonable_range =
        std::max<std::uint64_t>(1024u, static_cast<std::uint64_t>(n) * 2u);
    if (range64 > max_reasonable_range)
        return false;

    std::vector<std::uint32_t> dense(static_cast<std::size_t>(range64), invalid_id);
    for (std::uint32_t i = 0; i < n; ++i)
    {
        std::uint64_t value = 0;
        if (!graph_node_numeric_value_for_write(i, value))
            return false;
        const std::size_t offset = static_cast<std::size_t>(value - min_value);
        if (dense[offset] != invalid_id)
            return false;
        dense[offset] = i;
    }

    plan.encoding = 2u;
    plan.base = min_value;
    plan.dense_domain = std::move(dense);
    return true;
}

static void write_graph_node_numeric_lookup_payload(std::ostream &out,
                                                    const NumericLookupWritePlan &plan)
{
    write_column_payload_header(out, section_id_graph_node_numeric_lookup);
    detail::write_scalar<std::uint8_t>(out, plan.encoding);
    detail::write_scalar<std::uint64_t>(out, plan.graph_node_count);
    detail::write_scalar<std::uint64_t>(out, plan.base);
    if (plan.encoding == 2u)
    {
        write_u32_vector(out, plan.dense_domain);
    }
}

void read_graph_node_numeric_lookup_payload(std::istream &in, std::uint32_t expected_graph_nodes,
                                            const std::string &path)
{
    const std::uint8_t encoding =
        detail::read_scalar<std::uint8_t>(in, "columnar graph-node numeric lookup encoding");
    const std::uint32_t graph_nodes = read_count(in, "columnar graph-node numeric lookup count");
    if (graph_nodes != expected_graph_nodes)
    {
        throw std::runtime_error("columnar SPQR graph-node numeric lookup count mismatch in " +
                                 path);
    }
    graph_node_numeric_lookup_base =
        detail::read_scalar<std::uint64_t>(in, "columnar graph-node numeric lookup base");
    compact_graph_node_count = expected_graph_nodes;

    if (encoding == 1u)
    {
        if (expected_graph_nodes != 0 &&
            graph_node_numeric_lookup_base >
                std::numeric_limits<std::uint64_t>::max() -
                    static_cast<std::uint64_t>(expected_graph_nodes - 1u))
        {
            throw std::runtime_error(
                "columnar SPQR affine graph-node numeric lookup overflows in " + path);
        }
        graph_node_numeric_lookup_dense = true;
        graph_node_numeric_lookup_ready = true;
        return;
    }

    if (encoding == 2u)
    {
        read_u32_vector(in, graph_node_by_dense_numeric_name,
                        "columnar graph-node dense numeric lookup");
        if (graph_node_by_dense_numeric_name.empty())
        {
            throw std::runtime_error("columnar SPQR dense graph-node numeric lookup is empty in " +
                                     path);
        }
        if (!graph_node_by_dense_numeric_name.empty() &&
            graph_node_numeric_lookup_base >
                std::numeric_limits<std::uint64_t>::max() -
                    static_cast<std::uint64_t>(graph_node_by_dense_numeric_name.size() - 1u))
        {
            throw std::runtime_error("columnar SPQR dense graph-node numeric lookup overflows in " +
                                     path);
        }
        for (std::uint32_t value : graph_node_by_dense_numeric_name)
        {
            if (value != invalid_id && value >= expected_graph_nodes)
            {
                throw std::runtime_error(
                    "columnar SPQR dense graph-node numeric lookup has an out-of-range ordinal in " +
                    path);
            }
        }
        graph_node_numeric_lookup_dense_domain = true;
        graph_node_numeric_lookup_ready = true;
        return;
    }

    throw std::runtime_error("unsupported columnar graph-node numeric lookup encoding in " + path);
}

void drop_graph_node_name_storage(std::uint32_t graph_nodes)
{
    drop_storage(strings);
    drop_storage(node_names);
    compact_graph_node_count = graph_nodes;
    drop_storage(graph_node_numeric_names);
    drop_storage(graph_node_numeric_names32);
    graph_node_numeric_names_dense = false;
    graph_node_numeric_name_base = 0;
    drop_storage(graph_node_numeric_name_valid);
    drop_storage(graph_node_string_names);
}

void materialize_graph_node_names_from_numeric_lookup(std::uint32_t expected_graph_nodes,
                                                      const std::string &path)
{
    drop_graph_node_name_storage(expected_graph_nodes);

    if (!graph_node_numeric_lookup_ready)
    {
        throw std::runtime_error("columnar SPQR graph-node numeric lookup is not available in " +
                                 path);
    }

    if (graph_node_numeric_lookup_dense)
    {
        graph_node_numeric_names_dense = true;
        graph_node_numeric_name_base = graph_node_numeric_lookup_base;
        if (expected_graph_nodes != 0 &&
            graph_node_numeric_name_base >
                std::numeric_limits<std::uint64_t>::max() -
                    static_cast<std::uint64_t>(expected_graph_nodes - 1u))
        {
            throw std::runtime_error("columnar SPQR affine graph-node numeric names overflow in " +
                                     path);
        }
        return;
    }

    if (!graph_node_numeric_lookup_dense_domain)
    {
        throw std::runtime_error(
            "columnar SPQR graph-node numeric lookup cannot materialize names in " + path);
    }

    if (!graph_node_by_dense_numeric_name.empty() &&
        graph_node_numeric_lookup_base >
            std::numeric_limits<std::uint64_t>::max() -
                static_cast<std::uint64_t>(graph_node_by_dense_numeric_name.size() - 1u))
    {
        throw std::runtime_error("columnar SPQR dense graph-node numeric names overflow in " +
                                 path);
    }

    const std::uint64_t max_value =
        graph_node_by_dense_numeric_name.empty()
            ? graph_node_numeric_lookup_base
            : graph_node_numeric_lookup_base +
                  static_cast<std::uint64_t>(graph_node_by_dense_numeric_name.size() - 1u);
    const bool fits_u32 =
        max_value <= static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
    std::vector<std::uint8_t> seen(expected_graph_nodes, 0);
    std::uint32_t seen_count = 0;

    if (fits_u32)
    {
        graph_node_numeric_names32.assign(expected_graph_nodes, 0u);
    }
    else
    {
        graph_node_numeric_names.assign(expected_graph_nodes, 0u);
    }

    for (std::size_t offset = 0; offset < graph_node_by_dense_numeric_name.size(); ++offset)
    {
        const std::uint32_t ordinal = graph_node_by_dense_numeric_name[offset];
        if (ordinal == invalid_id)
            continue;
        if (ordinal >= expected_graph_nodes || seen[ordinal] != 0)
        {
            throw std::runtime_error(
                "columnar SPQR dense graph-node numeric lookup is not a valid inverse name table in " +
                path);
        }
        seen[ordinal] = 1u;
        ++seen_count;
        const std::uint64_t numeric =
            graph_node_numeric_lookup_base + static_cast<std::uint64_t>(offset);
        if (fits_u32)
        {
            graph_node_numeric_names32[ordinal] = static_cast<std::uint32_t>(numeric);
        }
        else
        {
            graph_node_numeric_names[ordinal] = numeric;
        }
    }

    if (seen_count != expected_graph_nodes)
    {
        throw std::runtime_error(
            "columnar SPQR dense graph-node numeric lookup does not cover every graph node in " +
            path);
    }
}

void write_graph_node_names_payload(std::ostream &out) const
{
    write_column_payload_header(out, section_id_graph_node_names);

    const std::uint32_t graph_nodes = graph_node_count();
    const bool compact_numeric_source = has_compact_numeric_graph_node_names();
    const bool compact_string_source = !compact_numeric_source && node_names.empty() &&
                                       graph_node_string_names.size() == graph_nodes;
    auto sparse_it = graph_node_string_names.begin();

    auto sparse_string_at = [&](std::uint32_t compact) -> const std::string *
    {
        while (sparse_it != graph_node_string_names.end() && sparse_it->first < compact)
        {
            ++sparse_it;
        }
        if (sparse_it != graph_node_string_names.end() && sparse_it->first == compact)
        {
            return &sparse_it->second;
        }
        return nullptr;
    };

    auto source_numeric = [&](std::uint32_t compact, std::uint64_t &out_numeric) -> bool
    {
        if (compact_numeric_source || compact_string_source)
        {
            if (sparse_string_at(compact) != nullptr)
                return false;
            if (compact_string_source)
            {
                throw std::runtime_error("SPQR compact index graph node name out of range");
            }
            out_numeric = graph_node_numeric_name_at(compact);
            return true;
        }

        const std::uint32_t old_name = node_names[compact];
        if (old_name >= strings.size())
        {
            throw std::runtime_error("SPQR compact index graph node name out of range");
        }
        if (uses_oriented_numeric_graph_node_names())
        {
            return parse_oriented_canonical_u64(strings[old_name], out_numeric);
        }
        return parse_canonical_u64(strings[old_name], out_numeric);
    };

    auto source_string = [&](std::uint32_t compact) -> std::string
    {
        if (compact_numeric_source || compact_string_source)
        {
            if (const std::string *sparse = sparse_string_at(compact))
            {
                return *sparse;
            }
            if (compact_string_source)
            {
                throw std::runtime_error("SPQR compact index graph node name out of range");
            }
            if (uses_oriented_numeric_graph_node_names())
            {
                return oriented_numeric_graph_node_name(graph_node_numeric_name_at(compact));
            }
            return std::to_string(graph_node_numeric_name_at(compact));
        }

        const std::uint32_t old_name = node_names[compact];
        if (old_name >= strings.size())
        {
            throw std::runtime_error("SPQR compact index graph node name out of range");
        }
        return strings[old_name];
    };

    std::uint64_t numeric_name_count = 0;
    std::uint64_t string_name_count = 0;
    std::uint64_t full_string_payload_bytes = 0;
    std::uint64_t sparse_string_payload_bytes = 0;
    std::uint64_t max_numeric_name = 0;
    bool dense_numeric_possible = true;
    bool dense_numeric_base_set = false;
    std::uint64_t dense_numeric_base = 0;
    for (std::uint32_t compact = 0; compact < graph_nodes; ++compact)
    {
        std::uint64_t numeric = 0;
        const bool numeric_name = source_numeric(compact, numeric);
        if (numeric_name)
        {
            ++numeric_name_count;
            max_numeric_name = std::max(max_numeric_name, numeric);
            if (dense_numeric_possible)
            {
                if (numeric < static_cast<std::uint64_t>(compact))
                {
                    dense_numeric_possible = false;
                }
                else if (!dense_numeric_base_set)
                {
                    dense_numeric_base = numeric - static_cast<std::uint64_t>(compact);
                    dense_numeric_base_set = true;
                }
                else if (dense_numeric_base > std::numeric_limits<std::uint64_t>::max() -
                                                  static_cast<std::uint64_t>(compact) ||
                         numeric != dense_numeric_base + static_cast<std::uint64_t>(compact))
                {
                    dense_numeric_possible = false;
                }
            }
            full_string_payload_bytes += 8u + decimal_u64_digits(numeric);
        }
        else
        {
            const std::string value = source_string(compact);
            ++string_name_count;
            full_string_payload_bytes += 8u + static_cast<std::uint64_t>(value.size());
            sparse_string_payload_bytes += 4u + 8u + static_cast<std::uint64_t>(value.size());
        }
    }

    const bool numeric_fits_u32 =
        max_numeric_name <= static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
    const std::uint64_t numeric_width = numeric_fits_u32 ? 4u : 8u;
    const bool dense_numeric_source = dense_numeric_possible && dense_numeric_base_set;
    std::uint8_t node_name_encoding = 0u;
    if (dense_numeric_source && string_name_count == 0)
    {
        node_name_encoding = 5u;
    }
    else if (dense_numeric_source && string_name_count != 0)
    {
        const std::uint64_t n = static_cast<std::uint64_t>(graph_nodes);
        const std::uint64_t dense_mixed_payload_bytes = 8u + 8u + sparse_string_payload_bytes;
        if (dense_mixed_payload_bytes <= full_string_payload_bytes || numeric_name_count * 2u >= n)
        {
            node_name_encoding = 6u;
        }
        else
        {
            const std::uint64_t mixed_payload_bytes =
                8u + n * numeric_width + 8u + sparse_string_payload_bytes;
            if (mixed_payload_bytes <= full_string_payload_bytes || numeric_name_count * 2u >= n)
            {
                node_name_encoding = numeric_fits_u32 ? 4u : 2u;
            }
        }
    }
    else if (numeric_name_count != 0 && string_name_count == 0)
    {
        node_name_encoding = numeric_fits_u32 ? 3u : 1u;
    }
    else if (numeric_name_count != 0 && string_name_count != 0)
    {
        const std::uint64_t n = static_cast<std::uint64_t>(graph_nodes);
        const std::uint64_t mixed_payload_bytes =
            8u + n * numeric_width + 8u + sparse_string_payload_bytes;
        if (mixed_payload_bytes <= full_string_payload_bytes || numeric_name_count * 2u >= n)
        {
            node_name_encoding = numeric_fits_u32 ? 4u : 2u;
        }
    }

    detail::write_scalar<std::uint8_t>(out, node_name_encoding);
    detail::write_scalar<std::uint64_t>(out, graph_nodes);
    if (node_name_encoding == 5u || node_name_encoding == 6u)
    {
        detail::write_scalar<std::uint64_t>(out, dense_numeric_base);
        if (node_name_encoding == 6u)
        {
            detail::write_scalar<std::uint64_t>(out, string_name_count);
            sparse_it = graph_node_string_names.begin();
            for (std::uint32_t compact = 0; compact < graph_nodes; ++compact)
            {
                std::uint64_t numeric = 0;
                if (source_numeric(compact, numeric))
                    continue;
                detail::write_scalar<std::uint32_t>(out, compact);
                const std::string value = source_string(compact);
                detail::write_string(out, value);
            }
        }
        return;
    }
    if (node_name_encoding == 1u || node_name_encoding == 2u || node_name_encoding == 3u ||
        node_name_encoding == 4u)
    {
        constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
        if (node_name_encoding == 3u || node_name_encoding == 4u)
        {
            const std::size_t values_per_chunk =
                std::max<std::size_t>(1, target_bytes / sizeof(std::uint32_t));
            std::vector<std::uint32_t> values;
            values.reserve(values_per_chunk);
            sparse_it = graph_node_string_names.begin();
            for (std::size_t base = 0; base < graph_nodes;)
            {
                const std::size_t n = std::min<std::size_t>(
                    values_per_chunk, static_cast<std::size_t>(graph_nodes) - base);
                values.clear();
                for (std::size_t i = 0; i < n; ++i)
                {
                    std::uint64_t numeric = 0;
                    const bool numeric_name =
                        source_numeric(static_cast<std::uint32_t>(base + i), numeric);
                    if (!numeric_name && node_name_encoding == 3u)
                    {
                        throw std::runtime_error(
                            "SPQR compact index graph node name remap changed during write");
                    }
                    values.push_back(static_cast<std::uint32_t>(numeric_name ? numeric : 0u));
                }
                write_raw_bytes(out, values.data(), values.size() * sizeof(std::uint32_t));
                base += n;
            }
        }
        else
        {
            const std::size_t values_per_chunk =
                std::max<std::size_t>(1, target_bytes / sizeof(std::uint64_t));
            std::vector<std::uint64_t> values;
            values.reserve(values_per_chunk);
            sparse_it = graph_node_string_names.begin();
            for (std::size_t base = 0; base < graph_nodes;)
            {
                const std::size_t n = std::min<std::size_t>(
                    values_per_chunk, static_cast<std::size_t>(graph_nodes) - base);
                values.clear();
                for (std::size_t i = 0; i < n; ++i)
                {
                    std::uint64_t numeric = 0;
                    const bool numeric_name =
                        source_numeric(static_cast<std::uint32_t>(base + i), numeric);
                    if (!numeric_name && node_name_encoding == 1u)
                    {
                        throw std::runtime_error(
                            "SPQR compact index graph node name remap changed during write");
                    }
                    values.push_back(numeric_name ? numeric : 0u);
                }
                write_raw_bytes(out, values.data(), values.size() * sizeof(std::uint64_t));
                base += n;
            }
        }

        if (node_name_encoding == 2u || node_name_encoding == 4u)
        {
            detail::write_scalar<std::uint64_t>(out, string_name_count);
            sparse_it = graph_node_string_names.begin();
            for (std::uint32_t compact = 0; compact < graph_nodes; ++compact)
            {
                std::uint64_t numeric = 0;
                if (source_numeric(compact, numeric))
                    continue;
                detail::write_scalar<std::uint32_t>(out, compact);
                const std::string value = source_string(compact);
                detail::write_string(out, value);
            }
        }
    }
    else
    {
        sparse_it = graph_node_string_names.begin();
        for (std::uint32_t compact = 0; compact < graph_nodes; ++compact)
        {
            const std::string value = source_string(compact);
            detail::write_string(out, value);
        }
    }
}

void read_string_graph_node_names(std::istream &in, const char *count_what, const char *name_what)
{
    const std::uint32_t count = read_count(in, count_what);
    strings.reserve(count);
    node_names.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        strings.push_back(detail::read_string(in, name_what));
        node_names.push_back(i);
    }
}

void read_graph_node_names_payload(std::istream &in, const std::string &path)
{
    const std::uint8_t node_name_encoding =
        detail::read_scalar<std::uint8_t>(in, "columnar graph node name encoding");
    if (node_name_encoding == 5u || node_name_encoding == 6u)
    {
        const std::uint32_t graph_node_count = read_count(in, "columnar dense graph node names");
        graph_node_numeric_name_base =
            detail::read_scalar<std::uint64_t>(in, "columnar dense graph node name base");
        compact_graph_node_count = graph_node_count;
        graph_node_numeric_names_dense = true;
        if (graph_node_count != 0 &&
            graph_node_numeric_name_base > std::numeric_limits<std::uint64_t>::max() -
                                               static_cast<std::uint64_t>(graph_node_count - 1u))
        {
            throw std::runtime_error("columnar dense SPQR graph node name range overflows in " +
                                     path);
        }
        if (node_name_encoding == 6u)
        {
            const std::uint32_t sparse_count =
                read_count(in, "columnar dense mixed graph node string names");
            graph_node_string_names.reserve(sparse_count);
            std::uint32_t previous = invalid_id;
            for (std::uint32_t i = 0; i < sparse_count; ++i)
            {
                const std::uint32_t compact = detail::read_scalar<std::uint32_t>(
                    in, "columnar dense mixed graph node string id");
                if (compact >= graph_node_count)
                {
                    throw std::runtime_error(
                        "columnar dense SPQR graph node string id out of range in " + path);
                }
                if (i != 0 && compact <= previous)
                {
                    throw std::runtime_error(
                        "columnar dense SPQR graph node string ids are not strictly sorted in " +
                        path);
                }
                previous = compact;
                graph_node_string_names.emplace_back(
                    compact,
                    detail::read_string(in, "columnar dense mixed graph node string name"));
            }
        }
    }
    else if (node_name_encoding == 1u)
    {
        read_u64_vector(in, graph_node_numeric_names, "columnar numeric graph node names");
        compact_graph_node_count = graph_index::require_spqr_count_size(
            graph_node_numeric_names.size(), "columnar numeric graph node count");
    }
    else if (node_name_encoding == 3u)
    {
        read_u32_vector(in, graph_node_numeric_names32, "columnar u32 graph node names");
        compact_graph_node_count = graph_index::require_spqr_count_size(
            graph_node_numeric_names32.size(), "columnar u32 graph node count");
    }
    else if (node_name_encoding == 2u || node_name_encoding == 4u)
    {
        if (node_name_encoding == 4u)
        {
            read_u32_vector(in, graph_node_numeric_names32,
                            "columnar mixed u32 graph node numeric names");
        }
        else
        {
            read_u64_vector(in, graph_node_numeric_names,
                            "columnar mixed graph node numeric names");
        }
        const std::uint32_t graph_node_count =
            graph_node_numeric_names32.empty()
                ? graph_index::require_spqr_count_size(graph_node_numeric_names.size(),
                                                       "columnar mixed graph node count")
                : graph_index::require_spqr_count_size(graph_node_numeric_names32.size(),
                                                       "columnar mixed graph node count");
        compact_graph_node_count = graph_node_count;
        const std::uint32_t sparse_count = read_count(in, "columnar mixed graph node string names");
        graph_node_string_names.reserve(sparse_count);
        std::uint32_t previous = invalid_id;
        for (std::uint32_t i = 0; i < sparse_count; ++i)
        {
            const std::uint32_t compact =
                detail::read_scalar<std::uint32_t>(in, "columnar mixed graph node string id");
            if (compact >= graph_node_count)
            {
                throw std::runtime_error("columnar SPQR graph node string id out of range in " +
                                         path);
            }
            if (i != 0 && compact <= previous)
            {
                throw std::runtime_error(
                    "columnar SPQR graph node string ids are not strictly sorted in " + path);
            }
            previous = compact;
            graph_node_string_names.emplace_back(
                compact, detail::read_string(in, "columnar mixed graph node string name"));
        }
    }
    else if (node_name_encoding == 0u)
    {
        read_string_graph_node_names(in, "columnar graph node names", "columnar graph node name");
    }
    else
    {
        throw std::runtime_error("unsupported columnar graph node name encoding in " + path);
    }
}

using GraphNodeDegrees = std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>;

static void write_graph_node_degrees_payload(std::ostream &out, const GraphNodeDegrees &degrees,
                                             std::uint32_t graph_nodes)
{
    write_column_payload_header(out, section_id_graph_node_degrees);
    detail::write_scalar<std::uint64_t>(out, graph_nodes);
    write_graph_node_degree_table(out, degrees.first);
    write_graph_node_degree_table(out, degrees.second);
}

void read_graph_node_degrees_payload(std::istream &in, std::uint32_t expected_graph_nodes,
                                     const std::string &path)
{
    const std::uint32_t graph_nodes = read_count(in, "columnar graph node degree count");
    if (graph_nodes != expected_graph_nodes)
    {
        throw std::runtime_error("columnar SPQR graph node degree count mismatch in " + path);
    }
    read_graph_node_degree_tables(in, graph_nodes, path);
}

void write_macro_tree_cache_payload(std::ostream &out) const
{
    write_column_payload_header(out, section_id_macro_tree_cache);
    detail::write_scalar<std::uint32_t>(out, 6u);
    detail::write_scalar<std::uint32_t>(out, 0u);
    write_trivial_vector64(out, macro_cache_blocks);
    write_trivial_vector64(out, macro_cache_nodes);
    write_trivial_vector64(out, macro_cache_children);
    write_trivial_vector64(out, macro_cache_core_edges);
    write_trivial_vector64(out, macro_cache_core_nodes);
    write_trivial_vector64(out, macro_cache_input_endpoints);
    write_trivial_vector64(out, macro_cache_input_edge_ids);
    write_trivial_vector64(out, macro_cache_core_node_inv);
    write_trivial_vector64(out, macro_cache_core_tree_node_types);
    write_trivial_vector64(out, macro_cache_core_tree_parents);
    write_trivial_vector64(out, macro_cache_core_tree_child_offsets);
    write_trivial_vector64(out, macro_cache_core_tree_children);
    write_trivial_vector64(out, macro_cache_core_tree_skeleton_offsets);
    write_trivial_vector64(out, macro_cache_core_tree_skeleton_edges);
    write_trivial_vector64(out, macro_cache_core_tree_mapping_offsets);
    write_trivial_vector64(out, macro_cache_core_tree_mapping);
    write_trivial_vector64(out, macro_cache_core_tree_skeleton_num_nodes);
}

struct SnarlReadyStructuralPayload
{
    std::uint64_t node_count = 0;
    std::uint64_t edge_count = 0;
    std::uint32_t flags = 0;
    std::vector<SnarlReadyBlockRecord> blocks;
    std::vector<std::uint32_t> block_nodes;
    std::vector<SnarlReadyCutRecord> cuts;
    std::vector<SnarlReadyCutIncidenceRecord> cut_incidences;
};

static std::uint8_t snarl_ready_visit_bit_from_stored(std::uint8_t stored)
{
    if (stored == 1u)
        return 2u;
    if (stored == 2u)
        return 1u;
    return 0u;
}

bool can_write_snarl_ready_structural_payload() const
{
    const std::uint32_t blocks_n = block_count();
    return graph_profile_is_raw_or_parallel_subdivided(graph_view) && !graph_edges.empty() &&
           graph_edge_type_pairs.size() == graph_edges.size() &&
           block_input_edge_offsets.size() == static_cast<std::size_t>(blocks_n) + 1u &&
           !block_input_edge_offsets.empty() &&
           block_input_edge_offsets.back() == block_input_edges.size() &&
           block_input_edge_local_endpoints.size() == block_input_edges.size() &&
           (block_input_edge_orientations.empty() ||
            block_input_edge_orientations.size() == block_input_edges.size());
}

SnarlReadyStructuralPayload build_snarl_ready_structural_payload(
    const NodeRemapTable &node_remap, const GraphComponentsPayload &components_payload,
    const std::vector<GraphEdgeRecord> *compact_edges = nullptr) const
{
    if (!can_write_snarl_ready_structural_payload())
    {
        throw std::runtime_error("SPQR snarl-ready structural payload prerequisites are missing");
    }
    const std::uint32_t node_count = graph_node_count();
    const std::uint32_t edge_count =
        graph_index::require_spqr_count_size(graph_edges.size(), "snarl-ready graph edge count");
    if (components_payload.node_count != node_count || components_payload.edge_count != edge_count)
    {
        throw std::runtime_error("SPQR snarl-ready graph-component payload count mismatch");
    }
    const std::uint32_t block_total = block_count();

    SnarlReadyStructuralPayload payload;
    payload.node_count = node_count;
    payload.edge_count = edge_count;
    if ((components_payload.flags & graph_component_nodes_identity_flag) != 0u)
    {
        payload.flags |= snarl_ready_component_nodes_identity_flag;
    }
    if ((components_payload.flags & graph_component_edges_identity_flag) != 0u)
    {
        payload.flags |= snarl_ready_component_edges_identity_flag;
    }

    const bool nodes_identity = (payload.flags & snarl_ready_component_nodes_identity_flag) != 0u;

    auto compact_edge_at = [&](std::uint32_t edge_id) -> GraphEdgeRecord
    {
        if (edge_id >= edge_count)
        {
            throw std::runtime_error("SPQR snarl-ready graph edge id out of range");
        }
        if (compact_edges != nullptr)
            return (*compact_edges)[edge_id];
        const auto &edge = graph_edges[edge_id];
        return GraphEdgeRecord{
            remap_graph_node_id(node_remap, edge.src, "snarl-ready graph edge src"),
            remap_graph_node_id(node_remap, edge.dst, "snarl-ready graph edge dst")};
    };
    auto component_node_at = [&](const GraphComponentRecord &rec,
                                 std::uint32_t local) -> std::uint32_t
    {
        if (local >= rec.node_end - rec.node_begin)
        {
            throw std::runtime_error("SPQR snarl-ready component node offset out of range");
        }
        return nodes_identity ? rec.node_begin + local
                              : components_payload.nodes[rec.node_begin + local];
    };

    std::vector<std::uint32_t> graph_node_to_component(node_count, invalid_id);
    std::vector<std::uint32_t> graph_node_to_local(node_count, invalid_id);
    for (std::uint32_t cid = 0; cid < components_payload.records.size(); ++cid)
    {
        const auto &rec = components_payload.records[cid];
        if (rec.node_begin > rec.node_end || rec.edge_begin > rec.edge_end)
        {
            throw std::runtime_error("SPQR snarl-ready component range is invalid");
        }
        for (std::uint32_t local = 0; local < rec.node_end - rec.node_begin; ++local)
        {
            const std::uint32_t node = component_node_at(rec, local);
            if (node >= node_count || graph_node_to_component[node] != invalid_id)
            {
                throw std::runtime_error("SPQR snarl-ready component node mapping is invalid");
            }
            graph_node_to_component[node] = cid;
            graph_node_to_local[node] = local;
        }
    }

    payload.blocks.reserve(block_total);
    std::vector<std::uint32_t> block_incidence_count(node_count, 0u);
    for (std::uint32_t bi = 0; bi < block_total; ++bi)
    {
        const auto block = block_at(bi);
        if (block.node_begin > block.node_end || block.node_end > block_nodes.size())
        {
            throw std::runtime_error("SPQR snarl-ready block node range is invalid");
        }
        const std::uint32_t out_node_begin = graph_index::require_spqr_count_size(
            payload.block_nodes.size(), "snarl-ready block node begin");
        std::uint32_t component = invalid_id;
        for (std::uint32_t p = block.node_begin; p < block.node_end; ++p)
        {
            const std::uint32_t node =
                remap_graph_node_id(node_remap, block_nodes[p], "snarl-ready block node");
            if (node >= node_count || graph_node_to_component[node] == invalid_id)
            {
                throw std::runtime_error("SPQR snarl-ready block node is outside graph components");
            }
            if (component == invalid_id)
                component = graph_node_to_component[node];
            else if (component != graph_node_to_component[node])
            {
                throw std::runtime_error("SPQR snarl-ready block spans multiple components");
            }
            payload.block_nodes.push_back(node);
            ++block_incidence_count[node];
        }
        payload.blocks.push_back(
            SnarlReadyBlockRecord{bi, component, out_node_begin,
                                  graph_index::require_spqr_count_size(
                                      payload.block_nodes.size(), "snarl-ready block node end"),
                                  block_input_edge_offsets[bi], block_input_edge_offsets[bi + 1u]});
    }

    std::vector<std::uint32_t> cut_index(node_count, invalid_id);
    std::uint64_t incidence_total = 0;
    for (std::uint32_t node = 0; node < node_count; ++node)
    {
        const std::uint32_t count = block_incidence_count[node];
        if (count <= 1u)
            continue;
        const std::uint32_t component = graph_node_to_component[node];
        if (component == invalid_id)
        {
            throw std::runtime_error("SPQR snarl-ready cut node has no component");
        }
        cut_index[node] =
            graph_index::require_spqr_count_size(payload.cuts.size(), "snarl-ready cut count");
        payload.cuts.push_back(SnarlReadyCutRecord{
            component, node, graph_node_to_local[node],
            graph_index::require_spqr_count(incidence_total, "snarl-ready cut incidence begin"),
            count, snarl_ready_cut_is_cut_flag | snarl_ready_cut_good_flag, 0u, invalid_id});
        incidence_total += count;
    }
    payload.cut_incidences.resize(
        graph_index::require_spqr_count(incidence_total, "snarl-ready cut incidence count"));
    std::vector<std::uint32_t> cut_cursor;
    cut_cursor.reserve(payload.cuts.size());
    for (const auto &cut : payload.cuts)
        cut_cursor.push_back(cut.first_incidence);
    for (const auto &block : payload.blocks)
    {
        for (std::uint32_t local = 0; local < block.node_end - block.node_begin; ++local)
        {
            const std::uint32_t node = payload.block_nodes[block.node_begin + local];
            const std::uint32_t ci = cut_index[node];
            if (ci == invalid_id)
                continue;
            const std::uint32_t pos = cut_cursor[ci]++;
            payload.cut_incidences[pos] = SnarlReadyCutIncidenceRecord{block.block, local};
        }
    }

    std::vector<std::uint8_t> block_node_flags;
    for (const auto &block : payload.blocks)
    {
        const std::uint32_t n_block = block.node_end - block.node_begin;
        block_node_flags.assign(n_block, 0u);
        for (std::uint32_t p = block.input_edge_begin; p < block.input_edge_end; ++p)
        {
            if (p >= block_input_edges.size() || p >= block_input_edge_local_endpoints.size())
            {
                throw std::runtime_error("SPQR snarl-ready block input-edge range is invalid");
            }
            const std::uint32_t edge_id = block_input_edges[p];
            const auto endpoints = block_input_edge_local_endpoints[p];
            if (endpoints.src >= n_block || endpoints.dst >= n_block)
            {
                throw std::runtime_error("SPQR snarl-ready block input-edge endpoint is invalid");
            }
            const GraphEdgeRecord edge = compact_edge_at(edge_id);
            const std::uint32_t src_name = payload.block_nodes[block.node_begin + endpoints.src];
            const std::uint32_t dst_name = payload.block_nodes[block.node_begin + endpoints.dst];
            std::uint32_t src_local = endpoints.src;
            std::uint32_t dst_local = endpoints.dst;
            if (edge.src == dst_name && edge.dst == src_name)
            {
                src_local = endpoints.dst;
                dst_local = endpoints.src;
            }
            else if (edge.src != src_name || edge.dst != dst_name)
            {
                throw std::runtime_error(
                    "SPQR snarl-ready block input-edge endpoints mismatch graph edge");
            }
            const std::uint8_t type_pair = graph_edge_type_pairs[edge_id];
            const std::uint8_t src_type = static_cast<std::uint8_t>((type_pair >> 4u) & 0x0fu);
            const std::uint8_t dst_type = static_cast<std::uint8_t>(type_pair & 0x0fu);
            block_node_flags[src_local] |= snarl_ready_visit_bit_from_stored(src_type);
            block_node_flags[dst_local] |= snarl_ready_visit_bit_from_stored(dst_type);
        }
        for (std::uint32_t local = 0; local < n_block; ++local)
        {
            if ((block_node_flags[local] & 3u) != 3u)
                continue;
            const std::uint32_t node = payload.block_nodes[block.node_begin + local];
            const std::uint32_t ci = cut_index[node];
            if (ci == invalid_id)
                continue;
            auto &cut = payload.cuts[ci];
            cut.flags &= ~snarl_ready_cut_good_flag;
            cut.flags |= snarl_ready_cut_is_cut_flag | snarl_ready_cut_bad_here_flag;
            ++cut.bad_count;
            cut.last_bad_block = block.block;
        }
    }
    return payload;
}

void write_snarl_ready_component_edge_records(
    std::ostream &out, const GraphComponentsPayload &components_payload,
    const NodeRemapTable &node_remap,
    const std::vector<GraphEdgeRecord> *compact_edges = nullptr) const
{
    const std::uint32_t node_count = graph_node_count();
    const std::uint32_t edge_count =
        graph_index::require_spqr_count_size(graph_edges.size(), "snarl-ready graph edge count");
    if (components_payload.node_count != node_count || components_payload.edge_count != edge_count)
    {
        throw std::runtime_error("SPQR snarl-ready graph-component payload count mismatch");
    }
    const bool edges_identity =
        (components_payload.flags & graph_component_edges_identity_flag) != 0u;
    std::uint64_t record_count = 0;
    for (const auto &rec : components_payload.records)
    {
        if (rec.node_begin > rec.node_end || rec.edge_begin > rec.edge_end ||
            rec.edge_end > edge_count ||
            (!edges_identity && rec.edge_end > components_payload.edges.size()))
        {
            throw std::runtime_error("SPQR snarl-ready component range is invalid");
        }
        const std::uint64_t width = rec.edge_end - rec.edge_begin;
        if (width > std::numeric_limits<std::uint64_t>::max() - record_count)
        {
            throw std::runtime_error("SPQR snarl-ready component edge count overflows");
        }
        record_count += width;
    }
    if (record_count > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::runtime_error("SPQR snarl-ready component edge count exceeds u32");
    }
    if (compact_edges != nullptr && compact_edges->size() != edge_count)
    {
        throw std::runtime_error("SPQR snarl-ready compact graph edge count mismatch");
    }

    std::size_t component_index = 0;
    std::uint64_t component_flat_begin = 0;
    write_compact_records<SnarlReadyComponentEdgeRecord>(
        out, record_count,
        [&](std::uint32_t ordinal) -> SnarlReadyComponentEdgeRecord
        {
            while (component_index < components_payload.records.size())
            {
                const auto &rec = components_payload.records[component_index];
                const std::uint64_t width = rec.edge_end - rec.edge_begin;
                if (static_cast<std::uint64_t>(ordinal) < component_flat_begin + width)
                {
                    const std::uint32_t local = static_cast<std::uint32_t>(
                        static_cast<std::uint64_t>(ordinal) - component_flat_begin);
                    const std::uint32_t edge_id =
                        edges_identity ? rec.edge_begin + local
                                       : components_payload.edges[rec.edge_begin + local];
                    if (edge_id >= edge_count)
                    {
                        throw std::runtime_error("SPQR snarl-ready component edge id out of range");
                    }
                    const GraphEdgeRecord edge =
                        compact_edges != nullptr
                            ? (*compact_edges)[edge_id]
                            : GraphEdgeRecord{
                                  remap_graph_node_id(node_remap, graph_edges[edge_id].src,
                                                      "snarl-ready graph edge src"),
                                  remap_graph_node_id(node_remap, graph_edges[edge_id].dst,
                                                      "snarl-ready graph edge dst")};
                    const std::uint8_t type_pair = graph_edge_type_pairs[edge_id];
                    const std::uint8_t src_type =
                        static_cast<std::uint8_t>((type_pair >> 4u) & 0x0fu);
                    const std::uint8_t dst_type = static_cast<std::uint8_t>(type_pair & 0x0fu);
                    if (edge.src >= node_count || edge.dst >= node_count ||
                        snarl_ready_visit_bit_from_stored(src_type) == 0u ||
                        snarl_ready_visit_bit_from_stored(dst_type) == 0u)
                    {
                        throw std::runtime_error(
                            "SPQR snarl-ready component edge record is invalid");
                    }
                    return SnarlReadyComponentEdgeRecord{
                        edge.src, edge.dst, edge_id, type_pair, {}};
                }
                component_flat_begin += width;
                ++component_index;
            }
            throw std::runtime_error("SPQR snarl-ready component edge stream is incomplete");
        });
}

void write_snarl_ready_payload(std::ostream &out, const NodeRemapTable &node_remap,
                               const std::vector<GraphEdgeRecord> *compact_edges = nullptr,
                               const GraphComponentsPayload *precomputed_components = nullptr) const
{
    write_column_payload_header(out, section_id_snarl_ready);
    if (!can_write_snarl_ready_structural_payload())
    {
        detail::write_scalar<std::uint32_t>(out, 1u);
        detail::write_scalar<std::uint32_t>(out, 0u);
        write_trivial_vector64(out, snarl_ready_nodes);
        return;
    }
    GraphComponentsPayload local_components_payload;
    const GraphComponentsPayload *components_payload = precomputed_components;
    if (components_payload == nullptr)
    {
        local_components_payload = build_graph_components_payload(node_remap, compact_edges);
        components_payload = &local_components_payload;
    }
    const SnarlReadyStructuralPayload payload =
        build_snarl_ready_structural_payload(node_remap, *components_payload, compact_edges);
    detail::write_scalar<std::uint32_t>(out, 2u);
    detail::write_scalar<std::uint32_t>(out, 0u);
    write_trivial_vector64(out, snarl_ready_nodes);
    detail::write_scalar<std::uint64_t>(out, payload.node_count);
    detail::write_scalar<std::uint64_t>(out, payload.edge_count);
    detail::write_scalar<std::uint32_t>(out, block_count());
    detail::write_scalar<std::uint32_t>(out, payload.flags);
    write_trivial_vector64(out, components_payload->records);
    write_u32_vector(out, components_payload->nodes);
    write_u32_vector(out, components_payload->edges);
    write_snarl_ready_component_edge_records(out, *components_payload, node_remap, compact_edges);
    write_trivial_vector64(out, payload.blocks);
    write_u32_vector(out, payload.block_nodes);
    write_u32_vector(out, block_input_edge_offsets);
    write_u32_vector(out, block_input_edges);
    write_u8_vector(out, block_input_edge_orientations);
    write_trivial_vector64(out, block_input_edge_local_endpoints);
    write_trivial_vector64(out, payload.cuts);
    write_trivial_vector64(out, payload.cut_incidences);
}

void validate_snarl_ready_nodes(std::uint32_t expected_graph_nodes, std::uint32_t expected_blocks,
                                const std::string &path)
{
    std::uint32_t previous = invalid_id;
    for (std::size_t i = 0; i < snarl_ready_nodes.size(); ++i)
    {
        const auto &rec = snarl_ready_nodes[i];
        if (rec.node >= expected_graph_nodes)
        {
            throw std::runtime_error("SPQR snarl-ready node id out of range in " + path);
        }
        if (i != 0 && rec.node <= previous)
        {
            throw std::runtime_error("SPQR snarl-ready nodes are not strictly sorted in " + path);
        }
        previous = rec.node;
        constexpr std::uint8_t allowed = snarl_ready_tip_flag | snarl_ready_cut_flag |
                                         snarl_ready_good_cut_flag |
                                         snarl_ready_last_bad_valid_flag;
        if ((rec.flags & ~allowed) != 0u)
        {
            throw std::runtime_error("SPQR snarl-ready node flags are invalid in " + path);
        }
        if ((rec.flags & snarl_ready_last_bad_valid_flag) != 0u)
        {
            if (rec.last_bad_block >= expected_blocks)
            {
                throw std::runtime_error("SPQR snarl-ready last-bad block out of range in " + path);
            }
        }
        else if (rec.last_bad_block != invalid_id)
        {
            throw std::runtime_error("SPQR snarl-ready last-bad block set without flag in " + path);
        }
        if ((rec.flags & snarl_ready_cut_flag) == 0u &&
            (rec.bad_cut_count != 0u || (rec.flags & snarl_ready_good_cut_flag) != 0u ||
             (rec.flags & snarl_ready_last_bad_valid_flag) != 0u))
        {
            throw std::runtime_error("SPQR snarl-ready non-cut node has cut metadata in " + path);
        }
        if ((rec.flags & snarl_ready_good_cut_flag) != 0u && rec.bad_cut_count != 0u)
        {
            throw std::runtime_error("SPQR snarl-ready good cut has bad-cut count in " + path);
        }
    }
}

void read_snarl_ready_payload(std::istream &in, std::uint32_t expected_graph_nodes,
                              std::uint32_t expected_graph_edges, std::uint32_t expected_blocks,
                              const std::string &path)
{
    const std::uint32_t version =
        detail::read_scalar<std::uint32_t>(in, "SPQR snarl-ready index version");
    if (version != 1u && version != 2u)
    {
        throw std::runtime_error("unsupported SPQR snarl-ready index version in " + path);
    }
    (void)detail::read_scalar<std::uint32_t>(in, "SPQR snarl-ready index flags");
    read_trivial_vector64(in, snarl_ready_nodes, "SPQR snarl-ready node records");
    validate_snarl_ready_nodes(expected_graph_nodes, expected_blocks, path);
    if (version == 1u)
        return;

    const std::uint64_t node_count =
        detail::read_scalar<std::uint64_t>(in, "SPQR snarl-ready graph node count");
    const std::uint64_t edge_count =
        detail::read_scalar<std::uint64_t>(in, "SPQR snarl-ready graph edge count");
    const std::uint32_t block_count_disk =
        detail::read_scalar<std::uint32_t>(in, "SPQR snarl-ready block count");
    if (node_count != expected_graph_nodes || edge_count != expected_graph_edges ||
        block_count_disk != expected_blocks)
    {
        throw std::runtime_error("SPQR snarl-ready structural count mismatch in " + path);
    }
    const std::uint32_t structural_flags =
        detail::read_scalar<std::uint32_t>(in, "SPQR snarl-ready structural flags");
    const std::uint32_t allowed_flags =
        snarl_ready_component_nodes_identity_flag | snarl_ready_component_edges_identity_flag;
    if ((structural_flags & ~allowed_flags) != 0u)
    {
        throw std::runtime_error("SPQR snarl-ready structural flags are invalid in " + path);
    }
    snarl_ready_component_nodes_identity =
        (structural_flags & snarl_ready_component_nodes_identity_flag) != 0u;
    snarl_ready_component_edges_identity =
        (structural_flags & snarl_ready_component_edges_identity_flag) != 0u;
    read_trivial_vector64(in, snarl_ready_components, "SPQR snarl-ready component records");
    read_u32_vector(in, snarl_ready_component_nodes, "SPQR snarl-ready component nodes");
    read_u32_vector(in, snarl_ready_component_edges, "SPQR snarl-ready component edges");
    read_trivial_vector64(in, snarl_ready_component_edge_records,
                          "SPQR snarl-ready component edge records");
    read_trivial_vector64(in, snarl_ready_blocks, "SPQR snarl-ready block records");
    read_u32_vector(in, snarl_ready_block_nodes, "SPQR snarl-ready block nodes");
    read_u32_vector(in, snarl_ready_block_input_edge_offsets,
                    "SPQR snarl-ready block input-edge offsets");
    read_u32_vector(in, snarl_ready_block_input_edges, "SPQR snarl-ready block input edges");
    read_u8_vector(in, snarl_ready_block_input_edge_orientations,
                   "SPQR snarl-ready block input-edge orientations");
    read_trivial_vector64(in, snarl_ready_block_input_edge_local_endpoints,
                          "SPQR snarl-ready block input-edge local endpoints");
    read_trivial_vector64(in, snarl_ready_cuts, "SPQR snarl-ready cut records");
    read_trivial_vector64(in, snarl_ready_cut_incidences, "SPQR snarl-ready cut incidences");

    const std::size_t node_table_size = snarl_ready_component_nodes_identity
                                            ? static_cast<std::size_t>(expected_graph_nodes)
                                            : snarl_ready_component_nodes.size();
    const std::size_t edge_table_size = snarl_ready_component_edge_records.size();
    if (snarl_ready_component_nodes_identity && !snarl_ready_component_nodes.empty())
    {
        throw std::runtime_error(
            "SPQR snarl-ready identity component nodes section is non-empty in " + path);
    }
    if (!snarl_ready_component_nodes_identity &&
        snarl_ready_component_nodes.size() != expected_graph_nodes)
    {
        throw std::runtime_error("SPQR snarl-ready component node table size mismatch in " + path);
    }
    if (snarl_ready_component_edges_identity && !snarl_ready_component_edges.empty())
    {
        throw std::runtime_error(
            "SPQR snarl-ready identity component edges section is non-empty in " + path);
    }
    if (!snarl_ready_component_edges_identity &&
        snarl_ready_component_edges.size() != expected_graph_edges)
    {
        throw std::runtime_error("SPQR snarl-ready component edge table size mismatch in " + path);
    }
    if (edge_table_size != expected_graph_edges || snarl_ready_blocks.size() != expected_blocks ||
        snarl_ready_block_input_edge_offsets.size() !=
            static_cast<std::size_t>(expected_blocks) + 1u ||
        snarl_ready_block_input_edge_offsets.back() != snarl_ready_block_input_edges.size() ||
        snarl_ready_block_input_edge_local_endpoints.size() != snarl_ready_block_input_edges.size())
    {
        throw std::runtime_error("SPQR snarl-ready structural table size mismatch in " + path);
    }
    if (!snarl_ready_block_input_edge_orientations.empty() &&
        snarl_ready_block_input_edge_orientations.size() != snarl_ready_block_input_edges.size())
    {
        throw std::runtime_error("SPQR snarl-ready block input-edge orientation size mismatch in " +
                                 path);
    }
    for (const auto &rec : snarl_ready_components)
    {
        if (rec.node_begin > rec.node_end || rec.edge_begin > rec.edge_end ||
            rec.node_end > node_table_size || rec.edge_end > edge_table_size)
        {
            throw std::runtime_error("SPQR snarl-ready component range out of bounds in " + path);
        }
    }
    for (std::uint32_t node : snarl_ready_component_nodes)
    {
        if (node >= expected_graph_nodes)
        {
            throw std::runtime_error("SPQR snarl-ready component node out of range in " + path);
        }
    }
    for (std::uint32_t edge : snarl_ready_component_edges)
    {
        if (edge >= expected_graph_edges)
        {
            throw std::runtime_error("SPQR snarl-ready component edge id out of range in " + path);
        }
    }
    for (const auto &edge : snarl_ready_component_edge_records)
    {
        const std::uint8_t src_type = static_cast<std::uint8_t>((edge.type_pair >> 4u) & 0x0fu);
        const std::uint8_t dst_type = static_cast<std::uint8_t>(edge.type_pair & 0x0fu);
        if (edge.src >= expected_graph_nodes || edge.dst >= expected_graph_nodes ||
            edge.edge >= expected_graph_edges ||
            snarl_ready_visit_bit_from_stored(src_type) == 0u ||
            snarl_ready_visit_bit_from_stored(dst_type) == 0u)
        {
            throw std::runtime_error("SPQR snarl-ready component edge record out of range in " +
                                     path);
        }
    }
    for (const auto &block : snarl_ready_blocks)
    {
        if (block.block >= expected_blocks ||
            (block.component != invalid_id && block.component >= snarl_ready_components.size()) ||
            block.node_begin > block.node_end || block.node_end > snarl_ready_block_nodes.size() ||
            block.input_edge_begin > block.input_edge_end ||
            block.input_edge_end > snarl_ready_block_input_edges.size())
        {
            throw std::runtime_error("SPQR snarl-ready block record out of range in " + path);
        }
        const std::uint32_t n_block = block.node_end - block.node_begin;
        for (std::uint32_t p = block.input_edge_begin; p < block.input_edge_end; ++p)
        {
            const auto ep = snarl_ready_block_input_edge_local_endpoints[p];
            if (snarl_ready_block_input_edges[p] >= expected_graph_edges || ep.src >= n_block ||
                ep.dst >= n_block)
            {
                throw std::runtime_error("SPQR snarl-ready block input edge out of range in " +
                                         path);
            }
        }
    }
    for (std::uint32_t node : snarl_ready_block_nodes)
    {
        if (node >= expected_graph_nodes)
        {
            throw std::runtime_error("SPQR snarl-ready block node out of range in " + path);
        }
    }
    constexpr std::uint32_t allowed_cut_flags =
        snarl_ready_cut_is_cut_flag | snarl_ready_cut_good_flag | snarl_ready_cut_bad_here_flag;
    for (const auto &cut : snarl_ready_cuts)
    {
        if ((cut.flags & ~allowed_cut_flags) != 0u ||
            (cut.flags & snarl_ready_cut_is_cut_flag) == 0u ||
            cut.component >= snarl_ready_components.size() || cut.node >= expected_graph_nodes ||
            cut.first_incidence > snarl_ready_cut_incidences.size() ||
            cut.incidence_count > snarl_ready_cut_incidences.size() - cut.first_incidence ||
            ((cut.flags & snarl_ready_cut_bad_here_flag) == 0u &&
             cut.last_bad_block != invalid_id) ||
            ((cut.flags & snarl_ready_cut_bad_here_flag) != 0u &&
             cut.last_bad_block >= expected_blocks))
        {
            throw std::runtime_error("SPQR snarl-ready cut record out of range in " + path);
        }
    }
    for (const auto &incidence : snarl_ready_cut_incidences)
    {
        if (incidence.block >= expected_blocks)
        {
            throw std::runtime_error("SPQR snarl-ready cut incidence block out of range in " +
                                     path);
        }
        const auto &block = snarl_ready_blocks[incidence.block];
        if (incidence.block_local >= block.node_end - block.node_begin)
        {
            throw std::runtime_error("SPQR snarl-ready cut incidence local node out of range in " +
                                     path);
        }
    }
}

void read_macro_tree_cache_payload(std::istream &in, const std::string &path)
{
    const std::uint32_t version =
        detail::read_scalar<std::uint32_t>(in, "SPQR macro-tree cache version");
    if (version != 6u)
    {
        throw std::runtime_error("unsupported SPQR macro-tree cache version in " + path);
    }
    (void)detail::read_scalar<std::uint32_t>(in, "SPQR macro-tree cache flags");
    read_trivial_vector64(in, macro_cache_blocks, "SPQR macro-tree cache block records");
    read_trivial_vector64(in, macro_cache_nodes, "SPQR macro-tree cache macro nodes");
    read_trivial_vector64(in, macro_cache_children, "SPQR macro-tree cache child refs");
    read_trivial_vector64(in, macro_cache_core_edges, "SPQR macro-tree cache core edges");
    read_trivial_vector64(in, macro_cache_core_nodes, "SPQR macro-tree cache core nodes");
    read_trivial_vector64(in, macro_cache_input_endpoints, "SPQR macro-tree cache input endpoints");
    read_trivial_vector64(in, macro_cache_input_edge_ids, "SPQR macro-tree cache input edge ids");
    read_trivial_vector64(in, macro_cache_core_node_inv,
                          "SPQR macro-tree cache core node inverse map");
    read_trivial_vector64(in, macro_cache_core_tree_node_types,
                          "SPQR macro-tree cache core tree node types");
    read_trivial_vector64(in, macro_cache_core_tree_parents,
                          "SPQR macro-tree cache core tree parents");
    read_trivial_vector64(in, macro_cache_core_tree_child_offsets,
                          "SPQR macro-tree cache core tree child offsets");
    read_trivial_vector64(in, macro_cache_core_tree_children,
                          "SPQR macro-tree cache core tree children");
    read_trivial_vector64(in, macro_cache_core_tree_skeleton_offsets,
                          "SPQR macro-tree cache core tree skeleton offsets");
    read_trivial_vector64(in, macro_cache_core_tree_skeleton_edges,
                          "SPQR macro-tree cache core tree skeleton edges");
    read_trivial_vector64(in, macro_cache_core_tree_mapping_offsets,
                          "SPQR macro-tree cache core tree mapping offsets");
    read_trivial_vector64(in, macro_cache_core_tree_mapping,
                          "SPQR macro-tree cache core tree mapping");
    read_trivial_vector64(in, macro_cache_core_tree_skeleton_num_nodes,
                          "SPQR macro-tree cache core tree skeleton node counts");

    auto require_range =
        [&](std::uint64_t begin, std::uint64_t end, std::uint64_t size, const char *what)
    {
        if (begin > end || end > size)
        {
            throw std::runtime_error(std::string("SPQR macro-tree cache ") + what +
                                     " range is out of bounds in " + path);
        }
    };
    for (const auto &rec : macro_cache_blocks)
    {
        require_range(rec.macro_begin, rec.macro_end, macro_cache_nodes.size(), "macro-node");
        require_range(rec.child_begin, rec.child_end, macro_cache_children.size(), "child-ref");
        require_range(rec.core_edge_begin, rec.core_edge_end, macro_cache_core_edges.size(),
                      "core-edge");
        require_range(rec.core_node_begin, rec.core_node_end, macro_cache_core_nodes.size(),
                      "core-node");
        require_range(rec.input_endpoint_begin, rec.input_endpoint_end,
                      macro_cache_input_endpoints.size(), "input-endpoint");
        require_range(rec.core_node_inv_begin, rec.core_node_inv_end,
                      macro_cache_core_node_inv.size(), "core-node inverse");
        require_range(rec.core_tree_node_type_begin, rec.core_tree_node_type_end,
                      macro_cache_core_tree_node_types.size(), "core tree type");
        require_range(rec.core_tree_parent_begin, rec.core_tree_parent_end,
                      macro_cache_core_tree_parents.size(), "core tree parent");
        require_range(rec.core_tree_child_offset_begin, rec.core_tree_child_offset_end,
                      macro_cache_core_tree_child_offsets.size(), "core tree child-offset");
        require_range(rec.core_tree_child_begin, rec.core_tree_child_end,
                      macro_cache_core_tree_children.size(), "core tree child");
        require_range(rec.core_tree_skeleton_offset_begin, rec.core_tree_skeleton_offset_end,
                      macro_cache_core_tree_skeleton_offsets.size(), "core tree skeleton-offset");
        require_range(rec.core_tree_skeleton_edge_begin, rec.core_tree_skeleton_edge_end,
                      macro_cache_core_tree_skeleton_edges.size(), "core tree skeleton-edge");
        require_range(rec.core_tree_mapping_offset_begin, rec.core_tree_mapping_offset_end,
                      macro_cache_core_tree_mapping_offsets.size(), "core tree mapping-offset");
        require_range(rec.core_tree_mapping_begin, rec.core_tree_mapping_end,
                      macro_cache_core_tree_mapping.size(), "core tree mapping");
        require_range(rec.core_tree_skeleton_num_nodes_begin, rec.core_tree_skeleton_num_nodes_end,
                      macro_cache_core_tree_skeleton_num_nodes.size(),
                      "core tree skeleton-node-count");
        if (((rec.input_endpoint_end - rec.input_endpoint_begin) & 1u) != 0u)
        {
            throw std::runtime_error("SPQR macro-tree cache input endpoint count is odd in " +
                                     path);
        }
        if (!macro_cache_input_edge_ids.empty())
        {
            if ((rec.input_endpoint_begin & 1u) != 0u || (rec.input_endpoint_end & 1u) != 0u)
            {
                throw std::runtime_error("SPQR macro-tree cache input endpoint offset is odd in " +
                                         path);
            }
            require_range(rec.input_endpoint_begin / 2u, rec.input_endpoint_end / 2u,
                          macro_cache_input_edge_ids.size(), "input-edge id");
        }
        if (rec.core_tree_node_count != 0u)
        {
            const std::uint64_t n = rec.core_tree_node_count;
            if (rec.core_tree_node_type_end - rec.core_tree_node_type_begin != n ||
                rec.core_tree_parent_end - rec.core_tree_parent_begin != n ||
                rec.core_tree_child_offset_end - rec.core_tree_child_offset_begin != n + 1u ||
                rec.core_tree_skeleton_offset_end - rec.core_tree_skeleton_offset_begin != n + 1u ||
                rec.core_tree_mapping_offset_end - rec.core_tree_mapping_offset_begin != n + 1u ||
                rec.core_tree_skeleton_num_nodes_end - rec.core_tree_skeleton_num_nodes_begin != n)
            {
                throw std::runtime_error(
                    "SPQR macro-tree cache core tree column sizes mismatch in " + path);
            }
        }
    }
}

void write_columnar_sectioned_runtime_binary(std::ostream &out) const
{
    // Sections let commands load only what they need
    detail::write_scalar<std::uint32_t>(out, sectioned_runtime_magic);
    detail::write_scalar<std::uint32_t>(out, 2u);
    detail::write_scalar<std::uint64_t>(out, 0u);
    const std::uint64_t table_offset_field = tellp_u64(out, "columnar sectioned SPQR header");
    detail::write_scalar<std::uint64_t>(out, 0u);

    const SectionCodec codec = selected_section_codec();
    std::vector<SectionEntryDisk> sections;
    std::vector<SectionChunkDirectoryRecord> chunk_directory;
    auto write_column_with_codec =
        [&](std::uint32_t id, const char *what, bool prefer_raw, auto &&write_payload)
    {
        const SectionCodec section_codec = selected_columnar_section_codec(codec, prefer_raw);
        sections.push_back(write_section_payload_with_codec(
            out, id, what, section_codec, std::forward<decltype(write_payload)>(write_payload),
            &chunk_directory));
    };
    auto write_column = [&](std::uint32_t id, const char *what, auto &&write_payload) {
        write_column_with_codec(id, what, false,
                                std::forward<decltype(write_payload)>(write_payload));
    };

    const bool external_graph_edge_tables = !graph_edges.empty();
    const std::uint32_t graph_nodes = graph_node_count();
    constexpr std::uint64_t parallel_graph_edge_limit = 1ull << 30;
    const bool parallel_graph_tables =
        spqri_section_worker_count() > 1 && graph_edges.size() < parallel_graph_edge_limit;
    const bool parallel_prepare = graph_nodes >= (1u << 20) && parallel_graph_tables;
    std::future<NodeRemapTable> node_remap_future;
    std::future<std::pair<bool, NumericLookupWritePlan>> numeric_lookup_future;
    if (parallel_prepare)
    {
        node_remap_future = schedule_section_task([this]() { return build_node_remap_table(); });
        numeric_lookup_future = schedule_section_task(
            [this]()
            {
                NumericLookupWritePlan plan;
                const bool available = build_graph_node_numeric_lookup_write_plan(plan);
                return std::make_pair(available, std::move(plan));
            });
    }

    write_column_with_codec(
        section_id_runtime_header, "columnar SPQR runtime header", true,
        [&](std::ostream &section_out)
        { write_runtime_header_payload(section_out, external_graph_edge_tables); });

    NodeRemapTable shared_node_remap;
    NumericLookupWritePlan numeric_lookup_plan;
    bool has_numeric_lookup_plan = false;
    if (parallel_prepare)
    {
        shared_node_remap = node_remap_future.get();
        auto numeric_lookup = numeric_lookup_future.get();
        has_numeric_lookup_plan = numeric_lookup.first;
        numeric_lookup_plan = std::move(numeric_lookup.second);
    }
    else
    {
        shared_node_remap = build_node_remap_table();
        has_numeric_lookup_plan = build_graph_node_numeric_lookup_write_plan(numeric_lookup_plan);
    }

    std::future<GraphNodeDegrees> graph_node_degrees_future;
    if (parallel_prepare)
    {
        graph_node_degrees_future = schedule_section_task(
            [this, &shared_node_remap]()
            { return build_compact_graph_node_degree_vectors(shared_node_remap); });
    }
    std::shared_future<std::shared_ptr<std::vector<GraphEdgeRecord>>> compact_graph_edges_future;
    if (external_graph_edge_tables && !shared_node_remap.identity &&
        graph_edges.size() >= (1ull << 20) && parallel_graph_tables)
    {
        compact_graph_edges_future =
            schedule_section_task(
                [this, &shared_node_remap]()
                {
                    return std::make_shared<std::vector<GraphEdgeRecord>>(
                        build_compact_graph_edge_records(shared_node_remap));
                })
                .share();
    }
    std::shared_future<GraphComponentsPayload> graph_components_future;
    if (external_graph_edge_tables && parallel_graph_tables)
    {
        graph_components_future =
            schedule_section_task(
                [this, &shared_node_remap, compact_graph_edges_future]() mutable
                {
                    std::shared_ptr<std::vector<GraphEdgeRecord>> compact_edges;
                    if (compact_graph_edges_future.valid())
                    {
                        compact_edges = compact_graph_edges_future.get();
                    }
                    return build_graph_components_payload(shared_node_remap, compact_edges.get());
                })
                .share();
    }

    const bool omit_graph_node_names_section = has_numeric_lookup_plan;
    if (!omit_graph_node_names_section)
    {
        write_column(section_id_graph_node_names, "columnar SPQR graph-node name section",
                     [&](std::ostream &section_out)
                     { write_graph_node_names_payload(section_out); });
    }
    if (has_numeric_lookup_plan)
    {
        auto numeric_lookup_plan_ptr =
            std::make_shared<NumericLookupWritePlan>(std::move(numeric_lookup_plan));
        write_column(
            section_id_graph_node_numeric_lookup, "columnar SPQR graph-node numeric lookup section",
            [numeric_lookup_plan_ptr](std::ostream &section_out)
            { write_graph_node_numeric_lookup_payload(section_out, *numeric_lookup_plan_ptr); });
    }
    GraphNodeDegrees graph_node_degrees;
    if (parallel_prepare)
    {
        graph_node_degrees = graph_node_degrees_future.get();
    }
    else
    {
        graph_node_degrees = build_compact_graph_node_degree_vectors(shared_node_remap);
    }
    write_column(section_id_graph_node_degrees, "columnar SPQR graph-node degree section",
                 [&](std::ostream &section_out) {
                     write_graph_node_degrees_payload(section_out, graph_node_degrees, graph_nodes);
                 });
    write_column(section_id_block_nodes, "columnar SPQR block-node section",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_block_nodes);
                     write_mapped_u32_vector(section_out, block_nodes, shared_node_remap,
                                             "block nodes");
                 });
    write_column(section_id_blocks, "columnar SPQR block-record section",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_blocks);
                     write_compact_records<SlimBlockRecord>(
                         section_out, block_count(),
                         [&](std::uint32_t i)
                         {
                             const auto block = block_at(i);
                             const auto tree_edge_counts = block_tree_edge_counts(i);
                             return SlimBlockRecord{
                                 block.node_begin,       block.node_end,
                                 block.spqr_begin,       block.spqr_end,
                                 block.real_edge_begin,  block.real_edge_end,
                                 tree_edge_counts.first, tree_edge_counts.second};
                         });
                 });
    write_column(section_id_tree_node_original_nodes,
                 "columnar SPQR tree-node original-node section",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_tree_node_original_nodes);
                     write_mapped_u32_vector(section_out, tree_node_original_nodes,
                                             shared_node_remap, "tree-node original nodes");
                 });
    write_column(section_id_tree_node_node_begins,
                 "columnar SPQR tree-node skeleton-node begin column",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_tree_node_node_begins);
                     write_tree_node_node_begins_column(section_out);
                 });
    write_column(
        section_id_tree_node_real_edge_begins, "columnar SPQR tree-node real-edge begin column",
        [&](std::ostream &section_out)
        {
            write_column_payload_header(section_out, section_id_tree_node_real_edge_begins);
            write_tree_node_real_edge_begins_column(section_out);
        });
    write_column(section_id_tree_node_virtual_edge_begins,
                 "columnar SPQR tree-node virtual-edge begin column",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out,
                                                 section_id_tree_node_virtual_edge_begins);
                     write_tree_node_virtual_edge_begins_column(section_out);
                 });
    write_column(section_id_tree_node_node_counts,
                 "columnar SPQR tree-node skeleton-node count column",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_tree_node_node_counts);
                     write_tree_node_node_counts_column(section_out);
                 });
    write_column(
        section_id_tree_node_real_edge_counts, "columnar SPQR tree-node real-edge count column",
        [&](std::ostream &section_out)
        {
            write_column_payload_header(section_out, section_id_tree_node_real_edge_counts);
            write_tree_node_real_edge_counts_column(section_out);
        });
    write_column(section_id_tree_node_virtual_edge_counts,
                 "columnar SPQR tree-node virtual-edge count column",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out,
                                                 section_id_tree_node_virtual_edge_counts);
                     write_tree_node_virtual_edge_counts_column(section_out);
                 });
    write_column(
        section_id_tree_node_types, "columnar SPQR tree-node type section",
        [&](std::ostream &section_out)
        {
            write_column_payload_header(section_out, section_id_tree_node_types);
            const std::uint32_t count = tree_node_count();
            detail::write_scalar<std::uint64_t>(section_out, count);
            constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
            std::vector<std::uint8_t> buffer;
            buffer.reserve(std::min<std::size_t>(target_bytes, count));
            for (std::uint32_t base = 0; base < count;)
            {
                const std::size_t n =
                    std::min<std::size_t>(target_bytes, static_cast<std::size_t>(count - base));
                buffer.clear();
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::uint32_t idx = base + static_cast<std::uint32_t>(i);
                    buffer.push_back(tree_node_at(idx).type);
                }
                write_raw_bytes(section_out, buffer.data(), buffer.size() * sizeof(std::uint8_t));
                base += static_cast<std::uint32_t>(n);
            }
        });
    write_column(
        section_id_virtual_edges, "columnar SPQR virtual-edge section",
        [&](std::ostream &section_out)
        {
            write_column_payload_header(section_out, section_id_virtual_edges);
            write_compact_records<SlimVirtualEdgeRecord>(
                section_out, virtual_edge_count(),
                [&](std::uint32_t i)
                {
                    const auto ve = virtual_edge_at(i);
                    return SlimVirtualEdgeRecord{
                        ve.node1_index, ve.node2_index,
                        remap_graph_node_id(shared_node_remap, ve.pole1, "virtual-edge pole1"),
                        remap_graph_node_id(shared_node_remap, ve.pole2, "virtual-edge pole2")};
                });
        });
    write_column(
        section_id_real_edges, "columnar SPQR real-edge endpoint section",
        [&](std::ostream &section_out)
        {
            write_column_payload_header(section_out, section_id_real_edges);
            if (!real_edge_endpoints.empty())
            {
                write_remapped_edge_records(section_out, real_edge_endpoints, shared_node_remap,
                                            "real-edge endpoints");
            }
            else
            {
                const std::uint32_t real_edge_total = real_edge_count();
                detail::write_scalar<std::uint64_t>(section_out, real_edge_total);
                constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
                const std::size_t records_per_chunk =
                    std::max<std::size_t>(1, target_bytes / sizeof(GraphEdgeRecord));
                if (real_edge_total >= records_per_chunk * 2u && spqri_chunk_worker_count() > 1u)
                {
                    write_prepared_record_chunks<GraphEdgeRecord>(
                        section_out, real_edge_total, records_per_chunk,
                        [&](std::size_t begin, std::size_t end)
                        {
                            std::vector<GraphEdgeRecord> records;
                            records.reserve(end - begin);
                            for (std::size_t i = begin; i < end; ++i)
                            {
                                const auto edge =
                                    real_edge_endpoint_at(static_cast<std::uint32_t>(i));
                                records.push_back(
                                    GraphEdgeRecord{remap_graph_node_id(shared_node_remap, edge.src,
                                                                        "real-edge src"),
                                                    remap_graph_node_id(shared_node_remap, edge.dst,
                                                                        "real-edge dst")});
                            }
                            return records;
                        });
                    return;
                }
                std::vector<GraphEdgeRecord> buffer;
                buffer.reserve(records_per_chunk);
                for (std::size_t base = 0; base < real_edge_total;)
                {
                    const std::size_t n = std::min<std::size_t>(
                        records_per_chunk, static_cast<std::size_t>(real_edge_total) - base);
                    buffer.clear();
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const auto edge =
                            real_edge_endpoint_at(static_cast<std::uint32_t>(base + i));
                        buffer.push_back(GraphEdgeRecord{
                            remap_graph_node_id(shared_node_remap, edge.src, "real-edge src"),
                            remap_graph_node_id(shared_node_remap, edge.dst, "real-edge dst")});
                    }
                    write_raw_bytes(section_out, buffer.data(),
                                    buffer.size() * sizeof(GraphEdgeRecord));
                    base += n;
                }
            }
        });
    write_column_with_codec(
        section_id_block_to_tree_nodes, "columnar SPQR block-to-tree-node section",
        block_to_tree_nodes_identity || block_to_tree_nodes.empty(),
        [&](std::ostream &section_out)
        {
            write_column_payload_header(section_out, section_id_block_to_tree_nodes);
            write_identity_or_u32_vector(section_out, block_to_tree_nodes, tree_node_count(),
                                         block_to_tree_nodes_identity);
        });
    if (!block_input_edge_offsets.empty() || !block_input_edges.empty())
    {
        write_column(section_id_block_input_edges, "columnar SPQR block input-edge order section",
                     [&](std::ostream &section_out)
                     {
                         write_column_payload_header(section_out, section_id_block_input_edges);
                         write_u32_vector(section_out, block_input_edge_offsets);
                         write_u32_vector(section_out, block_input_edges);
                     });
    }
    if (!block_input_edge_orientations.empty())
    {
        write_column(section_id_block_input_edge_orientations,
                     "columnar SPQR block input-edge orientation section",
                     [&](std::ostream &section_out)
                     {
                         write_column_payload_header(section_out,
                                                     section_id_block_input_edge_orientations);
                         write_u8_vector(section_out, block_input_edge_orientations);
                     });
    }
    if (!block_input_edge_local_endpoints.empty())
    {
        if (block_input_edge_local_endpoints.size() != block_input_edges.size())
        {
            throw std::runtime_error("SPQR block input-edge local endpoint count mismatch");
        }
        write_column(section_id_block_input_edge_local_endpoints,
                     "columnar SPQR block input-edge local-endpoint section",
                     [&](std::ostream &section_out)
                     {
                         write_column_payload_header(section_out,
                                                     section_id_block_input_edge_local_endpoints);
                         write_trivial_vector64(section_out, block_input_edge_local_endpoints);
                     });
    }
    write_column(section_id_tree_node_real_edges, "columnar SPQR tree-node real-edge section",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_tree_node_real_edges);
                     write_tree_node_real_edge_index(section_out);
                 });
    write_column(section_id_tree_node_virtual_edges, "columnar SPQR tree-node virtual-edge section",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_tree_node_virtual_edges);
                     write_u32_vector(section_out, tree_node_virtual_edges);
                 });
    write_column(section_id_real_edge_types, "columnar SPQR real-edge type section",
                 [&](std::ostream &section_out)
                 {
                     write_column_payload_header(section_out, section_id_real_edge_types);
                     const std::uint64_t bf_count =
                         bubble_edge_type_count_hint != 0
                             ? bubble_edge_type_count_hint
                             : static_cast<std::uint64_t>(bubble_edge_types.size());
                     detail::write_scalar<std::uint64_t>(section_out, bf_count);
                     write_u8_vector(section_out, real_edge_type_pairs);
                 });
    write_column_with_codec(section_id_block_hashes, "columnar SPQR block-hash section", true,
                            [&](std::ostream &section_out)
                            {
                                write_column_payload_header(section_out, section_id_block_hashes);
                                write_compact_block_hashes(section_out, shared_node_remap);
                            });
    if (!macro_cache_blocks.empty())
    {
        write_column(
            section_id_macro_tree_cache, "columnar SPQR macro-tree/core-SPQR cache section",
            [&](std::ostream &section_out) { write_macro_tree_cache_payload(section_out); });
    }
    if (!snarl_ready_nodes.empty() || can_write_snarl_ready_structural_payload())
    {
        write_column(section_id_snarl_ready, "columnar SPQR snarl-ready index section",
                     [&, compact_graph_edges_future](std::ostream &section_out) mutable
                     {
                         std::shared_ptr<std::vector<GraphEdgeRecord>> compact_edges;
                         if (compact_graph_edges_future.valid())
                         {
                             compact_edges = compact_graph_edges_future.get();
                         }
                         const GraphComponentsPayload *components_payload = nullptr;
                         if (graph_components_future.valid())
                         {
                             components_payload = &graph_components_future.get();
                         }
                         write_snarl_ready_payload(section_out, shared_node_remap,
                                                   compact_edges.get(), components_payload);
                     });
    }

    if (external_graph_edge_tables)
    {
        sections.push_back(write_section_payload_with_codec(
            out, section_id_graph_edge_tables, "columnar SPQR graph-edge table section",
            selected_columnar_section_codec(codec, false),
            [&, compact_graph_edges_future](std::ostream &section_out) mutable
            {
                std::shared_ptr<std::vector<GraphEdgeRecord>> compact_edges;
                if (compact_graph_edges_future.valid())
                {
                    compact_edges = compact_graph_edges_future.get();
                }
                write_graph_edge_tables_binary(section_out, &shared_node_remap,
                                               compact_edges.get());
            },
            &chunk_directory));
    }

    if (external_graph_edge_tables)
    {
        sections.push_back(write_section_payload_with_codec(
            out, section_id_graph_components, "columnar SPQR graph-component partition section",
            selected_columnar_section_codec(codec, false),
            [&, compact_graph_edges_future](std::ostream &section_out) mutable
            {
                if (graph_components_future.valid())
                {
                    write_graph_components_payload(section_out, graph_components_future.get());
                }
                else
                {
                    std::shared_ptr<std::vector<GraphEdgeRecord>> compact_edges;
                    if (compact_graph_edges_future.valid())
                    {
                        compact_edges = compact_graph_edges_future.get();
                    }
                    write_graph_components_binary(section_out, shared_node_remap,
                                                  compact_edges.get());
                }
            },
            &chunk_directory));
    }

    if (!haplotype_paths.empty() && !haplotype_steps.empty())
    {
        sections.push_back(write_section_payload_with_codec(
            out, section_id_haplotypes, "columnar SPQR haplotype path section",
            selected_columnar_section_codec(codec, false), [&](std::ostream &section_out)
            { write_haplotypes_binary(section_out, shared_node_remap); }, &chunk_directory));
    }

    if (!chunk_directory.empty())
    {
        sections.push_back(write_section_payload_with_codec(
            out, section_id_zstd_chunk_directory, "SPQRI zstd chunk directory section",
            SectionCodec::Raw, [&](std::ostream &section_out)
            { write_zstd_chunk_directory_payload(section_out, chunk_directory); }));
    }

    const std::uint64_t table_offset = tellp_u64(out, "columnar sectioned SPQR table");
    detail::write_scalar<std::uint32_t>(out, section_table_magic);
    detail::write_scalar<std::uint32_t>(out, 1u);
    detail::write_scalar<std::uint64_t>(out, sections.size());
    for (const auto &section : sections)
        write_section_entry(out, section);

    const std::uint64_t end_offset = tellp_u64(out, "columnar sectioned SPQR footer");
    seekp_u64(out, table_offset_field, "columnar SPQR table pointer");
    detail::write_scalar<std::uint64_t>(out, table_offset);
    seekp_u64(out, end_offset, "columnar sectioned SPQR end");
}

// Read the .spqri sections. After the small header, the rest can load in parallel.
//
//     header
//       |-- node names and degrees
//       |-- SPQR arrays
//       |-- graph edges, endpoint types and multi-edge flags
//       |-- graph components, if requested
//       `-- haplotype paths, if requested

void read_columnar_runtime_binary(const std::string &path,
                                  const std::vector<SectionEntryDisk> &sections,
                                  const LoadOptions &options, std::uint64_t legacy_offset_bias)
{
    const std::uint64_t offset_bias = options.binary_file_offset_bias;
    preload_zstd_chunk_directory(path, sections, offset_bias, legacy_offset_bias);

    ColumnarRuntimeHeaderDisk header;
    const SectionEntryDisk header_section =
        require_section(sections, section_id_runtime_header, path, "the columnar runtime header");
    read_section_payload_from_file(
        path, header_section, "columnar SPQR runtime header", 1,
        [&](std::istream &section_in)
        {
            read_column_payload_header(section_in, section_id_runtime_header, path);
            header = read_runtime_header_payload(section_in);
        },
        offset_bias);

    const std::uint32_t expected_graph_nodes =
        graph_index::require_spqr_count(header.graph_node_count, "columnar SPQR graph node count");
    const std::uint32_t expected_components =
        graph_index::require_spqr_count(header.component_count, "columnar SPQR component count");
    const std::uint32_t expected_blocks =
        graph_index::require_spqr_count(header.block_count, "columnar SPQR block count");
    const std::uint32_t expected_tree_nodes =
        graph_index::require_spqr_count(header.tree_node_count, "columnar SPQR tree-node count");
    const std::uint32_t expected_virtual_edges = graph_index::require_spqr_count(
        header.virtual_edge_count, "columnar SPQR virtual-edge count");
    const std::uint32_t expected_real_edges =
        graph_index::require_spqr_count(header.real_edge_count, "columnar SPQR real-edge count");
    const std::uint32_t expected_graph_edges =
        graph_index::require_spqr_count(header.graph_edge_count, "columnar SPQR graph-edge count");
    const SectionLoadPlan plan = build_section_load_plan(options);
    const SectionEntryDisk *graph_node_names_section =
        find_section(sections, section_id_graph_node_names);
    const SectionEntryDisk *graph_node_numeric_lookup_section =
        find_section(sections, section_id_graph_node_numeric_lookup);
    const bool use_precomputed_graph_node_numeric_lookup =
        options.prefer_precomputed_graph_node_numeric_lookup && plan.eager_graph_node_name_lookup &&
        graph_node_numeric_lookup_section != nullptr;
    const bool materialize_graph_node_names_from_numeric_lookup =
        !use_precomputed_graph_node_numeric_lookup && graph_node_names_section == nullptr &&
        graph_node_numeric_lookup_section != nullptr;

    std::future<std::vector<char>> tree_node_real_edges_payload_future;
    if (plan.tree_node_real_edges)
    {
        const SectionEntryDisk tree_real_section =
            require_section(sections, section_id_tree_node_real_edges, path,
                            "the columnar tree-node real-edge section");
        tree_node_real_edges_payload_future = schedule_section_task(
            [path, tree_real_section, offset_bias]()
            {
                return read_section_payload_bytes_from_file(
                    path, tree_real_section, "columnar SPQR tree-node real-edge section",
                    selected_zstd_chunk_prefetch(4), offset_bias);
            });
    }

    auto launch_tmp = [&](std::uint32_t id, const char *what, auto read_payload)
    {
        const SectionEntryDisk section = require_section(sections, id, path, what);
        return schedule_section_task(
            [path, section, id, what, read_payload, offset_bias]() mutable
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, what, selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(section_in, id, path);
                        read_payload(tmp, section_in);
                    },
                    offset_bias);
                return tmp;
            });
    };

    std::future<IndexedSpqrTree> node_names_future;
    if (!use_precomputed_graph_node_numeric_lookup &&
        !materialize_graph_node_names_from_numeric_lookup)
    {
        node_names_future =
            launch_tmp(section_id_graph_node_names, "the columnar graph-node name section",
                       [path](IndexedSpqrTree &tmp, std::istream &section_in)
                       { tmp.read_graph_node_names_payload(section_in, path); });
    }
    std::future<IndexedSpqrTree> graph_node_numeric_lookup_future;
    if (use_precomputed_graph_node_numeric_lookup ||
        materialize_graph_node_names_from_numeric_lookup)
    {
        const SectionEntryDisk section = *graph_node_numeric_lookup_section;
        graph_node_numeric_lookup_future = schedule_section_task(
            [path, section, expected_graph_nodes, offset_bias]()
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, "the columnar graph-node numeric lookup section",
                    selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(section_in, section_id_graph_node_numeric_lookup,
                                                   path);
                        tmp.read_graph_node_numeric_lookup_payload(section_in, expected_graph_nodes,
                                                                   path);
                    },
                    offset_bias);
                return tmp;
            });
    }
    std::future<IndexedSpqrTree> degrees_future;
    if (plan.graph_node_degrees)
    {
        degrees_future = launch_tmp(
            section_id_graph_node_degrees, "the columnar graph-node degree section",
            [path, expected_graph_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
            { tmp.read_graph_node_degrees_payload(section_in, expected_graph_nodes, path); });
    }

    const SectionEntryDisk *graph_edge_section =
        find_section(sections, section_id_graph_edge_tables);
    const bool skip_graph_edge_tables = !plan.graph_edge_tables;
    std::future<IndexedSpqrTree> graph_edge_future;
    if (!skip_graph_edge_tables && expected_graph_edges != 0u && graph_edge_section == nullptr)
    {
        throw std::runtime_error(
            "binary SPQR section table is missing the graph-edge table section in " + path);
    }
    if (!skip_graph_edge_tables && graph_edge_section != nullptr)
    {
        const SectionEntryDisk section = *graph_edge_section;
        graph_edge_future = schedule_section_task(
            [path, section, offset_bias]()
            { return load_graph_edge_tables_section_from_file(path, section, offset_bias); });
    }

    std::future<IndexedSpqrTree> graph_components_future;
    const SectionEntryDisk *graph_components_section =
        find_section(sections, section_id_graph_components);
    if (plan.graph_components && graph_components_section != nullptr)
    {
        const SectionEntryDisk section = *graph_components_section;
        graph_components_future = schedule_section_task(
            [path, section, expected_graph_nodes, expected_graph_edges, offset_bias]()
            {
                return load_graph_components_section_from_file(path, section, expected_graph_nodes,
                                                               expected_graph_edges, offset_bias);
            });
    }

    std::future<IndexedSpqrTree> haplotypes_future;
    const SectionEntryDisk *haplotypes_section = find_section(sections, section_id_haplotypes);
    if (plan.haplotypes && haplotypes_section != nullptr)
    {
        const SectionEntryDisk section = *haplotypes_section;
        haplotypes_future = schedule_section_task(
            [path, section, expected_graph_nodes, offset_bias,
             preserve_local_string_ids = options.strict_linear_direct]()
            {
                return load_haplotypes_section_from_file(path, section, expected_graph_nodes,
                                                         preserve_local_string_ids, offset_bias);
            });
    }

    std::future<IndexedSpqrTree> snarl_ready_future;
    const SectionEntryDisk *snarl_ready_section = find_section(sections, section_id_snarl_ready);
    if (plan.snarl_ready && snarl_ready_section != nullptr)
    {
        const SectionEntryDisk section = *snarl_ready_section;
        snarl_ready_future = schedule_section_task(
            [path, section, expected_graph_nodes, expected_graph_edges, expected_blocks,
             offset_bias]()
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, "columnar SPQR snarl-ready index section",
                    selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(section_in, section_id_snarl_ready, path);
                        tmp.read_snarl_ready_payload(section_in, expected_graph_nodes,
                                                     expected_graph_edges, expected_blocks, path);
                    },
                    offset_bias);
                return tmp;
            });
    }

    auto load_requested_graph_view = [&]()
    {
        graph_edge_count_hint = expected_graph_edges;
        if (graph_edge_future.valid())
        {
            IndexedSpqrTree graph_edge_tables = graph_edge_future.get();
            if (graph_edge_tables.graph_edges.size() != expected_graph_edges)
            {
                throw std::runtime_error("columnar SPQR graph-edge count mismatch in " + path);
            }
            take_graph_edge_tables(graph_edge_tables);
        }
    };

    auto load_requested_graph_components = [&]()
    {
        if (graph_components_future.valid())
        {
            IndexedSpqrTree graph_components_tmp = graph_components_future.get();
            graph_components = std::move(graph_components_tmp.graph_components);
            graph_component_nodes = std::move(graph_components_tmp.graph_component_nodes);
            graph_component_edges = std::move(graph_components_tmp.graph_component_edges);
            graph_component_nodes_identity = graph_components_tmp.graph_component_nodes_identity;
            graph_component_edges_identity = graph_components_tmp.graph_component_edges_identity;
        }
    };

    auto load_requested_snarl_ready = [&]()
    {
        if (!snarl_ready_future.valid())
            return;
        IndexedSpqrTree snarl_ready_tmp = snarl_ready_future.get();
        snarl_ready_nodes = std::move(snarl_ready_tmp.snarl_ready_nodes);
        snarl_ready_components = std::move(snarl_ready_tmp.snarl_ready_components);
        snarl_ready_component_nodes = std::move(snarl_ready_tmp.snarl_ready_component_nodes);
        snarl_ready_component_edges = std::move(snarl_ready_tmp.snarl_ready_component_edges);
        snarl_ready_component_edge_records =
            std::move(snarl_ready_tmp.snarl_ready_component_edge_records);
        snarl_ready_component_nodes_identity = snarl_ready_tmp.snarl_ready_component_nodes_identity;
        snarl_ready_component_edges_identity = snarl_ready_tmp.snarl_ready_component_edges_identity;
        snarl_ready_blocks = std::move(snarl_ready_tmp.snarl_ready_blocks);
        snarl_ready_block_nodes = std::move(snarl_ready_tmp.snarl_ready_block_nodes);
        snarl_ready_block_input_edge_offsets =
            std::move(snarl_ready_tmp.snarl_ready_block_input_edge_offsets);
        snarl_ready_block_input_edges = std::move(snarl_ready_tmp.snarl_ready_block_input_edges);
        snarl_ready_block_input_edge_orientations =
            std::move(snarl_ready_tmp.snarl_ready_block_input_edge_orientations);
        snarl_ready_block_input_edge_local_endpoints =
            std::move(snarl_ready_tmp.snarl_ready_block_input_edge_local_endpoints);
        snarl_ready_cuts = std::move(snarl_ready_tmp.snarl_ready_cuts);
        snarl_ready_cut_incidences = std::move(snarl_ready_tmp.snarl_ready_cut_incidences);
    };

    auto load_requested_haplotypes = [&]()
    {
        if (!haplotypes_future.valid())
            return;
        IndexedSpqrTree haplotypes_tmp = haplotypes_future.get();
        const std::size_t local_string_count = haplotypes_tmp.strings.size();
        const std::size_t string_base = strings.size();
        if (options.strict_linear_direct)
        {
            if (string_base > static_cast<std::size_t>(invalid_id) ||
                local_string_count > static_cast<std::size_t>(invalid_id) - string_base)
            {
                throw std::runtime_error("columnar SPQR haplotype metadata string table exceeds "
                                         "the 32-bit index range in " +
                                         path);
            }
            strings.reserve(string_base + local_string_count);
            for (std::string &value : haplotypes_tmp.strings)
            {
                strings.push_back(std::move(value));
            }
        }
        std::vector<std::uint32_t> string_remap;
        if (!options.strict_linear_direct)
        {
            string_remap.reserve(local_string_count);
            for (const std::string &value : haplotypes_tmp.strings)
            {
                string_remap.push_back(intern(value));
            }
        }
        auto remap_string = [&](std::uint32_t old) -> std::uint32_t
        {
            if (old == invalid_id)
                return invalid_id;
            if (old >= local_string_count)
            {
                throw std::runtime_error(
                    "columnar SPQR haplotype metadata string out of range in " + path);
            }
            if (options.strict_linear_direct)
            {
                return static_cast<std::uint32_t>(string_base + static_cast<std::size_t>(old));
            }
            return string_remap[old];
        };
        for (auto &rec : haplotypes_tmp.haplotype_paths)
        {
            rec.name = remap_string(rec.name);
            rec.sample = remap_string(rec.sample);
            rec.locus = remap_string(rec.locus);
        }
        haplotype_paths = std::move(haplotypes_tmp.haplotype_paths);
        haplotype_steps = std::move(haplotypes_tmp.haplotype_steps);
    };

    auto take_graph_node_names = [&](IndexedSpqrTree &tmp)
    {
        strings = std::move(tmp.strings);
        node_names = std::move(tmp.node_names);
        compact_graph_node_count = tmp.compact_graph_node_count;
        graph_node_numeric_names = std::move(tmp.graph_node_numeric_names);
        graph_node_numeric_names32 = std::move(tmp.graph_node_numeric_names32);
        graph_node_numeric_names_dense = tmp.graph_node_numeric_names_dense;
        graph_node_numeric_name_base = tmp.graph_node_numeric_name_base;
        graph_node_numeric_name_valid = std::move(tmp.graph_node_numeric_name_valid);
        graph_node_string_names = std::move(tmp.graph_node_string_names);
    };

    auto load_requested_graph_node_names = [&]()
    {
        if (node_names_future.valid())
        {
            IndexedSpqrTree tmp = node_names_future.get();
            take_graph_node_names(tmp);
        }
        else
        {
            drop_graph_node_name_storage(expected_graph_nodes);
        }
        if (graph_node_count() != expected_graph_nodes)
        {
            throw std::runtime_error("columnar SPQR graph node count mismatch in " + path);
        }
    };

    auto load_requested_graph_degrees = [&]()
    {
        if (!degrees_future.valid())
            return;
        IndexedSpqrTree tmp = degrees_future.get();
        graph_node_in_degrees = std::move(tmp.graph_node_in_degrees);
        graph_node_out_degrees = std::move(tmp.graph_node_out_degrees);
        graph_node_in_degrees8 = std::move(tmp.graph_node_in_degrees8);
        graph_node_out_degrees8 = std::move(tmp.graph_node_out_degrees8);
        graph_node_in_degree_overflow_nodes = std::move(tmp.graph_node_in_degree_overflow_nodes);
        graph_node_in_degree_overflow_values = std::move(tmp.graph_node_in_degree_overflow_values);
        graph_node_out_degree_overflow_nodes = std::move(tmp.graph_node_out_degree_overflow_nodes);
        graph_node_out_degree_overflow_values =
            std::move(tmp.graph_node_out_degree_overflow_values);
    };

    auto validate_requested_graph_view = [&]()
    {
        if (!graph_edge_type_pairs.empty() && graph_edge_type_pairs.size() != graph_edges.size())
        {
            throw std::runtime_error("columnar SPQR graph-edge type count mismatch in " + path);
        }
        if (!graph_edge_multi_flags.empty() && graph_edge_multi_flags.size() != graph_edges.size())
        {
            throw std::runtime_error("columnar SPQR graph-edge multi-link count mismatch in " +
                                     path);
        }
    };

    auto load_requested_graph_node_lookup = [&]()
    {
        if (!graph_node_numeric_lookup_future.valid())
            return;
        IndexedSpqrTree tmp = graph_node_numeric_lookup_future.get();
        if (materialize_graph_node_names_from_numeric_lookup)
        {
            tmp.materialize_graph_node_names_from_numeric_lookup(expected_graph_nodes, path);
            take_graph_node_names(tmp);
            if (graph_node_count() != expected_graph_nodes)
            {
                throw std::runtime_error("columnar SPQR graph-node lookup count mismatch in " +
                                         path);
            }
        }
        else
        {
            graph_node_by_numeric_name = std::move(tmp.graph_node_by_numeric_name);
            graph_node_by_dense_numeric_name = std::move(tmp.graph_node_by_dense_numeric_name);
            graph_node_numeric_lookup_dense = tmp.graph_node_numeric_lookup_dense;
            graph_node_numeric_lookup_dense_domain = tmp.graph_node_numeric_lookup_dense_domain;
            graph_node_numeric_lookup_base = tmp.graph_node_numeric_lookup_base;
            graph_node_numeric_lookup_ready = tmp.graph_node_numeric_lookup_ready;
        }
    };

    if (options.graph_only)
    {
        load_requested_graph_node_names();
        load_requested_graph_degrees();

        component_count_hint = expected_components;
        cut_count_hint = header.cut_count;

        block_count_hint = expected_blocks;

        tree_node_count_hint = expected_tree_nodes;
        virtual_edge_count_hint = expected_virtual_edges;
        slim_record_tables = true;

        real_edge_count_hint = expected_real_edges;
        bubble_edge_type_count_hint = header.bubble_edge_type_count;

        load_requested_graph_view();
        load_requested_graph_components();
        validate_requested_graph_view();

        runtime_indices_ready = true;
        load_requested_graph_node_lookup();
        load_requested_snarl_ready();
        load_requested_haplotypes();
        apply_eager_load_plan_indexes(plan);
        return;
    }

    auto block_nodes_future =
        launch_tmp(section_id_block_nodes, "the columnar block-node section",
                   [](IndexedSpqrTree &tmp, std::istream &section_in)
                   { read_u32_vector(section_in, tmp.block_nodes, "columnar block nodes"); });
    auto blocks_future = launch_tmp(
        section_id_blocks, "the columnar block-record section",
        [path, expected_blocks](IndexedSpqrTree &tmp, std::istream &section_in)
        {
            const std::uint32_t count = read_count(section_in, "columnar block records");
            if (count != expected_blocks)
            {
                throw std::runtime_error("columnar SPQR block count mismatch in " + path);
            }
            tmp.slim_blocks.resize(count);
            if (!tmp.slim_blocks.empty())
            {
                read_raw_bytes(section_in, tmp.slim_blocks.data(),
                               tmp.slim_blocks.size() * sizeof(SlimBlockRecord),
                               "columnar block records payload");
            }
            tmp.block_tree_edge_counts_ready = true;
        });
    std::future<IndexedSpqrTree> tree_node_original_nodes_future;
    if (plan.tree_node_original_nodes)
    {
        tree_node_original_nodes_future = launch_tmp(
            section_id_tree_node_original_nodes, "the columnar tree-node original-node section",
            [](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_u32_vector(section_in, tmp.tree_node_original_nodes,
                                "columnar tree-node original nodes");
            });
    }
    std::future<IndexedSpqrTree> tree_node_node_begins_future;
    std::future<IndexedSpqrTree> tree_node_real_edge_begins_future;
    std::future<IndexedSpqrTree> tree_node_virtual_edge_begins_future;
    std::future<IndexedSpqrTree> tree_node_node_counts_future;
    std::future<IndexedSpqrTree> tree_node_real_edge_counts_future;
    std::future<IndexedSpqrTree> tree_node_virtual_edge_counts_future;
    if (plan.tree_nodes)
    {
        tree_node_node_begins_future = launch_tmp(
            section_id_tree_node_node_begins, "the columnar tree-node skeleton-node begin column",
            [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_u32_vector(section_in, tmp.compact_tree_node_node_begins,
                                "columnar tree-node skeleton-node begins");
                require_compact_tree_node_vector_size(tmp.compact_tree_node_node_begins.size(),
                                                      expected_tree_nodes, "skeleton-node begins",
                                                      path);
            });
        tree_node_real_edge_begins_future = launch_tmp(
            section_id_tree_node_real_edge_begins, "the columnar tree-node real-edge begin column",
            [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_u32_vector(section_in, tmp.compact_tree_node_real_edge_begins,
                                "columnar tree-node real-edge begins");
                require_compact_tree_node_vector_size(tmp.compact_tree_node_real_edge_begins.size(),
                                                      expected_tree_nodes, "real-edge begins",
                                                      path);
            });
        tree_node_virtual_edge_begins_future =
            launch_tmp(section_id_tree_node_virtual_edge_begins,
                       "the columnar tree-node virtual-edge begin column",
                       [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
                       {
                           read_u32_vector(section_in, tmp.compact_tree_node_virtual_edge_begins,
                                           "columnar tree-node virtual-edge begins");
                           require_compact_tree_node_vector_size(
                               tmp.compact_tree_node_virtual_edge_begins.size(),
                               expected_tree_nodes, "virtual-edge begins", path);
                       });
        tree_node_node_counts_future = launch_tmp(
            section_id_tree_node_node_counts, "the columnar tree-node skeleton-node count column",
            [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_tree_node_count_column(
                    section_in, expected_tree_nodes, tmp.compact_tree_node_node_counts16,
                    tmp.compact_tree_node_node_count_overflow_nodes,
                    tmp.compact_tree_node_node_count_overflow_values, "skeleton-node counts", path);
            });
        tree_node_real_edge_counts_future = launch_tmp(
            section_id_tree_node_real_edge_counts, "the columnar tree-node real-edge count column",
            [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_tree_node_count_column(section_in, expected_tree_nodes,
                                            tmp.compact_tree_node_real_edge_counts16,
                                            tmp.compact_tree_node_real_edge_count_overflow_nodes,
                                            tmp.compact_tree_node_real_edge_count_overflow_values,
                                            "real-edge counts", path);
            });
        tree_node_virtual_edge_counts_future = launch_tmp(
            section_id_tree_node_virtual_edge_counts,
            "the columnar tree-node virtual-edge count column",
            [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_tree_node_count_column(
                    section_in, expected_tree_nodes, tmp.compact_tree_node_virtual_edge_counts16,
                    tmp.compact_tree_node_virtual_edge_count_overflow_nodes,
                    tmp.compact_tree_node_virtual_edge_count_overflow_values, "virtual-edge counts",
                    path);
            });
    }
    std::future<IndexedSpqrTree> tree_node_types_future;
    if (plan.tree_node_types)
    {
        tree_node_types_future =
            launch_tmp(section_id_tree_node_types, "the columnar tree-node type section",
                       [path, expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
                       {
                           read_u8_vector(section_in, tmp.slim_tree_node_types,
                                          "columnar tree-node type index");
                           if (tmp.slim_tree_node_types.size() != expected_tree_nodes)
                           {
                               throw std::runtime_error(
                                   "columnar SPQR tree-node type count mismatch in " + path);
                           }
                       });
    }
    std::future<IndexedSpqrTree> virtual_edges_future;
    if (plan.virtual_edges)
    {
        virtual_edges_future = launch_tmp(
            section_id_virtual_edges, "the columnar virtual-edge section",
            [path, expected_virtual_edges](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                const std::uint32_t count = read_count(section_in, "columnar virtual-edge records");
                if (count != expected_virtual_edges)
                {
                    throw std::runtime_error("columnar SPQR virtual-edge count mismatch in " +
                                             path);
                }
                tmp.slim_virtual_edges.resize(count);
                if (!tmp.slim_virtual_edges.empty())
                {
                    read_raw_bytes(section_in, tmp.slim_virtual_edges.data(),
                                   tmp.slim_virtual_edges.size() * sizeof(SlimVirtualEdgeRecord),
                                   "columnar virtual-edge records payload");
                }
            });
    }
    std::future<IndexedSpqrTree> real_edges_future;
    if (plan.real_edges)
    {
        real_edges_future = launch_tmp(
            section_id_real_edges, "the columnar real-edge endpoint section",
            [path, expected_real_edges](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                const std::uint32_t count = read_count(section_in, "columnar real-edge records");
                if (count != expected_real_edges)
                {
                    throw std::runtime_error("columnar SPQR real-edge count mismatch in " + path);
                }
                tmp.real_edge_endpoints.resize(count);
                if (!tmp.real_edge_endpoints.empty())
                {
                    read_raw_bytes(section_in, tmp.real_edge_endpoints.data(),
                                   tmp.real_edge_endpoints.size() * sizeof(GraphEdgeRecord),
                                   "columnar real-edge records payload");
                }
            });
    }
    std::future<IndexedSpqrTree> block_to_tree_nodes_future;
    if (plan.block_to_tree_nodes)
    {
        block_to_tree_nodes_future =
            launch_tmp(section_id_block_to_tree_nodes, "the columnar block-to-tree-node section",
                       [expected_tree_nodes](IndexedSpqrTree &tmp, std::istream &section_in)
                       {
                           tmp.block_to_tree_nodes_identity = read_identity_or_u32_vector(
                               section_in, tmp.block_to_tree_nodes,
                               "columnar block-to-tree-node index", expected_tree_nodes);
                       });
    }
    std::future<IndexedSpqrTree> block_input_edges_future;
    const SectionEntryDisk *block_input_edges_section =
        find_section(sections, section_id_block_input_edges);
    if (plan.block_input_edges && block_input_edges_section != nullptr)
    {
        const SectionEntryDisk section = *block_input_edges_section;
        block_input_edges_future = schedule_section_task(
            [path, section, expected_blocks, offset_bias]()
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, "columnar SPQR block input-edge order section",
                    selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(section_in, section_id_block_input_edges, path);
                        read_u32_vector(section_in, tmp.block_input_edge_offsets,
                                        "columnar block input-edge offsets");
                        read_u32_vector(section_in, tmp.block_input_edges,
                                        "columnar block input-edge order");
                    },
                    offset_bias);
                if (!tmp.block_input_edge_offsets.empty() &&
                    tmp.block_input_edge_offsets.size() !=
                        static_cast<std::size_t>(expected_blocks) + 1u)
                {
                    throw std::runtime_error(
                        "columnar SPQR block input-edge offset count mismatch in " + path);
                }
                std::uint32_t prev = 0;
                for (std::uint32_t off : tmp.block_input_edge_offsets)
                {
                    if (off < prev || off > tmp.block_input_edges.size())
                    {
                        throw std::runtime_error(
                            "columnar SPQR block input-edge offsets are invalid in " + path);
                    }
                    prev = off;
                }
                if (!tmp.block_input_edge_offsets.empty() &&
                    tmp.block_input_edge_offsets.back() != tmp.block_input_edges.size())
                {
                    throw std::runtime_error(
                        "columnar SPQR block input-edge order size mismatch in " + path);
                }
                return tmp;
            });
    }
    std::future<IndexedSpqrTree> block_input_orientations_future;
    const SectionEntryDisk *block_input_orientations_section =
        find_section(sections, section_id_block_input_edge_orientations);
    if (plan.block_input_edges && block_input_orientations_section != nullptr)
    {
        const SectionEntryDisk section = *block_input_orientations_section;
        block_input_orientations_future = schedule_section_task(
            [path, section, offset_bias]()
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, "columnar SPQR block input-edge orientation section",
                    selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(section_in,
                                                   section_id_block_input_edge_orientations, path);
                        read_u8_vector(section_in, tmp.block_input_edge_orientations,
                                       "columnar block input-edge orientations");
                    },
                    offset_bias);
                for (std::uint8_t orientation : tmp.block_input_edge_orientations)
                {
                    if (orientation > 1u)
                    {
                        throw std::runtime_error("columnar SPQR block input-edge orientation "
                                                 "value is invalid in " +
                                                 path);
                    }
                }
                return tmp;
            });
    }
    std::future<IndexedSpqrTree> block_input_local_endpoints_future;
    const SectionEntryDisk *block_input_local_endpoints_section =
        find_section(sections, section_id_block_input_edge_local_endpoints);
    if (plan.block_input_edges && block_input_local_endpoints_section != nullptr)
    {
        const SectionEntryDisk section = *block_input_local_endpoints_section;
        block_input_local_endpoints_future = schedule_section_task(
            [path, section, offset_bias]()
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, "columnar SPQR block input-edge local-endpoint section",
                    selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(
                            section_in, section_id_block_input_edge_local_endpoints, path);
                        read_trivial_vector64<GraphEdgeRecord>(
                            section_in, tmp.block_input_edge_local_endpoints,
                            "columnar block input-edge local endpoints");
                    },
                    offset_bias);
                return tmp;
            });
    }
    std::future<IndexedSpqrTree> tree_node_virtual_edges_future;
    if (plan.tree_node_virtual_edges)
    {
        tree_node_virtual_edges_future = launch_tmp(
            section_id_tree_node_virtual_edges, "the columnar tree-node virtual-edge section",
            [](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_u32_vector(section_in, tmp.tree_node_virtual_edges,
                                "columnar tree-node virtual-edge index");
            });
    }
    std::future<IndexedSpqrTree> real_edge_types_future;
    if (plan.real_edge_types)
    {
        real_edge_types_future =
            launch_tmp(section_id_real_edge_types, "the columnar real-edge type section",
                       [path, expected_real_edges](IndexedSpqrTree &tmp, std::istream &section_in)
                       {
                           tmp.bubble_edge_type_count_hint = detail::read_scalar<std::uint64_t>(
                               section_in, "columnar BubbleFinder edge type count hint");
                           read_u8_vector(section_in, tmp.real_edge_type_pairs,
                                          "columnar real-edge endpoint type index");
                           if (!tmp.real_edge_type_pairs.empty() &&
                               tmp.real_edge_type_pairs.size() != expected_real_edges)
                           {
                               throw std::runtime_error(
                                   "columnar SPQR real-edge type count mismatch in " + path);
                           }
                       });
    }
    std::future<IndexedSpqrTree> block_hashes_future;
    if (plan.block_hashes)
    {
        block_hashes_future = launch_tmp(
            section_id_block_hashes, "the columnar block-hash section",
            [path, expected_blocks](IndexedSpqrTree &tmp, std::istream &section_in)
            {
                read_u64_vector(section_in, tmp.block_node_hashes, "columnar block node hashes");
                if (tmp.block_node_hashes.size() != expected_blocks)
                {
                    throw std::runtime_error("columnar SPQR block hash count mismatch in " + path);
                }
            });
    }

    std::future<IndexedSpqrTree> macro_tree_cache_future;
    const SectionEntryDisk *macro_tree_cache_section =
        find_section(sections, section_id_macro_tree_cache);
    if (plan.macro_tree_cache && macro_tree_cache_section != nullptr)
    {
        const SectionEntryDisk section = *macro_tree_cache_section;
        macro_tree_cache_future = schedule_section_task(
            [path, section, offset_bias]()
            {
                IndexedSpqrTree tmp;
                read_section_payload_from_file(
                    path, section, "columnar SPQR macro-tree/core-SPQR cache section",
                    selected_zstd_chunk_prefetch(4),
                    [&](std::istream &section_in)
                    {
                        read_column_payload_header(section_in, section_id_macro_tree_cache, path);
                        tmp.read_macro_tree_cache_payload(section_in, path);
                    },
                    offset_bias);
                return tmp;
            });
    }

    load_requested_graph_node_names();
    load_requested_graph_degrees();

    component_count_hint = expected_components;
    cut_count_hint = header.cut_count;

    IndexedSpqrTree block_nodes_tmp = block_nodes_future.get();
    block_nodes = std::move(block_nodes_tmp.block_nodes);
    IndexedSpqrTree blocks_tmp = blocks_future.get();
    slim_blocks = std::move(blocks_tmp.slim_blocks);
    block_tree_edge_counts_ready = true;

    if (tree_node_original_nodes_future.valid())
    {
        IndexedSpqrTree tree_node_original_nodes_tmp = tree_node_original_nodes_future.get();
        tree_node_original_nodes = std::move(tree_node_original_nodes_tmp.tree_node_original_nodes);
    }
    if (plan.tree_nodes)
    {
        IndexedSpqrTree node_begins_tmp = tree_node_node_begins_future.get();
        IndexedSpqrTree real_edge_begins_tmp = tree_node_real_edge_begins_future.get();
        IndexedSpqrTree virtual_edge_begins_tmp = tree_node_virtual_edge_begins_future.get();
        IndexedSpqrTree node_counts_tmp = tree_node_node_counts_future.get();
        IndexedSpqrTree real_edge_counts_tmp = tree_node_real_edge_counts_future.get();
        IndexedSpqrTree virtual_edge_counts_tmp = tree_node_virtual_edge_counts_future.get();
        compact_tree_node_node_begins = std::move(node_begins_tmp.compact_tree_node_node_begins);
        compact_tree_node_real_edge_begins =
            std::move(real_edge_begins_tmp.compact_tree_node_real_edge_begins);
        compact_tree_node_virtual_edge_begins =
            std::move(virtual_edge_begins_tmp.compact_tree_node_virtual_edge_begins);
        compact_tree_node_node_counts16 =
            std::move(node_counts_tmp.compact_tree_node_node_counts16);
        compact_tree_node_node_count_overflow_nodes =
            std::move(node_counts_tmp.compact_tree_node_node_count_overflow_nodes);
        compact_tree_node_node_count_overflow_values =
            std::move(node_counts_tmp.compact_tree_node_node_count_overflow_values);
        compact_tree_node_real_edge_counts16 =
            std::move(real_edge_counts_tmp.compact_tree_node_real_edge_counts16);
        compact_tree_node_real_edge_count_overflow_nodes =
            std::move(real_edge_counts_tmp.compact_tree_node_real_edge_count_overflow_nodes);
        compact_tree_node_real_edge_count_overflow_values =
            std::move(real_edge_counts_tmp.compact_tree_node_real_edge_count_overflow_values);
        compact_tree_node_virtual_edge_counts16 =
            std::move(virtual_edge_counts_tmp.compact_tree_node_virtual_edge_counts16);
        compact_tree_node_virtual_edge_count_overflow_nodes =
            std::move(virtual_edge_counts_tmp.compact_tree_node_virtual_edge_count_overflow_nodes);
        compact_tree_node_virtual_edge_count_overflow_values =
            std::move(virtual_edge_counts_tmp.compact_tree_node_virtual_edge_count_overflow_values);
    }
    else
    {
        tree_node_count_hint = expected_tree_nodes;
    }
    if (tree_node_types_future.valid())
    {
        IndexedSpqrTree tree_node_types_tmp = tree_node_types_future.get();
        slim_tree_node_types = std::move(tree_node_types_tmp.slim_tree_node_types);
    }
    if (virtual_edges_future.valid())
    {
        IndexedSpqrTree virtual_edges_tmp = virtual_edges_future.get();
        slim_virtual_edges = std::move(virtual_edges_tmp.slim_virtual_edges);
    }
    else
    {
        virtual_edge_count_hint = expected_virtual_edges;
    }
    slim_record_tables = true;

    if (real_edges_future.valid())
    {
        IndexedSpqrTree real_edges_tmp = real_edges_future.get();
        real_edge_endpoints = std::move(real_edges_tmp.real_edge_endpoints);
    }
    else
    {
        real_edge_count_hint = expected_real_edges;
    }

    if (block_to_tree_nodes_future.valid())
    {
        IndexedSpqrTree block_to_tree_nodes_tmp = block_to_tree_nodes_future.get();
        block_to_tree_nodes = std::move(block_to_tree_nodes_tmp.block_to_tree_nodes);
        block_to_tree_nodes_identity = block_to_tree_nodes_tmp.block_to_tree_nodes_identity;
    }
    if (block_input_edges_future.valid())
    {
        IndexedSpqrTree block_input_edges_tmp = block_input_edges_future.get();
        block_input_edge_offsets = std::move(block_input_edges_tmp.block_input_edge_offsets);
        block_input_edges = std::move(block_input_edges_tmp.block_input_edges);
    }
    if (block_input_orientations_future.valid())
    {
        IndexedSpqrTree block_input_orientations_tmp = block_input_orientations_future.get();
        block_input_edge_orientations =
            std::move(block_input_orientations_tmp.block_input_edge_orientations);
    }
    if (block_input_local_endpoints_future.valid())
    {
        IndexedSpqrTree block_input_local_endpoints_tmp = block_input_local_endpoints_future.get();
        block_input_edge_local_endpoints =
            std::move(block_input_local_endpoints_tmp.block_input_edge_local_endpoints);
    }
    if (!block_input_edge_orientations.empty() &&
        block_input_edge_orientations.size() != block_input_edges.size())
    {
        throw std::runtime_error("columnar SPQR block input-edge orientation size mismatch in " +
                                 path);
    }
    if (!block_input_edge_local_endpoints.empty())
    {
        if (block_input_edge_local_endpoints.size() != block_input_edges.size())
        {
            throw std::runtime_error(
                "columnar SPQR block input-edge local endpoint size mismatch in " + path);
        }
        const std::uint32_t block_total = block_count();
        if (block_input_edge_offsets.size() != static_cast<std::size_t>(block_total) + 1u)
        {
            throw std::runtime_error(
                "columnar SPQR block input-edge local endpoints require block offsets in " + path);
        }
        for (std::uint32_t bi = 0; bi < block_total; ++bi)
        {
            const auto block = block_at(bi);
            const std::uint32_t node_count = block.node_end - block.node_begin;
            const std::uint32_t begin = block_input_edge_offsets[bi];
            const std::uint32_t end = block_input_edge_offsets[bi + 1u];
            for (std::uint32_t p = begin; p < end; ++p)
            {
                const auto &ep = block_input_edge_local_endpoints[p];
                if (ep.src >= node_count || ep.dst >= node_count)
                {
                    throw std::runtime_error(
                        "columnar SPQR block input-edge local endpoint out of range in " + path);
                }
            }
        }
    }

    if (tree_node_virtual_edges_future.valid())
    {
        IndexedSpqrTree tree_node_virtual_edges_tmp = tree_node_virtual_edges_future.get();
        tree_node_virtual_edges = std::move(tree_node_virtual_edges_tmp.tree_node_virtual_edges);
    }

    bubble_edge_type_count_hint = header.bubble_edge_type_count;
    if (real_edge_types_future.valid())
    {
        IndexedSpqrTree real_edge_types_tmp = real_edge_types_future.get();
        bubble_edge_type_count_hint = real_edge_types_tmp.bubble_edge_type_count_hint != 0
                                          ? real_edge_types_tmp.bubble_edge_type_count_hint
                                          : header.bubble_edge_type_count;
        real_edge_type_pairs = std::move(real_edge_types_tmp.real_edge_type_pairs);
    }

    if (block_hashes_future.valid())
    {
        IndexedSpqrTree block_hashes_tmp = block_hashes_future.get();
        block_node_hashes = std::move(block_hashes_tmp.block_node_hashes);
    }
    if (macro_tree_cache_future.valid())
    {
        IndexedSpqrTree macro_tree_cache_tmp = macro_tree_cache_future.get();
        macro_cache_blocks = std::move(macro_tree_cache_tmp.macro_cache_blocks);
        macro_cache_nodes = std::move(macro_tree_cache_tmp.macro_cache_nodes);
        macro_cache_children = std::move(macro_tree_cache_tmp.macro_cache_children);
        macro_cache_core_edges = std::move(macro_tree_cache_tmp.macro_cache_core_edges);
        macro_cache_core_nodes = std::move(macro_tree_cache_tmp.macro_cache_core_nodes);
        macro_cache_input_endpoints = std::move(macro_tree_cache_tmp.macro_cache_input_endpoints);
        macro_cache_input_edge_ids = std::move(macro_tree_cache_tmp.macro_cache_input_edge_ids);
        macro_cache_core_node_inv = std::move(macro_tree_cache_tmp.macro_cache_core_node_inv);
        macro_cache_core_tree_node_types =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_node_types);
        macro_cache_core_tree_parents =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_parents);
        macro_cache_core_tree_child_offsets =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_child_offsets);
        macro_cache_core_tree_children =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_children);
        macro_cache_core_tree_skeleton_offsets =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_skeleton_offsets);
        macro_cache_core_tree_skeleton_edges =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_skeleton_edges);
        macro_cache_core_tree_mapping_offsets =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_mapping_offsets);
        macro_cache_core_tree_mapping =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_mapping);
        macro_cache_core_tree_skeleton_num_nodes =
            std::move(macro_tree_cache_tmp.macro_cache_core_tree_skeleton_num_nodes);
    }

    if (tree_node_real_edges_payload_future.valid())
    {
        std::vector<char> tree_node_real_edges_payload = tree_node_real_edges_payload_future.get();
        MemoryInputBuf tree_real_buf(tree_node_real_edges_payload.data(),
                                     tree_node_real_edges_payload.size());
        std::istream tree_real_in(&tree_real_buf);
        read_column_payload_header(tree_real_in, section_id_tree_node_real_edges, path);
        read_tree_node_real_edge_index(tree_real_in, path);
        drain_stream(tree_real_in, "columnar tree-node real-edge section", path);
    }

    load_requested_graph_view();
    load_requested_graph_components();

    if (block_count() != expected_blocks || tree_node_count() != expected_tree_nodes ||
        virtual_edge_count() != expected_virtual_edges || real_edge_count() != expected_real_edges)
    {
        throw std::runtime_error("columnar SPQR runtime count mismatch in " + path);
    }
    if (!real_edge_type_pairs.empty() && real_edge_type_pairs.size() != real_edge_count())
    {
        throw std::runtime_error("columnar SPQR real-edge type count mismatch in " + path);
    }
    validate_requested_graph_view();

    runtime_indices_ready = true;
    load_requested_graph_node_lookup();
    load_requested_snarl_ready();
    load_requested_haplotypes();
    apply_eager_load_plan_indexes(plan);
}

// Helpers for the small arrays and indexes of the SPQRI file format.
// Helpers that read and write the arrays stored in .spqri files

static std::uint32_t read_count(std::istream &in, const char *what)
{
    const std::uint64_t n = detail::read_scalar<std::uint64_t>(in, what);
    return graph_index::require_spqr_count(n, what);
}

static void write_u32_vector(std::ostream &out, const std::vector<std::uint32_t> &v)
{
    detail::write_scalar<std::uint64_t>(out, v.size());
    if (!v.empty())
    {
        write_raw_bytes(out, v.data(), v.size() * sizeof(std::uint32_t));
    }
}

static void read_u32_vector(std::istream &in, std::vector<std::uint32_t> &v, const char *what)
{
    const std::uint32_t n = read_count(in, what);
    v.resize(n);
    if (!v.empty())
    {
        read_raw_bytes(in, v.data(), v.size() * sizeof(std::uint32_t), what);
    }
}

static void write_u8_vector(std::ostream &out, const std::vector<std::uint8_t> &v)
{
    detail::write_scalar<std::uint64_t>(out, v.size());
    if (!v.empty())
    {
        write_raw_bytes(out, v.data(), v.size() * sizeof(std::uint8_t));
    }
}

static void read_u8_vector(std::istream &in, std::vector<std::uint8_t> &v, const char *what)
{
    const std::uint32_t n = read_count(in, what);
    v.resize(n);
    if (!v.empty())
    {
        read_raw_bytes(in, v.data(), v.size() * sizeof(std::uint8_t), what);
    }
}

static void read_u16_vector(std::istream &in, std::vector<std::uint16_t> &v, const char *what)
{
    const std::uint32_t n = read_count(in, what);
    v.resize(n);
    if (!v.empty())
    {
        read_raw_bytes(in, v.data(), v.size() * sizeof(std::uint16_t), what);
    }
}

static void write_graph_node_degree_table(std::ostream &out,
                                          const std::vector<std::uint32_t> &degrees)
{
    if (degrees.empty())
    {
        detail::write_scalar<std::uint8_t>(out, 0u);
        return;
    }

    std::size_t overflow_count = 0;
    for (std::uint32_t degree : degrees)
    {
        if (degree > std::numeric_limits<std::uint8_t>::max())
        {
            ++overflow_count;
        }
    }

    const std::size_t encoded_bytes = graph_index::checked_add_size(
        degrees.size(),
        graph_index::checked_mul_size(overflow_count, 2u * sizeof(std::uint32_t),
                                      "SPQR graph node degree overflow table"),
        "SPQR graph node degree table");
    const std::size_t raw_bytes = graph_index::checked_mul_size(
        degrees.size(), sizeof(std::uint32_t), "SPQR graph node raw degree table");
    if (encoded_bytes >= raw_bytes)
    {
        detail::write_scalar<std::uint8_t>(out, 2u);
        write_u32_vector(out, degrees);
        return;
    }

    detail::write_scalar<std::uint8_t>(out, 1u);
    std::vector<std::uint8_t> base;
    std::vector<std::uint32_t> overflow_nodes;
    std::vector<std::uint32_t> overflow_values;
    base.reserve(degrees.size());
    overflow_nodes.reserve(overflow_count);
    overflow_values.reserve(overflow_count);
    for (std::uint32_t i = 0; i < degrees.size(); ++i)
    {
        const std::uint32_t degree = degrees[i];
        if (degree > std::numeric_limits<std::uint8_t>::max())
        {
            base.push_back(std::numeric_limits<std::uint8_t>::max());
            overflow_nodes.push_back(i);
            overflow_values.push_back(degree);
        }
        else
        {
            base.push_back(static_cast<std::uint8_t>(degree));
        }
    }
    write_u8_vector(out, base);
    write_u32_vector(out, overflow_nodes);
    write_u32_vector(out, overflow_values);
}

static void read_graph_node_degree_table(std::istream &in, std::uint32_t expected_count,
                                         std::vector<std::uint8_t> &base,
                                         std::vector<std::uint32_t> &overflow_nodes,
                                         std::vector<std::uint32_t> &overflow_values,
                                         std::vector<std::uint32_t> &raw, const std::string &path)
{
    const std::uint8_t encoding =
        detail::read_scalar<std::uint8_t>(in, "compact graph node degree encoding");
    if (encoding == 0u)
    {
        return;
    }
    if (encoding == 1u)
    {
        read_u8_vector(in, base, "compact graph node degree base table");
        read_u32_vector(in, overflow_nodes, "compact graph node degree overflow nodes");
        read_u32_vector(in, overflow_values, "compact graph node degree overflow values");
        if (base.size() != expected_count || overflow_nodes.size() != overflow_values.size())
        {
            throw std::runtime_error(
                "binary SPQR compact runtime has wrong graph node degree table size in " + path);
        }
        std::uint32_t previous = invalid_id;
        for (std::uint32_t i = 0; i < overflow_nodes.size(); ++i)
        {
            const std::uint32_t node = overflow_nodes[i];
            if (node >= expected_count || (i != 0 && node <= previous) ||
                overflow_values[i] <= std::numeric_limits<std::uint8_t>::max())
            {
                throw std::runtime_error(
                    "binary SPQR compact runtime has invalid graph node degree overflow table in " +
                    path);
            }
            previous = node;
        }
        return;
    }
    if (encoding == 2u)
    {
        read_u32_vector(in, raw, "compact graph node raw degree table");
        if (raw.size() != expected_count)
        {
            throw std::runtime_error(
                "binary SPQR compact runtime has wrong raw graph node degree count in " + path);
        }
        return;
    }
    throw std::runtime_error("unsupported compact graph node degree encoding in " + path);
}

void read_graph_node_degree_tables(std::istream &in, std::uint32_t graph_nodes,
                                   const std::string &path)
{
    read_graph_node_degree_table(in, graph_nodes, graph_node_in_degrees8,
                                 graph_node_in_degree_overflow_nodes,
                                 graph_node_in_degree_overflow_values, graph_node_in_degrees, path);
    read_graph_node_degree_table(
        in, graph_nodes, graph_node_out_degrees8, graph_node_out_degree_overflow_nodes,
        graph_node_out_degree_overflow_values, graph_node_out_degrees, path);
}

static void write_u64_vector(std::ostream &out, const std::vector<std::uint64_t> &v)
{
    detail::write_scalar<std::uint64_t>(out, v.size());
    if (!v.empty())
    {
        write_raw_bytes(out, v.data(), v.size() * sizeof(std::uint64_t));
    }
}

static void read_u64_vector(std::istream &in, std::vector<std::uint64_t> &v, const char *what)
{
    const std::uint32_t n = read_count(in, what);
    v.resize(n);
    if (!v.empty())
    {
        read_raw_bytes(in, v.data(), v.size() * sizeof(std::uint64_t), what);
    }
}

static bool is_identity_u32_vector(const std::vector<std::uint32_t> &v)
{
    for (std::uint32_t i = 0; i < v.size(); ++i)
    {
        if (v[i] != i)
            return false;
    }
    return true;
}

static void write_identity_or_u32_vector(std::ostream &out, const std::vector<std::uint32_t> &v,
                                         std::uint32_t expected_identity_count,
                                         bool already_identity = false)
{
    const bool identity =
        already_identity || (v.size() == expected_identity_count && is_identity_u32_vector(v));
    detail::write_scalar<std::uint8_t>(out, identity ? 1u : 0u);
    if (identity)
    {
        detail::write_scalar<std::uint64_t>(out, expected_identity_count);
    }
    else
    {
        write_u32_vector(out, v);
    }
}

static bool read_identity_or_u32_vector(std::istream &in, std::vector<std::uint32_t> &v,
                                        const char *what, std::uint32_t expected_identity_count)
{
    const std::uint8_t encoding = detail::read_scalar<std::uint8_t>(in, what);
    if (encoding == 1u)
    {
        const std::uint32_t count = read_count(in, what);
        if (count != expected_identity_count)
        {
            throw std::runtime_error(
                std::string("binary SPQR compact identity index count mismatch: ") + what);
        }
        drop_storage(v);
        return true;
    }
    if (encoding != 0u)
    {
        throw std::runtime_error(
            std::string("unsupported binary SPQR compact identity index encoding: ") + what);
    }
    read_u32_vector(in, v, what);
    return false;
}

std::uint32_t tree_node_real_index_count() const
{
    const std::uint32_t tree_count = tree_node_count();
    std::uint32_t count = 0;
    for (std::uint32_t i = 0; i < tree_count; ++i)
    {
        const auto tn = tree_node_at(i);
        count = std::max(count, tn.real_edge_end);
    }
    return count;
}

bool can_encode_tree_node_real_edge_ranges() const
{
    const std::uint32_t count = tree_node_count();
    if (tree_node_real_edges_range)
    {
        return tree_node_real_edge_firsts.size() == count;
    }
    if (tree_node_real_edges_identity)
    {
        return true;
    }
    const std::uint32_t logical_count = tree_node_real_index_count();
    if (tree_node_real_edges.size() != logical_count)
    {
        return false;
    }
    for (std::uint32_t i = 0; i < count; ++i)
    {
        const auto tn = tree_node_at(i);
        if (tn.real_edge_begin == tn.real_edge_end)
            continue;
        if (tn.real_edge_end > tree_node_real_edges.size())
            return false;
        for (std::uint32_t p = tn.real_edge_begin + 1u; p < tn.real_edge_end; ++p)
        {
            if (tree_node_real_edges[p] != tree_node_real_edges[p - 1u] + 1u)
            {
                return false;
            }
        }
    }
    return true;
}

std::uint32_t tree_node_real_edge_first_for_write(std::uint32_t tree_node_index) const
{
    const auto tn = tree_node_at(tree_node_index);
    if (tn.real_edge_begin == tn.real_edge_end)
    {
        return invalid_id;
    }
    if (tree_node_real_edges_range)
    {
        if (tree_node_index >= tree_node_real_edge_firsts.size())
        {
            throw std::runtime_error("SPQR compact tree-node real-edge range table is truncated");
        }
        return tree_node_real_edge_firsts[tree_node_index];
    }
    if (tree_node_real_edges_identity)
    {
        return tn.real_edge_begin;
    }
    if (tn.real_edge_begin >= tree_node_real_edges.size())
    {
        throw std::runtime_error("SPQR compact tree-node real-edge range is out of bounds");
    }
    return tree_node_real_edges[tn.real_edge_begin];
}

void write_tree_node_real_edge_firsts(std::ostream &out) const
{
    const std::uint32_t count = tree_node_count();
    detail::write_scalar<std::uint64_t>(out, count);
    constexpr std::size_t target_bytes = 4ull * 1024ull * 1024ull;
    const std::size_t values_per_chunk =
        std::max<std::size_t>(1, target_bytes / sizeof(std::uint32_t));
    std::vector<std::uint32_t> buffer;
    buffer.reserve(values_per_chunk);
    for (std::uint32_t base = 0; base < count;)
    {
        const std::size_t n = std::min<std::size_t>(values_per_chunk, count - base);
        buffer.clear();
        for (std::size_t i = 0; i < n; ++i)
        {
            buffer.push_back(
                tree_node_real_edge_first_for_write(base + static_cast<std::uint32_t>(i)));
        }
        write_raw_bytes(out, buffer.data(), buffer.size() * sizeof(std::uint32_t));
        base += static_cast<std::uint32_t>(n);
    }
}

void write_tree_node_real_edge_index(std::ostream &out) const
{
    const std::uint32_t logical_count = tree_node_real_index_count();
    const bool identity =
        tree_node_real_edges_identity || (tree_node_real_edges.size() == logical_count &&
                                          is_identity_u32_vector(tree_node_real_edges));
    if (identity)
    {
        detail::write_scalar<std::uint8_t>(out, 1u);
        detail::write_scalar<std::uint64_t>(out, logical_count);
        return;
    }
    if (can_encode_tree_node_real_edge_ranges())
    {
        detail::write_scalar<std::uint8_t>(out, 2u);
        detail::write_scalar<std::uint64_t>(out, logical_count);
        write_tree_node_real_edge_firsts(out);
        return;
    }

    detail::write_scalar<std::uint8_t>(out, 0u);
    if (identity)
    {
        detail::write_scalar<std::uint64_t>(out, logical_count);
    }
    else
    {
        write_u32_vector(out, tree_node_real_edges);
    }
}

void validate_tree_node_real_edge_range_count(std::uint32_t logical_count,
                                              const std::string &path) const
{
    const std::uint32_t count = tree_node_count();
    for (std::uint32_t i = 0; i < count; ++i)
    {
        const auto tn = tree_node_at(i);
        if (tn.real_edge_end < tn.real_edge_begin || tn.real_edge_end > logical_count)
        {
            throw std::runtime_error(
                "binary SPQR compact runtime has invalid tree-node real-edge range in " + path);
        }
    }
}

void read_tree_node_real_edge_index(std::istream &in, const std::string &path)
{
    const std::uint8_t encoding =
        detail::read_scalar<std::uint8_t>(in, "compact tree-node real-edge index encoding");
    if (encoding == 2u)
    {
        const std::uint32_t logical_count =
            read_count(in, "compact tree-node real-edge range count");
        validate_tree_node_real_edge_range_count(logical_count, path);
        read_u32_vector(in, tree_node_real_edge_firsts, "compact tree-node real-edge first index");
        const std::uint32_t tree_total = tree_node_count();
        if (tree_node_real_edge_firsts.size() != tree_total)
        {
            throw std::runtime_error(
                "binary SPQR compact runtime has wrong tree-node real-edge first count in " + path);
        }
        const std::uint32_t real_edge_count = this->real_edge_count();
        for (std::uint32_t i = 0; i < tree_total; ++i)
        {
            const auto tn = tree_node_at(i);
            const std::uint32_t first = tree_node_real_edge_firsts[i];
            if (tn.real_edge_begin == tn.real_edge_end)
                continue;
            const std::uint32_t len = tn.real_edge_end - tn.real_edge_begin;
            if (first == invalid_id || len > real_edge_count || first > real_edge_count - len)
            {
                throw std::runtime_error(
                    "binary SPQR compact runtime has invalid tree-node real-edge first in " + path);
            }
        }
        drop_storage(tree_node_real_edges);
        tree_node_real_edges_identity = false;
        tree_node_real_edges_range = true;
        return;
    }
    if (encoding == 1u)
    {
        const std::uint32_t logical_count =
            read_count(in, "compact tree-node real-edge identity count");
        validate_tree_node_real_edge_range_count(logical_count, path);
        drop_storage(tree_node_real_edges);
        drop_storage(tree_node_real_edge_firsts);
        tree_node_real_edges_identity = true;
        tree_node_real_edges_range = false;
        return;
    }
    if (encoding != 0u)
    {
        throw std::runtime_error(
            "unsupported binary SPQR compact tree-node real-edge index encoding in " + path);
    }
    read_u32_vector(in, tree_node_real_edges, "compact tree-node real-edge index");
    drop_storage(tree_node_real_edge_firsts);
    tree_node_real_edges_identity = false;
    tree_node_real_edges_range = false;
}

void build_bubble_edge_type_index()
{
    bubble_edge_type_count_hint = bubble_edge_types.size();
    real_edge_type_pairs.assign(real_edges.size(), 0);
    if (bubble_edge_types.empty())
        return;

    std::unordered_map<std::uint32_t, std::uint32_t> real_edge_by_name;
    real_edge_by_name.reserve(real_edges.size());
    for (std::uint32_t i = 0; i < real_edges.size(); ++i)
    {
        real_edge_by_name[real_edges[i].name] = i;
    }

    for (const auto &rec : bubble_edge_types)
    {
        const std::uint32_t edge_index = find_or_invalid(real_edge_by_name, rec.edge);
        if (edge_index == invalid_id || edge_index >= real_edge_type_pairs.size())
            continue;
        real_edge_type_pairs[edge_index] =
            static_cast<std::uint8_t>((rec.src_type << 4) | (rec.dst_type & 0x0fu));
    }
}
