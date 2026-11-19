// Members of the SPQR index class that hold it in memory, build its lookup tables and load or save it.

// Data kept in RAM for one index. Most vectors are flat.

std::string format_version;
std::string format_url;
std::string graph_view;
std::uint64_t cut_count_hint = 0;
std::uint64_t component_count_hint = 0;
std::uint64_t block_count_hint = 0;
std::uint64_t tree_node_count_hint = 0;
std::uint64_t virtual_edge_count_hint = 0;
std::uint64_t real_edge_count_hint = 0;

std::vector<std::string> strings;
std::vector<std::uint32_t> component_nodes;
std::vector<ComponentRecord> components;
std::vector<std::uint32_t> block_nodes;
std::vector<BlockRecord> blocks;
std::vector<std::uint32_t> cut_blocks;
std::vector<CutRecord> cuts;
std::vector<std::uint32_t> tree_node_original_nodes;
std::vector<TreeNodeRecord> tree_nodes;
std::vector<VirtualEdgeRecord> virtual_edges;
std::vector<SlimBlockRecord> slim_blocks;
std::vector<std::uint8_t> slim_tree_node_types;
std::vector<std::uint32_t> compact_tree_node_node_begins;
std::vector<std::uint32_t> compact_tree_node_real_edge_begins;
std::vector<std::uint32_t> compact_tree_node_virtual_edge_begins;
std::vector<std::uint16_t> compact_tree_node_node_counts16;
std::vector<std::uint16_t> compact_tree_node_real_edge_counts16;
std::vector<std::uint16_t> compact_tree_node_virtual_edge_counts16;
std::vector<std::uint32_t> compact_tree_node_node_count_overflow_nodes;
std::vector<std::uint32_t> compact_tree_node_node_count_overflow_values;
std::vector<std::uint32_t> compact_tree_node_real_edge_count_overflow_nodes;
std::vector<std::uint32_t> compact_tree_node_real_edge_count_overflow_values;
std::vector<std::uint32_t> compact_tree_node_virtual_edge_count_overflow_nodes;
std::vector<std::uint32_t> compact_tree_node_virtual_edge_count_overflow_values;
std::vector<SlimVirtualEdgeRecord> slim_virtual_edges;
bool slim_record_tables = false;
std::vector<RealEdgeRecord> real_edges;
std::vector<GraphEdgeRecord> real_edge_endpoints;
std::vector<GraphEdgeRecord> graph_edges;
std::vector<GraphComponentRecord> graph_components;
std::vector<std::uint32_t> graph_component_nodes;
std::vector<std::uint32_t> graph_component_edges;
bool graph_component_nodes_identity = false;
bool graph_component_edges_identity = false;

std::vector<GraphComponentRecord> snarl_ready_components;
std::vector<std::uint32_t> snarl_ready_component_nodes;
std::vector<std::uint32_t> snarl_ready_component_edges;
std::vector<SnarlReadyComponentEdgeRecord> snarl_ready_component_edge_records;
bool snarl_ready_component_nodes_identity = false;
bool snarl_ready_component_edges_identity = false;
std::vector<SnarlReadyBlockRecord> snarl_ready_blocks;
std::vector<std::uint32_t> snarl_ready_block_nodes;
std::vector<std::uint32_t> snarl_ready_block_input_edge_offsets;
std::vector<std::uint32_t> snarl_ready_block_input_edges;
std::vector<std::uint8_t> snarl_ready_block_input_edge_orientations;
std::vector<GraphEdgeRecord> snarl_ready_block_input_edge_local_endpoints;
std::vector<SnarlReadyCutRecord> snarl_ready_cuts;
std::vector<SnarlReadyCutIncidenceRecord> snarl_ready_cut_incidences;
std::vector<SnarlReadyNodeRecord> snarl_ready_nodes;
std::vector<BubbleEdgeTypeRecord> bubble_edge_types;
std::uint64_t bubble_edge_type_count_hint = 0;
std::uint64_t graph_edge_count_hint = 0;
spqr_partition_index::topology_view::MappedTopologyEdgeColumn borrowed_graph_edge_records{};
std::uint64_t borrowed_graph_edge_record_count = 0;

// Optional haplotype data. Every path uses a range in the shared step list.
//   haplotype_paths[i] -> haplotype_steps[step_begin ... step_end)
std::vector<HaplotypePathRecord> haplotype_paths;
std::vector<HaplotypeStepRecord> haplotype_steps;

std::vector<std::uint32_t> block_to_tree_nodes;
std::vector<std::uint32_t> block_input_edge_offsets;
std::vector<std::uint32_t> block_input_edges;
std::vector<std::uint8_t> block_input_edge_orientations;
std::vector<GraphEdgeRecord> block_input_edge_local_endpoints;
std::vector<std::uint32_t> tree_node_real_edges;
std::vector<std::uint32_t> tree_node_real_edge_firsts;
std::vector<std::uint32_t> tree_node_virtual_edges;
bool block_to_tree_nodes_identity = false;
bool tree_node_real_edges_identity = false;
bool tree_node_real_edges_range = false;
std::vector<std::uint32_t> node_names;
std::vector<std::uint8_t> real_edge_type_pairs;
std::vector<std::uint8_t> graph_edge_type_pairs;
std::vector<std::uint8_t> graph_edge_multi_flags;
std::vector<std::uint64_t> block_node_hashes;
std::uint32_t compact_graph_node_count = 0;
std::vector<std::uint32_t> graph_node_in_degrees;
std::vector<std::uint32_t> graph_node_out_degrees;
std::vector<std::uint8_t> graph_node_in_degrees8;
std::vector<std::uint8_t> graph_node_out_degrees8;
std::vector<std::uint32_t> graph_node_in_degree_overflow_nodes;
std::vector<std::uint32_t> graph_node_in_degree_overflow_values;
std::vector<std::uint32_t> graph_node_out_degree_overflow_nodes;
std::vector<std::uint32_t> graph_node_out_degree_overflow_values;
std::vector<std::uint64_t> graph_node_numeric_names;
std::vector<std::uint32_t> graph_node_numeric_names32;
bool graph_node_numeric_names_dense = false;
std::uint64_t graph_node_numeric_name_base = 0;
std::vector<std::uint8_t> graph_node_numeric_name_valid;
std::vector<std::pair<std::uint32_t, std::string>> graph_node_string_names;

std::vector<MacroCacheBlockRecord> macro_cache_blocks;
std::vector<MacroCacheNodeRecord> macro_cache_nodes;
std::vector<std::uint64_t> macro_cache_children;
std::vector<MacroCacheCoreEdgeRecord> macro_cache_core_edges;
std::vector<std::uint32_t> macro_cache_core_nodes;
std::vector<std::uint32_t> macro_cache_input_endpoints;
std::vector<std::uint32_t> macro_cache_input_edge_ids;
std::vector<std::uint32_t> macro_cache_core_node_inv;
std::vector<std::uint8_t> macro_cache_core_tree_node_types;
std::vector<std::uint32_t> macro_cache_core_tree_parents;
std::vector<std::uint32_t> macro_cache_core_tree_child_offsets;
std::vector<std::uint32_t> macro_cache_core_tree_children;
std::vector<std::uint32_t> macro_cache_core_tree_skeleton_offsets;
std::vector<MacroCacheSkeletonEdgeRecord> macro_cache_core_tree_skeleton_edges;
std::vector<std::uint32_t> macro_cache_core_tree_mapping_offsets;
std::vector<std::uint32_t> macro_cache_core_tree_mapping;
std::vector<std::uint32_t> macro_cache_core_tree_skeleton_num_nodes;
mutable std::vector<std::uint32_t> macro_cache_block_lookup;
mutable std::vector<std::uint64_t> macro_cache_input_edge_id_begin_by_record;
mutable bool macro_cache_block_lookup_ready = false;

std::unordered_map<std::string, std::uint32_t> string_to_id;
std::unordered_map<std::uint32_t, std::uint32_t> component_by_name;
std::unordered_map<std::uint32_t, std::uint32_t> block_by_name;
std::unordered_map<std::uint32_t, std::uint32_t> tree_node_by_name;
std::unordered_map<std::uint32_t, std::uint32_t> node_ordinal_by_name;
std::vector<std::uint32_t> blocks_by_node_hash;
std::unordered_map<std::string_view, std::uint32_t> graph_node_by_name;
std::unordered_map<std::uint64_t, std::uint32_t> graph_node_by_numeric_name;
std::vector<std::uint32_t> graph_node_by_dense_numeric_name;
bool block_tree_edge_counts_ready = false;

// Builds the indexes in memory and uses them to look up data.
// Builds the SPQR index in memory and looks data up in it

template <typename T> static void drop_storage(T &value)
{
    value.clear();
    value.shrink_to_fit();
}

std::uint32_t intern(std::string_view value)
{
    if (string_to_id.empty() && !strings.empty())
    {
        rebuild_lookup_maps();
    }
    std::string key(value);
    auto it = string_to_id.find(key);
    if (it != string_to_id.end())
        return it->second;
    invalidate_graph_node_lookup();
    const std::uint32_t id =
        graph_index::require_spqr_count_size(strings.size(), "SPQR index string table");
    strings.emplace_back(std::move(key));
    string_to_id.emplace(strings.back(), id);
    return id;
}

void drop_bubble_edge_type_records()
{
    if (!bubble_edge_types.empty())
    {
        bubble_edge_type_count_hint = bubble_edge_types.size();
    }
    std::vector<BubbleEdgeTypeRecord>().swap(bubble_edge_types);
}

void drop_graph_edge_tables()
{
    if (!graph_edges.empty())
    {
        graph_edge_count_hint = graph_edges.size();
    }
    else if (has_borrowed_graph_edge_records())
    {
        graph_edge_count_hint = borrowed_graph_edge_record_count;
    }
    std::vector<GraphEdgeRecord>().swap(graph_edges);
    std::vector<std::uint8_t>().swap(graph_edge_type_pairs);
    std::vector<std::uint8_t>().swap(graph_edge_multi_flags);
    borrowed_graph_edge_records = {};
    borrowed_graph_edge_record_count = 0;
}

static std::uint8_t
graph_edge_type_pair_from_topology_orientation(std::uint8_t orientation) noexcept
{
    const std::uint8_t source_type = (orientation & 1u) == 0u ? 1u : 2u;
    const std::uint8_t target_type = (orientation & 2u) == 0u ? 2u : 1u;
    return static_cast<std::uint8_t>((source_type << 4u) | target_type);
}

void borrow_topology_graph_edges(
    spqr_partition_index::topology_view::MappedTopologyEdgeColumn edges)
{
    if (!graph_edges.empty() || !graph_edge_type_pairs.empty())
    {
        throw std::runtime_error(
            "cannot borrow mapped graph edges over materialized graph-edge tables");
    }
    borrowed_graph_edge_records = edges;
    borrowed_graph_edge_record_count = edges.size;
    graph_edge_count_hint = edges.size;
}

bool has_borrowed_graph_edge_records() const noexcept
{
    return borrowed_graph_edge_records.data != nullptr ||
           borrowed_graph_edge_records.packed_data != nullptr;
}

std::uint64_t graph_edge_record_count() const
{
    if (!graph_edges.empty())
        return graph_edges.size();
    if (has_borrowed_graph_edge_records())
        return borrowed_graph_edge_record_count;
    return 0;
}

bool has_complete_graph_edge_records() const
{
    return graph_edge_record_count() == graph_edge_count();
}

std::uint64_t graph_edge_type_pair_count() const
{
    if (!graph_edge_type_pairs.empty())
        return graph_edge_type_pairs.size();
    if (has_borrowed_graph_edge_records())
        return borrowed_graph_edge_record_count;
    return 0;
}

bool has_complete_graph_edge_type_pairs() const
{
    return graph_edge_type_pair_count() == graph_edge_record_count();
}

GraphEdgeRecord graph_edge_record_at(std::uint64_t i) const
{
    if (!graph_edges.empty())
    {
        if (i >= graph_edges.size())
        {
            throw std::out_of_range("SPQR index graph edge id out of range");
        }
        return graph_edges[static_cast<std::size_t>(i)];
    }
    if (has_borrowed_graph_edge_records())
    {
        if (i >= borrowed_graph_edge_record_count)
        {
            throw std::out_of_range("SPQR index borrowed graph edge id out of range");
        }
        const auto edge = borrowed_graph_edge_records.at(i);
        return GraphEdgeRecord{edge.source, edge.target};
    }
    throw std::out_of_range("SPQR index graph edge table is not loaded");
}

std::uint8_t graph_edge_type_pair_at(std::uint64_t i) const
{
    if (!graph_edge_type_pairs.empty())
    {
        if (i >= graph_edge_type_pairs.size())
        {
            throw std::out_of_range("SPQR index graph edge type id out of range");
        }
        return graph_edge_type_pairs[static_cast<std::size_t>(i)];
    }
    if (has_borrowed_graph_edge_records())
    {
        if (i >= borrowed_graph_edge_record_count)
        {
            throw std::out_of_range("SPQR index borrowed graph edge type id out of range");
        }
        const auto edge = borrowed_graph_edge_records.at(i);
        return graph_edge_type_pair_from_topology_orientation(edge.orientation);
    }
    throw std::out_of_range("SPQR index graph edge type table is not loaded");
}

bool has_graph_components() const
{
    return !graph_components.empty() &&
           (graph_component_nodes_identity || !graph_component_nodes.empty()) &&
           (graph_component_edges_identity || !graph_component_edges.empty());
}

const std::string &name(std::uint32_t id) const
{
    if (id >= strings.size())
    {
        throw std::out_of_range("SPQR index string id out of range");
    }
    return strings[id];
}

bool has_compact_numeric_graph_node_names() const
{
    const std::uint32_t n = graph_node_count();
    return n != 0 && (graph_node_numeric_names_dense || graph_node_numeric_names.size() == n ||
                      graph_node_numeric_names32.size() == n);
}

std::uint32_t graph_node_count() const
{
    if (compact_graph_node_count != 0)
        return compact_graph_node_count;
    return graph_index::require_spqr_count_size(node_names.size(), "SPQR index graph node count");
}

std::uint64_t graph_edge_count() const
{
    if (!graph_edges.empty())
        return graph_edges.size();
    if (has_borrowed_graph_edge_records())
        return borrowed_graph_edge_record_count;
    return graph_edge_count_hint;
}

std::uint64_t component_count() const
{
    return components.empty() ? component_count_hint
                              : static_cast<std::uint64_t>(components.size());
}

std::uint32_t block_count() const
{
    if (blocks.empty() && slim_blocks.empty() && block_count_hint != 0)
    {
        return graph_index::require_spqr_count(block_count_hint, "SPQR index block count");
    }
    return graph_index::require_spqr_count_size(
        slim_record_tables ? slim_blocks.size() : blocks.size(), "SPQR index block count");
}

std::uint32_t tree_node_count() const
{
    if (slim_record_tables)
    {
        if (compact_tree_node_ranges_active())
        {
            return graph_index::require_spqr_count_size(compact_tree_node_node_begins.size(),
                                                        "SPQR index compact tree-node count");
        }
        return graph_index::require_spqr_count(tree_node_count_hint, "SPQR index tree-node count");
    }
    return graph_index::require_spqr_count_size(tree_nodes.size(), "SPQR index tree-node count");
}

std::uint32_t virtual_edge_count() const
{
    if (slim_virtual_edges.empty() && virtual_edges.empty() && virtual_edge_count_hint != 0)
    {
        return graph_index::require_spqr_count(virtual_edge_count_hint,
                                               "SPQR index virtual-edge count");
    }
    return graph_index::require_spqr_count_size(slim_record_tables ? slim_virtual_edges.size()
                                                                   : virtual_edges.size(),
                                                "SPQR index virtual-edge count");
}

BlockRecord block_at(std::uint32_t i) const
{
    if (slim_record_tables)
    {
        if (i >= slim_blocks.size())
        {
            throw std::out_of_range("SPQR index slim block out of range");
        }
        const auto &r = slim_blocks[i];
        BlockRecord out{};
        out.node_begin = r.node_begin;
        out.node_end = r.node_end;
        out.spqr_begin = r.spqr_begin;
        out.spqr_end = r.spqr_end;
        out.real_edge_begin = r.real_edge_begin;
        out.real_edge_end = r.real_edge_end;
        out.tree_real_edge_count = r.tree_real_edge_count;
        out.tree_virtual_edge_count = r.tree_virtual_edge_count;
        return out;
    }
    if (i >= blocks.size())
    {
        throw std::out_of_range("SPQR index block out of range");
    }
    return blocks[i];
}

TreeNodeRecord tree_node_at(std::uint32_t i) const
{
    if (slim_record_tables)
    {
        if (!compact_tree_node_ranges_active() || i >= compact_tree_node_node_begins.size())
        {
            throw std::out_of_range("SPQR index compact tree node out of range");
        }
        if (i >= slim_tree_node_types.size())
        {
            throw std::out_of_range("SPQR index slim tree-node type out of range");
        }
        TreeNodeRecord out{};
        out.type = slim_tree_node_types[i];
        out.node_begin = compact_tree_node_node_begins[i];
        out.real_edge_begin = compact_tree_node_real_edge_begins[i];
        out.virtual_edge_begin = compact_tree_node_virtual_edge_begins[i];
        out.node_end = checked_range_end(
            out.node_begin,
            compact_tree_node_count_at(
                compact_tree_node_node_counts16, compact_tree_node_node_count_overflow_nodes,
                compact_tree_node_node_count_overflow_values, i, "tree-node skeleton-node count"),
            "tree-node skeleton-node range");
        out.real_edge_end = checked_range_end(
            out.real_edge_begin,
            compact_tree_node_count_at(compact_tree_node_real_edge_counts16,
                                       compact_tree_node_real_edge_count_overflow_nodes,
                                       compact_tree_node_real_edge_count_overflow_values, i,
                                       "tree-node real-edge count"),
            "tree-node real-edge range");
        out.virtual_edge_end = checked_range_end(
            out.virtual_edge_begin,
            compact_tree_node_count_at(compact_tree_node_virtual_edge_counts16,
                                       compact_tree_node_virtual_edge_count_overflow_nodes,
                                       compact_tree_node_virtual_edge_count_overflow_values, i,
                                       "tree-node virtual-edge count"),
            "tree-node virtual-edge range");
        return out;
    }
    if (i >= tree_nodes.size())
    {
        throw std::out_of_range("SPQR index tree node out of range");
    }
    return tree_nodes[i];
}

VirtualEdgeRecord virtual_edge_at(std::uint32_t i) const
{
    if (slim_record_tables)
    {
        if (i >= slim_virtual_edges.size())
        {
            throw std::out_of_range("SPQR index slim virtual edge out of range");
        }
        const auto &r = slim_virtual_edges[i];
        VirtualEdgeRecord out{};
        out.node1_index = r.node1_index;
        out.node2_index = r.node2_index;
        out.pole1 = r.pole1;
        out.pole2 = r.pole2;
        return out;
    }
    if (i >= virtual_edges.size())
    {
        throw std::out_of_range("SPQR index virtual edge out of range");
    }
    return virtual_edges[i];
}

std::uint32_t real_edge_count() const
{
    if (real_edge_endpoints.empty() && real_edges.empty() && real_edge_count_hint != 0)
    {
        return graph_index::require_spqr_count(real_edge_count_hint, "SPQR index real edge count");
    }
    return graph_index::require_spqr_count_size(
        real_edge_endpoints.empty() ? real_edges.size() : real_edge_endpoints.size(),
        "SPQR index real edge count");
}

bool has_compact_real_edge_endpoints() const
{
    return !real_edge_endpoints.empty();
}

GraphEdgeRecord real_edge_endpoint_at(std::uint32_t i) const
{
    if (!real_edge_endpoints.empty())
    {
        if (i >= real_edge_endpoints.size())
        {
            throw std::out_of_range("SPQR index compact real-edge endpoint out of range");
        }
        return real_edge_endpoints[i];
    }
    if (i >= real_edges.size())
    {
        throw std::out_of_range("SPQR index real-edge endpoint out of range");
    }
    return GraphEdgeRecord{real_edges[i].src, real_edges[i].dst};
}

std::uint64_t graph_node_numeric_name_at(std::uint32_t i) const
{
    const std::uint32_t n = graph_node_count();
    if (graph_node_numeric_names_dense)
    {
        if (i >= n)
        {
            throw std::out_of_range("SPQR index dense numeric graph node name out of range");
        }
        if (graph_node_numeric_name_base >
            std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(i))
        {
            throw std::overflow_error("SPQR index dense numeric graph node name overflow");
        }
        return graph_node_numeric_name_base + static_cast<std::uint64_t>(i);
    }
    if (graph_node_numeric_names32.size() == n)
    {
        if (i >= graph_node_numeric_names32.size())
        {
            throw std::out_of_range("SPQR index compact u32 graph node name out of range");
        }
        return graph_node_numeric_names32[i];
    }
    if (i >= graph_node_numeric_names.size())
    {
        throw std::out_of_range("SPQR index compact u64 graph node name out of range");
    }
    return graph_node_numeric_names[i];
}

// Small read only access to the index, used to rebuild the certificate
bool certificate_numeric_graph_node_name_valid(std::uint32_t i) const
{
    if (i >= graph_node_count())
    {
        throw std::out_of_range("SPQR certificate graph-node ordinal out of range");
    }
    return graph_node_numeric_name_valid_at(i);
}

bool uses_oriented_numeric_graph_node_names() const
{
    return graph_profile_is_oriented_double(graph_view);
}

static bool parse_oriented_canonical_u64(std::string_view s, std::uint64_t &out)
{
    if (s.size() < 2)
        return false;
    const char orient = s.back();
    if (orient != '+' && orient != '-')
        return false;
    std::uint64_t base = 0;
    if (!parse_canonical_u64(s.substr(0, s.size() - 1), base))
        return false;
    if (base > (std::numeric_limits<std::uint64_t>::max() >> 1))
        return false;
    out = (base << 1) | (orient == '-' ? 1ull : 0ull);
    return true;
}

static std::string oriented_numeric_graph_node_name(std::uint64_t encoded)
{
    std::string out = std::to_string(encoded >> 1);
    out.push_back((encoded & 1ull) ? '-' : '+');
    return out;
}

void copy_graph_node_numeric_names(std::vector<std::uint64_t> &out) const
{
    const std::uint32_t n = graph_node_count();
    if (graph_node_numeric_names_dense)
    {
        out.resize(n);
        for (std::uint32_t i = 0; i < n; ++i)
        {
            out[i] = graph_node_numeric_name_at(i);
        }
        return;
    }
    if (graph_node_numeric_names.size() == n)
    {
        out = graph_node_numeric_names;
        return;
    }
    out.resize(graph_node_numeric_names32.size());
    for (std::uint32_t i = 0; i < graph_node_numeric_names32.size(); ++i)
    {
        out[i] = graph_node_numeric_names32[i];
    }
}

static bool parse_canonical_u64(std::string_view s, std::uint64_t &out)
{
    if (s.empty())
        return false;
    if (s.size() > 1 && s[0] == '0')
        return false;
    std::uint64_t value = 0;
    const char *begin = s.data();
    const char *end = s.data() + s.size();
    auto result = std::from_chars(begin, end, value);
    if (result.ec != std::errc() || result.ptr != end)
        return false;
    out = value;
    return true;
}

static std::uint64_t decimal_u64_digits(std::uint64_t value)
{
    std::uint64_t digits = 1;
    while (value >= 10u)
    {
        value /= 10u;
        ++digits;
    }
    return digits;
}

bool has_complete_bubble_edge_types() const
{
    const std::uint32_t count = real_edge_count();
    if (count == 0)
        return false;
    if (real_edge_type_pairs.size() != count)
        return false;
    for (std::uint8_t pair : real_edge_type_pairs)
    {
        const std::uint8_t src = static_cast<std::uint8_t>((pair >> 4) & 0x0fu);
        const std::uint8_t dst = static_cast<std::uint8_t>(pair & 0x0fu);
        if ((src != 1u && src != 2u) || (dst != 1u && dst != 2u))
            return false;
    }
    return true;
}

std::pair<std::uint8_t, std::uint8_t> real_edge_endpoint_types(std::uint32_t real_edge_index) const
{
    if (real_edge_index >= real_edge_type_pairs.size())
        return {0, 0};
    const std::uint8_t pair = real_edge_type_pairs[real_edge_index];
    return {static_cast<std::uint8_t>((pair >> 4) & 0x0fu),
            static_cast<std::uint8_t>(pair & 0x0fu)};
}

std::uint32_t block_tree_node_at(std::uint32_t offset) const
{
    if (block_to_tree_nodes_identity)
    {
        if (offset >= tree_node_count())
        {
            throw std::out_of_range("SPQR index block-to-tree-node identity offset out of range");
        }
        return offset;
    }
    if (offset >= block_to_tree_nodes.size())
    {
        throw std::out_of_range("SPQR index block-to-tree-node offset out of range");
    }
    return block_to_tree_nodes[offset];
}

std::uint32_t tree_node_real_edge_at(std::uint32_t offset) const
{
    if (tree_node_real_edges_range)
    {
        throw std::out_of_range(
            "SPQR index compact tree-node real-edge range requires a tree-node index");
    }
    if (tree_node_real_edges_identity)
    {
        if (offset >= real_edge_count())
        {
            throw std::out_of_range("SPQR index tree-node real-edge identity offset out of range");
        }
        return offset;
    }
    if (offset >= tree_node_real_edges.size())
    {
        throw std::out_of_range("SPQR index tree-node real-edge offset out of range");
    }
    return tree_node_real_edges[offset];
}

std::uint32_t tree_node_real_edge_at(std::uint32_t tree_node_index, std::uint32_t offset) const
{
    if (tree_node_index >= tree_node_count())
    {
        throw std::out_of_range("SPQR index tree-node real-edge tree node out of range");
    }
    const auto tn = tree_node_at(tree_node_index);
    if (offset < tn.real_edge_begin || offset >= tn.real_edge_end)
    {
        throw std::out_of_range("SPQR index tree-node real-edge offset outside tree node range");
    }
    if (tree_node_real_edges_range)
    {
        if (tree_node_index >= tree_node_real_edge_firsts.size())
        {
            throw std::out_of_range("SPQR index tree-node real-edge range table is truncated");
        }
        const std::uint32_t first = tree_node_real_edge_firsts[tree_node_index];
        if (first == invalid_id)
        {
            throw std::out_of_range("SPQR index tree-node real-edge range is empty");
        }
        const std::uint32_t delta = offset - tn.real_edge_begin;
        if (first > std::numeric_limits<std::uint32_t>::max() - delta)
        {
            throw std::out_of_range("SPQR index tree-node real-edge range overflows");
        }
        return first + delta;
    }
    return tree_node_real_edge_at(offset);
}

std::uint32_t block_tree_real_edge_count(std::uint32_t block_index) const
{
    const auto block = block_at(block_index);
    if (block_tree_edge_counts_ready)
        return block.tree_real_edge_count;
    return compute_block_tree_edge_counts(block).first;
}

std::pair<std::uint32_t, std::uint32_t> block_tree_edge_counts(std::uint32_t block_index) const
{
    const auto block = block_at(block_index);
    if (block_tree_edge_counts_ready)
    {
        return {block.tree_real_edge_count, block.tree_virtual_edge_count};
    }
    return compute_block_tree_edge_counts(block);
}

void rebuild_lookup_maps()
{
    string_to_id.clear();
    string_to_id.reserve(strings.size());
    for (std::uint32_t i = 0; i < strings.size(); ++i)
    {
        string_to_id.emplace(strings[i], i);
    }
    invalidate_graph_node_lookup();
}

void prepare_graph_node_name_lookup()
{
    if (has_compact_numeric_graph_node_names())
    {
        if (!graph_node_numeric_lookup_ready)
        {
            std::uint64_t dense_base = 0;
            graph_node_by_numeric_name.clear();
            graph_node_by_numeric_name.rehash(0);
            drop_storage(graph_node_by_dense_numeric_name);
            graph_node_numeric_lookup_dense_domain = false;
            graph_node_numeric_lookup_dense = detect_dense_numeric_graph_node_lookup(dense_base);
            graph_node_numeric_lookup_base = dense_base;
            if (!graph_node_numeric_lookup_dense && !build_dense_numeric_graph_node_domain_lookup())
            {
                const std::uint32_t n = graph_node_count();
                graph_node_by_numeric_name.reserve(n);
                for (std::uint32_t i = 0; i < n; ++i)
                {
                    if (!graph_node_numeric_name_valid_at(i))
                        continue;
                    graph_node_by_numeric_name.emplace(graph_node_numeric_name_at(i), i);
                }
            }
            graph_node_numeric_lookup_ready = true;
        }

        if (!graph_node_string_names.empty() && !graph_node_name_lookup_ready)
        {
            graph_node_by_name.clear();
            graph_node_by_name.reserve(graph_node_string_names.size());
            for (const auto &item : graph_node_string_names)
            {
                graph_node_by_name.emplace(std::string_view(item.second), item.first);
            }
            graph_node_name_lookup_ready = true;
        }
        return;
    }
    if (graph_node_name_lookup_ready)
        return;
    graph_node_by_name.clear();
    graph_node_by_name.reserve(node_names.size());
    for (std::uint32_t name_id : node_names)
    {
        if (name_id >= strings.size())
            continue;
        graph_node_by_name.emplace(std::string_view(strings[name_id]), name_id);
    }
    graph_node_name_lookup_ready = true;
}

bool find_graph_node_name_id(const std::string &value, std::uint32_t &out) const
{
    if (graph_node_numeric_lookup_ready)
    {
        std::uint64_t numeric = 0;
        const bool parsed = uses_oriented_numeric_graph_node_names()
                                ? parse_oriented_canonical_u64(value, numeric)
                                : parse_canonical_u64(value, numeric);
        if (parsed)
        {
            if (find_prepared_graph_node_numeric_name_id(numeric, out))
                return true;
        }
    }
    if (graph_node_name_lookup_ready)
    {
        auto it = graph_node_by_name.find(std::string_view(value));
        if (it != graph_node_by_name.end())
        {
            out = it->second;
            return true;
        }
        return false;
    }

    if (!string_to_id.empty())
    {
        auto it = string_to_id.find(value);
        if (it != string_to_id.end())
        {
            out = it->second;
            return true;
        }
    }
    return false;
}

bool find_graph_node_numeric_name_id(std::uint64_t value, std::uint32_t &out) const
{
    if (!graph_node_numeric_lookup_ready)
        return false;
    return find_prepared_graph_node_numeric_name_id(value, out);
}

void prepare_block_hash_lookup()
{
    if (block_node_hash_lookup_ready)
        return;
    const std::uint32_t count = block_count();
    if (block_node_hashes.size() != count)
    {
        build_block_node_signature_index();
        return;
    }
    blocks_by_node_hash.clear();
    blocks_by_node_hash.reserve(count);
    for (std::uint32_t bi = 0; bi < count; ++bi)
    {
        blocks_by_node_hash.push_back(bi);
    }
    sort_block_hash_index();
    block_node_hash_lookup_ready = true;
}

void build_indices()
{
    runtime_indices_ready = false;
    cut_count_hint = cuts.size();
    component_count_hint = components.size();
    tree_node_count_hint = tree_nodes.size();
    virtual_edge_count_hint = virtual_edges.size();
    bubble_edge_type_count_hint = bubble_edge_types.size();
    graph_edge_count_hint = graph_edges.size();
    component_by_name.clear();
    block_by_name.clear();
    tree_node_by_name.clear();
    node_ordinal_by_name.clear();
    node_names.clear();
    if (!real_edge_endpoints.empty() && real_edges.empty())
    {
        throw std::runtime_error(
            "cannot rebuild full SPQR runtime indices from compact endpoint-only real edges");
    }
    std::vector<std::uint8_t> precomputed_real_edge_type_pairs;
    if (!real_edge_type_pairs.empty())
    {
        if (real_edge_type_pairs.size() != real_edges.size())
        {
            throw std::runtime_error("precomputed SPQR real-edge type table size mismatch");
        }
        precomputed_real_edge_type_pairs = std::move(real_edge_type_pairs);
    }
    real_edge_endpoints.clear();
    block_to_tree_nodes.clear();
    tree_node_real_edges.clear();
    tree_node_real_edge_firsts.clear();
    tree_node_virtual_edges.clear();
    block_to_tree_nodes_identity = false;
    tree_node_real_edges_identity = false;
    tree_node_real_edges_range = false;
    real_edge_type_pairs.clear();
    block_node_hashes.clear();
    compact_graph_node_count = 0;
    graph_node_in_degrees.clear();
    graph_node_out_degrees.clear();
    graph_node_in_degrees8.clear();
    graph_node_out_degrees8.clear();
    graph_node_in_degree_overflow_nodes.clear();
    graph_node_in_degree_overflow_values.clear();
    graph_node_out_degree_overflow_nodes.clear();
    graph_node_out_degree_overflow_values.clear();
    graph_node_numeric_names.clear();
    graph_node_numeric_names32.clear();
    graph_node_numeric_names_dense = false;
    graph_node_numeric_name_base = 0;
    graph_node_numeric_name_valid.clear();
    graph_node_string_names.clear();
    slim_blocks.clear();
    slim_tree_node_types.clear();
    clear_compact_tree_node_ranges();
    slim_virtual_edges.clear();
    slim_record_tables = false;
    blocks_by_node_hash.clear();
    graph_node_by_name.clear();
    graph_node_by_numeric_name.clear();
    graph_node_by_dense_numeric_name.clear();
    graph_node_numeric_lookup_dense = false;
    graph_node_numeric_lookup_dense_domain = false;
    graph_node_numeric_lookup_base = 0;
    graph_components.clear();
    graph_component_nodes.clear();
    graph_component_edges.clear();
    graph_component_nodes_identity = false;
    graph_component_edges_identity = false;
    graph_node_name_lookup_ready = false;
    graph_node_numeric_lookup_ready = false;
    block_node_hash_lookup_ready = false;
    block_tree_edge_counts_ready = false;
    macro_cache_block_lookup.clear();
    macro_cache_input_edge_id_begin_by_record.clear();
    macro_cache_block_lookup_ready = false;

    component_by_name.reserve(components.size());
    for (std::uint32_t i = 0; i < components.size(); ++i)
    {
        if (!component_by_name.emplace(components[i].name, i).second)
        {
            throw std::runtime_error("SPQR index contains duplicate component identities");
        }
        components[i].real_edge_begin = components[i].real_edge_end = 0;
        for (std::uint32_t j = components[i].node_begin; j < components[i].node_end; ++j)
        {
            add_node_name(component_nodes[j]);
        }
    }

    block_by_name.reserve(blocks.size());
    for (std::uint32_t i = 0; i < blocks.size(); ++i)
    {
        if (!block_by_name.emplace(blocks[i].name, i).second)
        {
            throw std::runtime_error("SPQR index contains duplicate block identities");
        }
        blocks[i].spqr_begin = blocks[i].spqr_end = 0;
        blocks[i].real_edge_begin = blocks[i].real_edge_end = 0;
        for (std::uint32_t j = blocks[i].node_begin; j < blocks[i].node_end; ++j)
        {
            add_node_name(block_nodes[j]);
        }
    }

    tree_node_by_name.reserve(tree_nodes.size());
    for (std::uint32_t i = 0; i < tree_nodes.size(); ++i)
    {
        if (!tree_node_by_name.emplace(tree_nodes[i].name, i).second)
        {
            throw std::runtime_error("SPQR index contains duplicate tree-node identities");
        }
        tree_nodes[i].block_index = find_or_invalid(block_by_name, tree_nodes[i].block);
        tree_nodes[i].real_edge_begin = tree_nodes[i].real_edge_end = 0;
        tree_nodes[i].virtual_edge_begin = tree_nodes[i].virtual_edge_end = 0;
        for (std::uint32_t j = tree_nodes[i].node_begin; j < tree_nodes[i].node_end; ++j)
        {
            add_node_name(tree_node_original_nodes[j]);
        }
    }

    for (auto &ve : virtual_edges)
    {
        ve.node1_index = find_or_invalid(tree_node_by_name, ve.node1);
        ve.node2_index = find_or_invalid(tree_node_by_name, ve.node2);
        add_node_name(ve.pole1);
        add_node_name(ve.pole2);
    }

    for (auto &re : real_edges)
    {
        const std::uint32_t tree_owner = find_or_invalid(tree_node_by_name, re.container);
        const std::uint32_t block_owner = find_or_invalid(block_by_name, re.container);
        const std::uint32_t component_owner = find_or_invalid(component_by_name, re.container);
        const unsigned owner_count = (tree_owner != invalid_id ? 1u : 0u) +
                                     (block_owner != invalid_id ? 1u : 0u) +
                                     (component_owner != invalid_id ? 1u : 0u);
        if (owner_count != 1u)
        {
            throw std::runtime_error("SPQR real edge must resolve to exactly one canonical owner");
        }
        if (tree_owner != invalid_id)
        {
            re.container_kind = ContainerKind::SpqrNode;
            re.container_index = tree_owner;
        }
        else if (block_owner != invalid_id)
        {
            re.container_kind = ContainerKind::Block;
            re.container_index = block_owner;
        }
        else
        {
            re.container_kind = ContainerKind::Component;
            re.container_index = component_owner;
        }
        add_node_name(re.src);
        add_node_name(re.dst);
    }
    for (auto &ge : graph_edges)
    {
        add_node_name(ge.src);
        add_node_name(ge.dst);
    }

    // Block and component ranges index this table, so sort edges by the component, block or tree node
    // that holds them first
    const std::uint32_t real_edge_total = graph_index::require_spqr_count_size(
        real_edges.size(), "SPQR canonical real-edge ownership");
    std::vector<std::uint32_t> component_counts(components.size(), 0u);
    std::vector<std::uint32_t> block_counts(blocks.size(), 0u);
    std::vector<std::uint32_t> tree_counts(tree_nodes.size(), 0u);
    // If edges are already sorted by the part that holds them, skip building a second edge table
    bool real_edges_in_owner_order = true;
    ContainerKind previous_kind = ContainerKind::Unknown;
    std::uint32_t previous_index = 0u;
    for (const auto &re : real_edges)
    {
        std::vector<std::uint32_t> *counts = nullptr;
        switch (re.container_kind)
        {
        case ContainerKind::Component:
            counts = &component_counts;
            break;
        case ContainerKind::Block:
            counts = &block_counts;
            break;
        case ContainerKind::SpqrNode:
            counts = &tree_counts;
            break;
        default:
            throw std::runtime_error("SPQR real edge has no canonical owner category");
        }
        if (re.container_index >= counts->size() ||
            (*counts)[re.container_index] == std::numeric_limits<std::uint32_t>::max())
        {
            throw std::runtime_error("SPQR real-edge canonical owner is out of range");
        }
        ++(*counts)[re.container_index];
        if (re.container_kind < previous_kind ||
            (re.container_kind == previous_kind && re.container_index < previous_index))
        {
            real_edges_in_owner_order = false;
        }
        previous_kind = re.container_kind;
        previous_index = re.container_index;
    }
    auto owner_offsets =
        [](const std::vector<std::uint32_t> &counts, std::uint32_t base, const char *what)
    {
        std::vector<std::uint32_t> offsets(counts.size() + 1u, base);
        std::uint64_t next = base;
        for (std::size_t owner = 0; owner < counts.size(); ++owner)
        {
            next += counts[owner];
            offsets[owner + 1u] = graph_index::require_spqr_count(next, what);
        }
        return offsets;
    };
    const auto component_offsets =
        owner_offsets(component_counts, 0u, "SPQR component real-edge ownership");
    const auto block_offsets =
        owner_offsets(block_counts, component_offsets.back(), "SPQR block real-edge ownership");
    const auto tree_offsets =
        owner_offsets(tree_counts, block_offsets.back(), "SPQR tree real-edge ownership");
    if (tree_offsets.back() != real_edge_total)
    {
        throw std::runtime_error("SPQR canonical real-edge ownership is incomplete");
    }
    std::vector<std::uint8_t> canonical_real_edge_type_pairs;
    if (real_edges_in_owner_order)
    {
        canonical_real_edge_type_pairs = std::move(precomputed_real_edge_type_pairs);
    }
    else
    {
        auto component_cursor = component_offsets;
        auto block_cursor = block_offsets;
        auto tree_cursor = tree_offsets;
        std::vector<RealEdgeRecord> canonical_real_edges(real_edges.size());
        if (!precomputed_real_edge_type_pairs.empty())
        {
            canonical_real_edge_type_pairs.assign(real_edges.size(), 0);
        }
        for (std::uint32_t i = 0; i < real_edges.size(); ++i)
        {
            auto &re = real_edges[i];
            std::uint32_t position = invalid_id;
            switch (re.container_kind)
            {
            case ContainerKind::Component:
                position = component_cursor[re.container_index]++;
                break;
            case ContainerKind::Block:
                position = block_cursor[re.container_index]++;
                break;
            case ContainerKind::SpqrNode:
                position = tree_cursor[re.container_index]++;
                break;
            default:
                throw std::runtime_error("SPQR real edge lost its canonical owner during ordering");
            }
            if (position >= canonical_real_edges.size())
            {
                throw std::runtime_error("SPQR canonical real-edge position is out of range");
            }
            canonical_real_edges[position] = std::move(re);
            if (!precomputed_real_edge_type_pairs.empty())
            {
                canonical_real_edge_type_pairs[position] = precomputed_real_edge_type_pairs[i];
            }
        }
        real_edges = std::move(canonical_real_edges);
    }
    if (!canonical_real_edge_type_pairs.empty())
    {
        bubble_edge_type_count_hint = static_cast<std::uint64_t>(std::count_if(
            canonical_real_edge_type_pairs.begin(), canonical_real_edge_type_pairs.end(),
            [](std::uint8_t v) { return v != 0; }));
        real_edge_type_pairs = std::move(canonical_real_edge_type_pairs);
    }
    for (std::uint32_t owner = 0; owner < components.size(); ++owner)
    {
        components[owner].real_edge_begin = component_offsets[owner];
        components[owner].real_edge_end = component_offsets[owner + 1u];
    }
    for (std::uint32_t owner = 0; owner < blocks.size(); ++owner)
    {
        blocks[owner].real_edge_begin = block_offsets[owner];
        blocks[owner].real_edge_end = block_offsets[owner + 1u];
    }

    build_owner_index(
        blocks.size(), tree_nodes.size(),
        [&](std::uint32_t i) { return tree_nodes[i].block_index; }, block_to_tree_nodes,
        [&](std::uint32_t owner, std::uint32_t begin, std::uint32_t end)
        {
            blocks[owner].spqr_begin = begin;
            blocks[owner].spqr_end = end;
        });

    build_owner_index(
        tree_nodes.size(), real_edges.size(),
        [&](std::uint32_t i)
        {
            return real_edges[i].container_kind == ContainerKind::SpqrNode
                       ? real_edges[i].container_index
                       : invalid_id;
        },
        tree_node_real_edges,
        [&](std::uint32_t owner, std::uint32_t begin, std::uint32_t end)
        {
            tree_nodes[owner].real_edge_begin = begin;
            tree_nodes[owner].real_edge_end = end;
        });

    build_virtual_index();
    populate_block_tree_edge_counts();
    if (real_edge_type_pairs.empty())
    {
        build_bubble_edge_type_index();
    }
    else
    {
        bubble_edge_types.clear();
    }
    build_block_node_signature_index();
    runtime_indices_ready = true;
}

void finalize_direct_preindexed()
{
    runtime_indices_ready = false;
    cut_count_hint = cuts.size();
    component_count_hint = components.size();
    block_count_hint = blocks.size();
    tree_node_count_hint = tree_nodes.size();
    virtual_edge_count_hint = virtual_edges.size();
    graph_edge_count_hint = graph_edges.size();

    if (compact_graph_node_count == 0 && !graph_edges.empty())
    {
        throw std::runtime_error("preindexed direct SPQR graph has edges but no nodes");
    }
    if (!real_edge_endpoints.empty() && real_edges.empty())
    {
        throw std::runtime_error("preindexed direct SPQR cannot mix endpoint-only real edges with "
                                 "direct construction");
    }

    std::vector<std::uint8_t> precomputed_real_edge_type_pairs;
    if (!real_edge_type_pairs.empty())
    {
        if (real_edge_type_pairs.size() != real_edges.size())
        {
            throw std::runtime_error("preindexed direct SPQR real-edge type table size mismatch");
        }
        precomputed_real_edge_type_pairs = std::move(real_edge_type_pairs);
    }

    component_by_name.clear();
    block_by_name.clear();
    tree_node_by_name.clear();
    node_ordinal_by_name.clear();
    real_edge_endpoints.clear();
    block_to_tree_nodes.clear();
    tree_node_real_edges.clear();
    tree_node_real_edge_firsts.clear();
    tree_node_virtual_edges.clear();
    block_to_tree_nodes_identity = false;
    tree_node_real_edges_identity = false;
    tree_node_real_edges_range = false;
    real_edge_type_pairs.clear();
    block_node_hashes.clear();
    blocks_by_node_hash.clear();
    graph_node_by_name.clear();
    graph_node_by_numeric_name.clear();
    graph_node_by_dense_numeric_name.clear();
    graph_node_numeric_lookup_dense = false;
    graph_node_numeric_lookup_dense_domain = false;
    graph_node_numeric_lookup_base = 0;
    graph_node_name_lookup_ready = false;
    graph_node_numeric_lookup_ready = false;
    block_node_hash_lookup_ready = false;
    block_tree_edge_counts_ready = false;
    macro_cache_block_lookup.clear();
    macro_cache_input_edge_id_begin_by_record.clear();
    macro_cache_block_lookup_ready = false;

    for (auto &component : components)
    {
        component.real_edge_begin = component.real_edge_end = 0;
    }
    for (auto &block : blocks)
    {
        block.spqr_begin = block.spqr_end = 0;
        block.real_edge_begin = block.real_edge_end = 0;
        block.tree_real_edge_count = 0;
        block.tree_virtual_edge_count = 0;
    }
    for (auto &tree_node : tree_nodes)
    {
        if (tree_node.block_index == invalid_id || tree_node.block_index >= blocks.size())
        {
            throw std::runtime_error("preindexed direct SPQR tree node has invalid block owner");
        }
        tree_node.real_edge_begin = tree_node.real_edge_end = 0;
        tree_node.virtual_edge_begin = tree_node.virtual_edge_end = 0;
    }
    for (const auto &edge : virtual_edges)
    {
        if (edge.node1_index == invalid_id || edge.node2_index == invalid_id ||
            edge.node1_index >= tree_nodes.size() || edge.node2_index >= tree_nodes.size())
        {
            throw std::runtime_error("preindexed direct SPQR virtual edge has invalid endpoint");
        }
    }

    const std::uint32_t real_edge_total = graph_index::require_spqr_count_size(
        real_edges.size(), "preindexed direct SPQR real-edge ownership");
    std::vector<std::uint32_t> component_counts(components.size(), 0u);
    std::vector<std::uint32_t> block_counts(blocks.size(), 0u);
    std::vector<std::uint32_t> tree_counts(tree_nodes.size(), 0u);
    // If edges are already sorted by the part that holds them, skip building a second edge table
    bool real_edges_in_owner_order = true;
    ContainerKind previous_kind = ContainerKind::Unknown;
    std::uint32_t previous_index = 0u;
    for (const auto &re : real_edges)
    {
        std::vector<std::uint32_t> *counts = nullptr;
        switch (re.container_kind)
        {
        case ContainerKind::Component:
            counts = &component_counts;
            break;
        case ContainerKind::Block:
            counts = &block_counts;
            break;
        case ContainerKind::SpqrNode:
            counts = &tree_counts;
            break;
        default:
            throw std::runtime_error("preindexed direct SPQR real edge has no owner category");
        }
        if (re.container_index >= counts->size() ||
            (*counts)[re.container_index] == std::numeric_limits<std::uint32_t>::max())
        {
            throw std::runtime_error("preindexed direct SPQR real-edge owner is out of range");
        }
        ++(*counts)[re.container_index];
        if (re.container_kind < previous_kind ||
            (re.container_kind == previous_kind && re.container_index < previous_index))
        {
            real_edges_in_owner_order = false;
        }
        previous_kind = re.container_kind;
        previous_index = re.container_index;
    }

    auto owner_offsets =
        [](const std::vector<std::uint32_t> &counts, std::uint32_t base, const char *what)
    {
        std::vector<std::uint32_t> offsets(counts.size() + 1u, base);
        std::uint64_t next = base;
        for (std::size_t owner = 0; owner < counts.size(); ++owner)
        {
            next += counts[owner];
            offsets[owner + 1u] = graph_index::require_spqr_count(next, what);
        }
        return offsets;
    };
    const auto component_offsets =
        owner_offsets(component_counts, 0u, "preindexed direct SPQR component real edges");
    const auto block_offsets = owner_offsets(block_counts, component_offsets.back(),
                                             "preindexed direct SPQR block real edges");
    const auto tree_offsets =
        owner_offsets(tree_counts, block_offsets.back(), "preindexed direct SPQR tree real edges");
    if (tree_offsets.back() != real_edge_total)
    {
        throw std::runtime_error("preindexed direct SPQR real-edge ownership is incomplete");
    }

    std::vector<std::uint8_t> canonical_real_edge_type_pairs;
    if (real_edges_in_owner_order)
    {
        canonical_real_edge_type_pairs = std::move(precomputed_real_edge_type_pairs);
    }
    else
    {
        auto component_cursor = component_offsets;
        auto block_cursor = block_offsets;
        auto tree_cursor = tree_offsets;
        std::vector<RealEdgeRecord> canonical_real_edges(real_edges.size());
        if (!precomputed_real_edge_type_pairs.empty())
        {
            canonical_real_edge_type_pairs.assign(real_edges.size(), 0u);
        }
        for (std::uint32_t i = 0; i < real_edges.size(); ++i)
        {
            auto &re = real_edges[i];
            std::uint32_t position = invalid_id;
            switch (re.container_kind)
            {
            case ContainerKind::Component:
                position = component_cursor[re.container_index]++;
                break;
            case ContainerKind::Block:
                position = block_cursor[re.container_index]++;
                break;
            case ContainerKind::SpqrNode:
                position = tree_cursor[re.container_index]++;
                break;
            default:
                throw std::runtime_error("preindexed direct SPQR real edge lost its owner");
            }
            if (position >= canonical_real_edges.size())
            {
                throw std::runtime_error(
                    "preindexed direct SPQR canonical real-edge position is out of range");
            }
            canonical_real_edges[position] = std::move(re);
            if (!precomputed_real_edge_type_pairs.empty())
            {
                canonical_real_edge_type_pairs[position] = precomputed_real_edge_type_pairs[i];
            }
        }
        real_edges = std::move(canonical_real_edges);
    }
    if (!canonical_real_edge_type_pairs.empty())
    {
        bubble_edge_type_count_hint = static_cast<std::uint64_t>(std::count_if(
            canonical_real_edge_type_pairs.begin(), canonical_real_edge_type_pairs.end(),
            [](std::uint8_t v) { return v != 0; }));
        real_edge_type_pairs = std::move(canonical_real_edge_type_pairs);
        bubble_edge_types.clear();
    }
    else
    {
        if (!bubble_edge_types.empty())
        {
            throw std::runtime_error("preindexed direct SPQR cannot resolve named BubbleFinder "
                                     "edge-type records");
        }
        bubble_edge_type_count_hint = 0;
    }

    for (std::uint32_t owner = 0; owner < components.size(); ++owner)
    {
        components[owner].real_edge_begin = component_offsets[owner];
        components[owner].real_edge_end = component_offsets[owner + 1u];
    }
    for (std::uint32_t owner = 0; owner < blocks.size(); ++owner)
    {
        blocks[owner].real_edge_begin = block_offsets[owner];
        blocks[owner].real_edge_end = block_offsets[owner + 1u];
    }

    build_owner_index(
        blocks.size(), tree_nodes.size(),
        [&](std::uint32_t i) { return tree_nodes[i].block_index; }, block_to_tree_nodes,
        [&](std::uint32_t owner, std::uint32_t begin, std::uint32_t end)
        {
            blocks[owner].spqr_begin = begin;
            blocks[owner].spqr_end = end;
        });

    build_owner_index(
        tree_nodes.size(), real_edges.size(),
        [&](std::uint32_t i)
        {
            return real_edges[i].container_kind == ContainerKind::SpqrNode
                       ? real_edges[i].container_index
                       : invalid_id;
        },
        tree_node_real_edges,
        [&](std::uint32_t owner, std::uint32_t begin, std::uint32_t end)
        {
            tree_nodes[owner].real_edge_begin = begin;
            tree_nodes[owner].real_edge_end = end;
        });

    build_virtual_index();
    populate_block_tree_edge_counts();
    runtime_indices_ready = true;
}

void finalize_preindexed()
{
    if (compact_graph_node_count == 0 && graph_edge_record_count() != 0)
    {
        throw std::runtime_error("preindexed SPQR graph has edges but no nodes");
    }
    if (!real_edge_endpoints.empty() && real_edge_endpoints.size() != real_edge_count())
    {
        throw std::runtime_error("preindexed SPQR real-edge table is inconsistent");
    }
    if (!block_to_tree_nodes_identity && block_to_tree_nodes.size() != tree_node_count())
    {
        throw std::runtime_error("preindexed SPQR block/tree index is incomplete");
    }
    if (block_to_tree_nodes_identity)
    {
        drop_storage(block_to_tree_nodes);
    }
    if (!graph_edge_type_pairs.empty() && graph_edge_type_pairs.size() != graph_edge_record_count())
    {
        throw std::runtime_error("preindexed SPQR graph-edge types are incomplete");
    }
    if (!real_edge_type_pairs.empty() && real_edge_type_pairs.size() != real_edge_endpoints.size())
    {
        throw std::runtime_error("preindexed SPQR real-edge types are incomplete");
    }
    runtime_indices_ready = true;
}

static std::uint64_t hash_sorted_name_set(const std::vector<std::uint32_t> &names)
{
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&](std::uint64_t x)
    {
        h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 1099511628211ull;
    };
    mix(static_cast<std::uint64_t>(names.size()));
    for (std::uint32_t id : names)
        mix(id);
    return h;
}

void sort_block_hash_index()
{
    std::sort(blocks_by_node_hash.begin(), blocks_by_node_hash.end(),
              [&](std::uint32_t a, std::uint32_t b)
              {
                  const std::uint64_t ah = block_node_hashes[a];
                  const std::uint64_t bh = block_node_hashes[b];
                  if (ah != bh)
                      return ah < bh;
                  return a < b;
              });
}

std::uint32_t find_block_by_sorted_node_names(const std::vector<std::uint32_t> &sorted_names) const
{
    if (!block_node_hash_lookup_ready)
    {
        const_cast<IndexedSpqrTree *>(this)->prepare_block_hash_lookup();
    }
    const std::uint64_t h = hash_sorted_name_set(sorted_names);
    auto it = std::lower_bound(blocks_by_node_hash.begin(), blocks_by_node_hash.end(), h,
                               [&](std::uint32_t block, std::uint64_t value) {
                                   return block < block_node_hashes.size() &&
                                          block_node_hashes[block] < value;
                               });
    const std::uint32_t count = block_count();
    for (; it != blocks_by_node_hash.end(); ++it)
    {
        const std::uint32_t bi = *it;
        if (bi >= count)
            continue;
        if (bi >= block_node_hashes.size() || block_node_hashes[bi] != h)
            break;
        const auto block = block_at(bi);
        if (static_cast<std::size_t>(block.node_end - block.node_begin) != sorted_names.size())
            continue;
        std::vector<std::uint32_t> candidate(block_nodes.begin() + block.node_begin,
                                             block_nodes.begin() + block.node_end);
        std::sort(candidate.begin(), candidate.end());
        if (candidate == sorted_names)
            return bi;
    }
    return invalid_id;
}

void prepare_macro_cache_block_lookup() const
{
    if (macro_cache_block_lookup_ready)
        return;
    auto *self = const_cast<IndexedSpqrTree *>(this);
    const std::uint32_t count = block_count();
    self->macro_cache_block_lookup.assign(count, invalid_id);
    self->macro_cache_input_edge_id_begin_by_record.assign(macro_cache_blocks.size(), 0);
    std::uint64_t edge_id_prefix = 0;
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(macro_cache_blocks.size()); ++i)
    {
        const auto &rec = macro_cache_blocks[i];
        self->macro_cache_input_edge_id_begin_by_record[i] = edge_id_prefix;
        const std::uint64_t endpoint_count = rec.input_endpoint_end >= rec.input_endpoint_begin
                                                 ? rec.input_endpoint_end - rec.input_endpoint_begin
                                                 : 0;
        edge_id_prefix += endpoint_count / 2u;
        if (rec.block < count)
        {
            self->macro_cache_block_lookup[rec.block] = i;
        }
    }
    self->macro_cache_block_lookup_ready = true;
}

const MacroCacheBlockRecord *
find_macro_cache_block(std::uint32_t block, std::uint64_t *input_edge_id_begin = nullptr,
                       std::uint64_t *input_edge_id_count = nullptr) const
{
    if (!macro_cache_block_lookup_ready)
    {
        const_cast<IndexedSpqrTree *>(this)->prepare_macro_cache_block_lookup();
    }
    if (block >= macro_cache_block_lookup.size())
        return nullptr;
    const std::uint32_t rec_index = macro_cache_block_lookup[block];
    if (rec_index == invalid_id || rec_index >= macro_cache_blocks.size())
    {
        return nullptr;
    }
    const auto &rec = macro_cache_blocks[rec_index];
    if (rec.block != block)
        return nullptr;
    const std::uint64_t endpoint_count = rec.input_endpoint_end >= rec.input_endpoint_begin
                                             ? rec.input_endpoint_end - rec.input_endpoint_begin
                                             : 0;
    if ((endpoint_count & 1u) != 0)
        return nullptr;
    if (input_edge_id_begin)
    {
        *input_edge_id_begin = rec_index < macro_cache_input_edge_id_begin_by_record.size()
                                   ? macro_cache_input_edge_id_begin_by_record[rec_index]
                                   : 0;
    }
    if (input_edge_id_count)
    {
        *input_edge_id_count = endpoint_count / 2u;
    }
    return &rec;
}

// load and save for .spqr and .spqri files

static IndexedSpqrTree load_text(const std::string &path)
{
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open SPQR text file: " + path);
    IndexedSpqrTree idx;
    idx.parse_text_stream(in, path);
    idx.build_indices();
    return idx;
}

static IndexedSpqrTree load_text_compressed(const std::string &path)
{
    const std::string cmd = detail::decompressor_command(path);
    if (cmd.empty())
    {
        throw std::runtime_error("no decompressor configured for: " + path);
    }

    FILE *pipe = ::popen(cmd.c_str(), "r");
    if (!pipe)
    {
        throw std::runtime_error("failed to run decompressor for: " + path);
    }

    struct TextPipeGuard
    {
        FILE *pipe = nullptr;
        char *raw = nullptr;

        ~TextPipeGuard()
        {
            std::free(raw);
            if (pipe != nullptr)
                (void)::pclose(pipe);
        }

        int close_pipe() noexcept
        {
            if (pipe == nullptr)
                return 0;
            FILE *const current = pipe;
            pipe = nullptr;
            return ::pclose(current);
        }
    } guard{pipe, nullptr};

    IndexedSpqrTree idx;
    std::size_t cap = 0;
    std::uint64_t line_no = 0;
    while (true)
    {
        const ssize_t n = ::getline(&guard.raw, &cap, guard.pipe);
        if (n < 0)
            break;
        ++line_no;
        std::string_view line(guard.raw, static_cast<std::size_t>(n));
        idx.parse_text_line(line, path, line_no);
    }
    std::free(guard.raw);
    guard.raw = nullptr;

    const int status = guard.close_pipe();
    if (status != 0)
    {
        throw std::runtime_error("decompressor failed for: " + path);
    }

    idx.build_indices();
    return idx;
}

static IndexedSpqrTree load_binary(const std::string &path,
                                   const LoadOptions &options = LoadOptions{})
{
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open binary SPQR index: " + path);
    IndexedSpqrTree idx;
    idx.read_binary(in, path, options);
    return idx;
}

static IndexedSpqrTree load_binary_region(const std::string &path, std::uint64_t offset,
                                          std::uint64_t size,
                                          const LoadOptions &options = LoadOptions{})
{
    if (size == 0)
        throw std::runtime_error("empty embedded binary SPQR index: " + path);
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
    {
        throw std::runtime_error("embedded binary SPQR index offset is too large: " + path);
    }
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open binary SPQR index: " + path);
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in)
        throw std::runtime_error("cannot seek embedded binary SPQR index: " + path);
    LoadOptions region_options = options;
    region_options.binary_file_offset_bias = offset;
    region_options.binary_logical_file_size = size;
    IndexedSpqrTree idx;
    idx.read_binary(in, path, region_options);
    return idx;
}

static IndexedSpqrTree load_binary_compressed(const std::string &path,
                                              const LoadOptions &options = LoadOptions{})
{
#if defined(__unix__) || defined(__APPLE__)
    const std::string cmd = detail::decompressor_command(path);
    if (cmd.empty())
    {
        throw std::runtime_error("no decompressor configured for: " + path);
    }

    std::string tmp_path =
        secure_temp::path_pattern(secure_temp::temporary_directory(), "bf_spqri_binary_");
    std::vector<char> tmp_template(tmp_path.begin(), tmp_path.end());
    tmp_template.push_back('\0');

    const int fd = ::mkstemp(tmp_template.data());
    if (fd < 0)
    {
        throw std::runtime_error("failed to create temporary decompressed .spqri file for: " +
                                 path);
    }
    tmp_path.assign(tmp_template.data());
    const int descriptor_flags = ::fcntl(fd, F_GETFD);
    if (descriptor_flags < 0 || ::fcntl(fd, F_SETFD, descriptor_flags | FD_CLOEXEC) != 0)
    {
        const int error = errno;
        ::close(fd);
        std::remove(tmp_path.c_str());
        throw std::runtime_error("failed to protect temporary decompressed .spqri file for: " +
                                 path + ": " + std::strerror(error));
    }
    struct TempFileGuard
    {
        std::string path;
        ~TempFileGuard()
        {
            if (!path.empty())
                std::remove(path.c_str());
        }
    } guard{tmp_path};

    FILE *out = ::fdopen(fd, "wb");
    if (out == nullptr)
    {
        ::close(fd);
        throw std::runtime_error("failed to open temporary decompressed .spqri file for: " + path);
    }
    FILE *pipe = ::popen(cmd.c_str(), "r");
    if (pipe == nullptr)
    {
        ::fclose(out);
        throw std::runtime_error("failed to run decompressor for: " + path);
    }

    std::vector<char> buffer(1u << 20);
    bool io_error = false;
    while (true)
    {
        const std::size_t n = std::fread(buffer.data(), 1, buffer.size(), pipe);
        if (n != 0)
        {
            if (std::fwrite(buffer.data(), 1, n, out) != n)
            {
                io_error = true;
                break;
            }
        }
        if (n < buffer.size())
        {
            if (std::ferror(pipe))
                io_error = true;
            break;
        }
    }
    const int close_status = std::fclose(out);
    const int pipe_status = ::pclose(pipe);
    if (io_error || close_status != 0)
    {
        throw std::runtime_error("failed while writing temporary decompressed .spqri file for: " +
                                 path);
    }
    if (pipe_status != 0)
    {
        throw std::runtime_error("decompressor failed for: " + path);
    }

    return load_binary(tmp_path, options);
#else
    (void)options;
    throw std::runtime_error("compressed .spqri binary input is not supported on this platform: " +
                             path);
#endif
}

static IndexedSpqrTree load(const std::string &path, const LoadOptions &options = LoadOptions{})
{
    const bool compressed = detail::ends_with_case_insensitive(path, ".gz") ||
                            detail::ends_with_case_insensitive(path, ".bgz") ||
                            detail::ends_with_case_insensitive(path, ".bz2") ||
                            detail::ends_with_case_insensitive(path, ".xz");
    if (compressed)
    {
        if (detail::ends_with_case_insensitive(path, ".spqri.gz") ||
            detail::ends_with_case_insensitive(path, ".spqri.bgz") ||
            detail::ends_with_case_insensitive(path, ".spqri.bz2") ||
            detail::ends_with_case_insensitive(path, ".spqri.xz"))
        {
            return load_binary_compressed(path, options);
        }
        IndexedSpqrTree idx = load_text_compressed(path);
        idx.apply_eager_load_plan_indexes(idx.build_section_load_plan(options));
        return idx;
    }
    std::ifstream probe(path, std::ios::in | std::ios::binary);
    if (!probe)
        throw std::runtime_error("cannot open SPQR input: " + path);
    char magic[8] = {};
    probe.read(magic, sizeof(magic));
    if (probe.gcount() == static_cast<std::streamsize>(sizeof(magic)) &&
        std::memcmp(magic, binary_magic, sizeof(magic)) == 0)
    {
        return load_binary(path, options);
    }
    IndexedSpqrTree idx = load_text(path);
    idx.apply_eager_load_plan_indexes(idx.build_section_load_plan(options));
    return idx;
}

static constexpr std::uint32_t current_binary_version = 34u;

static bool is_current_binary_cache(const std::string &path)
{
    const bool compressed = detail::ends_with_case_insensitive(path, ".gz") ||
                            detail::ends_with_case_insensitive(path, ".bgz") ||
                            detail::ends_with_case_insensitive(path, ".bz2") ||
                            detail::ends_with_case_insensitive(path, ".xz");
    if (compressed)
        return false;

    try
    {
        std::ifstream in(path, std::ios::in | std::ios::binary);
        if (!in)
            return false;
        in.seekg(0, std::ios::end);
        const std::streampos end_position = in.tellg();
        if (end_position < 0)
            return false;
        const std::uint64_t file_size = static_cast<std::uint64_t>(end_position);
        in.seekg(0, std::ios::beg);
        char magic[8] = {};
        in.read(magic, sizeof(magic));
        if (!in || std::memcmp(magic, binary_magic, sizeof(magic)) != 0)
        {
            return false;
        }
        const std::uint32_t version = detail::read_scalar<std::uint32_t>(in, "version");
        if (version != current_binary_version)
            return false;

        const auto skip_string = [&](const char *what)
        {
            const std::uint64_t size = detail::read_scalar<std::uint64_t>(in, what);
            const std::streampos position = in.tellg();
            if (position < 0)
                return false;
            const std::uint64_t offset = static_cast<std::uint64_t>(position);
            if (offset > file_size || size > file_size - offset ||
                size > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
            {
                return false;
            }
            in.seekg(static_cast<std::streamoff>(size), std::ios::cur);
            return static_cast<bool>(in);
        };
        if (!skip_string("format version") || !skip_string("format url") ||
            !skip_string("graph view"))
        {
            return false;
        }
        const std::uint32_t runtime_magic =
            detail::read_scalar<std::uint32_t>(in, "sectioned runtime magic");
        const std::uint32_t runtime_version =
            detail::read_scalar<std::uint32_t>(in, "sectioned runtime version");
        (void)detail::read_scalar<std::uint64_t>(in, "sectioned runtime flags");
        const std::uint64_t table_offset =
            detail::read_scalar<std::uint64_t>(in, "section table offset");
        const std::streampos header_position = in.tellg();
        if (runtime_magic != sectioned_runtime_magic || runtime_version != 2u ||
            header_position < 0)
        {
            return false;
        }
        const std::uint64_t header_end = static_cast<std::uint64_t>(header_position);
        constexpr std::uint64_t table_header_size = 16u;
        constexpr std::uint64_t section_entry_size = 40u;
        if (table_offset < header_end || table_offset > file_size ||
            file_size - table_offset < table_header_size ||
            table_offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
        {
            return false;
        }

        in.seekg(static_cast<std::streamoff>(table_offset), std::ios::beg);
        if (!in)
            return false;
        if (detail::read_scalar<std::uint32_t>(in, "section table magic") != section_table_magic ||
            detail::read_scalar<std::uint32_t>(in, "section table version") != 1u)
        {
            return false;
        }
        const std::uint64_t section_count = detail::read_scalar<std::uint64_t>(in, "section count");
        const std::uint64_t table_payload = file_size - table_offset - table_header_size;
        if (section_count > table_payload / section_entry_size ||
            section_count * section_entry_size != table_payload ||
            section_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            return false;
        }

        std::vector<std::uint32_t> section_ids;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        SectionEntryDisk runtime_header;
        bool have_runtime_header = false;
        section_ids.reserve(static_cast<std::size_t>(section_count));
        ranges.reserve(static_cast<std::size_t>(section_count));
        for (std::uint64_t i = 0; i < section_count; ++i)
        {
            const SectionEntryDisk section = read_section_entry(in);
            if (section.id == 0u ||
                section.codec > static_cast<std::uint8_t>(SectionCodec::ZstdChunked) ||
                section.offset < header_end || section.offset > table_offset ||
                section.encoded_size > table_offset - section.offset ||
                (section.codec == static_cast<std::uint8_t>(SectionCodec::Raw) &&
                 section.encoded_size != section.decoded_size))
            {
                return false;
            }
            if (section.id == section_id_runtime_header)
            {
                runtime_header = section;
                have_runtime_header = true;
            }
            section_ids.push_back(section.id);
            ranges.emplace_back(section.offset, section.offset + section.encoded_size);
        }
        std::sort(section_ids.begin(), section_ids.end());
        if (std::adjacent_find(section_ids.begin(), section_ids.end()) != section_ids.end())
        {
            return false;
        }
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i)
        {
            if (ranges[i].first < ranges[i - 1].second)
                return false;
        }

        // Check the fixed size header before the fast copy, because the section data has no checksum
        if (!have_runtime_header)
            return false;
        read_section_payload_from_file(
            path, runtime_header, "columnar SPQR runtime header", 1,
            [&](std::istream &section_in)
            {
                read_column_payload_header(section_in, section_id_runtime_header, path);
                const ColumnarRuntimeHeaderDisk header = read_runtime_header_payload(section_in);
                (void)graph_index::require_spqr_count(header.original_string_count,
                                                      "columnar SPQR original string count");
                (void)graph_index::require_spqr_count(header.cut_count, "columnar SPQR cut count");
                (void)graph_index::require_spqr_count(header.component_count,
                                                      "columnar SPQR component count");
                (void)graph_index::require_spqr_count(header.graph_node_count,
                                                      "columnar SPQR graph node count");
                (void)graph_index::require_spqr_count(header.block_count,
                                                      "columnar SPQR block count");
                (void)graph_index::require_spqr_count(header.tree_node_count,
                                                      "columnar SPQR tree-node count");
                (void)graph_index::require_spqr_count(header.virtual_edge_count,
                                                      "columnar SPQR virtual-edge count");
                (void)graph_index::require_spqr_count(header.real_edge_count,
                                                      "columnar SPQR real-edge count");
                (void)graph_index::require_spqr_count(header.graph_edge_count,
                                                      "columnar SPQR graph-edge count");
                (void)graph_index::require_spqr_count(header.bubble_edge_type_count,
                                                      "columnar BubbleFinder edge type count");
            });
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

void save_binary(const std::string &path) const
{
    std::vector<char> buffer(4ull * 1024ull * 1024ull);
    std::filebuf file;
    file.pubsetbuf(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    if (!file.open(path, std::ios::out | std::ios::binary))
    {
        throw std::runtime_error("cannot open binary SPQR index for writing: " + path);
    }
    std::ostream out(&file);
    write_binary(out);
    if (!out)
        throw std::runtime_error("failed while writing binary SPQR index: " + path);
    if (file.close() == nullptr)
    {
        throw std::runtime_error("failed while closing binary SPQR index: " + path);
    }
}

void save_binary(std::ostream &out) const
{
    write_binary(out);
    if (!out)
        throw std::runtime_error("failed while writing binary SPQR index");
}
