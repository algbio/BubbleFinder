// Orders node names for bubble searches on an index.
// Nodes with the same name share a rank and keep their separate graph IDs.

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <type_traits>

#include "io/partitioned_input.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/top_view.hpp"

namespace spqr_partition_index::top_view::writer
{
    namespace
    {
        class NameHashBuffer final : public std::streambuf
        {
          public:
            explicit NameHashBuffer(bfcore::Sha256 &hash) : hash_(hash) {}

          protected:
            std::streamsize xsputn(const char *data, std::streamsize size) override
            {
                if (size > 0)
                    hash_.update({data, static_cast<std::size_t>(size)});
                return size;
            }

            int_type overflow(int_type value) override
            {
                if (traits_type::eq_int_type(value, traits_type::eof()))
                    return traits_type::not_eof(value);
                const char byte = traits_type::to_char_type(value);
                xsputn(&byte, 1);
                return value;
            }

          private:
            bfcore::Sha256 &hash_;
        };

        bfcore::Sha256Digest node_names_fingerprint(const gfa_wide::Graph &graph)
        {
            bfcore::Sha256 hash;
            NameHashBuffer buffer(hash);
            std::ostream out(&buffer);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            write_global_node_names(out, graph);
            return hash.finish_bytes();
        }

        std::string_view node_name(const gfa_wide::Graph &graph, std::uint64_t node,
                                   std::array<char, 20> &storage)
        {
            if (!graph.node_has_numeric_name(node))
                return graph.node_name(node);
            const auto result = std::to_chars(storage.data(), storage.data() + storage.size(),
                                              graph.numeric_node_name(node));
            if (result.ec != std::errc{})
                throw std::logic_error("cannot format a node name");
            return {storage.data(), static_cast<std::size_t>(result.ptr - storage.data())};
        }
    }

    CanonicalNameNamespaceStorage::CanonicalNameNamespaceStorage(const gfa_wide::Graph &graph)
        : global_node_count_(graph.node_count()),
          node_namespace_fingerprint_(node_names_fingerprint(graph))
    {
        if (global_node_count_ == 0 ||
            global_node_count_ >= std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("invalid node count for index name order");

        const bool narrow_ids = owned_alias_raws_are_narrow(global_node_count_);
        if (narrow_ids && graph.has_dense_numeric_names() && graph.numeric_name_base() <= 1u)
        {
            canonical_name_count_ = global_node_count_;
            mapped_singletons_ = true;
            dense_ = dense_decimal_names::DenseDecimalNamespace(graph.numeric_name_base(),
                                                                global_node_count_);
            if (!dense_.self_test())
                throw std::runtime_error("invalid order for consecutive numeric names");
            return;
        }

        const auto nodes = static_cast<std::size_t>(global_node_count_);
        const auto compare_names = [&](std::uint64_t left, std::uint64_t right) {
            std::array<char, 20> left_storage;
            std::array<char, 20> right_storage;
            return node_name(graph, left, left_storage)
                .compare(node_name(graph, right, right_storage));
        };
        const auto build_tables = [&](auto &ordered_nodes) {
            ordered_nodes.resize(nodes);
            std::iota(ordered_nodes.begin(), ordered_nodes.end(),
                      typename std::decay_t<decltype(ordered_nodes)>::value_type{0});
            std::sort(ordered_nodes.begin(), ordered_nodes.end(), [&](auto left, auto right) {
                const auto order = compare_names(left, right);
                return order == 0 ? left < right : order < 0;
            });

            canonical_rank_by_global_raw_.resize(nodes);
            std::uint64_t rank = 0;
            for (std::size_t i = 0; i < nodes; ++i)
            {
                const auto node = ordered_nodes[i];
                if (i != 0 && compare_names(ordered_nodes[i - 1], node) != 0)
                {
                    ++rank;
                    if (rank >= invalid_id)
                        throw std::runtime_error("too many distinct node names for the index");
                    if (!alias_offsets_.empty())
                        alias_offsets_.push_back(i);
                }
                else if (i != 0 && alias_offsets_.empty())
                {
                    // Store group bounds only if more than one node has a name
                    alias_offsets_.resize(i);
                    std::iota(alias_offsets_.begin(), alias_offsets_.end(), std::uint64_t{0});
                }
                canonical_rank_by_global_raw_[node] = static_cast<std::uint32_t>(rank);
            }
            canonical_name_count_ = rank + 1u;
            if (!alias_offsets_.empty())
                alias_offsets_.push_back(nodes);
        };
        if (narrow_ids)
            build_tables(alias_raws_u32_);
        else
            build_tables(alias_raws_);
        mapped_singletons_ = alias_offsets_.empty();
        validate_full();
        bind_owned_alias_raws();
        rank_column_.store(
            reinterpret_cast<const std::uint8_t *>(canonical_rank_by_global_raw_.data()),
            std::memory_order_relaxed);
    }

    void CanonicalNameNamespaceStorage::materialize_dense_columns() const
    {
        const auto nodes = static_cast<std::size_t>(global_node_count_);
        alias_raws_u32_.resize(nodes);
        canonical_rank_by_global_raw_.resize(nodes, invalid_id);
        std::size_t rank = 0;
        dense_.for_each_raw_in_rank_order([&](std::uint64_t node) {
            if (node >= nodes || rank >= nodes)
                throw std::runtime_error("invalid order for consecutive numeric names");
            alias_raws_u32_[rank] = static_cast<std::uint32_t>(node);
            canonical_rank_by_global_raw_[node] = static_cast<std::uint32_t>(rank);
            ++rank;
        });
        if (rank != nodes)
            throw std::runtime_error("incomplete order for consecutive numeric names");
        validate_full();
        // Readers keep using the name formulas until the tables are ready
        packed_raws_.store(reinterpret_cast<const std::uint8_t *>(alias_raws_u32_.data()),
                           std::memory_order_release);
        rank_column_.store(
            reinterpret_cast<const std::uint8_t *>(canonical_rank_by_global_raw_.data()),
            std::memory_order_release);
    }
}
