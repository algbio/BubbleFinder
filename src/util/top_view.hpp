// Keeps node names in order for bubble output.
// Loads the names from an index or builds their order from a graph.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "util/spqr_partition_index.hpp"

namespace gfa_wide
{
    struct Graph;
}

namespace spqr_partition_index::top_view
{
    inline constexpr std::uint32_t invalid_id = std::numeric_limits<std::uint32_t>::max();
    inline constexpr std::uint64_t invalid_u64 = std::numeric_limits<std::uint64_t>::max();
}

namespace spqr_partition_index::top_view::writer
{
    class ValidatedCanonicalNameNamespaceView;

    inline constexpr std::array<char, 8> canonical_names_section_type = {
        {'N', 'A', 'M', 'E', 'S', 'I', 'D', 'X'}};

    // Use 32 bit node IDs when the graph fits.
    bool owned_alias_raws_are_narrow(std::uint64_t global_node_count) noexcept;

    class CanonicalNameNamespaceStorage
    {
      public:
        explicit CanonicalNameNamespaceStorage(const gfa_wide::Graph &graph);
        // The mapped file must stay open while the name table is used.
        CanonicalNameNamespaceStorage(const void *payload, std::uint64_t bytes,
                                      std::uint64_t expected_nodes,
                                      const std::array<std::uint8_t, 32> &expected_fingerprint);
        void write_generic_index(std::ostream &out) const;
        CanonicalNameNamespaceStorage(const CanonicalNameNamespaceStorage &) = delete;
        CanonicalNameNamespaceStorage &operator=(const CanonicalNameNamespaceStorage &) = delete;
        CanonicalNameNamespaceStorage(CanonicalNameNamespaceStorage &&) = delete;
        CanonicalNameNamespaceStorage &operator=(CanonicalNameNamespaceStorage &&) = delete;

        ValidatedCanonicalNameNamespaceView view() const noexcept;
        // Builds the columns once. Other readers can still compute ranks.
        void materialize() const;

      private:
        void validate_full() const;
        void bind_owned_alias_raws() noexcept;
        void materialize_dense_columns() const;
        std::uint64_t global_node_count_ = 0;
        std::uint64_t canonical_name_count_ = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint_{};
        // Readers can compute numeric ranks while this column is filled.
        mutable std::vector<std::uint32_t> canonical_rank_by_global_raw_;
        std::vector<std::uint64_t> alias_offsets_;
        // Only one node ID column is used.
        std::vector<std::uint64_t> alias_raws_;
        mutable std::vector<std::uint32_t> alias_raws_u32_;
        const std::uint8_t *mapped_ranks_ = nullptr;
        // Null while ranks still come from the numeric name rules.
        mutable std::atomic<const std::uint8_t *> rank_column_{nullptr};
        // Null when 32 bit node IDs are not available.
        mutable std::atomic<const std::uint8_t *> packed_raws_{nullptr};
        const std::uint8_t *mapped_offsets_ = nullptr;
        bool mapped_singletons_ = false;
        // Holds the rules for consecutive numeric names.
        dense_decimal_names::DenseDecimalNamespace dense_;
        mutable std::once_flag dense_materialized_;

        friend class ValidatedCanonicalNameNamespaceView;
    };

    // This handle borrows the name tables without copying them.
    class ValidatedCanonicalNameNamespaceView
    {
      public:
        std::uint64_t canonical_names() const;
        std::uint32_t rank(std::uint64_t node) const;
        std::uint64_t representative(std::uint32_t rank) const;
        void materialize() const;

      private:
        void require_bound() const;
        const CanonicalNameNamespaceStorage *storage_ = nullptr;

        friend class CanonicalNameNamespaceStorage;
    };
}

namespace spqr_index
{
    class NativeStructuralReady;
}

namespace spqr_partition_index
{
    class MappedPartitionViews;
}

namespace haplobubble
{
    std::optional<std::uint64_t> compute_gfa_superbubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial);

    std::optional<std::uint64_t> compute_gfa_ultrabubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial);
    std::optional<std::uint64_t> try_reload_spqr_superbubbles(const std::string &path,
                                                              const std::string &output_path,
                                                              std::uint32_t threads,
                                                              bool include_trivial);
    std::optional<std::uint64_t> try_reload_spqr_snarls(const std::string &path,
                                                        const std::string &output_path,
                                                        bool include_trivial,
                                                        std::uint32_t threads);
    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const std::string &path,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads = 1u);

    // An empty result means the index lacks data for this query.
    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_partition_index::MappedPartitionViews &mapped,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial);
    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_partition_index::MappedPartitionViews &mapped,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads);
    std::uint64_t
    reload_spqr_ultrabubbles_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                    const std::string &output_path, bool include_trivial,
                                    std::uint32_t threads = 1u);

    // The saved graph and trees must outlive the query.
    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_index::NativeStructuralReady &ready,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial);
    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_index::NativeStructuralReady &ready,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads);
    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads = 1u);

}
