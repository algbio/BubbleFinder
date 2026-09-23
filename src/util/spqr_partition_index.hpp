// File format of a partitioned .spqri index. A big graph is cut into parts, so its SPQR trees can be built and read
// part by part without holding them all in memory. It also keeps the links between blocks and cut nodes, and says
// which parts need 64 bit ids.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iosfwd>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// A small file format that holds the parts of a partitioned .spqri
namespace spqr_partition_index
{

    namespace detail
    {
        inline std::uint64_t remaining_stream_size(std::istream &in)
        {
            const auto begin = in.tellg();
            if (begin == std::streampos(-1))
                throw std::runtime_error("cannot size stream");
            in.seekg(0, std::ios::end);
            const auto end = in.tellg();
            in.seekg(begin);
            if (!in || end == std::streampos(-1) || end < begin)
            {
                throw std::runtime_error("cannot size stream");
            }
            return static_cast<std::uint64_t>(end - begin);
        }

        // Finds repeated mappings in one part of the index and can be reused for the next part.
        // insert() checks inside the caller's loop
        class MappingUniquenessWorkspace
        {
          public:
            MappingUniquenessWorkspace() = default;

            void reset(std::uint64_t count, std::uint64_t global_node_count = 0);
            bool insert(std::uint64_t value);

          private:
            static std::uint64_t mix(std::uint64_t value) noexcept;
            static std::size_t table_capacity(std::size_t count);

            std::vector<std::uint64_t> slots_;
            std::uint64_t bitmap_node_count_ = 0;
            std::size_t active_size_ = 0;
            bool dense_ = false;
            bool has_empty_slot_value_ = false;
        };

        // Local ids must not repeat in one part of the index. Different parts may share global nodes
        void require_injective_mapping(const std::uint64_t *values, std::uint64_t count,
                                       const char *duplicate_error,
                                       std::uint64_t global_node_count = 0);
    }

    inline constexpr std::uint32_t format_version = 4;

    bool is_partitioned(const std::string &path);

    struct GlobalCounts
    {
        std::uint64_t nodes = 0;
        std::uint64_t edges = 0;
        std::uint64_t components = 0;
        std::uint64_t blocks = 0;
    };

    struct ShardCounts
    {
        std::uint64_t nodes = 0;
        std::uint64_t edges = 0;
        std::uint64_t components = 0;
        std::uint64_t blocks = 0;
    };

    struct ShardDescriptor
    {
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
        ShardCounts counts;
    };

    using SectionType = std::array<char, 8>;

    struct SectionDescriptor
    {
        SectionType type{};
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
    };

    struct Shard
    {
        ShardCounts counts;
        std::vector<std::uint64_t> local_to_global;
        std::vector<std::uint8_t> payload;
        bool identity_mapping = false;
    };

    struct Section
    {
        SectionType type{};
        std::vector<std::uint8_t> payload;
    };

    class Writer
    {
      public:
        Writer(const std::string &path, GlobalCounts global_counts);
        ~Writer();

        Writer(const Writer &) = delete;
        Writer &operator=(const Writer &) = delete;

        void add_shard(const ShardCounts &counts, const std::vector<std::uint64_t> &local_to_global,
                       const std::vector<std::uint8_t> &payload);

        void add_shard(const ShardCounts &counts, const std::vector<std::uint64_t> &local_to_global,
                       std::istream &payload, std::uint64_t payload_size);
        void add_shard(const ShardCounts &counts, const std::vector<std::uint64_t> &local_to_global,
                       const std::function<void(std::ostream &)> &write_payload);
        void add_shard(const ShardCounts &counts, const std::uint64_t *local_to_global,
                       std::uint64_t mapping_count,
                       const std::function<void(std::ostream &)> &write_payload);
        void add_identity_shard(const ShardCounts &counts,
                                const std::function<void(std::ostream &)> &write_payload);

        void add_section(const SectionType &type, const std::vector<std::uint8_t> &payload);
        void add_section(const SectionType &type, std::istream &payload,
                         std::uint64_t payload_size);
        void add_section(const SectionType &type,
                         const std::function<void(std::ostream &)> &write_payload);

        // Overwrite bytes already written, and the write position is kept
        void patch(std::uint64_t offset, const void *data, std::uint64_t size);

        void set_global_counts(GlobalCounts counts);
        void finish();

        bool finished() const noexcept;
        const std::vector<ShardDescriptor> &shards() const noexcept;

      private:
        void write_shard_prefix(const ShardCounts &counts,
                                const std::vector<std::uint64_t> &local_to_global,
                                std::uint64_t payload_size);

        std::string path_;
        std::string temporary_path_;
        GlobalCounts global_counts_;
        std::vector<ShardDescriptor> shards_;
        std::vector<SectionDescriptor> sections_;
        bool finished_ = false;

        std::ofstream output_;
    };

    class Reader
    {
      public:
        explicit Reader(const std::string &path);

        const GlobalCounts &global_counts() const noexcept;
        const std::vector<ShardDescriptor> &shards() const noexcept;
        const std::vector<SectionDescriptor> &sections() const noexcept;

        Shard read_shard(std::uint64_t shard_index) const;
        Section read_section(std::uint64_t section_index) const;
        void copy_payload(std::uint64_t shard_index, std::ostream &out) const;
        void copy_section(std::uint64_t section_index, std::ostream &out) const;
        void validate() const;

      private:
        const ShardDescriptor &shard_descriptor(std::uint64_t shard_index) const;
        const SectionDescriptor &section_descriptor(std::uint64_t section_index) const;

        std::string path_;
        std::uint32_t version_ = format_version;
        GlobalCounts global_counts_;
        std::vector<ShardDescriptor> shards_;
        std::vector<SectionDescriptor> sections_;
    };

    // Links between blocks and cut vertices, shared by all parts of the graph

    inline constexpr std::array<char, 8> block_cut_section_type = {'B', 'L', 'O', 'C',
                                                                   'K', 'C', 'U', 'T'};
    inline constexpr std::array<char, 8> block_cut_degrees_section_type = {'C', 'U', 'T', 'D',
                                                                           'E', 'G', 'R', 'E'};
    inline constexpr std::uint32_t block_cut_wide_spqr_flag = 1;

    struct BlockCutComponent
    {
        std::uint64_t first_block = 0;
        std::uint64_t block_count = 0;
    };

    struct BlockCutBlock
    {
        std::uint64_t shard = 0;
        std::uint32_t flags = 0;
    };

    struct BlockCutVertex
    {
        std::uint64_t global_node = 0;
        std::uint64_t first_incidence = 0;
        std::uint64_t incidence_count = 0;
    };

    struct BlockCutIncidence
    {
        std::uint64_t block = 0;
        std::uint64_t local_node = 0;
    };

    struct BlockCutManifest
    {
        std::vector<BlockCutComponent> components;
        std::vector<BlockCutBlock> blocks;
        std::vector<BlockCutVertex> cuts;
        std::vector<BlockCutIncidence> incidences;

        void validate(std::uint64_t global_nodes,
                      const std::vector<std::uint64_t> &shard_nodes) const;
        void write(std::ostream &out) const;
        static BlockCutManifest read(std::istream &in);
        static BlockCutManifest read(std::istream &in, std::uint64_t size);
    };

    void write_block_cut_manifest_prefix(std::ostream &out,
                                         const std::vector<BlockCutComponent> &components,
                                         const std::vector<BlockCutBlock> &blocks,
                                         std::uint64_t cut_count, std::uint64_t incidence_count);

    // Reads and checks only the header of the stored SPQR data of a big block, without loading the rest.

    // checks only the directory and header. No graph rebuild or allocation
    struct WideSpqrEnvelope
    {
        std::uint64_t source_nodes, source_edges, nodes, root, tree_nodes;
    };

    inline WideSpqrEnvelope bind_wide_spqr_envelope(const std::uint8_t *bytes, std::uint64_t size)
    {
        const auto fail = []() { throw std::invalid_argument("invalid wide SPQR envelope"); };
        std::uint64_t position = 0;
        const auto skip = [&](std::uint64_t count, std::uint64_t width)
        {
            if (position > size || (width && count > (size - position) / width))
                fail();
            position += count * width;
        };
        const auto number = [&](unsigned width)
        {
            if (position > size || width > size - position)
                fail();
            std::uint64_t result = 0;
            for (unsigned i = 0; i < width; ++i)
                result |= std::uint64_t(bytes[position++]) << (8 * i);
            return result;
        };
        const auto vector = [&](std::uint64_t width)
        {
            const auto count = number(8);
            skip(count, width);
            return count;
        };
        const auto packed = [&](std::uint64_t count)
        {
            if (!number(4))
                fail();
            // A chunk is just an array of low u32 parts and an array of high u8 parts, with no header
            skip(count, 5);
        };
        if (!bytes || size < 48 || std::memcmp(bytes, "BFWSPQR\0", 8))
            fail();
        position = 8;
        if (number(4) != 3 || number(4) != 1)
            fail();
        WideSpqrEnvelope out{number(8), number(8), number(8), number(8), 0};
        if (out.source_nodes > out.nodes)
            fail();
        const auto edges = number(8), graph_encoding = number(1);
        if (out.source_edges > edges || out.nodes - out.source_nodes != edges - out.source_edges)
            fail();
        if (graph_encoding == 0)
            skip(edges, 16);
        else if (graph_encoding == 1)
        {
            if (edges > std::numeric_limits<std::uint64_t>::max() / 2)
                fail();
            packed(edges * 2);
        }
        else
            fail();
        if (vector(1) != edges)
            fail();
        out.tree_nodes = vector(1);
        if (!out.tree_nodes || out.tree_nodes == std::numeric_limits<std::uint64_t>::max() ||
            out.root >= out.tree_nodes)
            fail();
        if (vector(8) != out.tree_nodes || vector(8) != out.tree_nodes + 1)
            fail();
        const auto children = vector(8);
        if (children != (out.tree_nodes ? out.tree_nodes - 1 : 0))
            fail();
        if (vector(8) != out.tree_nodes + 1 || vector(8) != out.tree_nodes)
            fail();
        const auto skeleton_edges = number(8), skeleton_encoding = number(1);
        if (skeleton_encoding == 0)
            skip(skeleton_edges, 48);
        else if (skeleton_encoding == 1)
        {
            const auto first = number(8), pairs = number(8);
            constexpr auto maximum = (std::uint64_t{1} << 40) - 1;
            if (first > maximum || pairs > maximum - first)
                fail();
            for (unsigned i = 0; i < 4; ++i)
                packed(pairs);
            skip(skeleton_edges, 16);
        }
        else
            fail();
        if (vector(8) != out.tree_nodes + 1)
            fail();
        const auto mappings = number(8), mapping_encoding = number(1);
        if (mapping_encoding == 0)
            skip(mappings, 8);
        else if (mapping_encoding == 1)
            packed(mappings);
        else
            fail();
        if (position != size)
            fail();
        return out;
    }
}

// Tells if a node name was made by BubbleFinder as a placeholder name.
namespace spqr_generated_name
{

    inline bool is_trash_name(std::string_view name, std::uint64_t ordinal)
    {
        if (name.rfind("__BF__", 0) != 0)
            return false;
        const std::string suffix = "N" + std::to_string(ordinal);
        if (name.size() >= suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
        {
            return true;
        }

        std::size_t n_position = 6;
        while (n_position < name.size() && name[n_position] == '_')
            ++n_position;
        if (n_position == name.size() || name[n_position] != 'N' || n_position + 1 == name.size())
            return false;
        for (++n_position; n_position < name.size(); ++n_position)
        {
            if (name[n_position] < '0' || name[n_position] > '9')
                return false;
        }
        return true;
    }

}

// Puts numeric names in sorted text order.
namespace haplobubble::detail
{
    // numbers in [base, base+count) in decimal text order. Skips prefixes outside the range
    inline void append_numeric_name_order(std::uint64_t base, std::uint64_t count,
                                          std::vector<std::uint64_t> &order)
    {
        if (!count)
            return;
        const auto max = std::numeric_limits<std::uint64_t>::max();
        if (base > max - (count - 1u))
            throw std::overflow_error("numeric name range");
        const auto last = base + count - 1u;
        const auto intersects = [&](std::uint64_t prefix)
        {
            auto lo = prefix, hi = prefix;
            while (lo <= last)
            {
                if (hi >= base)
                    return true;
                if (lo > last / 10u)
                    break;
                lo *= 10u;
                hi = hi > (max - 9u) / 10u ? max : hi * 10u + 9u;
            }
            return false;
        };
        const auto visit = [&](const auto &self, std::uint64_t prefix) -> void
        {
            if (!intersects(prefix))
                return;
            if (prefix >= base)
                order.push_back(prefix - base);
            if (prefix > last / 10u)
                return;
            const auto child = prefix * 10u;
            const auto digits = std::min<std::uint64_t>(9u, last - child);
            for (std::uint64_t d = 0u; d <= digits; ++d)
                self(self, child + d);
        };
        if (!base)
            order.push_back(0u);
        for (std::uint64_t digit = 1u; digit <= 9u; ++digit)
            visit(visit, digit);
    }

    // Sorts names fast, using a cached first 8 bytes of each name.
    inline std::uint64_t canonical_name_prefix(std::string_view name) noexcept
    {
        std::uint64_t key = 0;
        for (unsigned i = 0; i < 8; ++i)
            key = (key << 8u) | (i < name.size() ? static_cast<unsigned char>(name[i]) : 0u);
        return key;
    }

    // Compare the cached prefix first, and equal prefixes use the full comparator
    template <class Prefix, class Less>
    void sort_cached_name_order(std::vector<std::uint64_t> &order, unsigned workers, Prefix prefix,
                                Less less)
    {
        const auto n = order.size();
        if (n < 4096u)
        {
            std::sort(order.begin(), order.end(), less);
            return;
        }
        std::vector<std::uint64_t> keys(n), scratch(n);
        for (std::size_t i = 0; i < n; ++i)
            keys[i] = prefix(i);
        for (unsigned shift = 0; shift < 64; shift += 8)
        {
            std::array<std::size_t, 256> offsets{};
            for (auto raw : order)
                ++offsets[(keys[raw] >> shift) & 255u];
            if (std::find(offsets.begin(), offsets.end(), n) != offsets.end())
                continue;
            std::size_t total = 0;
            for (auto &count : offsets)
            {
                const auto old = count;
                count = total;
                total += old;
            }
            for (auto raw : order)
                scratch[offsets[(keys[raw] >> shift) & 255u]++] = raw;
            order.swap(scratch);
        }
        std::vector<std::uint64_t>().swap(scratch);
        workers = std::max(1u, workers);
        const auto lanes = static_cast<unsigned>(
            std::min<std::size_t>(workers, std::max<std::size_t>(1, n / 65536u)));
        std::vector<std::size_t> boundaries(lanes + 1u);
        boundaries.back() = n;
        // Find all boundaries before sorting, so workers never race on the order
        for (unsigned lane = 1; lane < lanes; ++lane)
        {
            const auto target = n * lane / lanes;
            const auto key = keys[order[target]];
            boundaries[lane] = std::upper_bound(order.begin() + target, order.end(), key,
                                                [&](std::uint64_t value, std::uint64_t raw)
                                                { return value < keys[raw]; }) -
                               order.begin();
        }
        std::vector<std::exception_ptr> failures(lanes);
        const auto run = [&](unsigned lane)
        {
            try
            {
                for (auto begin = boundaries[lane]; begin < boundaries[lane + 1];)
                {
                    auto end = begin + 1;
                    while (end < boundaries[lane + 1] && keys[order[end]] == keys[order[begin]])
                        ++end;
                    if (end - begin > 1)
                        std::sort(order.begin() + begin, order.begin() + end, less);
                    begin = end;
                }
            }
            catch (...)
            {
                failures[lane] = std::current_exception();
            }
        };
        std::vector<std::thread> threads;
        try
        {
            for (unsigned lane = 1; lane < lanes; ++lane)
                threads.emplace_back(run, lane);
            run(0);
        }
        catch (...)
        {
            for (auto &thread : threads)
                thread.join();
            throw;
        }
        for (auto &thread : threads)
            thread.join();
        for (auto &failure : failures)
            if (failure)
                std::rethrow_exception(failure);
    }
}
