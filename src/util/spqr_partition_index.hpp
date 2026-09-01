// File format of a partitioned .spqri index. A big graph is cut into parts, so its SPQR trees can be built and read
// part by part without holding them all in memory. It also keeps the links between blocks and cut nodes, and says
// which parts need 64 bit ids.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iosfwd>
#include <stdexcept>
#include <string>
#include <string_view>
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
