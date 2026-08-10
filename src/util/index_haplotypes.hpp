// Haplotype paths stored in a .spqri index, next to its SPQR trees. For each node it keeps which haplotypes visit
// it, and for each bubble end the list of haplotypes that visit it (the postings). Haplobubbles need this to sort
// pairs into isobubbles and allobubbles without reading all the paths again.
#pragma once

#include <iosfwd>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"

// Haplotype paths stored in the index next to its SPQR parts
namespace spqr_partition_index
{

    inline constexpr SectionType global_haplotypes_section_type = {'G', 'L', 'O', 'B',
                                                                   'H', 'A', 'P', 'S'};

    struct GlobalHaplotypes
    {
        std::uint64_t graph_nodes = 0;
        std::vector<gfa_wide::HaplotypePath> paths;
        gfa_wide::HaplotypeSteps steps;

        void validate() const;
        static GlobalHaplotypes read(std::istream &in);
        static GlobalHaplotypes read(std::istream &in, std::uint64_t size);
    };

    void write_global_haplotypes(std::ostream &out, const gfa_wide::Graph &graph);

}
