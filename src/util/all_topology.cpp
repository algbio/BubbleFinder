// One pass over all blocks of an index that finds every bubble type at once, for the all command, with the
// metrics of each bubble.

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "util/all_topology.hpp"
#include "util/spqr_partition_topology_overlay.hpp"
#include "util/spqr_topology_types.hpp"

// Computes the counts of each block for the all command and adds them up, with overflow checks.
namespace haplobubble
{
    namespace spqr_topology
    {
        namespace
        {

            [[noreturn]] void fail(const char *detail)
            {
                throw std::runtime_error(
                    std::string("invalid partitioned all-topology execution: ") + detail);
            }

        }

    }
}
