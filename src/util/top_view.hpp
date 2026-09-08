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