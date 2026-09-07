// Fills the top view, the table of bubble results of one query, from the SPQR trees of an index.

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "util/top_view.hpp"

// Reads and checks the in memory table of bubble results built from the SPQR trees.
// It holds single nodes, node pairs and cliques of bubble ends.