// Records the types that can belong to a pair of nodes.
// A pair can belong to several types, so each type uses one bit.
#pragma once

#include <cstdint>

namespace haplobubble
{

    enum TopologyBits : std::uint8_t
    {
        TopologySnarl = 1u << 0,
        TopologySuperbubble = 1u << 1,
        TopologyUltrabubble = 1u << 2,
        TopologyTwoSep = 1u << 3,
    };

}
