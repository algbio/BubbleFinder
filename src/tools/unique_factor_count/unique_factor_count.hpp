#pragma once

#include <cstdint>
#include <string>
#include <vector>

// BFUCF v1 is a temp file for the factor counting tool, not part of .spqri. See FORMAT.md
// endpoint values are indexes into the sorted vertices
namespace bfuc
{
    constexpr std::uint8_t snarl = 1, superbubble = 2, ultrabubble = 4, two_sep = 8;
    constexpr std::uint8_t inherit_topology = 255;
    constexpr char file_magic[9] = "BFUCF001", footer_magic[9] = "BFUCFEND";
    constexpr std::uint32_t format_version = 1;
    constexpr std::uint64_t header_bytes = 64, vertex_bytes = 8;
    constexpr std::uint64_t clique_header_bytes = 16, exception_bytes = 12;
    constexpr std::uint64_t pair_bytes = 12, oriented_bytes = 16, footer_bytes = 8;
    // up to 8 ends (28 pairs) are expanded, and bigger cliques stay grouped
    constexpr std::uint32_t small_clique_max_endpoints = 8;

    struct Mask
    {
        std::uint8_t topology = 0, nontrivial = 0;
    };
    struct Vertex
    {
        std::uint32_t rank = 0, profile = 0;
    };
    struct Exception
    {
        std::uint32_t first = 0, second = 0; // indexes into this clique's endpoints
        Mask mask;                           // topology 255 = use the clique's default
    };
    struct Clique
    {
        std::uint64_t endpoints_begin = 0, exceptions_begin = 0, exceptions_count = 0;
        std::uint32_t endpoints_count = 0;
        Mask mask;
    };
    struct Pair
    {
        std::uint32_t first = 0, second = 0;
        Mask mask;
    };
    struct Oriented
    {
        std::uint32_t first = 0, second = 0;
        std::uint8_t first_reverse = 0, second_reverse = 0;
        Mask mask;
        std::uint8_t kind = 0; // 1 directed superbubble, 2 signed ultrabubble
    };
    struct Input
    {
        std::uint64_t profile_count = 0, words_per_profile = 0;
        std::vector<std::uint64_t> profile_words;
        std::vector<Vertex> vertices;
        std::vector<Clique> cliques;
        std::vector<std::uint32_t> clique_endpoints;
        std::vector<Exception> clique_exceptions;
        std::vector<Pair> pairs;
        std::vector<Oriented> oriented;
    };
    struct Counts
    {
        std::uint64_t all = 0, iso = 0, allo = 0, unknown = 0;
    };
    struct Result
    {
        Counts include_trivial, nontrivial;
        std::uint64_t vertices = 0, cliques = 0, explicit_pairs = 0, oriented_rows = 0;
        std::uint64_t incidences = 0, signature_groups = 0, group_pairs = 0;
        std::uint64_t adjacency_visits = 0, special_events = 0, special_keys = 0;
        std::uint64_t large_cliques = 0, small_cliques = 0, small_pair_events = 0;
    };

    Input read_binary(const std::string &path);
    // checks its input, and big cliques are never split into pairs
    // bad input or overflow throws, and never gives a partial count
    Result count_exact(const Input &input);
    std::string result_json(const Result &result);
}
