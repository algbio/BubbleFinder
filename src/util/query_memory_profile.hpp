// Counts the memory a query uses at each step, for the memory report of a run.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <utility>

// Reports the memory used by query columns when profiling is on.
namespace bfcore
{

    inline bool profile_query_memory_enabled() noexcept
    {
        return std::getenv("BF_PROFILE_QUERY_MEMORY") != nullptr;
    }

    template <class Vector> inline std::uint64_t capacity_bytes(const Vector &values) noexcept
    {
        return static_cast<std::uint64_t>(values.capacity()) * sizeof(typename Vector::value_type);
    }

    using QueryMemoryColumn = std::pair<const char *, std::uint64_t>;

    inline void profile_query_columns(const char *name,
                                      std::initializer_list<QueryMemoryColumn> columns)
    {
        if (!profile_query_memory_enabled())
            return;
        std::string line = "[query-memory-column] name=";
        line += name;
        for (const auto &column : columns)
        {
            line += ' ';
            line += column.first;
            line += '=';
            line += std::to_string(column.second);
        }
        line += '\n';
        std::fputs(line.c_str(), stderr);
    }

}

// Prints memory use at a stage of a query when BF_PROFILE_QUERY_MEMORY is set.
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace bfcore
{
    inline void profile_query_memory(const char *stage, std::uint64_t nodes, std::uint64_t edges)
    {
        if (std::getenv("BF_PROFILE_QUERY_MEMORY") == nullptr)
            return;
        unsigned long long pages = 0, resident = 0;
        bool available = false;
        if (auto *file = std::fopen("/proc/self/statm", "r"))
        {
            available = std::fscanf(file, "%llu %llu", &pages, &resident) == 2;
            std::fclose(file);
        }
        timespec stamp{};
        ::clock_gettime(CLOCK_MONOTONIC, &stamp);
        const auto page_size = ::sysconf(_SC_PAGESIZE);
        available = available && page_size > 0;
        unsigned long long peak_rss_bytes = 0;
#ifdef __linux__
        rusage usage{};
        if (::getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0)
            peak_rss_bytes = static_cast<unsigned long long>(usage.ru_maxrss) * 1024u;
#endif
        char allocator[160] = " malloc_stats=unavailable";
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
        // glibc 2.33 or newer, with bytes in arenas, free in arenas (not given back), and in mmaps
        const struct mallinfo2 info = mallinfo2();
        std::snprintf(
            allocator, sizeof allocator,
            " malloc_arena_bytes=%llu malloc_arena_free_bytes=%llu malloc_mmap_bytes=%llu",
            static_cast<unsigned long long>(info.arena),
            static_cast<unsigned long long>(info.fordblks),
            static_cast<unsigned long long>(info.hblkhd));
#endif
#if defined(__GLIBC__)
        // glibc 2.28 has no mallinfo2, so parse malloc_info XML (only if asked, locks arenas)
        if (std::getenv("BF_PROFILE_QUERY_MALLOC_INFO") != nullptr)
        {
            char *xml = nullptr;
            std::size_t xml_size = 0;
            if (FILE *stream = ::open_memstream(&xml, &xml_size))
            {
                const bool ok = ::malloc_info(0, stream) == 0;
                std::fclose(stream);
                const auto last = [&](const char *key) -> unsigned long long
                {
                    unsigned long long value = 0;
                    bool found = false;
                    for (const char *at = xml; at && (at = std::strstr(at, key));
                         at += std::strlen(key))
                    {
                        const char *size = std::strstr(at, "size=\"");
                        if (size && std::sscanf(size, "size=\"%llu", &value) == 1)
                            found = true;
                    }
                    return found ? value : ~0ull;
                };
                if (ok && xml)
                    std::snprintf(
                        allocator, sizeof allocator,
                        " malloc_info_free_fast_bytes=%llu malloc_info_free_rest_bytes=%llu"
                        " malloc_info_mmap_bytes=%llu malloc_info_system_current_bytes=%llu",
                        last("<total type=\"fast\""), last("<total type=\"rest\""),
                        last("<total type=\"mmap\""), last("<system type=\"current\""));
                std::free(xml);
            }
        }
#endif
        std::fprintf(
            stderr,
            "[query-memory] stage=%s nodes=%llu edges=%llu steady_ns=%llu rss_available=%u rss_bytes=%llu peak_rss_bytes=%llu%s\n",
            stage, static_cast<unsigned long long>(nodes), static_cast<unsigned long long>(edges),
            static_cast<unsigned long long>(stamp.tv_sec) * 1000000000ull + stamp.tv_nsec,
            unsigned(available),
            available ? resident * static_cast<unsigned long long>(page_size) : 0ull,
            peak_rss_bytes, allocator);
    }
}
