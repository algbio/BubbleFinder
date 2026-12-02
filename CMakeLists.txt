cmake_minimum_required(VERSION 3.21)
project(sbSPQRnew LANGUAGES CXX C VERSION 1.1.0)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SB_NATIVE_OPTIMIZATIONS "Use -march=native in Release builds" ON)
option(SB_ENABLE_SANITIZERS "Enable ASan/UBSan (Debug)" OFF)
option(SB_ENABLE_LTO "Enable Link Time Optimization" ON)

option(BUBBLEFINDER_ENABLE_SPQR_STATS
    "Build optional `spqr-tree stats` support (SPQR-Rust backend)" OFF)
option(BUBBLEFINDER_ENABLE_SPQR_STATS_OGDF
    "Build the optional OGDF backend (also enables `spqr-tree stats`)" OFF)
option(BUBBLEFINDER_ENABLE_SPQR_STATS_SAGEMATH
    "Build the optional SageMath runner (also enables `spqr-tree stats`)" OFF)
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)

include(FetchContent)

FetchContent_Declare(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG        v1.15.3)
FetchContent_MakeAvailable(spdlog)
# Private headers of the minimality code, found through -I.
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/src/util/minimality_private")

# Auto-fetch external submodules if missing (GBZ + spqr-rust)
set(_needs_fetch FALSE)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/gbz/gbwtgraph/include")
    set(_needs_fetch TRUE)
endif()
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/spqr-rust/Cargo.toml")
    set(_needs_fetch TRUE)
endif()

if(_needs_fetch)
    message(FATAL_ERROR "The source bundle is incomplete; embedded dependencies are required.")
endif()

find_package(PkgConfig QUIET)
set(ZSTD_TARGET "")

if(PkgConfig_FOUND)
    pkg_check_modules(ZSTD_SYS QUIET IMPORTED_TARGET libzstd)
endif()

if(ZSTD_SYS_FOUND)
    message(STATUS "zstd: using system (${ZSTD_SYS_VERSION})")
    set(ZSTD_TARGET PkgConfig::ZSTD_SYS)
else()
    message(FATAL_ERROR "libzstd development files are required; this bundle never fetches at configure time.")
endif()

set(CRYPTO_TARGET "")

if(PkgConfig_FOUND)
    pkg_check_modules(CRYPTO_SYS QUIET IMPORTED_TARGET libcrypto)
endif()

if(CRYPTO_SYS_FOUND)
    message(STATUS "libcrypto: using system via pkg-config (${CRYPTO_SYS_VERSION})")
    set(CRYPTO_TARGET PkgConfig::CRYPTO_SYS)
else()
    find_package(OpenSSL QUIET)
    if(OpenSSL_FOUND AND TARGET OpenSSL::Crypto)
        message(STATUS "libcrypto: using system via FindOpenSSL (${OPENSSL_VERSION})")
        set(CRYPTO_TARGET OpenSSL::Crypto)
    else()
        message(FATAL_ERROR
            "libcrypto (OpenSSL) not found. Install it:\n"
            "  conda install -c conda-forge openssl\n"
            "  -or- sudo apt install libssl-dev\n"
            "  -or- sudo yum install openssl-devel\n"
            "OpenSSL is too large to auto-fetch; it is typically pre-installed on all Linux systems.")
    endif()
endif()

find_package(OpenMP QUIET)
find_package(Threads REQUIRED)

add_library(sbutil OBJECT
    src/util/safe_files.cpp
    src/util/context.cpp
    src/util/logger.cpp)
target_include_directories(sbutil
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/util
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/external/spqr-rust/include)
target_link_libraries(sbutil PUBLIC spdlog::spdlog_header_only ${ZSTD_TARGET})
target_compile_definitions(sbutil PUBLIC BF_HAVE_ZSTD=1)

add_library(spqr_partition_index STATIC
    src/util/spqr_partition_index.cpp
    src/util/spqr_partition_views.cpp
    src/util/top_view_writer.cpp
    src/util/index_haplotypes.cpp
    src/util/haplotype_postings.cpp
    src/util/spqr_partition_embedded_gbwt.cpp
    src/util/spqr64_index_reader.cpp)
target_include_directories(spqr_partition_index
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/external/spqr-rust/include)
add_library(sbio OBJECT
    src/io/graph_io.cpp
    src/io/partitioned_input.cpp
    src/io/gbz_partitioned_source.cpp)
target_include_directories(sbio
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/io)
target_link_libraries(sbio PUBLIC sbutil Threads::Threads)

# sdsl lite
set(WITH_GOOGLETEST OFF CACHE BOOL "" FORCE)
set(GENERATE_DOC    OFF CACHE BOOL "" FORCE)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "" FORCE)
add_subdirectory(external/gbz/sdsl-lite EXCLUDE_FROM_ALL)

# libhandlegraph 
add_subdirectory(external/gbz/libhandlegraph EXCLUDE_FROM_ALL)

if(TARGET handlegraph_static)
    set(HANDLEGRAPH_LIB handlegraph_static)
elseif(TARGET handlegraph)
    set(HANDLEGRAPH_LIB handlegraph)
elseif(TARGET handlegraph_shared)
    set(HANDLEGRAPH_LIB handlegraph_shared)
else()
    message(FATAL_ERROR "No handlegraph target found")
endif()
message(STATUS "Using handlegraph target: ${HANDLEGRAPH_LIB}")

# gbwt
add_library(gbwt STATIC
    external/gbz/gbwt/src/algorithms.cpp
    external/gbz/gbwt/src/bwtmerge.cpp
    external/gbz/gbwt/src/cached_gbwt.cpp
    external/gbz/gbwt/src/dynamic_gbwt.cpp
    external/gbz/gbwt/src/fast_locate.cpp
    external/gbz/gbwt/src/files.cpp
    external/gbz/gbwt/src/gbwt.cpp
    external/gbz/gbwt/src/internal.cpp
    external/gbz/gbwt/src/metadata.cpp
    external/gbz/gbwt/src/support.cpp
    external/gbz/gbwt/src/test.cpp
    external/gbz/gbwt/src/utils.cpp
    external/gbz/gbwt/src/variants.cpp)
target_include_directories(gbwt PUBLIC external/gbz/gbwt/include)
target_link_libraries(gbwt PUBLIC sdsl ${ZSTD_TARGET})
target_compile_features(gbwt PUBLIC cxx_std_17)
if(OpenMP_CXX_FOUND)
    target_link_libraries(gbwt PUBLIC OpenMP::OpenMP_CXX)
endif()
target_link_libraries(spqr_partition_index PUBLIC gbwt ${CRYPTO_TARGET})

# gbwtgraph
add_library(gbwtgraph STATIC
    external/gbz/gbwtgraph/src/algorithms.cpp
    external/gbz/gbwtgraph/src/cached_gbwtgraph.cpp
    external/gbz/gbwtgraph/src/gbwtgraph.cpp
    external/gbz/gbwtgraph/src/gbz.cpp
    external/gbz/gbwtgraph/src/gfa.cpp
    external/gbz/gbwtgraph/src/index.cpp
    external/gbz/gbwtgraph/src/internal.cpp
    external/gbz/gbwtgraph/src/minimizer.cpp
    external/gbz/gbwtgraph/src/naive_graph.cpp
    external/gbz/gbwtgraph/src/path_cover.cpp
    external/gbz/gbwtgraph/src/subgraph.cpp
    external/gbz/gbwtgraph/src/utils.cpp)
target_include_directories(gbwtgraph PUBLIC external/gbz/gbwtgraph/include)
target_link_libraries(gbwtgraph PUBLIC
    gbwt ${HANDLEGRAPH_LIB} sdsl
    ${ZSTD_TARGET} ${CRYPTO_TARGET})
target_compile_features(gbwtgraph PUBLIC cxx_std_17)
if(OpenMP_CXX_FOUND)
    target_link_libraries(gbwtgraph PUBLIC OpenMP::OpenMP_CXX)
endif()

target_link_libraries(spqr_partition_index PUBLIC gbwtgraph)
target_link_libraries(sbio PUBLIC gbwtgraph spqr_partition_index)

message(STATUS "GBZ support: ON (always enabled)")

add_executable(chunk_gbz
    external/gbz/gbwtgraph/src/chunk_gbz.cpp)
target_link_libraries(chunk_gbz PRIVATE gbwtgraph)
target_compile_features(chunk_gbz PRIVATE cxx_std_17)

add_executable(gbz_component_stats
    src/tools/gbz_component_stats.cpp)
target_include_directories(gbz_component_stats PRIVATE src)
target_link_libraries(gbz_component_stats PRIVATE gbwtgraph)
target_compile_features(gbz_component_stats PRIVATE cxx_std_17)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/external/clsd)

add_executable(BubbleFinder
    src/main.cpp
    src/dominators/d_bubbles.cpp
    src/dominators/d_bubbles_cli.cpp
    src/stats/cli.cpp
    src/stats/requests.cpp
    src/stats/commands.cpp
    src/stats/haplotype_commands.cpp
    src/batch/batch_topology.cpp
    src/fas.cpp
    src/util/clsd_interface.cpp
    src/util/spqr64_bubbles.cpp
    src/util/spqri_builder.cpp
    src/util/haplobubble_paths.cpp
    src/util/haplobubble_pairs.cpp
    src/util/ready_state.cpp
    external/clsd/graph.cc
    external/clsd/dfs.cc
    external/clsd/detect.cc
    external/clsd/cycle.cc
    external/clsd/config.cc)

target_include_directories(BubbleFinder PRIVATE src)

# Dataset-neutral value/evidence algorithms shared by stats export producers.
# This library has no solver or Context dependency and changes no query ABI.
add_library(bf_stats_provenance STATIC
    src/stats/provenance/provenance.cpp
    src/util/stable_sha256.cpp)
target_include_directories(bf_stats_provenance PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(bf_stats_provenance PUBLIC ${CRYPTO_TARGET} Threads::Threads)
target_link_libraries(BubbleFinder PRIVATE bf_stats_provenance)
# Biological source evidence uses the same strict parser, not a second identity
# implementation. Public linkage also covers standalone partitioned readers.
target_link_libraries(spqr_partition_index PUBLIC bf_stats_provenance)

find_program(CARGO cargo REQUIRED)
set(SPQR_RUST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/spqr-rust")
set(SPQR_RUST_TARGET_DIR "${CMAKE_BINARY_DIR}/spqr-rust")
set(SPQR_RUST_LIB "${SPQR_RUST_TARGET_DIR}/release/libspqr_rust.a")
file(GLOB_RECURSE SPQR_RUST_SOURCES CONFIGURE_DEPENDS "${SPQR_RUST_DIR}/src/*.rs")

add_custom_command(
    OUTPUT ${SPQR_RUST_LIB}
    COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${SPQR_RUST_TARGET_DIR}
            ${CARGO} build --release --lib --locked --manifest-path ${SPQR_RUST_DIR}/Cargo.toml
    WORKING_DIRECTORY ${SPQR_RUST_DIR}
    DEPENDS ${SPQR_RUST_DIR}/Cargo.toml
            ${SPQR_RUST_DIR}/Cargo.lock
            ${SPQR_RUST_DIR}/rust-toolchain.toml
            ${SPQR_RUST_SOURCES}
    COMMENT "Building spqr-rust (cargo --release)"
    VERBATIM)

add_custom_target(spqr_rust_build DEPENDS ${SPQR_RUST_LIB})
add_dependencies(BubbleFinder spqr_rust_build)

target_link_libraries(BubbleFinder PRIVATE
    sbio sbutil spqr_partition_index
    ${SPQR_RUST_LIB}
    spdlog::spdlog_header_only)
target_compile_definitions(BubbleFinder PRIVATE BUBBLEFINDER_VERSION="${PROJECT_VERSION}")

# Link OpenMP if available; the snarls solver uses #pragma omp for intra-block
# parallelism (taskloops). When OpenMP is not found, the pragmas degrade to
# no-ops and the code falls back to fully sequential intra-block execution.
if(OpenMP_CXX_FOUND)
    target_link_libraries(BubbleFinder PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(BubbleFinder PRIVATE BF_HAVE_OPENMP=1)
    message(STATUS "BubbleFinder: OpenMP enabled (intra-block parallelism active)")
else()
    target_compile_definitions(BubbleFinder PRIVATE BF_HAVE_OPENMP=0)
    message(STATUS "BubbleFinder: OpenMP not found (intra-block parallelism disabled)")
endif()

set_target_properties(BubbleFinder PROPERTIES
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
    BUILD_WITH_INSTALL_RPATH FALSE)

option(BUBBLEFINDER_INSTRUMENT
    "Enable BubbleFinder profiling counters and timers (zero overhead when OFF)"
    OFF)
if(BUBBLEFINDER_INSTRUMENT)
    target_compile_definitions(BubbleFinder PRIVATE BUBBLEFINDER_INSTRUMENT)
    target_compile_definitions(sbio PRIVATE BUBBLEFINDER_INSTRUMENT)
    target_compile_definitions(sbutil PRIVATE BUBBLEFINDER_INSTRUMENT)
endif()

# Link against libdl (libspqr_rust.a indirectly calls dlsym).
target_link_libraries(BubbleFinder PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(BubbleFinder PRIVATE Threads::Threads)

# Optional SPQR benchmarking support; the default build neither configures nor searches it.
if(BUBBLEFINDER_ENABLE_SPQR_STATS OR BUBBLEFINDER_ENABLE_SPQR_STATS_OGDF OR
   BUBBLEFINDER_ENABLE_SPQR_STATS_SAGEMATH)
    target_compile_definitions(BubbleFinder PRIVATE BF_ENABLE_SPQR_STATS=1)
    message(STATUS "SPQR tree stats command: ON")
    # libstdc++ before GCC 9 keeps std::filesystem in a separate archive.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
        target_link_libraries(BubbleFinder PRIVATE stdc++fs)
    endif()
    if(BUBBLEFINDER_ENABLE_SPQR_STATS_OGDF)
        find_package(OGDF REQUIRED)
        add_executable(BubbleFinder_spqr_ogdf src/tools/spqr_stats_ogdf.cpp)
        set_target_properties(BubbleFinder_spqr_ogdf PROPERTIES
            OUTPUT_NAME "BubbleFinder-spqr-ogdf")
        target_link_libraries(BubbleFinder_spqr_ogdf PRIVATE Threads::Threads)
        target_include_directories(BubbleFinder_spqr_ogdf PRIVATE src)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
            target_link_libraries(BubbleFinder_spqr_ogdf PRIVATE stdc++fs)
        endif()
        if(TARGET OGDF)
            target_link_libraries(BubbleFinder_spqr_ogdf PRIVATE OGDF)
        elseif(TARGET OGDF::OGDF)
            target_link_libraries(BubbleFinder_spqr_ogdf PRIVATE OGDF::OGDF)
        else()
            message(FATAL_ERROR "OGDF was found but exported neither OGDF nor OGDF::OGDF")
        endif()
        add_dependencies(BubbleFinder BubbleFinder_spqr_ogdf)
        target_compile_definitions(BubbleFinder PRIVATE BF_ENABLE_SPQR_STATS_OGDF=1)
        message(STATUS "SPQR tree stats backend OGDF: ON")
    endif()
    if(BUBBLEFINDER_ENABLE_SPQR_STATS_SAGEMATH)
        configure_file(scripts/spqr_stats_sage.py spqr_stats_sage.py COPYONLY)
        configure_file(scripts/BubbleFinder-spqr-sage BubbleFinder-spqr-sage COPYONLY)
        file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/spqr_stats_sage.py"
                   "${CMAKE_CURRENT_BINARY_DIR}/BubbleFinder-spqr-sage"
             PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                         GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
        target_compile_definitions(BubbleFinder PRIVATE BF_ENABLE_SPQR_STATS_SAGEMATH=1)
        message(STATUS "SPQR tree stats backend SageMath: ON (runtime: sage on PATH)")
    endif()
endif()

if(SB_ENABLE_SANITIZERS)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(WARNING "SB_ENABLE_SANITIZERS is ON but CMAKE_BUILD_TYPE != Debug")
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        if(UNIX AND NOT APPLE)
            add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -g)
            add_link_options   (-fsanitize=address,undefined -no-pie)
        else()
            add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
            add_link_options   (-fsanitize=address,undefined)
        endif()
    endif()
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_ok OUTPUT ipo_err)
if(SB_ENABLE_LTO AND ipo_ok AND NOT SB_ENABLE_SANITIZERS)
    foreach(t BubbleFinder BubbleFinder_spqr_ogdf sbio sbutil spqr_partition_index)
        if(TARGET ${t})
            set_property(TARGET ${t} PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        endif()
    endforeach()
endif()

foreach(t BubbleFinder BubbleFinder_spqr_ogdf sbio sbutil spqr_partition_index)
    if(TARGET ${t})
        target_compile_options(${t} PRIVATE
            $<$<CONFIG:Release>:
                -O3 -DNDEBUG
                $<$<BOOL:${SB_NATIVE_OPTIMIZATIONS}>:-march=native>
            >
            $<$<CONFIG:RelWithDebInfo>:-O2 -g -DENABLE_PROFILING -fno-omit-frame-pointer>
            $<$<CONFIG:Debug>:-O0 -g -fno-omit-frame-pointer>)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${t} PRIVATE -Wall -Wextra -Wshadow -pedantic)
        endif()
    endif()
endforeach()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "spqr-rust lib: ${SPQR_RUST_LIB}")
message(STATUS "zstd target: ${ZSTD_TARGET}")
message(STATUS "crypto target: ${CRYPTO_TARGET}")
message(STATUS "handlegraph target: ${HANDLEGRAPH_LIB}")
message(STATUS "Sanitizers: ${SB_ENABLE_SANITIZERS}")
message(STATUS "Enable LTO: ${SB_ENABLE_LTO} (ipo_ok=${ipo_ok})")
message(STATUS "Native optimizations (-march=native): ${SB_NATIVE_OPTIMIZATIONS}")

message(STATUS "BubbleFinder instrumentation: ${BUBBLEFINDER_INSTRUMENT}")

# GFA reader regression checks, including records longer than a scan window.
add_executable(gfa_parser_test src/io/gfa_parser_test.cpp)
target_include_directories(gfa_parser_test PRIVATE src/io)
target_link_libraries(gfa_parser_test PRIVATE Threads::Threads)

add_executable(snarls_bf src/snarls_bruteforce.cpp)
add_executable(bc_tree_test src/dominators/bc_tree_test.cpp)
target_include_directories(bc_tree_test PRIVATE src)
target_link_libraries(bc_tree_test PRIVATE Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bc_tree_test PRIVATE -Wall -Wextra -Wshadow -pedantic)
endif()
add_executable(superbubbles_bf src/superbubbles_bruteforce.cpp)
add_executable(ultrabubbles_bf src/ultrabubbles_bruteforce.cpp)

# Test the dominator bubbles.
add_executable(d_bubbles_test src/dominators/d_bubbles.cpp src/dominators/d_bubbles_test.cpp)
target_include_directories(d_bubbles_test PRIVATE src)
target_link_libraries(d_bubbles_test PRIVATE Threads::Threads)
add_executable(d_bubble_filter_test src/dominators/d_bubbles.cpp src/dominators/d_bubble_physical_filter_test.cpp)
target_include_directories(d_bubble_filter_test PRIVATE src)
target_link_libraries(d_bubble_filter_test PRIVATE Threads::Threads)
add_executable(d_bubble_hierarchy_test src/dominators/d_bubbles.cpp src/dominators/d_bubble_hierarchy_test.cpp)
target_include_directories(d_bubble_hierarchy_test PRIVATE src)
target_link_libraries(d_bubble_hierarchy_test PRIVATE Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(d_bubbles_test PRIVATE -Wall -Wextra -Wshadow -pedantic)
    target_compile_options(d_bubble_filter_test PRIVATE -Wall -Wextra -Wshadow -pedantic)
    target_compile_options(d_bubble_hierarchy_test PRIVATE -Wall -Wextra -Wshadow -pedantic)
endif()

# Standalone Rust statistics consume their private numeric certificate stream
# without the per-endpoint owning-string expansion of the general reader.
target_sources(BubbleFinder PRIVATE src/util/certificates.cpp)
set(BUBBLEFINDER_ALL_TOPOLOGY_SOURCES
    src/util/stable_sha256.cpp
    src/util/all_topology.cpp
    src/util/spqr_bubbles.cpp
    src/util/spqr_partition_topology_overlay.cpp
    src/util/all_output.cpp
    src/util/top_view_reload.cpp
    src/util/two_separations.cpp)
add_library(bubblefinder_all_topology OBJECT
    ${BUBBLEFINDER_ALL_TOPOLOGY_SOURCES})
target_include_directories(bubblefinder_all_topology PRIVATE
    src external/spqr-rust/include)
target_link_libraries(bubblefinder_all_topology PRIVATE ${CRYPTO_TARGET})

# Figure 2 haplobubble benchmark kernels.
target_sources(BubbleFinder PRIVATE
    $<TARGET_OBJECTS:bubblefinder_all_topology>
    src/util/run_reports.cpp
    src/util/minimality.cpp
)
target_link_libraries(BubbleFinder PRIVATE ${CRYPTO_TARGET})

# Bubble metrics collected during stats compression.
target_sources(BubbleFinder PRIVATE)

# Keep frequently used functions fast.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    foreach(t BubbleFinder BubbleFinder_spqr_ogdf sbio sbutil spqr_partition_index bubblefinder_all_topology bf_stats_provenance)
        if(TARGET ${t})
            target_compile_options(${t} PRIVATE --param=inline-unit-growth=100)
        endif()
    endforeach()
endif()
