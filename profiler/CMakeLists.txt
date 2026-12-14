cmake_minimum_required(VERSION 3.16)
project(profiler VERSION 1.0.0 LANGUAGES CXX)

set(PROFILER_IS_TOP_LEVEL OFF)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(PROFILER_IS_TOP_LEVEL ON)
endif()

if(PROFILER_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

find_package(Threads REQUIRED)

# Header-only C++17 interface library
add_library(profiler INTERFACE)
add_library(profiler::profiler ALIAS profiler)

target_compile_features(profiler INTERFACE cxx_std_17)
target_include_directories(profiler INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(profiler INTERFACE Threads::Threads)

option(PROFILER_BUILD_EXAMPLES "Build profiler C++ examples" ${PROFILER_IS_TOP_LEVEL})
option(PROFILER_BUILD_TESTS "Build profiler unit tests" ${PROFILER_IS_TOP_LEVEL})

if(PROFILER_BUILD_EXAMPLES)
    add_executable(profiler_example examples/example_basic.cpp)
    target_link_libraries(profiler_example PRIVATE profiler::profiler)
    target_compile_definitions(profiler_example PRIVATE
        PROFILING_ENABLED
        PROFILING_TRACE_ENABLED
        PROFILING_MEMORY_ENABLED
        PROFILING_DEFINE_GLOBAL_NEW_DELETE
        PROFILING_HW_COUNTERS_ENABLED
    )
    if(MSVC)
        target_compile_options(profiler_example PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(profiler_example PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    # Release-like zero-overhead build of the exact same example without PROFILING_ENABLED
    add_executable(profiler_example_disabled examples/example_basic.cpp)
    target_link_libraries(profiler_example_disabled PRIVATE profiler::profiler)
    if(MSVC)
        target_compile_options(profiler_example_disabled PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(profiler_example_disabled PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(PROFILER_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
