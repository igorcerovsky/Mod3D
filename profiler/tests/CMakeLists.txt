if(NOT TARGET GTest::gtest_main)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
endif()

include(GoogleTest)

function(profiler_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /WX /permissive- /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endfunction()

# 1. Full test suite (PROFILING_ENABLED + PROFILING_TRACE_ENABLED + multi-TU ODR check)
add_executable(test_profiler
    test_profiler.cpp
    test_multi_tu_helper.cpp
)
target_link_libraries(test_profiler PRIVATE profiler::profiler GTest::gtest_main)
target_compile_definitions(test_profiler PRIVATE
    PROFILING_ENABLED
    PROFILING_TRACE_ENABLED
)
profiler_apply_strict_warnings(test_profiler)
gtest_discover_tests(test_profiler)

# 2. Zero-overhead disabled build test (PROFILING_ENABLED NOT defined)
add_executable(test_profiler_disabled test_profiler_disabled.cpp)
target_link_libraries(test_profiler_disabled PRIVATE profiler::profiler GTest::gtest_main)
profiler_apply_strict_warnings(test_profiler_disabled)
gtest_discover_tests(test_profiler_disabled)

# 3. Lean release-profiling build test (PROFILING_ENABLED without PROFILING_TRACE_ENABLED)
add_executable(test_profiler_no_trace test_profiler_no_trace.cpp)
target_link_libraries(test_profiler_no_trace PRIVATE profiler::profiler GTest::gtest_main)
target_compile_definitions(test_profiler_no_trace PRIVATE PROFILING_ENABLED)
profiler_apply_strict_warnings(test_profiler_no_trace)
gtest_discover_tests(test_profiler_no_trace)
