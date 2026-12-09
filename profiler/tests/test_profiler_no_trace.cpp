#include <gtest/gtest.h>
#include <profiler/profiler.hpp>

#include <chrono>
#include <sstream>
#include <thread>

namespace {

void lean_work() {
    PROFILE_FUNCTION();
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(100);
    while (std::chrono::steady_clock::now() < end) {
    }
}

} // namespace

TEST(ProfilerNoTraceTest, ProfilingWorksWithoutTraceBufferOverhead) {
    EXPECT_TRUE(profiler::is_compile_time_enabled());
    EXPECT_FALSE(profiler::is_trace_compile_time_enabled());

    profiler::reset();
    PROFILE_THREAD("LeanThread");
    lean_work();

    const auto snap = profiler::snapshot();
    ASSERT_EQ(snap.threads.size(), 1u);
    ASSERT_EQ(snap.flat_entries.size(), 1u);
    EXPECT_EQ(snap.flat_entries[0].name, "lean_work");
    EXPECT_EQ(snap.flat_entries[0].calls, 1u);

    std::ostringstream oss;
    EXPECT_FALSE(profiler::export_chrome_trace(oss));
    EXPECT_NE(oss.str().find("\"traceEnabled\":false"), std::string::npos);
}
