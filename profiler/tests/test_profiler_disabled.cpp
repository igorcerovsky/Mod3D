#include <gtest/gtest.h>
#include <profiler/profiler.hpp>

#include <sstream>
#include <thread>

namespace {

int instrumented_work(int x) {
    PROFILE_FUNCTION();
    {
        PROFILE_SCOPE("inner_disabled_scope");
        PROFILE_BYTES(4096);
        PROFILE_ALLOC(1024);
        PROFILE_FREE(1024);
        {
            PROFILE_SCOPE_BYTES("disabled_bw_scope", 8192);
            return x * 2 + 1;
        }
    }
}

} // namespace

TEST(ProfilerDisabledTest, MacrosCompileOutWithZeroRecording) {
    EXPECT_FALSE(profiler::is_compile_time_enabled());
    EXPECT_FALSE(profiler::is_trace_compile_time_enabled());
    EXPECT_FALSE(profiler::is_memory_compile_time_enabled());
    EXPECT_FALSE(profiler::is_hw_counters_compile_time_enabled());

    std::ostringstream dump_stream;
    {
        PROFILE_DUMP_ON_EXIT(dump_stream);
        PROFILE_THREAD("IgnoredThread");
        PROFILE_RESET();
        PROFILE_SET_ENABLED(true);

        EXPECT_EQ(instrumented_work(20), 41);

        std::thread worker([]() {
            PROFILE_THREAD("IgnoredWorker");
            PROFILE_SCOPE("ignored_worker_scope");
            EXPECT_EQ(instrumented_work(5), 11);
        });
        worker.join();
    }

    // PROFILE_DUMP_ON_EXIT expanded to ((void)0) so nothing was written
    EXPECT_TRUE(dump_stream.str().empty());

    // Global history remains completely empty
    const auto snap = profiler::snapshot();
    EXPECT_TRUE(snap.threads.empty());
    EXPECT_TRUE(snap.merged_roots.empty());
    EXPECT_TRUE(snap.flat_entries.empty());
    EXPECT_EQ(snap.total_profiled_ns, 0u);
}
