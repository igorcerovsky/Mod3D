#include <gtest/gtest.h>
#include <profiler/profiler.hpp>

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <thread>
#include <vector>

namespace {

struct alignas(64) OverAlignedBlock {
    double values[16];
};

std::atomic<int> g_new_handler_calls{0};

void test_new_handler() {
    g_new_handler_calls.fetch_add(1, std::memory_order_relaxed);
    std::set_new_handler(nullptr);
}

const profiler::NodeSnapshot* find_node(const std::vector<profiler::NodeSnapshot>& nodes,
                                        const std::string& name) {
    for (const auto& n : nodes) {
        if (n.name == name) {
            return &n;
        }
    }
    return nullptr;
}

} // namespace

TEST(ProfilerMemoryHookTest, AutomaticGlobalNewDeleteTracking) {
    EXPECT_TRUE(profiler::is_compile_time_enabled());
    EXPECT_TRUE(profiler::is_memory_compile_time_enabled());

    profiler::reset();
    PROFILE_THREAD("MemHookMain");

    // 1. Balanced vector allocation & deallocation inside a scope
    {
        PROFILE_SCOPE("balanced_vector");
        std::vector<double> buf(4096, 3.14);
        volatile double sink = buf[1024];
        (void)sink;
    }

    // 2. Non-bucket-aligned unsized new[] / delete[] (must keep net_bytes == 0)
    {
        PROFILE_SCOPE("unsized_small_array");
        char* volatile arr = new char[10];
        arr[0] = 7;
        delete[] arr;
    }

    // 3. nothrow operator new / delete (must keep net_bytes == 0)
    {
        PROFILE_SCOPE("nothrow_small_alloc");
        void* volatile p = ::operator new(10, std::nothrow);
        ASSERT_NE(p, nullptr);
        ::operator delete(p, std::nothrow);
    }

    // 4. Retained allocation that outlives the profiled scope
    std::unique_ptr<char[]> retained;
    {
        PROFILE_SCOPE("retained_buffer");
        retained = std::make_unique<char[]>(8192);
        retained[0] = 42;
    }

    // 5. C++17 over-aligned allocation (std::align_val_t overloads)
    // Escape pointer via volatile to prevent C++17 heap-allocation elision in -O3
    {
        PROFILE_SCOPE("over_aligned_alloc");
        OverAlignedBlock* volatile vp = new OverAlignedBlock();
        vp->values[0] = 1.0;
        delete vp;
    }

    // 6. Multithreaded allocation tracking
    std::thread worker([]() {
        PROFILE_THREAD("MemHookWorker");
        PROFILE_SCOPE("worker_allocs");
        std::vector<int> v(1024, 1);
        volatile int s = v[0];
        (void)s;
    });
    worker.join();

    const auto snap = profiler::snapshot();

    const auto* bal = find_node(snap.merged_roots, "balanced_vector");
    ASSERT_NE(bal, nullptr);
    EXPECT_GE(bal->allocs, 1u);
    EXPECT_GE(bal->frees, 1u);
    EXPECT_GE(bal->alloc_bytes, 4096u * sizeof(double));
    EXPECT_EQ(bal->net_bytes(), 0);

    const auto* small_arr = find_node(snap.merged_roots, "unsized_small_array");
    ASSERT_NE(small_arr, nullptr);
    EXPECT_EQ(small_arr->allocs, 1u);
    EXPECT_EQ(small_arr->frees, 1u);
    EXPECT_GE(small_arr->alloc_bytes, 10u);
    EXPECT_EQ(small_arr->net_bytes(), 0);

    const auto* nt_alloc = find_node(snap.merged_roots, "nothrow_small_alloc");
    ASSERT_NE(nt_alloc, nullptr);
    EXPECT_EQ(nt_alloc->allocs, 1u);
    EXPECT_EQ(nt_alloc->frees, 1u);
    EXPECT_EQ(nt_alloc->net_bytes(), 0);

    const auto* ret = find_node(snap.merged_roots, "retained_buffer");
    ASSERT_NE(ret, nullptr);
    EXPECT_GE(ret->allocs, 1u);
    EXPECT_GE(ret->alloc_bytes, 8192u);
    EXPECT_GE(ret->net_bytes(), 8192);

    const auto* aligned = find_node(snap.merged_roots, "over_aligned_alloc");
    ASSERT_NE(aligned, nullptr);
    EXPECT_GE(aligned->allocs, 1u);
    EXPECT_GE(aligned->frees, 1u);
    EXPECT_GE(aligned->alloc_bytes, sizeof(OverAlignedBlock));
    EXPECT_EQ(aligned->net_bytes(), 0);

    const auto* wnode = find_node(snap.merged_roots, "worker_allocs");
    ASSERT_NE(wnode, nullptr);
    EXPECT_GE(wnode->allocs, 1u);
    EXPECT_EQ(wnode->net_bytes(), 0);

    // 7. Profiler's own internal calls must not pollute allocs OR frees inside a scope
    std::ostringstream dump_out;
    std::ostringstream trace_out;
    {
        PROFILE_SCOPE("profiler_self_calls_excluded");
        profiler::dump(dump_out);
        profiler::export_chrome_trace(trace_out);
        const auto cal = profiler::measure_overhead(500);
        EXPECT_GT(cal.ns_per_scope, 0.0);
        const auto bw = profiler::measure_memory_bandwidth(1U * 1024U * 1024U, 1);
        EXPECT_GT(bw.peak_gb_s, 0.0);
    }
    EXPECT_NE(dump_out.str().find("balanced_vector"), std::string::npos);

    const auto after_snap = profiler::snapshot();
    const auto* self_calls = find_node(after_snap.merged_roots, "profiler_self_calls_excluded");
    ASSERT_NE(self_calls, nullptr);
    EXPECT_EQ(self_calls->allocs, 0u);
    EXPECT_EQ(self_calls->frees, 0u);
    EXPECT_EQ(self_calls->alloc_bytes, 0u);
    EXPECT_EQ(self_calls->free_bytes, 0u);
    EXPECT_EQ(self_calls->net_bytes(), 0);

    retained.reset();
}

TEST(ProfilerMemoryHookTest, HonorsStdNewHandlerOnAllocationFailure) {
    g_new_handler_calls.store(0, std::memory_order_relaxed);
    std::new_handler prev = std::set_new_handler(&test_new_handler);

    // Impossible allocation size triggers std::get_new_handler() before returning nullptr
    void* p = ::operator new(std::numeric_limits<std::size_t>::max() / 2U, std::nothrow);
    std::set_new_handler(prev);

    EXPECT_EQ(p, nullptr);
    EXPECT_EQ(g_new_handler_calls.load(std::memory_order_relaxed), 1);
}
