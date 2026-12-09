#include <gtest/gtest.h>
#include <profiler/profiler.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace profiler_test_helper {
void cross_tu_work(int iterations);
}

namespace {

void spin_us(int us) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < end) {
        // Busy spin for deterministic microsecond timing
    }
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

const profiler::FlatEntry* find_flat(const std::vector<profiler::FlatEntry>& entries,
                                     const std::string& name) {
    for (const auto& e : entries) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

std::uint64_t sum_self_ns(const std::vector<profiler::NodeSnapshot>& nodes) {
    std::uint64_t sum = 0;
    for (const auto& n : nodes) {
        sum += n.self_ns;
        sum += sum_self_ns(n.children);
    }
    return sum;
}

void leaf_fast() {
    PROFILE_FUNCTION();
    spin_us(150);
}

void leaf_slow() {
    PROFILE_FUNCTION();
    spin_us(500);
}

void parent_workload() {
    PROFILE_FUNCTION();
    spin_us(200);
    leaf_fast();
    leaf_fast();
    {
        PROFILE_SCOPE("custom_inner_block");
        leaf_slow();
    }
}

void shared_helper() {
    PROFILE_FUNCTION();
    spin_us(150);
}

void branch_a() {
    PROFILE_FUNCTION();
    shared_helper();
    shared_helper();
}

void branch_b() {
    PROFILE_FUNCTION();
    shared_helper();
}

void direct_recursive(int depth) {
    PROFILE_FUNCTION();
    spin_us(100);
    if (depth > 0) {
        direct_recursive(depth - 1);
    } else {
        leaf_fast();
    }
}

void mutual_pong(int depth);

void mutual_ping(int depth) {
    PROFILE_FUNCTION();
    spin_us(100);
    if (depth > 0) {
        mutual_pong(depth - 1);
    } else {
        leaf_fast();
    }
}

void mutual_pong(int depth) {
    PROFILE_FUNCTION();
    spin_us(100);
    if (depth > 0) {
        mutual_ping(depth - 1);
    }
}

void throwing_inner() {
    PROFILE_FUNCTION();
    PROFILE_SCOPE("about_to_throw");
    spin_us(100);
    throw std::runtime_error("intentional test exception");
}

class ProfilerTest : public ::testing::Test {
protected:
    void SetUp() override {
        profiler::set_enabled(true);
        profiler::reset();
        PROFILE_THREAD("TestMain");
    }

    void TearDown() override {
        profiler::set_enabled(true);
        profiler::reset();
    }
};

} // namespace

TEST_F(ProfilerTest, CompileTimeFlagsEnabled) {
    EXPECT_TRUE(profiler::is_compile_time_enabled());
    EXPECT_TRUE(profiler::is_trace_compile_time_enabled());
    EXPECT_TRUE(profiler::is_enabled());
}

TEST_F(ProfilerTest, BasicNestedHierarchyAndMetrics) {
    parent_workload();

    const auto snap = profiler::snapshot();
    ASSERT_EQ(snap.threads.size(), 1u);
    EXPECT_EQ(snap.threads[0].thread_name, "TestMain");
    EXPECT_TRUE(snap.threads[0].alive);

    const auto* parent = find_node(snap.merged_roots, "parent_workload");
    ASSERT_NE(parent, nullptr);
    EXPECT_EQ(parent->calls, 1u);
    EXPECT_EQ(parent->recursive_calls, 0u);
    EXPECT_NEAR(parent->percent_of_total, 100.0, 1e-6);
    EXPECT_NEAR(parent->percent_of_parent, 100.0, 1e-6);
    EXPECT_GT(parent->inclusive_ns, 0u);
    EXPECT_GT(parent->self_ns, 0u);
    EXPECT_LT(parent->self_ns, parent->inclusive_ns);
    EXPECT_LE(parent->min_ns, parent->avg_ns());
    EXPECT_LE(parent->avg_ns(), static_cast<double>(parent->max_ns));

    const auto* fast = find_node(parent->children, "leaf_fast");
    ASSERT_NE(fast, nullptr);
    EXPECT_EQ(fast->calls, 2u);
    EXPECT_EQ(fast->inclusive_ns, fast->self_ns);
    EXPECT_LE(fast->min_ns, fast->max_ns);

    const auto* block = find_node(parent->children, "custom_inner_block");
    ASSERT_NE(block, nullptr);
    EXPECT_EQ(block->calls, 1u);

    const auto* slow = find_node(block->children, "leaf_slow");
    ASSERT_NE(slow, nullptr);
    EXPECT_EQ(slow->calls, 1u);
    EXPECT_GT(slow->inclusive_ns, fast->min_ns);

    // Self times across the entire tree must sum exactly to total profiled time
    EXPECT_EQ(sum_self_ns(snap.merged_roots), snap.total_profiled_ns);
}

TEST_F(ProfilerTest, FlatTableAggregatesMultipleCallSites) {
    {
        PROFILE_SCOPE("multi_callsite_root");
        branch_a();
        branch_b();
    }

    const auto snap = profiler::snapshot();
    const auto* root = find_node(snap.merged_roots, "multi_callsite_root");
    ASSERT_NE(root, nullptr);

    const auto* ba = find_node(root->children, "branch_a");
    const auto* bb = find_node(root->children, "branch_b");
    ASSERT_NE(ba, nullptr);
    ASSERT_NE(bb, nullptr);

    const auto* helper_a = find_node(ba->children, "shared_helper");
    const auto* helper_b = find_node(bb->children, "shared_helper");
    ASSERT_NE(helper_a, nullptr);
    ASSERT_NE(helper_b, nullptr);
    EXPECT_EQ(helper_a->calls, 2u);
    EXPECT_EQ(helper_b->calls, 1u);

    const auto* flat_helper = find_flat(snap.flat_entries, "shared_helper");
    ASSERT_NE(flat_helper, nullptr);
    EXPECT_EQ(flat_helper->calls, 3u);
    EXPECT_EQ(flat_helper->inclusive_ns, helper_a->inclusive_ns + helper_b->inclusive_ns);
    EXPECT_EQ(flat_helper->self_ns, helper_a->self_ns + helper_b->self_ns);
    EXPECT_EQ(flat_helper->min_ns, std::min(helper_a->min_ns, helper_b->min_ns));
    EXPECT_EQ(flat_helper->max_ns, std::max(helper_a->max_ns, helper_b->max_ns));
}

TEST_F(ProfilerTest, DirectRecursionNoDoubleCounting) {
    direct_recursive(5); // 6 total calls (depth 5,4,3,2,1,0), 5 recursive calls

    const auto snap = profiler::snapshot();
    const auto* rec = find_node(snap.merged_roots, "direct_recursive");
    ASSERT_NE(rec, nullptr);
    EXPECT_EQ(rec->calls, 6u);
    EXPECT_EQ(rec->recursive_calls, 5u);
    EXPECT_NEAR(rec->percent_of_total, 100.0, 1e-6);
    EXPECT_LE(rec->percent_of_total, 100.0 + 1e-6);
    EXPECT_LE(rec->min_ns, rec->avg_ns());
    EXPECT_LE(rec->avg_ns(), static_cast<double>(rec->max_ns));

    // Must NOT create recursive self-children; leaf_fast should be direct child
    EXPECT_EQ(find_node(rec->children, "direct_recursive"), nullptr);
    const auto* leaf = find_node(rec->children, "leaf_fast");
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->calls, 1u);

    // Exact telescoping self-time conservation
    EXPECT_EQ(sum_self_ns(snap.merged_roots), snap.total_profiled_ns);
    EXPECT_EQ(rec->self_ns + leaf->self_ns, rec->inclusive_ns);

    const std::string text = profiler::report();
    EXPECT_NE(text.find("[rec]"), std::string::npos);
}

TEST_F(ProfilerTest, MutualRecursionNoDoubleCounting) {
    mutual_ping(4); // ping(4)->pong(3)->ping(2)->pong(1)->ping(0)->leaf_fast()

    const auto snap = profiler::snapshot();
    const auto* ping = find_node(snap.merged_roots, "mutual_ping");
    ASSERT_NE(ping, nullptr);
    EXPECT_EQ(ping->calls, 3u);
    EXPECT_EQ(ping->recursive_calls, 2u);
    EXPECT_NEAR(ping->percent_of_total, 100.0, 1e-6);

    const auto* pong = find_node(ping->children, "mutual_pong");
    ASSERT_NE(pong, nullptr);
    EXPECT_EQ(pong->calls, 2u);
    EXPECT_EQ(pong->recursive_calls, 1u);
    EXPECT_LE(pong->percent_of_total, 100.0 + 1e-6);
    EXPECT_LE(pong->percent_of_parent, 100.0 + 1e-6);

    const auto* leaf = find_node(ping->children, "leaf_fast");
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->calls, 1u);

    // Self-time conservation holds even under mutual recursion
    EXPECT_EQ(sum_self_ns(snap.merged_roots), snap.total_profiled_ns);
    EXPECT_EQ(ping->self_ns + pong->self_ns + leaf->self_ns, snap.total_profiled_ns);
}

TEST_F(ProfilerTest, MultithreadedHistorySurvivesWorkerExit) {
    constexpr int kNumWorkers = 6;
    constexpr int kCallsPerWorker = 5;

    std::vector<std::thread> workers;
    workers.reserve(kNumWorkers);
    for (int i = 0; i < kNumWorkers; ++i) {
        workers.emplace_back([i]() {
            PROFILE_THREAD("Worker-" + std::to_string(i));
            PROFILE_SCOPE("worker_root");
            for (int c = 0; c < kCallsPerWorker; ++c) {
                leaf_fast();
            }
        });
    }
    for (auto& t : workers) {
        t.join();
    }

    // All worker threads have exited; global static history must still retain all of them
    const auto snap = profiler::snapshot();
    EXPECT_EQ(snap.threads.size(), static_cast<std::size_t>(kNumWorkers));

    std::uint64_t sum_thread_totals = 0;
    for (const auto& ts : snap.threads) {
        EXPECT_FALSE(ts.alive);
        EXPECT_EQ(ts.thread_name.rfind("Worker-", 0), 0u);
        sum_thread_totals += ts.total_ns;
        EXPECT_EQ(sum_self_ns(ts.roots), ts.total_ns);
    }
    EXPECT_EQ(sum_thread_totals, snap.total_profiled_ns);

    const auto* merged_root = find_node(snap.merged_roots, "worker_root");
    ASSERT_NE(merged_root, nullptr);
    EXPECT_EQ(merged_root->calls, static_cast<std::uint64_t>(kNumWorkers));

    const auto* flat_leaf = find_flat(snap.flat_entries, "leaf_fast");
    ASSERT_NE(flat_leaf, nullptr);
    EXPECT_EQ(flat_leaf->calls, static_cast<std::uint64_t>(kNumWorkers * kCallsPerWorker));
}

TEST_F(ProfilerTest, ConcurrentStressAndLiveSnapshots) {
    std::atomic<bool> stop{false};
    constexpr int kWorkers = 4;

    std::vector<std::thread> workers;
    for (int i = 0; i < kWorkers; ++i) {
        workers.emplace_back([i, &stop]() {
            PROFILE_THREAD("Stress-" + std::to_string(i));
            int iter = 0;
            while (!stop.load(std::memory_order_relaxed) && iter < 400) {
                PROFILE_SCOPE("stress_outer");
                {
                    PROFILE_SCOPE("stress_inner_a");
                    spin_us(10);
                }
                {
                    PROFILE_SCOPE("stress_inner_b");
                    spin_us(10);
                }
                ++iter;
            }
        });
    }

    // Repeatedly take live snapshots and render reports while workers are running
    for (int r = 0; r < 20; ++r) {
        const auto snap = profiler::snapshot();
        (void)snap;
        const std::string rep = profiler::report();
        EXPECT_FALSE(rep.empty());
        std::ostringstream trace_ss;
        EXPECT_TRUE(profiler::export_chrome_trace(trace_ss));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : workers) {
        t.join();
    }

    const auto final_snap = profiler::snapshot();
    EXPECT_GE(final_snap.threads.size(), static_cast<std::size_t>(kWorkers));
    const auto* outer = find_flat(final_snap.flat_entries, "stress_outer");
    ASSERT_NE(outer, nullptr);
    EXPECT_GT(outer->calls, 0u);
    EXPECT_EQ(sum_self_ns(final_snap.merged_roots), final_snap.total_profiled_ns);
}

TEST_F(ProfilerTest, RuntimePauseResumeAndStackIntegrity) {
    {
        PROFILE_SCOPE("before_pause");
        spin_us(100);
    }

    PROFILE_SET_ENABLED(false);
    EXPECT_FALSE(profiler::is_enabled());
    {
        PROFILE_SCOPE("during_pause");
        leaf_fast();
    }
    PROFILE_SET_ENABLED(true);
    EXPECT_TRUE(profiler::is_enabled());

    // Disable mid-scope: outer scope was entered while enabled, inner while disabled
    {
        PROFILE_SCOPE("outer_disables_mid_scope");
        spin_us(100);
        PROFILE_SET_ENABLED(false);
        {
            PROFILE_SCOPE("skipped_child");
            spin_us(100);
        }
        PROFILE_SET_ENABLED(true);
    }

    // Subsequent root scope must still be at root level (stack wasn't corrupted)
    {
        PROFILE_SCOPE("after_resume");
        spin_us(100);
    }

    const auto snap = profiler::snapshot();
    EXPECT_NE(find_node(snap.merged_roots, "before_pause"), nullptr);
    EXPECT_EQ(find_node(snap.merged_roots, "during_pause"), nullptr);
    EXPECT_EQ(find_flat(snap.flat_entries, "leaf_fast"), nullptr);

    const auto* outer = find_node(snap.merged_roots, "outer_disables_mid_scope");
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(find_node(outer->children, "skipped_child"), nullptr);

    EXPECT_NE(find_node(snap.merged_roots, "after_resume"), nullptr);
}

TEST_F(ProfilerTest, ResetBetweenPhasesAndInsideActiveScope) {
    leaf_fast();
    ASSERT_FALSE(profiler::snapshot().flat_entries.empty());

    PROFILE_RESET();
    EXPECT_TRUE(profiler::snapshot().flat_entries.empty());

    // Call reset() while inside an active outer scope
    {
        PROFILE_SCOPE("pre_reset_outer");
        leaf_fast();
        PROFILE_RESET();
        leaf_slow();
        const auto mid_snap = profiler::snapshot();
        EXPECT_EQ(find_flat(mid_snap.flat_entries, "leaf_fast"), nullptr);
        ASSERT_NE(find_flat(mid_snap.flat_entries, "leaf_slow"), nullptr);
        // leaf_slow promoted cleanly because pre_reset_outer started in the previous epoch
        ASSERT_NE(find_node(mid_snap.merged_roots, "leaf_slow"), nullptr);
    }

    // Even after pre_reset_outer exits, its pre-reset duration must NOT appear
    const auto after_snap = profiler::snapshot();
    EXPECT_EQ(find_flat(after_snap.flat_entries, "pre_reset_outer"), nullptr);
    ASSERT_NE(find_flat(after_snap.flat_entries, "leaf_slow"), nullptr);
}

TEST_F(ProfilerTest, ExceptionUnwindingKeepsStackClean) {
    EXPECT_THROW(throwing_inner(), std::runtime_error);

    // Subsequent scope should be recorded as a root sibling, not nested under throwing_inner
    leaf_fast();

    const auto snap = profiler::snapshot();
    const auto* throwing_node = find_node(snap.merged_roots, "throwing_inner");
    ASSERT_NE(throwing_node, nullptr);
    EXPECT_EQ(throwing_node->calls, 1u);
    EXPECT_NE(find_node(throwing_node->children, "about_to_throw"), nullptr);

    const auto* fast_root = find_node(snap.merged_roots, "leaf_fast");
    ASSERT_NE(fast_root, nullptr);
    EXPECT_EQ(fast_root->calls, 1u);
}

TEST_F(ProfilerTest, NullAndDynamicScopeNamesAreSafe) {
    {
        const char* null_name = nullptr;
        PROFILE_SCOPE(null_name);
        spin_us(50);
    }

    {
        std::string dynamic_name = "temporary_dynamic_scope";
        PROFILE_SCOPE(dynamic_name);
        dynamic_name.assign(dynamic_name.size(), 'X'); // Mutate original buffer immediately
        spin_us(50);
    }

    const auto snap = profiler::snapshot();
    EXPECT_NE(find_flat(snap.flat_entries, "<null>"), nullptr);
    EXPECT_NE(find_flat(snap.flat_entries, "temporary_dynamic_scope"), nullptr);
    EXPECT_EQ(find_flat(snap.flat_entries, std::string(23, 'X')), nullptr);
}

TEST_F(ProfilerTest, MultiTranslationUnitSharedGlobalHistory) {
    {
        PROFILE_SCOPE("caller_in_tu1");
        profiler_test_helper::cross_tu_work(3);
    }

    const auto snap = profiler::snapshot();
    const auto* caller = find_node(snap.merged_roots, "caller_in_tu1");
    ASSERT_NE(caller, nullptr);

    const auto* tu2_work = find_node(caller->children, "cross_tu_work");
    ASSERT_NE(tu2_work, nullptr);
    EXPECT_EQ(tu2_work->calls, 1u);

    const auto* tu2_inner = find_node(tu2_work->children, "cross_tu_inner_scope");
    ASSERT_NE(tu2_inner, nullptr);
    EXPECT_EQ(tu2_inner->calls, 3u);

    const auto* tu2_leaf = find_node(tu2_inner->children, "cross_tu_leaf");
    ASSERT_NE(tu2_leaf, nullptr);
    EXPECT_EQ(tu2_leaf->calls, 3u);
}

TEST_F(ProfilerTest, FormattingOptionsAsciiMarkdownCsvAndFilters) {
    parent_workload();

    // Unicode nested tree
    profiler::ReportOptions uni_opts;
    uni_opts.use_unicode = true;
    uni_opts.show_bars = true;
    const std::string uni_report = profiler::report(uni_opts);
    EXPECT_NE(uni_report.find("\xE2\x94\x9C\xE2\x94\x80"), std::string::npos); // ├─
    EXPECT_NE(uni_report.find("\xE2\x96\x88"), std::string::npos);             // █

    // Pure ASCII nested tree + flat report (every single byte < 128)
    profiler::ReportOptions ascii_opts;
    ascii_opts.use_unicode = false;
    ascii_opts.show_bars = true;
    ascii_opts.unit = profiler::TimeUnit::Microseconds;
    const std::string ascii_report = profiler::report(ascii_opts);
    EXPECT_NE(ascii_report.find("|- "), std::string::npos);
    EXPECT_NE(ascii_report.find("us"), std::string::npos);
    for (unsigned char c : ascii_report) {
        EXPECT_LT(c, 128u) << "Non-ASCII byte found in use_unicode=false output";
    }

    // Sorting by Calls puts leaf_fast (2 calls) before parent_workload (1 call)
    const auto snap_by_calls = profiler::snapshot(profiler::SortBy::Calls);
    ASSERT_GE(snap_by_calls.flat_entries.size(), 2u);
    EXPECT_EQ(snap_by_calls.flat_entries[0].name, "leaf_fast");

    // Sorting by Name puts custom_inner_block first alphabetically
    const auto snap_by_name = profiler::snapshot(profiler::SortBy::Name);
    ASSERT_FALSE(snap_by_name.flat_entries.empty());
    EXPECT_EQ(snap_by_name.flat_entries[0].name, "custom_inner_block");

    // min_percent cutoff > 100 filters all entries cleanly
    profiler::ReportOptions filtered_opts;
    filtered_opts.min_percent = 101.0;
    const std::string filtered_report = profiler::report_tree(filtered_opts);
    EXPECT_NE(filtered_report.find("filtered out"), std::string::npos);

    // max_depth = 0 shows root only, not leaf_fast
    profiler::ReportOptions depth_opts;
    depth_opts.max_depth = 0;
    depth_opts.include_flat_table = false;
    const std::string depth_report = profiler::report_tree(depth_opts);
    EXPECT_NE(depth_report.find("parent_workload"), std::string::npos);
    EXPECT_EQ(depth_report.find("leaf_fast"), std::string::npos);

    // Markdown export
    const std::string md = profiler::report_markdown();
    EXPECT_NE(md.find("# Profiler Report"), std::string::npos);
    EXPECT_NE(md.find("| Function |"), std::string::npos);
    EXPECT_NE(md.find("`parent_workload`"), std::string::npos);

    // CSV export (including escaping of commas/quotes)
    {
        PROFILE_SCOPE("scope,with,\"quotes\"");
        spin_us(50);
    }
    const std::string csv = profiler::report_csv();
    EXPECT_NE(csv.find("name,calls,recursive_calls,inclusive_ns"), std::string::npos);
    EXPECT_NE(csv.find("\"scope,with,\"\"quotes\"\"\""), std::string::npos);
}

TEST_F(ProfilerTest, AutoDumpGuardAndFileDump) {
    std::ostringstream oss;
    {
        PROFILE_DUMP_ON_EXIT(oss);
        leaf_fast();
    }
    EXPECT_NE(oss.str().find("PROFILER REPORT"), std::string::npos);
    EXPECT_NE(oss.str().find("leaf_fast"), std::string::npos);

    const std::string tmp_file = "test_profiler_dump_output.txt";
    std::remove(tmp_file.c_str());
    {
        PROFILE_DUMP_ON_EXIT(tmp_file);
        leaf_slow();
    }
    std::ifstream ifs(tmp_file);
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream file_contents;
    file_contents << ifs.rdbuf();
    ifs.close();
    std::remove(tmp_file.c_str());

    EXPECT_NE(file_contents.str().find("leaf_slow"), std::string::npos);
}

TEST_F(ProfilerTest, ChromeTraceJsonExportAndEscaping) {
    {
        PROFILE_SCOPE("pre_reset_event");
        spin_us(50);
    }
    PROFILE_RESET();

    {
        PROFILE_SCOPE("trace_outer \"quoted\" \\path");
        leaf_fast();
    }

    std::ostringstream trace_ss;
    ASSERT_TRUE(profiler::export_chrome_trace(trace_ss));
    const std::string json = trace_ss.str();

    EXPECT_NE(json.find("\"traceEvents\""), std::string::npos);
    EXPECT_NE(json.find("\"ph\":\"M\""), std::string::npos);
    EXPECT_NE(json.find("\"thread_name\""), std::string::npos);
    EXPECT_NE(json.find("\"TestMain\""), std::string::npos);
    EXPECT_NE(json.find("\"ph\":\"X\""), std::string::npos);
    EXPECT_NE(json.find("\"leaf_fast\""), std::string::npos);
    EXPECT_NE(json.find("trace_outer \\\"quoted\\\" \\\\path"), std::string::npos);
    // Pre-reset events must be excluded
    EXPECT_EQ(json.find("pre_reset_event"), std::string::npos);

    // Also verify file export
    const std::string trace_path = "test_profiler_trace_output.json";
    std::remove(trace_path.c_str());
    ASSERT_TRUE(profiler::export_chrome_trace(trace_path));
    std::ifstream ifs(trace_path);
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream fcontent;
    fcontent << ifs.rdbuf();
    ifs.close();
    std::remove(trace_path.c_str());
    EXPECT_NE(fcontent.str().find("\"leaf_fast\""), std::string::npos);
}

TEST_F(ProfilerTest, OverheadCalibrationDoesNotPolluteHistory) {
    leaf_fast();
    const auto before = profiler::snapshot();
    ASSERT_EQ(before.flat_entries.size(), 1u);

    const auto cal = profiler::measure_overhead(5000);
    EXPECT_EQ(cal.iterations, 5000u);
    EXPECT_GT(cal.ns_per_scope, 0.0);
    EXPECT_GE(cal.ns_per_clock_read, 0.0);

    const auto after = profiler::snapshot();
    EXPECT_EQ(after.flat_entries.size(), 1u);
    EXPECT_EQ(find_flat(after.flat_entries, "calibration_scope"), nullptr);
}
