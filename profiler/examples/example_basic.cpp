#include <profiler/profiler.hpp>

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

// Deterministic CPU work helper so timings are realistic and repeatable
double busy_work(int iterations) {
    double acc = 0.0;
    for (int i = 1; i <= iterations; ++i) {
        acc += std::sin(static_cast<double>(i) * 0.001) * std::cos(static_cast<double>(i) * 0.002);
    }
    return acc;
}

double leaf_kernel(int n) {
    PROFILE_FUNCTION();
    return busy_work(n);
}

double recursive_divide_and_conquer(int depth) {
    PROFILE_FUNCTION();
    double v = busy_work(1500);
    if (depth <= 0) {
        return v + leaf_kernel(2000);
    }
    return v + recursive_divide_and_conquer(depth - 1);
}

// Memory-bound streaming kernel demonstrating PROFILE_BYTES + heap allocation tracking
double stream_transform(std::size_t elem_count) {
    PROFILE_FUNCTION();
    std::vector<double> src(elem_count, 1.25);
    std::vector<double> dst(elem_count, 0.0);

    {
        // Annotate total bytes moved: read src + write dst = 2 * elem_count * sizeof(double)
        PROFILE_SCOPE_BYTES("vector_saxpy_pass", 2U * elem_count * sizeof(double));
        for (std::size_t i = 0; i < elem_count; ++i) {
            dst[i] = 2.5 * src[i] + 1.0;
        }
    }

    return dst[elem_count / 2];
}

double process_batch(int batch_id) {
    PROFILE_FUNCTION();
    double total = 0.0;

    {
        PROFILE_SCOPE("prepare_inputs");
        total += busy_work(4000 + batch_id * 200);
    }

    {
        PROFILE_SCOPE("compute_kernels");
        for (int i = 0; i < 4; ++i) {
            total += leaf_kernel(5000);
        }
        total += recursive_divide_and_conquer(3);
    }

    total += stream_transform(128U * 1024U); // 1 MB per vector

    {
        PROFILE_SCOPE("post_process");
        total += busy_work(2500);
    }

    return total;
}

void run_pipeline() {
    PROFILE_FUNCTION();
    PROFILE_THREAD("MainThread");

    // Simulate a warmup phase we intentionally exclude using runtime toggle
    PROFILE_SET_ENABLED(false);
    volatile double warmup = busy_work(2000);
    (void)warmup;
    PROFILE_SET_ENABLED(true);

    // Spawn worker threads that exit BEFORE the final report is printed
    // (demonstrating that global static history preserves completed threads)
    constexpr int kWorkers = 3;
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    std::vector<double> results(kWorkers, 0.0);

    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([w, &results]() {
            PROFILE_THREAD("Worker-" + std::to_string(w + 1));
            PROFILE_SCOPE("worker_loop");
            double sum = 0.0;
            for (int b = 0; b < 3; ++b) {
                sum += process_batch(w * 10 + b);
            }
            results[static_cast<std::size_t>(w)] = sum;
        });
    }

    // Main thread also performs work concurrently
    volatile double main_sum = process_batch(99);
    (void)main_sum;

    for (auto& t : workers) {
        t.join();
    }
}

} // namespace

int main() {
    std::cout << "Compile-time profiling enabled:   "
              << (profiler::is_compile_time_enabled() ? "YES" : "NO (zero-overhead mode)") << "\n"
              << "Memory allocation tracking:       "
              << (profiler::is_memory_compile_time_enabled() ? "YES" : "NO") << "\n"
              << "Hardware PMU counters (Linux):    "
              << (profiler::is_hw_counters_available() ? "ACTIVE" : "unavailable/disabled")
              << "\n";

    // Measure profiler overhead & device peak memory bandwidth without polluting global history
    if (profiler::is_compile_time_enabled()) {
        const auto cal = profiler::measure_overhead(20000);
        std::cout << "Self-calibration (" << cal.iterations << " iterations): "
                  << cal.ns_per_scope << " ns/scope (steady_clock read: "
                  << cal.ns_per_clock_read << " ns)\n";

        const auto bw = profiler::calibrate_bandwidth(16U * 1024U * 1024U, 3);
        std::cout << "Memory bandwidth calibration:     "
                  << "Copy " << bw.copy_gb_s << " GB/s | Triad " << bw.triad_gb_s
                  << " GB/s | Peak " << bw.peak_gb_s << " GB/s\n\n";
    }

    // Optional RAII auto-dump guard: constructed first so it prints AFTER run_pipeline() ends
    profiler::ReportOptions opts;
    opts.sort_by = profiler::SortBy::InclusiveTime;
    opts.show_bars = true;
    opts.use_unicode = true;
    PROFILE_DUMP_ON_EXIT(std::cout, opts);

    run_pipeline();

    if (profiler::is_trace_compile_time_enabled()) {
        const std::string trace_file = "profiler_example_trace.json";
        if (profiler::export_chrome_trace(trace_file)) {
            std::cout << "Exported Perfetto / Chrome trace to: " << trace_file << "\n\n";
        }
    }

    return 0;
}
