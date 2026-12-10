# Lightweight C++17 Header-Only Profiler

A standalone, single-header, multithread-friendly C++17 profiler designed for low-overhead instrumentation in Release builds on target devices.

## Features

- **Header-only & C++17**: Drop [profiler.hpp](include/profiler/profiler.hpp) into any C++17 (or newer) project with zero external dependencies beyond the C++ standard library (`Threads`).
- **Zero-overhead compile-time toggle**: Macros expand to `((void)0)` unless `PROFILING_ENABLED` is defined.
- **Lock-free, allocation-free hot path**: Each thread records into a `thread_local` call tree backed by a chunked node pool and string arena — no mutexes or heap churn on hot paths.
- **Global static history**: Process-wide singleton registry preserves profiling data across translation units and after worker threads exit.
- **Recursion-safe accounting**: Direct (`A -> A`) and indirect (`A -> B -> A`) recursion are collapsed onto active stack ancestors so inclusive time never double-counts (>100%) and self time sums to 100%.
- **Rich metrics**: Call count, inclusive time, exclusive/self time, `% of total`, `% of parent`, `avg / min / max`.
- **Nested graph + flat text reports**: Unicode or pure-ASCII call-tree graphs with inline usage bars, per-thread and merged views, sortable flat summary tables, Markdown, and CSV export.
- **Runtime control & auto-dump**: `PROFILE_SET_ENABLED(bool)`, `PROFILE_RESET()`, `PROFILE_THREAD(name)`, `PROFILE_DUMP_ON_EXIT(...)`, `profiler::dump_to_file(...)`, and `profiler::enable_atexit_dump(...)`.
- **Opt-in Perfetto / Chrome Trace JSON export**: Define `PROFILING_TRACE_ENABLED` to record into a fixed-size per-thread ring buffer and call `profiler::export_chrome_trace("trace.json")` (open in [ui.perfetto.dev](https://ui.perfetto.dev) or `chrome://tracing`).
- **Device overhead self-calibration**: `profiler::measure_overhead()` benchmarks scope overhead on the target device without polluting global profiling history.

## Quick Start

```cpp
#define PROFILING_ENABLED
#include <profiler/profiler.hpp>

void compute() {
    PROFILE_FUNCTION();
    {
        PROFILE_SCOPE("inner_loop");
        // ...
    }
}

int main() {
    PROFILE_DUMP_ON_EXIT(std::cout); // Prints nested call graph + flat summary on exit
    PROFILE_THREAD("Main");
    compute();
    return 0;
}
```

## Compile-Time Macros

| Macro | Default | Description |
|---|---|---|
| `PROFILING_ENABLED` | *undefined* | Enables `PROFILE_*` macros. When undefined, all macros compile out to `((void)0)`. |
| `PROFILING_TRACE_ENABLED` | *undefined* | Opt-in fixed-size per-thread ring buffer for Chrome/Perfetto JSON trace export. |
| `PROFILING_TRACE_BUFFER_SIZE` | `16384` | Events per thread in the trace ring buffer. |
| `PROFILING_NODE_POOL_BLOCK_SIZE` | `256` | Nodes per chunk in each thread's node pool. |
| `PROFILING_USE_PRETTY_FUNCTION` | *undefined* | Uses `__PRETTY_FUNCTION__` / `__FUNCSIG__` instead of `__func__` in `PROFILE_FUNCTION()`. |

## Profiling Loops & Branches

`PROFILE_SCOPE("name")` is RAII-scoped to its enclosing `{ ... }` block (and closes cleanly on `break`, `continue`, `return`, or exceptions):

```cpp
// While loop: measures iteration count (Calls) and per-iteration Avg/Min/Max
while (condition()) {
    PROFILE_SCOPE("loop_iteration");
    {
        PROFILE_SCOPE("step_a");
        do_step_a();
    }
    {
        PROFILE_SCOPE("step_b");
        do_step_b();
    }
}

// Branches: always use braces { ... } around PROFILE_SCOPE
if (use_fast_path) {
    PROFILE_SCOPE("fast_path");
    run_fast();
} else {
    PROFILE_SCOPE("fallback_path");
    run_fallback();
}
```

## Saving Output to a File

```cpp
// 1. Explicit dump at any point (optional pure-ASCII mode for log files)
profiler::ReportOptions opts;
opts.use_unicode = false;
profiler::dump_to_file("profile_report.txt", opts);

// 2. Automatic RAII dump on exit (place first in main(); compiles out when disabled)
PROFILE_DUMP_ON_EXIT("profile_report.txt");
// or with options: PROFILE_DUMP_ON_EXIT("profile_report.txt", opts);

// 3. Automatic process-exit dump via std::atexit
profiler::enable_atexit_dump("profile_report.txt");

// 4. Markdown or CSV export
std::ofstream("profile.md")  << profiler::report_markdown();
std::ofstream("profile.csv") << profiler::report_csv();
```

## Perfetto / Chrome Trace JSON Export

Define `PROFILING_ENABLED` and `PROFILING_TRACE_ENABLED` consistently across all translation units in your target (e.g., via CMake):

```cmake
target_link_libraries(my_app PRIVATE profiler::profiler)
target_compile_definitions(my_app PRIVATE
    PROFILING_ENABLED
    PROFILING_TRACE_ENABLED
    PROFILING_TRACE_BUFFER_SIZE=65536 # optional (default: 16384 events/thread)
)
```

Export after the profiled work (and worker threads) finish:

```cpp
if (profiler::is_trace_compile_time_enabled()) {
    profiler::export_chrome_trace("trace.json");
}
```

Open the generated `.json` file at [https://ui.perfetto.dev](https://ui.perfetto.dev) (drag & drop or **Open trace file**) or `chrome://tracing` (**Load**).

## Building Standalone (Example & Tests)

```bash
cmake -S profiler -B profiler/build -DCMAKE_BUILD_TYPE=Release
cmake --build profiler/build
ctest --test-dir profiler/build --output-on-failure
./profiler/build/profiler_example
```
