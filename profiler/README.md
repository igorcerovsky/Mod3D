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

## Building Standalone (Example & Tests)

```bash
cmake -S profiler -B profiler/build -DCMAKE_BUILD_TYPE=Release
cmake --build profiler/build
ctest --test-dir profiler/build --output-on-failure
./profiler/build/profiler_example
```
