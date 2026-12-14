#pragma once

// =============================================================================
// Lightweight Header-Only C++17 Profiler Library
// =============================================================================
//
// Features:
//   - Zero-overhead compile-time toggle via PROFILING_ENABLED
//   - Lock-free, allocation-free hot path using thread-local call trees
//   - Global static history surviving worker thread exit
//   - Direct & indirect recursion-safe inclusive/self time accounting
//   - Thread naming, per-thread & merged nested call-tree graphs, flat table
//   - Runtime pause/resume, epoch-based reset(), auto-dump on exit
//   - Formatting options: auto-scaled units, sorting, cutoff filter,
//     Unicode/ASCII graphs with inline bars, Markdown, CSV
//   - Opt-in Perfetto / Chrome Trace JSON export (PROFILING_TRACE_ENABLED)
//   - Opt-in per-scope heap allocation tracking (PROFILING_MEMORY_ENABLED +
//     optional PROFILING_DEFINE_GLOBAL_NEW_DELETE) & process RSS reporting
//   - Effective memory bandwidth (GB/s) via PROFILE_BYTES / PROFILE_SCOPE_BYTES
//     + STREAM-like peak device bandwidth calibration
//   - Opt-in Linux hardware PMU counters (PROFILING_HW_COUNTERS_ENABLED) for
//     cycles, instructions (IPC), cache references/misses, and branch misses
//   - Built-in overhead self-calibration helper
//
// Compile-time configuration macros:
//   PROFILING_ENABLED                  Enable PROFILE_* instrumentation macros
//   PROFILING_TRACE_ENABLED            Enable fixed-size ring buffer for Chrome/Perfetto JSON trace
//   PROFILING_TRACE_BUFFER_SIZE        Per-thread trace ring buffer capacity (default: 16384)
//   PROFILING_MEMORY_ENABLED           Enable per-scope heap allocation counters
//   PROFILING_DEFINE_GLOBAL_NEW_DELETE Define global operator new/delete hooks (in ONE .cpp file)
//   PROFILING_HW_COUNTERS_ENABLED      Enable Linux perf_event_open PMU counters (no-op on other OS)
//   PROFILING_NODE_POOL_BLOCK_SIZE     Nodes allocated per pool chunk (default: 256)
//   PROFILING_USE_PRETTY_FUNCTION      Use full function signature in PROFILE_FUNCTION()
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
    #include <mach/mach.h>
    #include <malloc/malloc.h>
    #include <sys/resource.h>
#elif defined(__linux__)
    #include <malloc.h>
    #include <sys/resource.h>
    #include <unistd.h>
    #ifdef PROFILING_HW_COUNTERS_ENABLED
        #include <linux/perf_event.h>
        #include <sys/ioctl.h>
        #include <sys/syscall.h>
    #endif
#elif defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <malloc.h>
    #include <windows.h>
    #include <psapi.h>
#endif

#ifndef PROFILING_NODE_POOL_BLOCK_SIZE
#define PROFILING_NODE_POOL_BLOCK_SIZE 256
#endif

#ifndef PROFILING_TRACE_BUFFER_SIZE
#define PROFILING_TRACE_BUFFER_SIZE 16384
#endif

static_assert(PROFILING_NODE_POOL_BLOCK_SIZE > 0,
              "PROFILING_NODE_POOL_BLOCK_SIZE must be greater than 0");
static_assert(PROFILING_TRACE_BUFFER_SIZE > 0,
              "PROFILING_TRACE_BUFFER_SIZE must be greater than 0");

namespace profiler {

// =============================================================================
// Compile-time capability queries
// =============================================================================

constexpr bool is_compile_time_enabled() noexcept {
#ifdef PROFILING_ENABLED
    return true;
#else
    return false;
#endif
}

constexpr bool is_trace_compile_time_enabled() noexcept {
#ifdef PROFILING_TRACE_ENABLED
    return true;
#else
    return false;
#endif
}

constexpr bool is_memory_compile_time_enabled() noexcept {
#ifdef PROFILING_MEMORY_ENABLED
    return true;
#else
    return false;
#endif
}

constexpr bool is_hw_counters_compile_time_enabled() noexcept {
#ifdef PROFILING_HW_COUNTERS_ENABLED
    return true;
#else
    return false;
#endif
}

// =============================================================================
// Report configuration & snapshot data types
// =============================================================================

enum class SortBy {
    InclusiveTime,
    SelfTime,
    Calls,
    AvgTime,
    MaxTime,
    Name,
    AllocBytes,
    Bandwidth,
    CacheMisses
};

enum class TimeUnit {
    Auto,
    Nanoseconds,
    Microseconds,
    Milliseconds,
    Seconds
};

struct ReportOptions {
    SortBy sort_by = SortBy::InclusiveTime;
    TimeUnit unit = TimeUnit::Auto;
    double min_percent = 0.0;        // Filter out nodes below this % of total profiled time
    bool include_per_thread = true;  // Include per-thread nested graphs
    bool include_merged_tree = true; // Include merged nested graph across all threads
    bool include_flat_table = true;  // Include flat summary table
    bool show_bars = true;           // Inline bar visualization in nested graphs
    bool use_unicode = true;         // Unicode box/bar characters (false = pure ASCII)
    int bar_width = 16;              // Character width of inline bar
    int max_depth = -1;              // Max tree depth to print (-1 = unlimited)
};

struct ProcessMemoryInfo {
    std::uint64_t rss_bytes = 0;      // Current Resident Set Size
    std::uint64_t peak_rss_bytes = 0; // Peak Resident Set Size
};

struct NodeSnapshot {
    std::string name;
    std::uint64_t calls = 0;
    std::uint64_t recursive_calls = 0;
    std::uint64_t inclusive_ns = 0;
    std::uint64_t self_ns = 0;
    std::uint64_t total_call_ns = 0; // Sum of every invocation's duration (for avg)
    std::uint64_t min_ns = 0;
    std::uint64_t max_ns = 0;
    double percent_of_total = 0.0;
    double percent_of_parent = 0.0;

    // Heap allocation metrics (populated when PROFILING_MEMORY_ENABLED)
    std::uint64_t allocs = 0;
    std::uint64_t frees = 0;
    std::uint64_t alloc_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::uint64_t self_allocs = 0;
    std::uint64_t self_alloc_bytes = 0;

    // Bandwidth / throughput annotation (via PROFILE_BYTES / PROFILE_SCOPE_BYTES)
    std::uint64_t bytes_processed = 0;

    // Hardware PMU counters (Linux perf_event_open when PROFILING_HW_COUNTERS_ENABLED)
    std::uint64_t hw_cycles = 0;
    std::uint64_t hw_instructions = 0;
    std::uint64_t hw_cache_refs = 0;
    std::uint64_t hw_cache_misses = 0;
    std::uint64_t hw_branch_misses = 0;

    std::vector<NodeSnapshot> children;

    double avg_ns() const noexcept {
        return calls > 0 ? static_cast<double>(total_call_ns) / static_cast<double>(calls) : 0.0;
    }

    std::int64_t net_bytes() const noexcept {
        return static_cast<std::int64_t>(alloc_bytes) - static_cast<std::int64_t>(free_bytes);
    }

    // Effective memory bandwidth in decimal GB/s (1 byte / 1 ns = 1 GB/s)
    double bandwidth_gb_s() const noexcept {
        return (inclusive_ns > 0 && bytes_processed > 0)
                   ? static_cast<double>(bytes_processed) / static_cast<double>(inclusive_ns)
                   : 0.0;
    }

    double ipc() const noexcept {
        return hw_cycles > 0
                   ? static_cast<double>(hw_instructions) / static_cast<double>(hw_cycles)
                   : 0.0;
    }

    double cache_miss_rate_percent() const noexcept {
        return hw_cache_refs > 0
                   ? 100.0 * static_cast<double>(hw_cache_misses) /
                         static_cast<double>(hw_cache_refs)
                   : 0.0;
    }
};

struct FlatEntry {
    std::string name;
    std::uint64_t calls = 0;
    std::uint64_t recursive_calls = 0;
    std::uint64_t inclusive_ns = 0;
    std::uint64_t self_ns = 0;
    std::uint64_t total_call_ns = 0;
    std::uint64_t min_ns = 0;
    std::uint64_t max_ns = 0;
    double percent_of_total = 0.0;
    double percent_self = 0.0;

    std::uint64_t allocs = 0;
    std::uint64_t frees = 0;
    std::uint64_t alloc_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::uint64_t self_allocs = 0;
    std::uint64_t self_alloc_bytes = 0;

    std::uint64_t bytes_processed = 0;

    std::uint64_t hw_cycles = 0;
    std::uint64_t hw_instructions = 0;
    std::uint64_t hw_cache_refs = 0;
    std::uint64_t hw_cache_misses = 0;
    std::uint64_t hw_branch_misses = 0;

    double avg_ns() const noexcept {
        return calls > 0 ? static_cast<double>(total_call_ns) / static_cast<double>(calls) : 0.0;
    }

    std::int64_t net_bytes() const noexcept {
        return static_cast<std::int64_t>(alloc_bytes) - static_cast<std::int64_t>(free_bytes);
    }

    double bandwidth_gb_s() const noexcept {
        return (inclusive_ns > 0 && bytes_processed > 0)
                   ? static_cast<double>(bytes_processed) / static_cast<double>(inclusive_ns)
                   : 0.0;
    }

    double ipc() const noexcept {
        return hw_cycles > 0
                   ? static_cast<double>(hw_instructions) / static_cast<double>(hw_cycles)
                   : 0.0;
    }

    double cache_miss_rate_percent() const noexcept {
        return hw_cache_refs > 0
                   ? 100.0 * static_cast<double>(hw_cache_misses) /
                         static_cast<double>(hw_cache_refs)
                   : 0.0;
    }
};

struct ThreadSnapshot {
    std::uint32_t thread_index = 0;
    std::uint64_t os_thread_id = 0;
    std::string thread_name;
    bool alive = false;
    std::uint64_t total_ns = 0;
    std::vector<NodeSnapshot> roots;
};

struct Snapshot {
    std::uint64_t wall_time_ns = 0;
    std::uint64_t total_profiled_ns = 0;
    double peak_bandwidth_gb_s = 0.0; // Optional reference from calibrate_bandwidth()
    ProcessMemoryInfo process_memory;
    std::vector<ThreadSnapshot> threads;
    std::vector<NodeSnapshot> merged_roots;
    std::vector<FlatEntry> flat_entries;
};

struct CalibrationResult {
    double ns_per_scope = 0.0;
    double ns_per_clock_read = 0.0;
    std::size_t iterations = 0;
};

struct BandwidthCalibration {
    double copy_gb_s = 0.0;
    double triad_gb_s = 0.0;
    double peak_gb_s = 0.0;
    std::size_t buffer_bytes = 0;
    int iterations = 0;
};

// =============================================================================
// Internal implementation details
// =============================================================================

namespace detail {

using Clock = std::chrono::steady_clock;

inline std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch())
            .count());
}

inline std::uint64_t current_os_thread_id() noexcept {
    return static_cast<std::uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

// Trivially-destructible flag set when Profiler::instance() begins teardown,
// preventing use-after-free if static or thread_local destructors call PROFILE_*.
inline std::atomic<bool> g_profiler_destroyed{false};

inline std::uint64_t fnv1a_64(std::string_view sv) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (char ch : sv) {
        h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
        h *= 1099511628211ULL;
    }
    return h;
}

// =============================================================================
// Process RSS / Peak RSS helper (cold-path, called once per snapshot)
// =============================================================================

inline ProcessMemoryInfo query_process_memory() noexcept {
    ProcessMemoryInfo info;
#if defined(__APPLE__)
    mach_task_basic_info_data_t task_info_data{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&task_info_data), &count) == KERN_SUCCESS) {
        info.rss_bytes = static_cast<std::uint64_t>(task_info_data.resident_size);
        info.peak_rss_bytes = static_cast<std::uint64_t>(task_info_data.resident_size_max);
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        const std::uint64_t ru_peak = static_cast<std::uint64_t>(ru.ru_maxrss);
        if (ru_peak > info.peak_rss_bytes) {
            info.peak_rss_bytes = ru_peak; // macOS reports ru_maxrss in bytes
        }
    }
#elif defined(__linux__)
    {
        std::FILE* f = std::fopen("/proc/self/statm", "r");
        if (f != nullptr) {
            unsigned long long size_pages = 0;
            unsigned long long resident_pages = 0;
            if (std::fscanf(f, "%llu %llu", &size_pages, &resident_pages) == 2) {
                const long page_size = sysconf(_SC_PAGESIZE);
                if (page_size > 0) {
                    info.rss_bytes =
                        static_cast<std::uint64_t>(resident_pages) *
                        static_cast<std::uint64_t>(page_size);
                }
            }
            std::fclose(f);
        }
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        info.peak_rss_bytes = static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ULL; // Linux: KB
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        info.rss_bytes = static_cast<std::uint64_t>(pmc.WorkingSetSize);
        info.peak_rss_bytes = static_cast<std::uint64_t>(pmc.PeakWorkingSetSize);
    }
#endif
    if (info.peak_rss_bytes < info.rss_bytes) {
        info.peak_rss_bytes = info.rss_bytes;
    }
    return info;
}

// =============================================================================
// Lock-free thread-local memory counters & re-entrancy guard
// =============================================================================

struct ThreadMemoryCounters {
    std::uint64_t allocs;
    std::uint64_t frees;
    std::uint64_t alloc_bytes;
    std::uint64_t free_bytes;
};

// Pure POD zero-initialized thread_local — safe inside global operator new/delete!
inline ThreadMemoryCounters& thread_memory_counters() noexcept {
    thread_local ThreadMemoryCounters counters = {0, 0, 0, 0};
    return counters;
}

inline int& internal_alloc_depth() noexcept {
    thread_local int depth = 0;
    return depth;
}

struct InternalAllocGuard {
    InternalAllocGuard() noexcept { ++internal_alloc_depth(); }
    ~InternalAllocGuard() noexcept { --internal_alloc_depth(); }
    InternalAllocGuard(const InternalAllocGuard&) = delete;
    InternalAllocGuard& operator=(const InternalAllocGuard&) = delete;
};

inline void record_alloc(std::size_t bytes) noexcept {
    if (internal_alloc_depth() > 0) {
        return;
    }
    ThreadMemoryCounters& c = thread_memory_counters();
    ++c.allocs;
    c.alloc_bytes += static_cast<std::uint64_t>(bytes);
}

inline void record_free(std::size_t bytes) noexcept {
    if (internal_alloc_depth() > 0) {
        return;
    }
    ThreadMemoryCounters& c = thread_memory_counters();
    ++c.frees;
    c.free_bytes += static_cast<std::uint64_t>(bytes);
}

inline std::size_t usable_alloc_size(void* ptr) noexcept {
    if (ptr == nullptr) {
        return 0;
    }
#if defined(__APPLE__)
    return malloc_size(ptr);
#elif defined(__linux__)
    return malloc_usable_size(ptr);
#elif defined(_WIN32)
    return _msize(ptr);
#else
    return 0;
#endif
}

inline std::size_t usable_alloc_size_or(void* ptr, std::size_t fallback) noexcept {
    const std::size_t sz = usable_alloc_size(ptr);
    return sz > 0 ? sz : fallback;
}

inline std::size_t usable_aligned_alloc_size_or(void* ptr, std::size_t align,
                                                std::size_t fallback) noexcept {
    if (ptr == nullptr) {
        return 0;
    }
#if defined(_WIN32)
    const std::size_t sz = _aligned_msize(ptr, align, 0);
    return sz > 0 ? sz : fallback;
#else
    (void)align;
    return usable_alloc_size_or(ptr, fallback);
#endif
}

// =============================================================================
// Optional Linux Hardware PMU Counters (perf_event_open)
// =============================================================================

struct HwSample {
    std::uint64_t cycles = 0;
    std::uint64_t instructions = 0;
    std::uint64_t cache_refs = 0;
    std::uint64_t cache_misses = 0;
    std::uint64_t branch_misses = 0;
};

#ifdef PROFILING_HW_COUNTERS_ENABLED
class HwCounterGroup {
public:
    explicit HwCounterGroup(bool enable = true) noexcept {
        if (enable) {
            init();
        }
    }

    ~HwCounterGroup() noexcept { close_all(); }

    HwCounterGroup(const HwCounterGroup&) = delete;
    HwCounterGroup& operator=(const HwCounterGroup&) = delete;

    bool available() const noexcept { return available_; }

    HwSample read() const noexcept {
        HwSample s;
#if defined(__linux__)
        if (!available_) {
            return s;
        }
        if (grouped_) {
            if (leader_fd_ < 0) {
                return s;
            }
            struct GroupReadFormat {
                std::uint64_t nr;
                std::uint64_t time_enabled;
                std::uint64_t time_running;
                std::uint64_t values[5];
            };
            GroupReadFormat buf{};
            const std::size_t expected = sizeof(std::uint64_t) * (3U + active_count_);
            const ssize_t n = ::read(leader_fd_, &buf, expected);
            if (n != static_cast<ssize_t>(expected) || buf.nr != active_count_ ||
                buf.time_running == 0) {
                return s;
            }
            const double scale =
                (buf.time_enabled > buf.time_running)
                    ? static_cast<double>(buf.time_enabled) / static_cast<double>(buf.time_running)
                    : 1.0;
            auto scaled = [scale](std::uint64_t v) noexcept -> std::uint64_t {
                return scale == 1.0 ? v : static_cast<std::uint64_t>(static_cast<double>(v) * scale);
            };
            if (slot_cycles_ >= 0)       s.cycles        = scaled(buf.values[slot_cycles_]);
            if (slot_instructions_ >= 0) s.instructions  = scaled(buf.values[slot_instructions_]);
            if (slot_cache_refs_ >= 0)   s.cache_refs    = scaled(buf.values[slot_cache_refs_]);
            if (slot_cache_misses_ >= 0) s.cache_misses  = scaled(buf.values[slot_cache_misses_]);
            if (slot_branch_misses_ >= 0) s.branch_misses = scaled(buf.values[slot_branch_misses_]);
        } else {
            auto read_one = [](int fd) noexcept -> std::uint64_t {
                if (fd < 0) {
                    return 0;
                }
                struct SingleReadFormat {
                    std::uint64_t value;
                    std::uint64_t time_enabled;
                    std::uint64_t time_running;
                };
                SingleReadFormat buf{};
                if (::read(fd, &buf, sizeof(buf)) != static_cast<ssize_t>(sizeof(buf)) ||
                    buf.time_running == 0) {
                    return 0;
                }
                if (buf.time_enabled > buf.time_running) {
                    return static_cast<std::uint64_t>(
                        static_cast<double>(buf.value) *
                        (static_cast<double>(buf.time_enabled) /
                         static_cast<double>(buf.time_running)));
                }
                return buf.value;
            };
            if (slot_cycles_ >= 0)       s.cycles        = read_one(fds_[slot_cycles_]);
            if (slot_instructions_ >= 0) s.instructions  = read_one(fds_[slot_instructions_]);
            if (slot_cache_refs_ >= 0)   s.cache_refs    = read_one(fds_[slot_cache_refs_]);
            if (slot_cache_misses_ >= 0) s.cache_misses  = read_one(fds_[slot_cache_misses_]);
            if (slot_branch_misses_ >= 0) s.branch_misses = read_one(fds_[slot_branch_misses_]);
        }
#endif
        return s;
    }

private:
    void init() noexcept {
#if defined(__linux__)
        if (init_counters(true)) {
            // Probe whether the full group can actually co-schedule on this CPU's PMU slots
            volatile std::uint64_t probe_sink = 0;
            for (int i = 0; i < 256; ++i) {
                probe_sink += static_cast<std::uint64_t>(i);
            }
            (void)probe_sink;
            struct GroupReadFormat {
                std::uint64_t nr;
                std::uint64_t time_enabled;
                std::uint64_t time_running;
                std::uint64_t values[5];
            };
            GroupReadFormat buf{};
            const std::size_t expected = sizeof(std::uint64_t) * (3U + active_count_);
            const ssize_t n = ::read(leader_fd_, &buf, expected);
            if (n == static_cast<ssize_t>(expected) && buf.time_running > 0) {
                return;
            }
            // Group could not co-schedule (e.g. too few PMC slots); fall back to independent fds
            close_all();
        }
        init_counters(false);
#endif
    }

#if defined(__linux__)
    bool init_counters(bool use_group) noexcept {
        auto open_counter = [](std::uint64_t config, int group_fd, bool grouped_mode) -> int {
            struct perf_event_attr pe{};
            pe.type = PERF_TYPE_HARDWARE;
            pe.size = sizeof(struct perf_event_attr);
            pe.config = config;
            pe.disabled = (!grouped_mode || group_fd < 0) ? 1 : 0;
            pe.exclude_kernel = 1;
            pe.exclude_hv = 1;
            pe.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
            if (grouped_mode && group_fd < 0) {
                pe.read_format |= PERF_FORMAT_GROUP;
            }
            const unsigned long flags =
#ifdef PERF_FLAG_FD_CLOEXEC
                PERF_FLAG_FD_CLOEXEC;
#else
                0UL;
#endif
            return static_cast<int>(::syscall(__NR_perf_event_open, &pe, 0, -1, group_fd, flags));
        };

        auto try_add = [&](std::uint64_t config, int& slot_out) {
            const int grp = use_group ? leader_fd_ : -1;
            const int fd = open_counter(config, grp, use_group);
            if (fd >= 0) {
                if (use_group && leader_fd_ < 0) {
                    leader_fd_ = fd;
                }
                fds_[active_count_] = fd;
                slot_out = static_cast<int>(active_count_);
                ++active_count_;
            }
        };

        try_add(PERF_COUNT_HW_CPU_CYCLES, slot_cycles_);
        try_add(PERF_COUNT_HW_INSTRUCTIONS, slot_instructions_);
        try_add(PERF_COUNT_HW_CACHE_REFERENCES, slot_cache_refs_);
        try_add(PERF_COUNT_HW_CACHE_MISSES, slot_cache_misses_);
        try_add(PERF_COUNT_HW_BRANCH_MISSES, slot_branch_misses_);

        if (active_count_ == 0) {
            return false;
        }

        if (use_group) {
            if (::ioctl(leader_fd_, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) != 0 ||
                ::ioctl(leader_fd_, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) != 0) {
                close_all();
                return false;
            }
            grouped_ = true;
            available_ = true;
            return true;
        }

        bool any_enabled = false;
        for (std::size_t i = 0; i < active_count_; ++i) {
            if (::ioctl(fds_[i], PERF_EVENT_IOC_RESET, 0) == 0 &&
                ::ioctl(fds_[i], PERF_EVENT_IOC_ENABLE, 0) == 0) {
                any_enabled = true;
            } else {
                ::close(fds_[i]);
                fds_[i] = -1;
            }
        }
        grouped_ = false;
        available_ = any_enabled;
        if (!any_enabled) {
            close_all();
        }
        return any_enabled;
    }
#endif

    void close_all() noexcept {
#if defined(__linux__)
        if (grouped_ && leader_fd_ >= 0) {
            ::ioctl(leader_fd_, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        }
        for (std::size_t i = 0; i < active_count_; ++i) {
            if (fds_[i] >= 0) {
                if (!grouped_) {
                    ::ioctl(fds_[i], PERF_EVENT_IOC_DISABLE, 0);
                }
                ::close(fds_[i]);
                fds_[i] = -1;
            }
        }
        leader_fd_ = -1;
        active_count_ = 0;
        slot_cycles_ = -1;
        slot_instructions_ = -1;
        slot_cache_refs_ = -1;
        slot_cache_misses_ = -1;
        slot_branch_misses_ = -1;
        grouped_ = false;
        available_ = false;
#endif
    }

    bool available_ = false;
#if defined(__linux__)
    bool grouped_ = false;
    int leader_fd_ = -1;
    int fds_[5] = {-1, -1, -1, -1, -1};
    std::size_t active_count_ = 0;
    int slot_cycles_ = -1;
    int slot_instructions_ = -1;
    int slot_cache_refs_ = -1;
    int slot_cache_misses_ = -1;
    int slot_branch_misses_ = -1;
#endif
};
#endif

// Tag for strings guaranteed to have static storage duration (e.g., __func__)
struct StaticString {
    const char* ptr;
    std::size_t len;

    template <std::size_t N>
    constexpr explicit StaticString(const char (&arr)[N]) noexcept
        : ptr(arr), len(N > 0 ? N - 1 : 0) {}

    constexpr std::string_view view() const noexcept { return std::string_view(ptr, len); }
};

// Monotonic string arena owned by a ThreadContext (pointers stay valid for ThreadContext's lifetime)
class StringArena {
public:
    static constexpr std::size_t kBlockSize = 4096;

    StringArena() = default;
    ~StringArena() = default;
    StringArena(const StringArena&) = delete;
    StringArena& operator=(const StringArena&) = delete;

    std::string_view intern(std::string_view sv) {
        const std::size_t need = sv.size() + 1;
        if (need > kBlockSize) {
            auto large = std::make_unique<char[]>(need);
            if (!sv.empty()) {
                std::memcpy(large.get(), sv.data(), sv.size());
            }
            large[sv.size()] = '\0';
            const char* p = large.get();
            large_allocs_.push_back(std::move(large));
            return std::string_view(p, sv.size());
        }
        if (blocks_.empty() || (kBlockSize - blocks_.back()->used) < need) {
            blocks_.push_back(std::make_unique<Block>());
        }
        Block& blk = *blocks_.back();
        char* dst = blk.data + blk.used;
        if (!sv.empty()) {
            std::memcpy(dst, sv.data(), sv.size());
        }
        dst[sv.size()] = '\0';
        blk.used += need;
        return std::string_view(dst, sv.size());
    }

private:
    struct Block {
        char data[kBlockSize];
        std::size_t used = 0;
    };

    std::vector<std::unique_ptr<Block>> blocks_;
    std::vector<std::unique_ptr<char[]>> large_allocs_;
};

// Single node in a thread-local call tree.
// Structural links (name, parent, next_sibling) are immutable once published via
// parent->first_child.store(child, release). Numeric stats are written ONLY by
// the owning thread using relaxed load/store (zero RMW cost, TSan-clean).
struct CallNode {
    std::string_view name;
    const char* static_ptr = nullptr; // Non-null only for StaticString fast-path
    std::uint64_t name_hash = 0;
    CallNode* parent = nullptr;
    CallNode* next_sibling = nullptr;
    std::atomic<CallNode*> first_child{nullptr};

    // Per-epoch statistics (single-writer owning thread, multi-reader reporter).
    // stats_seq is an even/odd seqlock protecting consistent multi-field reads.
    std::atomic<std::uint64_t> stats_seq{0};
    std::atomic<std::uint64_t> epoch{0};
    std::atomic<std::uint64_t> calls{0};
    std::atomic<std::uint64_t> recursive_calls{0};
    std::atomic<std::uint64_t> inclusive_ns{0};
    std::atomic<std::uint64_t> self_ns{0};
    std::atomic<std::uint64_t> total_call_ns{0};
    std::atomic<std::uint64_t> min_ns{std::numeric_limits<std::uint64_t>::max()};
    std::atomic<std::uint64_t> max_ns{0};

    // Bandwidth / throughput annotation
    std::atomic<std::uint64_t> bytes_processed{0};

#ifdef PROFILING_MEMORY_ENABLED
    std::atomic<std::uint64_t> allocs{0};
    std::atomic<std::uint64_t> frees{0};
    std::atomic<std::uint64_t> alloc_bytes{0};
    std::atomic<std::uint64_t> free_bytes{0};
    std::atomic<std::uint64_t> self_allocs{0};
    std::atomic<std::uint64_t> self_alloc_bytes{0};
#endif

#ifdef PROFILING_HW_COUNTERS_ENABLED
    std::atomic<std::uint64_t> hw_cycles{0};
    std::atomic<std::uint64_t> hw_instructions{0};
    std::atomic<std::uint64_t> hw_cache_refs{0};
    std::atomic<std::uint64_t> hw_cache_misses{0};
    std::atomic<std::uint64_t> hw_branch_misses{0};
#endif

    // Accessed only by owning thread
    std::uint32_t active_depth = 0;
    std::uint64_t epoch_outer_epoch = 0;
    std::uint32_t epoch_active_depth = 0;

    void reset_stats_for_epoch(std::uint64_t new_epoch) noexcept {
        const std::uint64_t seq = stats_seq.load(std::memory_order_relaxed);
        stats_seq.store(seq + 1, std::memory_order_release);
        calls.store(0, std::memory_order_relaxed);
        recursive_calls.store(0, std::memory_order_relaxed);
        inclusive_ns.store(0, std::memory_order_relaxed);
        self_ns.store(0, std::memory_order_relaxed);
        total_call_ns.store(0, std::memory_order_relaxed);
        min_ns.store(std::numeric_limits<std::uint64_t>::max(), std::memory_order_relaxed);
        max_ns.store(0, std::memory_order_relaxed);
        bytes_processed.store(0, std::memory_order_relaxed);
#ifdef PROFILING_MEMORY_ENABLED
        allocs.store(0, std::memory_order_relaxed);
        frees.store(0, std::memory_order_relaxed);
        alloc_bytes.store(0, std::memory_order_relaxed);
        free_bytes.store(0, std::memory_order_relaxed);
        self_allocs.store(0, std::memory_order_relaxed);
        self_alloc_bytes.store(0, std::memory_order_relaxed);
#endif
#ifdef PROFILING_HW_COUNTERS_ENABLED
        hw_cycles.store(0, std::memory_order_relaxed);
        hw_instructions.store(0, std::memory_order_relaxed);
        hw_cache_refs.store(0, std::memory_order_relaxed);
        hw_cache_misses.store(0, std::memory_order_relaxed);
        hw_branch_misses.store(0, std::memory_order_relaxed);
#endif
        epoch.store(new_epoch, std::memory_order_relaxed);
        stats_seq.store(seq + 2, std::memory_order_release);
    }

    bool matches_static(StaticString s) const noexcept {
        if (static_ptr != nullptr && static_ptr == s.ptr) {
            return true;
        }
        return name.size() == s.len &&
               (s.len == 0 || std::memcmp(name.data(), s.ptr, s.len) == 0);
    }

    bool matches_view(std::string_view sv, std::uint64_t hash) const noexcept {
        return name_hash == hash && name.size() == sv.size() &&
               (sv.empty() || std::memcmp(name.data(), sv.data(), sv.size()) == 0);
    }
};

// Chunked pool allocator for CallNode: addresses never move or invalidate.
class NodePool {
public:
    static constexpr std::size_t kBlockSize = PROFILING_NODE_POOL_BLOCK_SIZE;

    NodePool() = default;
    ~NodePool() = default;
    NodePool(const NodePool&) = delete;
    NodePool& operator=(const NodePool&) = delete;

    CallNode* allocate() {
        if (blocks_.empty() || blocks_.back()->used >= kBlockSize) {
            blocks_.push_back(std::make_unique<Block>());
        }
        Block& blk = *blocks_.back();
        return &blk.nodes[blk.used++];
    }

private:
    struct Block {
        CallNode nodes[kBlockSize];
        std::size_t used = 0;
    };

    std::vector<std::unique_ptr<Block>> blocks_;
};

#ifdef PROFILING_TRACE_ENABLED
struct TraceEvent {
    const char* name = nullptr;
    std::uint64_t start_ns = 0;
    std::uint64_t duration_ns = 0;
    std::uint32_t depth = 0;
    std::uint64_t epoch = 0;
};

// Single-writer lock-free ring buffer slot using atomic relaxed fields + even/odd
// sequence counter. Zero RMW overhead on hot push() and 100% TSan-clean + tear-free
// during concurrent export_chrome_trace() even across ring-buffer wraparound.
struct TraceSlot {
    std::atomic<std::uint64_t> seq{0}; // 0 = empty, odd = writing, even >= 2 = stable
    std::atomic<const char*> name{nullptr};
    std::atomic<std::uint64_t> start_ns{0};
    std::atomic<std::uint64_t> duration_ns{0};
    std::atomic<std::uint32_t> depth{0};
    std::atomic<std::uint64_t> epoch{0};
};

struct TraceRingBuffer {
    static constexpr std::size_t kCapacity = PROFILING_TRACE_BUFFER_SIZE;
    std::unique_ptr<TraceSlot[]> slots = std::make_unique<TraceSlot[]>(kCapacity);
    std::atomic<std::uint64_t> write_count{0}; // Monotonically increasing total events written

    void push(const char* name, std::uint64_t start_ns, std::uint64_t dur_ns,
              std::uint32_t depth, std::uint64_t epoch) noexcept {
        const std::uint64_t idx = write_count.load(std::memory_order_relaxed);
        TraceSlot& slot = slots[idx % kCapacity];
        const std::uint64_t s = slot.seq.load(std::memory_order_relaxed);
        slot.seq.store(s + 1, std::memory_order_release);
        slot.name.store(name, std::memory_order_relaxed);
        slot.start_ns.store(start_ns, std::memory_order_relaxed);
        slot.duration_ns.store(dur_ns, std::memory_order_relaxed);
        slot.depth.store(depth, std::memory_order_relaxed);
        slot.epoch.store(epoch, std::memory_order_relaxed);
        slot.seq.store(s + 2, std::memory_order_release);
        write_count.store(idx + 1, std::memory_order_release);
    }

    bool read_slot(std::size_t pos, TraceEvent& out) const noexcept {
        const TraceSlot& slot = slots[pos];
        for (int attempt = 0; attempt < 4; ++attempt) {
            const std::uint64_t s1 = slot.seq.load(std::memory_order_acquire);
            if (s1 == 0 || (s1 & 1ULL) != 0) {
                return false;
            }
            TraceEvent tmp;
            tmp.name = slot.name.load(std::memory_order_relaxed);
            tmp.start_ns = slot.start_ns.load(std::memory_order_relaxed);
            tmp.duration_ns = slot.duration_ns.load(std::memory_order_relaxed);
            tmp.depth = slot.depth.load(std::memory_order_relaxed);
            tmp.epoch = slot.epoch.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t s2 = slot.seq.load(std::memory_order_acquire);
            if (s1 == s2) {
                out = tmp;
                return true;
            }
        }
        return false;
    }
};
#endif

struct ActiveFrame {
    CallNode* node = nullptr;
    std::uint64_t start_ns = 0;
    std::uint64_t child_time_ns = 0;
    std::uint64_t start_epoch = 0;
    std::uint64_t bytes_processed = 0;
    std::uint32_t depth_on_enter = 0; // node->active_depth BEFORE entering (0 = non-recursive)
#ifdef PROFILING_MEMORY_ENABLED
    std::uint64_t start_allocs = 0;
    std::uint64_t start_frees = 0;
    std::uint64_t start_alloc_bytes = 0;
    std::uint64_t start_free_bytes = 0;
    std::uint64_t child_allocs = 0;
    std::uint64_t child_alloc_bytes = 0;
#endif
#ifdef PROFILING_HW_COUNTERS_ENABLED
    HwSample start_hw;
#endif
};

// Per-thread profiling state. Kept alive by shared_ptr in global Profiler registry
// even after the owning thread exits.
struct ThreadContext {
    std::uint32_t thread_index = 0;
    std::uint64_t os_thread_id = 0;
    std::atomic<bool> alive{true};

    // Thread name protected by a dedicated cold-path mutex (never touched on hot path)
    mutable std::mutex name_mutex;
    std::string thread_name;

    // Hot-path state (owned exclusively by this thread)
    NodePool node_pool;
    StringArena string_arena;
    CallNode root;
    std::vector<ActiveFrame> stack;

#ifdef PROFILING_TRACE_ENABLED
    TraceRingBuffer trace_buffer;
#endif

#ifdef PROFILING_HW_COUNTERS_ENABLED
    HwCounterGroup hw_counters;
#endif

    ThreadContext(std::uint32_t idx, std::uint64_t os_tid, bool enable_hw = true)
        : thread_index(idx),
          os_thread_id(os_tid),
          thread_name("Thread-" + std::to_string(idx))
#ifdef PROFILING_HW_COUNTERS_ENABLED
          , hw_counters(enable_hw)
#endif
    {
        (void)enable_hw;
        InternalAllocGuard guard;
        root.name = "<root>";
        stack.reserve(64);
    }

    void add_bytes(std::uint64_t num_bytes) noexcept {
        if (!stack.empty()) {
            stack.back().bytes_processed += num_bytes;
        }
    }

    void set_name(std::string_view name) {
        std::lock_guard<std::mutex> lock(name_mutex);
        thread_name.assign(name.data(), name.size());
    }

    std::string get_name() const {
        std::lock_guard<std::mutex> lock(name_mutex);
        return thread_name;
    }

    // Locate or create child node, collapsing direct & indirect recursion onto
    // the active ancestor node on the current call stack.
    CallNode* enter_static(StaticString s, std::uint64_t cur_epoch) {
        // 1. Check active call stack for direct or indirect recursion
        for (std::size_t i = stack.size(); i > 0; --i) {
            CallNode* ancestor = stack[i - 1].node;
            if (ancestor->matches_static(s)) {
                return push_node(ancestor, cur_epoch);
            }
        }

        // 2. Find existing child under current parent
        CallNode* parent = stack.empty() ? &root : stack.back().node;
        for (CallNode* c = parent->first_child.load(std::memory_order_relaxed);
             c != nullptr;
             c = c->next_sibling) {
            if (c->matches_static(s)) {
                if (c->static_ptr == nullptr) {
                    c->static_ptr = s.ptr;
                }
                return push_node(c, cur_epoch);
            }
        }

        // 3. Allocate and publish new child node
        InternalAllocGuard guard;
        CallNode* node = node_pool.allocate();
        node->name = string_arena.intern(s.view());
        node->static_ptr = s.ptr;
        node->name_hash = fnv1a_64(node->name);
        node->parent = parent;
        node->next_sibling = parent->first_child.load(std::memory_order_relaxed);
        node->reset_stats_for_epoch(cur_epoch);
        parent->first_child.store(node, std::memory_order_release);
        return push_node(node, cur_epoch);
    }

    CallNode* enter_view(std::string_view sv, std::uint64_t cur_epoch) {
        if (sv.data() == nullptr) {
            sv = "<null>";
        }
        const std::uint64_t hash = fnv1a_64(sv);

        // 1. Check active call stack for direct or indirect recursion
        for (std::size_t i = stack.size(); i > 0; --i) {
            CallNode* ancestor = stack[i - 1].node;
            if (ancestor->matches_view(sv, hash)) {
                return push_node(ancestor, cur_epoch);
            }
        }

        // 2. Find existing child under current parent
        CallNode* parent = stack.empty() ? &root : stack.back().node;
        for (CallNode* c = parent->first_child.load(std::memory_order_relaxed);
             c != nullptr;
             c = c->next_sibling) {
            if (c->matches_view(sv, hash)) {
                return push_node(c, cur_epoch);
            }
        }

        // 3. Allocate and publish new child node
        InternalAllocGuard guard;
        CallNode* node = node_pool.allocate();
        node->name = string_arena.intern(sv);
        node->static_ptr = nullptr;
        node->name_hash = hash;
        node->parent = parent;
        node->next_sibling = parent->first_child.load(std::memory_order_relaxed);
        node->reset_stats_for_epoch(cur_epoch);
        parent->first_child.store(node, std::memory_order_release);
        return push_node(node, cur_epoch);
    }

    void exit_scope(std::uint64_t cur_epoch) noexcept {
        if (stack.empty()) {
            return;
        }
        const std::uint64_t end_ns = now_ns();
#ifdef PROFILING_HW_COUNTERS_ENABLED
        const HwSample end_hw = hw_counters.available() ? hw_counters.read() : HwSample{};
#endif
#ifdef PROFILING_MEMORY_ENABLED
        const ThreadMemoryCounters end_mem = thread_memory_counters();
#endif
        const ActiveFrame frame = stack.back();
        stack.pop_back();

        CallNode* node = frame.node;
        if (node->active_depth > 0) {
            --node->active_depth;
        }
        if (frame.start_epoch == node->epoch_outer_epoch && node->epoch_active_depth > 0) {
            --node->epoch_active_depth;
        }

        const std::uint64_t dt = (end_ns >= frame.start_ns) ? (end_ns - frame.start_ns) : 0;

        // Always propagate elapsed time & bytes to immediate caller frame
        if (!stack.empty()) {
            stack.back().child_time_ns += dt;
            if (frame.bytes_processed > 0) {
                stack.back().bytes_processed += frame.bytes_processed;
            }
        }

#ifdef PROFILING_MEMORY_ENABLED
        const std::uint64_t d_allocs =
            (end_mem.allocs >= frame.start_allocs) ? (end_mem.allocs - frame.start_allocs) : 0;
        const std::uint64_t d_frees =
            (end_mem.frees >= frame.start_frees) ? (end_mem.frees - frame.start_frees) : 0;
        const std::uint64_t d_alloc_bytes = (end_mem.alloc_bytes >= frame.start_alloc_bytes)
                                                ? (end_mem.alloc_bytes - frame.start_alloc_bytes)
                                                : 0;
        const std::uint64_t d_free_bytes = (end_mem.free_bytes >= frame.start_free_bytes)
                                               ? (end_mem.free_bytes - frame.start_free_bytes)
                                               : 0;
        if (!stack.empty()) {
            stack.back().child_allocs += d_allocs;
            stack.back().child_alloc_bytes += d_alloc_bytes;
        }
#endif

        // Discard timing for scopes that started before a reset()
        if (frame.start_epoch != cur_epoch) {
            return;
        }

        if (node->epoch.load(std::memory_order_relaxed) != cur_epoch) {
            node->reset_stats_for_epoch(cur_epoch);
        }

        const std::uint64_t self_dt = (dt >= frame.child_time_ns) ? (dt - frame.child_time_ns) : 0;

        // Single-writer seqlock + relaxed atomic updates (zero RMW cost, TSan-clean, tear-free)
        const std::uint64_t stat_seq = node->stats_seq.load(std::memory_order_relaxed);
        node->stats_seq.store(stat_seq + 1, std::memory_order_release);

        const std::uint64_t prev_calls = node->calls.load(std::memory_order_relaxed);
        node->calls.store(prev_calls + 1, std::memory_order_relaxed);

        if (frame.depth_on_enter > 0) {
            const std::uint64_t prev_rec = node->recursive_calls.load(std::memory_order_relaxed);
            node->recursive_calls.store(prev_rec + 1, std::memory_order_relaxed);
        } else {
            // Only the outermost invocation in cur_epoch adds to inclusive totals
            const std::uint64_t prev_incl = node->inclusive_ns.load(std::memory_order_relaxed);
            node->inclusive_ns.store(prev_incl + dt, std::memory_order_relaxed);

            if (frame.bytes_processed > 0) {
                const std::uint64_t prev_bytes =
                    node->bytes_processed.load(std::memory_order_relaxed);
                node->bytes_processed.store(prev_bytes + frame.bytes_processed,
                                            std::memory_order_relaxed);
            }
        }

        const std::uint64_t prev_self = node->self_ns.load(std::memory_order_relaxed);
        node->self_ns.store(prev_self + self_dt, std::memory_order_relaxed);

        const std::uint64_t prev_tot = node->total_call_ns.load(std::memory_order_relaxed);
        node->total_call_ns.store(prev_tot + dt, std::memory_order_relaxed);

        const std::uint64_t prev_min = node->min_ns.load(std::memory_order_relaxed);
        if (dt < prev_min) {
            node->min_ns.store(dt, std::memory_order_relaxed);
        }

        const std::uint64_t prev_max = node->max_ns.load(std::memory_order_relaxed);
        if (dt > prev_max) {
            node->max_ns.store(dt, std::memory_order_relaxed);
        }

#ifdef PROFILING_MEMORY_ENABLED
        if (frame.depth_on_enter == 0) {
            if (d_allocs > 0) {
                node->allocs.store(node->allocs.load(std::memory_order_relaxed) + d_allocs,
                                   std::memory_order_relaxed);
            }
            if (d_frees > 0) {
                node->frees.store(node->frees.load(std::memory_order_relaxed) + d_frees,
                                  std::memory_order_relaxed);
            }
            if (d_alloc_bytes > 0) {
                node->alloc_bytes.store(
                    node->alloc_bytes.load(std::memory_order_relaxed) + d_alloc_bytes,
                    std::memory_order_relaxed);
            }
            if (d_free_bytes > 0) {
                node->free_bytes.store(
                    node->free_bytes.load(std::memory_order_relaxed) + d_free_bytes,
                    std::memory_order_relaxed);
            }
        }
        const std::uint64_t self_allocs =
            (d_allocs >= frame.child_allocs) ? (d_allocs - frame.child_allocs) : 0;
        const std::uint64_t self_alloc_bytes = (d_alloc_bytes >= frame.child_alloc_bytes)
                                                   ? (d_alloc_bytes - frame.child_alloc_bytes)
                                                   : 0;
        if (self_allocs > 0) {
            node->self_allocs.store(
                node->self_allocs.load(std::memory_order_relaxed) + self_allocs,
                std::memory_order_relaxed);
        }
        if (self_alloc_bytes > 0) {
            node->self_alloc_bytes.store(
                node->self_alloc_bytes.load(std::memory_order_relaxed) + self_alloc_bytes,
                std::memory_order_relaxed);
        }
#endif

#ifdef PROFILING_HW_COUNTERS_ENABLED
        if (hw_counters.available() && frame.depth_on_enter == 0) {
            auto add_delta = [](std::atomic<std::uint64_t>& dst,
                                std::uint64_t end_v, std::uint64_t start_v) noexcept {
                if (end_v > start_v) {
                    dst.store(dst.load(std::memory_order_relaxed) + (end_v - start_v),
                              std::memory_order_relaxed);
                }
            };
            add_delta(node->hw_cycles, end_hw.cycles, frame.start_hw.cycles);
            add_delta(node->hw_instructions, end_hw.instructions, frame.start_hw.instructions);
            add_delta(node->hw_cache_refs, end_hw.cache_refs, frame.start_hw.cache_refs);
            add_delta(node->hw_cache_misses, end_hw.cache_misses, frame.start_hw.cache_misses);
            add_delta(node->hw_branch_misses, end_hw.branch_misses, frame.start_hw.branch_misses);
        }
#endif

        node->stats_seq.store(stat_seq + 2, std::memory_order_release);

#ifdef PROFILING_TRACE_ENABLED
        trace_buffer.push(node->name.data(), frame.start_ns, dt,
                          static_cast<std::uint32_t>(stack.size()), cur_epoch);
#endif
    }

private:
    CallNode* push_node(CallNode* node, std::uint64_t cur_epoch) {
        if (node->epoch.load(std::memory_order_relaxed) != cur_epoch) {
            node->reset_stats_for_epoch(cur_epoch);
        }
        if (node->epoch_outer_epoch != cur_epoch) {
            node->epoch_outer_epoch = cur_epoch;
            node->epoch_active_depth = 0;
        }
        const std::uint32_t prev_epoch_depth = node->epoch_active_depth;
        ++node->epoch_active_depth;
        ++node->active_depth;

        ActiveFrame frame;
        frame.node = node;
        frame.child_time_ns = 0;
        frame.start_epoch = cur_epoch;
        frame.bytes_processed = 0;
        frame.depth_on_enter = prev_epoch_depth;
#ifdef PROFILING_MEMORY_ENABLED
        {
            const ThreadMemoryCounters cur_mem = thread_memory_counters();
            frame.start_allocs = cur_mem.allocs;
            frame.start_frees = cur_mem.frees;
            frame.start_alloc_bytes = cur_mem.alloc_bytes;
            frame.start_free_bytes = cur_mem.free_bytes;
        }
#endif
#ifdef PROFILING_HW_COUNTERS_ENABLED
        if (hw_counters.available()) {
            frame.start_hw = hw_counters.read();
        }
#endif
        frame.start_ns = now_ns(); // Read clock as late as possible before user code
        {
            InternalAllocGuard guard;
            stack.push_back(frame);
        }
        return node;
    }
};

// =============================================================================
// Formatting helpers
// =============================================================================

inline std::size_t utf8_display_width(std::string_view sv) noexcept {
    std::size_t width = 0;
    for (char ch : sv) {
        if ((static_cast<unsigned char>(ch) & 0xC0U) != 0x80U) {
            ++width;
        }
    }
    return width;
}

inline std::string truncate_utf8(const std::string& s, std::size_t max_width) {
    if (utf8_display_width(s) <= max_width) {
        return s;
    }
    if (max_width <= 3) {
        return std::string(max_width, '.');
    }
    const std::size_t keep = max_width - 3;
    std::size_t count = 0;
    std::size_t byte_pos = 0;
    while (byte_pos < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[byte_pos]);
        if ((c & 0xC0U) != 0x80U) {
            if (count == keep) {
                break;
            }
            ++count;
        }
        ++byte_pos;
    }
    return s.substr(0, byte_pos) + "...";
}

inline std::string pad_right_utf8(const std::string& s, std::size_t target_width) {
    const std::size_t w = utf8_display_width(s);
    if (w > target_width) {
        return truncate_utf8(s, target_width);
    }
    if (w == target_width) {
        return s;
    }
    return s + std::string(target_width - w, ' ');
}

inline std::string pad_left_utf8(const std::string& s, std::size_t target_width) {
    const std::size_t w = utf8_display_width(s);
    if (w >= target_width) {
        return s;
    }
    return std::string(target_width - w, ' ') + s;
}

inline std::string format_duration(double ns, TimeUnit unit, bool use_unicode) {
    std::ostringstream oss;
    oss << std::fixed;

    auto fmt = [&](double val, int prec, const char* suffix) {
        oss << std::setprecision(prec) << val << ' ' << suffix;
        return oss.str();
    };

    const char* us_label = use_unicode ? "\xC2\xB5s" : "us";

    switch (unit) {
        case TimeUnit::Nanoseconds:
            return fmt(ns, 0, "ns");
        case TimeUnit::Microseconds:
            return fmt(ns / 1e3, 2, us_label);
        case TimeUnit::Milliseconds:
            return fmt(ns / 1e6, 2, "ms");
        case TimeUnit::Seconds:
            return fmt(ns / 1e9, 4, "s");
        case TimeUnit::Auto:
        default:
            if (ns < 1000.0) {
                return fmt(ns, 0, "ns");
            }
            if (ns < 1e6) {
                return fmt(ns / 1e3, 2, us_label);
            }
            if (ns < 1e9) {
                return fmt(ns / 1e6, 2, "ms");
            }
            return fmt(ns / 1e9, 3, "s");
    }
}

inline std::string format_percent(double pct) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << pct << '%';
    return oss.str();
}

inline std::string format_bytes(double bytes) {
    std::ostringstream oss;
    oss << std::fixed;
    const double abs_b = std::fabs(bytes);
    if (abs_b < 1024.0) {
        oss << std::setprecision(0) << bytes << " B";
    } else if (abs_b < 1024.0 * 1024.0) {
        oss << std::setprecision(2) << (bytes / 1024.0) << " KB";
    } else if (abs_b < 1024.0 * 1024.0 * 1024.0) {
        oss << std::setprecision(2) << (bytes / (1024.0 * 1024.0)) << " MB";
    } else {
        oss << std::setprecision(2) << (bytes / (1024.0 * 1024.0 * 1024.0)) << " GB";
    }
    return oss.str();
}

inline std::string format_signed_bytes(std::int64_t bytes) {
    if (bytes == 0) {
        return "0 B";
    }
    std::string s = format_bytes(static_cast<double>(bytes));
    if (bytes > 0) {
        return "+" + s;
    }
    return s;
}

inline std::string format_compact_u64(std::uint64_t v) {
    std::ostringstream oss;
    oss << std::fixed;
    if (v < 1000ULL) {
        oss << v;
    } else if (v < 1000000ULL) {
        oss << std::setprecision(1) << (static_cast<double>(v) / 1e3) << 'K';
    } else if (v < 1000000000ULL) {
        oss << std::setprecision(2) << (static_cast<double>(v) / 1e6) << 'M';
    } else {
        oss << std::setprecision(2) << (static_cast<double>(v) / 1e9) << 'G';
    }
    return oss.str();
}

inline std::string format_bandwidth(double gb_s, double peak_gb_s) {
    if (gb_s <= 0.0) {
        return "-";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << gb_s << " GB/s";
    if (peak_gb_s > 0.0) {
        const double pct = 100.0 * gb_s / peak_gb_s;
        oss << " (" << std::setprecision(0) << pct << "%)";
    }
    return oss.str();
}

inline std::string make_bar(double pct, int width, bool use_unicode) {
    if (width <= 0) {
        return "";
    }
    const double clamped = std::max(0.0, std::min(100.0, pct));
    const int filled = static_cast<int>(std::round((clamped / 100.0) * static_cast<double>(width)));
    std::string out;
    out.reserve(static_cast<std::size_t>(width) * 3 + 2);
    out.push_back('[');
    for (int i = 0; i < width; ++i) {
        if (i < filled) {
            out += use_unicode ? "\xE2\x96\x88" : "#";
        } else {
            out += use_unicode ? "\xE2\x96\x91" : ".";
        }
    }
    out.push_back(']');
    return out;
}

inline std::string escape_json(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    for (char ch : sv) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string escape_csv(std::string_view sv) {
    bool needs_quotes = false;
    for (char c : sv) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            needs_quotes = true;
            break;
        }
    }
    if (!needs_quotes) {
        return std::string(sv);
    }
    std::string out;
    out.reserve(sv.size() + 4);
    out.push_back('"');
    for (char c : sv) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

inline std::string escape_markdown_cell(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c == '|') {
            out += "\\|";
        } else if (c == '\\') {
            out += "\\\\";
        } else if (c == '`') {
            out += "'";
        } else if (c == '\n' || c == '\r') {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

template <typename T>
bool compare_metric(const T& a, const T& b, SortBy sort_by) noexcept {
    switch (sort_by) {
        case SortBy::InclusiveTime:
            if (a.inclusive_ns != b.inclusive_ns) return a.inclusive_ns > b.inclusive_ns;
            break;
        case SortBy::SelfTime:
            if (a.self_ns != b.self_ns) return a.self_ns > b.self_ns;
            break;
        case SortBy::Calls:
            if (a.calls != b.calls) return a.calls > b.calls;
            break;
        case SortBy::AvgTime: {
            const double av = a.avg_ns();
            const double bv = b.avg_ns();
            if (av != bv) return av > bv;
            break;
        }
        case SortBy::MaxTime:
            if (a.max_ns != b.max_ns) return a.max_ns > b.max_ns;
            break;
        case SortBy::Name:
            if (a.name != b.name) return a.name < b.name;
            break;
        case SortBy::AllocBytes:
            if (a.alloc_bytes != b.alloc_bytes) return a.alloc_bytes > b.alloc_bytes;
            break;
        case SortBy::Bandwidth: {
            const double ab = a.bandwidth_gb_s();
            const double bb = b.bandwidth_gb_s();
            if (ab != bb) return ab > bb;
            break;
        }
        case SortBy::CacheMisses:
            if (a.hw_cache_misses != b.hw_cache_misses) return a.hw_cache_misses > b.hw_cache_misses;
            break;
    }
    if (a.inclusive_ns != b.inclusive_ns) return a.inclusive_ns > b.inclusive_ns;
    return a.name < b.name;
}

} // namespace detail

// =============================================================================
// Global Static Profiler Registry
// =============================================================================

class Profiler {
public:
    static Profiler& instance() noexcept {
        static Profiler s_instance;
        return s_instance;
    }

    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;

    // -------------------------------------------------------------------------
    // Runtime control
    // -------------------------------------------------------------------------

    void set_enabled(bool enabled) noexcept {
        enabled_.store(enabled, std::memory_order_relaxed);
    }

    bool is_enabled() const noexcept {
        return enabled_.load(std::memory_order_relaxed);
    }

    // Resets global static history. Existing threads smoothly roll over to the
    // new epoch without taking locks on the hot path; dead threads are pruned.
    void reset() {
        detail::InternalAllocGuard guard;
        std::lock_guard<std::mutex> lock(registry_mutex_);
        session_start_ns_.store(detail::now_ns(), std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);

        threads_.erase(
            std::remove_if(threads_.begin(), threads_.end(),
                           [](const std::shared_ptr<detail::ThreadContext>& ctx) {
                               return !ctx->alive.load(std::memory_order_acquire);
                           }),
            threads_.end());
    }

    std::uint64_t current_epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    void set_thread_name(std::string_view name) {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return;
        }
        detail::InternalAllocGuard guard;
        if (auto* ctx = thread_context()) {
            ctx->set_name(name);
        }
    }

    void add_bytes_to_current_scope(std::uint64_t num_bytes) {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire) ||
            !is_enabled() || num_bytes == 0) {
            return;
        }
        if (auto* ctx = thread_context()) {
            ctx->add_bytes(num_bytes);
        }
    }

    void set_peak_bandwidth_gb_s(double gb_s) noexcept {
        peak_bandwidth_gb_s_.store(gb_s > 0.0 ? gb_s : 0.0, std::memory_order_relaxed);
    }

    double peak_bandwidth_gb_s() const noexcept {
        return peak_bandwidth_gb_s_.load(std::memory_order_relaxed);
    }

    bool is_hw_counters_available() {
#ifdef PROFILING_HW_COUNTERS_ENABLED
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return false;
        }
        auto* ctx = thread_context();
        return ctx != nullptr && ctx->hw_counters.available();
#else
        return false;
#endif
    }

    // -------------------------------------------------------------------------
    // Thread-local access (lock-free after first call per thread)
    // Returns nullptr safely if called during process or thread teardown.
    // -------------------------------------------------------------------------

    detail::ThreadContext* thread_context() {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return nullptr;
        }
        thread_local bool t_handle_destroyed = false;
        if (t_handle_destroyed) {
            return nullptr;
        }

        struct ThreadHandle {
            std::shared_ptr<detail::ThreadContext> ctx;
            bool* destroyed_flag = nullptr;

            explicit ThreadHandle(bool* flag) : destroyed_flag(flag) {
                if (!detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
                    ctx = Profiler::instance().register_thread();
                }
            }

            ~ThreadHandle() noexcept {
                if (destroyed_flag != nullptr) {
                    *destroyed_flag = true;
                }
                // Safe even if Profiler::instance() has already been destroyed!
                if (ctx) {
                    ctx->alive.store(false, std::memory_order_release);
                    detail::InternalAllocGuard guard;
                    ctx.reset();
                }
            }
        };

        thread_local ThreadHandle handle(&t_handle_destroyed);
        return handle.ctx.get();
    }

    // -------------------------------------------------------------------------
    // Snapshot extraction
    // -------------------------------------------------------------------------

    Snapshot snapshot(SortBy sort_by = SortBy::InclusiveTime) const {
        detail::InternalAllocGuard guard;
        std::uint64_t cur_epoch = 0;
        std::uint64_t start = 0;
        std::vector<std::shared_ptr<detail::ThreadContext>> contexts;
        {
            std::lock_guard<std::mutex> lock(registry_mutex_);
            cur_epoch = epoch_.load(std::memory_order_acquire);
            start = session_start_ns_.load(std::memory_order_acquire);
            contexts = threads_;
        }
        const std::uint64_t now = detail::now_ns();

        Snapshot snap;
        snap.wall_time_ns = (now >= start) ? (now - start) : 0;
        snap.peak_bandwidth_gb_s = peak_bandwidth_gb_s_.load(std::memory_order_relaxed);
        snap.process_memory = detail::query_process_memory();

        for (const auto& ctx : contexts) {
            ThreadSnapshot tsnap;
            tsnap.thread_index = ctx->thread_index;
            tsnap.os_thread_id = ctx->os_thread_id;
            tsnap.thread_name = ctx->get_name();
            tsnap.alive = ctx->alive.load(std::memory_order_acquire);

            collect_children_snapshot(&ctx->root, cur_epoch, tsnap.roots);
            if (tsnap.roots.empty()) {
                continue;
            }

            std::uint64_t t_total = 0;
            for (const auto& r : tsnap.roots) {
                t_total += r.inclusive_ns;
            }
            tsnap.total_ns = t_total;
            snap.total_profiled_ns += t_total;

            compute_percentages(tsnap.roots, t_total, t_total);
            sort_tree(tsnap.roots, sort_by);

            merge_trees(snap.merged_roots, tsnap.roots);
            snap.threads.push_back(std::move(tsnap));
        }

        // Order threads deterministically by registration index
        std::sort(snap.threads.begin(), snap.threads.end(),
                  [](const ThreadSnapshot& a, const ThreadSnapshot& b) {
                      return a.thread_index < b.thread_index;
                  });

        compute_percentages(snap.merged_roots, snap.total_profiled_ns, snap.total_profiled_ns);
        sort_tree(snap.merged_roots, sort_by);

        // Build flat summary by aggregating across all threads' trees
        std::unordered_map<std::string, FlatEntry> flat_map;
        for (const auto& ts : snap.threads) {
            accumulate_flat(ts.roots, flat_map);
        }
        snap.flat_entries.reserve(flat_map.size());
        for (auto& kv : flat_map) {
            FlatEntry& e = kv.second;
            if (snap.total_profiled_ns > 0) {
                e.percent_of_total = 100.0 * static_cast<double>(e.inclusive_ns) /
                                     static_cast<double>(snap.total_profiled_ns);
                e.percent_self = 100.0 * static_cast<double>(e.self_ns) /
                                 static_cast<double>(snap.total_profiled_ns);
            }
            snap.flat_entries.push_back(std::move(e));
        }
        std::sort(snap.flat_entries.begin(), snap.flat_entries.end(),
                  [sort_by](const FlatEntry& a, const FlatEntry& b) {
                      return detail::compare_metric(a, b, sort_by);
                  });

        return snap;
    }

    // -------------------------------------------------------------------------
    // Text, Nested Graph, Markdown, and CSV reporting
    // -------------------------------------------------------------------------

    std::string report(const ReportOptions& opts = {}) const {
        detail::InternalAllocGuard guard;
        const Snapshot snap = snapshot(opts.sort_by);
        std::ostringstream oss;
        render_header(oss, snap, opts);

        if (snap.threads.empty()) {
            oss << "\n(No profiling data recorded.)\n";
            return oss.str();
        }

        if (opts.include_merged_tree &&
            (snap.threads.size() > 1 || !opts.include_per_thread)) {
            const char* dash = opts.use_unicode ? "\xE2\x80\x94" : "-";
            oss << "\n[Nested Call Graph " << dash << " Merged (" << snap.threads.size()
                << (snap.threads.size() == 1 ? " thread" : " threads") << ")]\n";
            render_tree_section(oss, snap.merged_roots, snap.peak_bandwidth_gb_s, opts);
        }

        if (opts.include_per_thread) {
            for (const auto& ts : snap.threads) {
                oss << "\n[Thread: \"" << ts.thread_name << "\" | Total: "
                    << detail::format_duration(static_cast<double>(ts.total_ns),
                                               opts.unit, opts.use_unicode);
                if (snap.total_profiled_ns > 0 && snap.threads.size() > 1) {
                    const double share = 100.0 * static_cast<double>(ts.total_ns) /
                                         static_cast<double>(snap.total_profiled_ns);
                    oss << " (" << detail::format_percent(share) << " of profiled)";
                }
                oss << "]\n";
                render_tree_section(oss, ts.roots, snap.peak_bandwidth_gb_s, opts);
            }
        }

        if (opts.include_flat_table) {
            const char* dash = opts.use_unicode ? "\xE2\x80\x94" : "-";
            oss << "\n[Flat Summary " << dash << " Sorted by " << sort_label(opts.sort_by) << "]\n";
            render_flat_section(oss, snap.flat_entries, snap.peak_bandwidth_gb_s, opts);
        }

        return oss.str();
    }

    std::string report_tree(const ReportOptions& opts = {}) const {
        ReportOptions tree_opts = opts;
        tree_opts.include_flat_table = false;
        return report(tree_opts);
    }

    std::string report_flat(const ReportOptions& opts = {}) const {
        detail::InternalAllocGuard guard;
        const Snapshot snap = snapshot(opts.sort_by);
        std::ostringstream oss;
        render_header(oss, snap, opts);
        if (snap.flat_entries.empty()) {
            oss << "\n(No profiling data recorded.)\n";
            return oss.str();
        }
        const char* dash = opts.use_unicode ? "\xE2\x80\x94" : "-";
        oss << "\n[Flat Summary " << dash << " Sorted by " << sort_label(opts.sort_by) << "]\n";
        render_flat_section(oss, snap.flat_entries, snap.peak_bandwidth_gb_s, opts);
        return oss.str();
    }

    std::string report_markdown(const ReportOptions& opts = {}) const {
        detail::InternalAllocGuard guard;
        const Snapshot snap = snapshot(opts.sort_by);
        std::ostringstream oss;
        oss << "# Profiler Report\n\n";
        oss << "- **Threads:** " << snap.threads.size() << "\n";
        oss << "- **Wall time:** "
            << detail::format_duration(static_cast<double>(snap.wall_time_ns),
                                       opts.unit, opts.use_unicode)
            << "\n";
        oss << "- **Total profiled time:** "
            << detail::format_duration(static_cast<double>(snap.total_profiled_ns),
                                       opts.unit, opts.use_unicode)
            << "\n";
        if (snap.process_memory.rss_bytes > 0 || snap.process_memory.peak_rss_bytes > 0) {
            oss << "- **Process RSS:** "
                << detail::format_bytes(static_cast<double>(snap.process_memory.rss_bytes))
                << " (Peak: "
                << detail::format_bytes(static_cast<double>(snap.process_memory.peak_rss_bytes))
                << ")\n";
        }
        if (snap.peak_bandwidth_gb_s > 0.0) {
            oss << "- **Calibrated peak bandwidth:** " << std::fixed << std::setprecision(2)
                << snap.peak_bandwidth_gb_s << " GB/s\n";
        }
        oss << "\n";

        if (snap.threads.empty()) {
            oss << "_No profiling data recorded._\n";
            return oss.str();
        }

        oss << "## Nested Call Graph\n\n```text\n";
        render_tree_section(oss, snap.merged_roots, snap.peak_bandwidth_gb_s, opts);
        oss << "```\n\n";

        std::vector<const FlatEntry*> visible_flat;
        visible_flat.reserve(snap.flat_entries.size());
        for (const auto& e : snap.flat_entries) {
            if (e.percent_of_total >= opts.min_percent) {
                visible_flat.push_back(&e);
            }
        }

        ExtraCols cols;
        for (const FlatEntry* ep : visible_flat) {
            if (ep->allocs > 0 || ep->frees > 0 || ep->alloc_bytes > 0 || ep->free_bytes > 0) {
                cols.mem = true;
            }
            if (ep->bytes_processed > 0) {
                cols.bw = true;
            }
            if (ep->hw_cycles > 0 || ep->hw_instructions > 0 || ep->hw_cache_misses > 0) {
                cols.hw = true;
            }
        }

        oss << "## Flat Summary\n\n";
        oss << "| Function | Calls | Inclusive | Self | %Total | %Self | Avg | Min | Max |";
        if (cols.mem) oss << " Allocs | Alloc | Net |";
        if (cols.bw)  oss << " Bandwidth |";
        if (cols.hw)  oss << " IPC | Cache Misses | Miss% |";
        oss << "\n|---|---:|---:|---:|---:|---:|---:|---:|---:|";
        if (cols.mem) oss << "---:|---:|---:|";
        if (cols.bw)  oss << "---:|";
        if (cols.hw)  oss << "---:|---:|---:|";
        oss << "\n";

        for (const FlatEntry* ep : visible_flat) {
            const FlatEntry& e = *ep;
            oss << "| `" << detail::escape_markdown_cell(e.name) << "` | " << e.calls << " | "
                << detail::format_duration(static_cast<double>(e.inclusive_ns),
                                           opts.unit, opts.use_unicode)
                << " | "
                << detail::format_duration(static_cast<double>(e.self_ns),
                                           opts.unit, opts.use_unicode)
                << " | " << detail::format_percent(e.percent_of_total) << " | "
                << detail::format_percent(e.percent_self) << " | "
                << detail::format_duration(e.avg_ns(), opts.unit, opts.use_unicode) << " | "
                << detail::format_duration(static_cast<double>(e.min_ns),
                                           opts.unit, opts.use_unicode)
                << " | "
                << detail::format_duration(static_cast<double>(e.max_ns),
                                           opts.unit, opts.use_unicode)
                << " |";
            if (cols.mem) {
                oss << ' ' << e.allocs << " | "
                    << detail::format_bytes(static_cast<double>(e.alloc_bytes)) << " | "
                    << detail::format_signed_bytes(e.net_bytes()) << " |";
            }
            if (cols.bw) {
                oss << ' ' << detail::format_bandwidth(e.bandwidth_gb_s(), snap.peak_bandwidth_gb_s)
                    << " |";
            }
            if (cols.hw) {
                std::ostringstream ipc_ss;
                ipc_ss << std::fixed << std::setprecision(2) << e.ipc();
                oss << ' ' << (e.hw_cycles > 0 ? ipc_ss.str() : "-") << " | "
                    << detail::format_compact_u64(e.hw_cache_misses) << " | "
                    << (e.hw_cache_refs > 0 ? detail::format_percent(e.cache_miss_rate_percent())
                                            : "-")
                    << " |";
            }
            oss << "\n";
        }
        return oss.str();
    }

    std::string report_csv(const ReportOptions& opts = {}) const {
        detail::InternalAllocGuard guard;
        const Snapshot snap = snapshot(opts.sort_by);
        std::ostringstream oss;
        oss << "name,calls,recursive_calls,inclusive_ns,self_ns,percent_total,percent_self,"
               "avg_ns,min_ns,max_ns,allocs,alloc_bytes,free_bytes,net_bytes,"
               "bytes_processed,bandwidth_gb_s,hw_cycles,hw_instructions,"
               "hw_cache_refs,hw_cache_misses,hw_branch_misses\n";
        oss << std::fixed << std::setprecision(6);
        for (const auto& e : snap.flat_entries) {
            if (e.percent_of_total < opts.min_percent) {
                continue;
            }
            oss << detail::escape_csv(e.name) << ','
                << e.calls << ','
                << e.recursive_calls << ','
                << e.inclusive_ns << ','
                << e.self_ns << ','
                << e.percent_of_total << ','
                << e.percent_self << ','
                << e.avg_ns() << ','
                << e.min_ns << ','
                << e.max_ns << ','
                << e.allocs << ','
                << e.alloc_bytes << ','
                << e.free_bytes << ','
                << e.net_bytes() << ','
                << e.bytes_processed << ','
                << e.bandwidth_gb_s() << ','
                << e.hw_cycles << ','
                << e.hw_instructions << ','
                << e.hw_cache_refs << ','
                << e.hw_cache_misses << ','
                << e.hw_branch_misses << '\n';
        }
        return oss.str();
    }

    void dump(std::ostream& os = std::cout, const ReportOptions& opts = {}) const {
        detail::InternalAllocGuard guard;
        os << report(opts);
        os.flush();
    }

    bool dump_to_file(const std::string& filepath, const ReportOptions& opts = {}) const {
        detail::InternalAllocGuard guard;
        std::ofstream ofs(filepath, std::ios::out | std::ios::trunc);
        if (!ofs.is_open()) {
            return false;
        }
        ofs << report(opts);
        return ofs.good();
    }

    // -------------------------------------------------------------------------
    // Opt-in Perfetto / Chrome Trace JSON Export (PROFILING_TRACE_ENABLED)
    // -------------------------------------------------------------------------

    bool export_chrome_trace(std::ostream& os) const {
        detail::InternalAllocGuard guard;
#ifndef PROFILING_TRACE_ENABLED
        os << "{\"traceEvents\":[],\"metadata\":{\"traceEnabled\":false}}\n";
        return false;
#else
        std::uint64_t cur_epoch = 0;
        std::uint64_t origin_ns = 0;
        std::vector<std::shared_ptr<detail::ThreadContext>> contexts;
        {
            std::lock_guard<std::mutex> lock(registry_mutex_);
            cur_epoch = epoch_.load(std::memory_order_acquire);
            origin_ns = session_start_ns_.load(std::memory_order_acquire);
            contexts = threads_;
        }

        const std::ios::fmtflags saved_flags = os.flags();
        const std::streamsize saved_prec = os.precision();

        os << "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n";
        bool first = true;

        auto comma = [&]() {
            if (!first) {
                os << ",\n";
            }
            first = false;
        };

        // Emit thread metadata events so Perfetto / chrome://tracing displays names
        for (const auto& ctx : contexts) {
            comma();
            os << "{\"ph\":\"M\",\"pid\":1,\"tid\":" << (ctx->thread_index + 1)
               << ",\"name\":\"thread_name\",\"args\":{\"name\":\""
               << detail::escape_json(ctx->get_name()) << "\"}}";
        }

        // Emit recorded complete ("X") events using tear-free seqlock slot reads
        os << std::fixed << std::setprecision(3);
        for (const auto& ctx : contexts) {
            const std::uint64_t total_written =
                ctx->trace_buffer.write_count.load(std::memory_order_acquire);
            const std::uint64_t cap = detail::TraceRingBuffer::kCapacity;
            const std::uint64_t count = std::min(total_written, cap);
            const std::uint64_t start_idx = (total_written > cap) ? (total_written - cap) : 0;

            for (std::uint64_t i = 0; i < count; ++i) {
                detail::TraceEvent ev;
                if (!ctx->trace_buffer.read_slot(static_cast<std::size_t>((start_idx + i) % cap), ev)) {
                    continue;
                }
                if (ev.epoch != cur_epoch || ev.name == nullptr) {
                    continue;
                }
                const double ts_us = (ev.start_ns >= origin_ns)
                                         ? static_cast<double>(ev.start_ns - origin_ns) / 1000.0
                                         : 0.0;
                const double dur_us = static_cast<double>(ev.duration_ns) / 1000.0;

                comma();
                os << "{\"name\":\"" << detail::escape_json(ev.name)
                   << "\",\"cat\":\"profile\",\"ph\":\"X\",\"pid\":1,\"tid\":"
                   << (ctx->thread_index + 1)
                   << ",\"ts\":" << ts_us
                   << ",\"dur\":" << dur_us << "}";
            }
        }

        os << "\n]}\n";
        os.flags(saved_flags);
        os.precision(saved_prec);
        return os.good();
#endif
    }

    bool export_chrome_trace(const std::string& filepath) const {
        detail::InternalAllocGuard guard;
#ifndef PROFILING_TRACE_ENABLED
        (void)filepath;
        return false;
#else
        std::ofstream ofs(filepath, std::ios::out | std::ios::trunc);
        if (!ofs.is_open()) {
            return false;
        }
        return export_chrome_trace(ofs);
#endif
    }

    // -------------------------------------------------------------------------
    // Overhead self-calibration (isolated — never pollutes global history)
    // -------------------------------------------------------------------------

    static CalibrationResult measure_overhead(std::size_t iterations = 20000) {
        detail::InternalAllocGuard guard;
        CalibrationResult res;
        res.iterations = iterations;
        if (iterations == 0) {
            return res;
        }

        // Measure raw steady_clock read overhead
        std::uint64_t clock_sink = 0;
        const std::uint64_t c0 = detail::now_ns();
        for (std::size_t i = 0; i < iterations; ++i) {
            clock_sink += detail::now_ns();
        }
        const std::uint64_t c1 = detail::now_ns();
        volatile std::uint64_t prevent_opt = clock_sink;
        (void)prevent_opt;
        res.ns_per_clock_read =
            static_cast<double>(c1 - c0) / static_cast<double>(iterations);

        // Measure exact ThreadContext enter/exit hot-path cost in an isolated context
        // (disable duplicate HW PMU fds so we don't perturb the calling thread's PMU slots)
        detail::ThreadContext isolated(0, 0, /*enable_hw=*/false);
        constexpr detail::StaticString kCalibName("calibration_scope");
        // Warm up node lookup
        isolated.enter_static(kCalibName, 0);
        isolated.exit_scope(0);

        const std::uint64_t s0 = detail::now_ns();
        for (std::size_t i = 0; i < iterations; ++i) {
            isolated.enter_static(kCalibName, 0);
            isolated.exit_scope(0);
        }
        const std::uint64_t s1 = detail::now_ns();
        const detail::CallNode* cal_node = isolated.root.first_child.load(std::memory_order_relaxed);
        volatile std::uint64_t scope_sink =
            cal_node ? cal_node->calls.load(std::memory_order_relaxed) : 0;
        (void)scope_sink;
        res.ns_per_scope =
            static_cast<double>(s1 - s0) / static_cast<double>(iterations);

        return res;
    }

    // STREAM-like device memory bandwidth self-calibration (isolated from global history)
    static BandwidthCalibration measure_memory_bandwidth(
        std::size_t buffer_bytes = 16U * 1024U * 1024U,
        int iterations = 5) {
        detail::InternalAllocGuard guard;
        BandwidthCalibration res;
        res.iterations = std::max(1, iterations);

        const std::size_t elem_count =
            std::max<std::size_t>(1024U, buffer_bytes / sizeof(double));
        res.buffer_bytes = elem_count * sizeof(double);

        std::vector<double> a(elem_count, 1.5);
        std::vector<double> b(elem_count, 2.25);
        std::vector<double> c(elem_count, 0.0);

        constexpr double kScalar = 3.0;
        std::uint64_t best_copy_ns = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t best_triad_ns = std::numeric_limits<std::uint64_t>::max();
        volatile double sink = 0.0;

        // Warmup
        std::memcpy(c.data(), a.data(), res.buffer_bytes);
        sink = c[elem_count / 2];

        for (int it = 0; it < res.iterations; ++it) {
            const std::size_t sample_idx =
                (static_cast<std::size_t>(it) * 131U) % elem_count;

            const std::uint64_t t0 = detail::now_ns();
            std::memcpy(c.data(), a.data(), res.buffer_bytes);
            const std::uint64_t t1 = detail::now_ns();
            sink = c[sample_idx]; // Prevent dead-store elimination of memcpy
            if (t1 > t0 && (t1 - t0) < best_copy_ns) {
                best_copy_ns = t1 - t0;
            }

            const std::uint64_t t2 = detail::now_ns();
            double* cp = c.data();
            const double* ap = a.data();
            const double* bp = b.data();
            for (std::size_t i = 0; i < elem_count; ++i) {
                cp[i] = ap[i] + kScalar * bp[i];
            }
            const std::uint64_t t3 = detail::now_ns();
            sink = c[sample_idx]; // Prevent dead-store elimination of triad loop
            if (t3 > t2 && (t3 - t2) < best_triad_ns) {
                best_triad_ns = t3 - t2;
            }
        }
        (void)sink;

        // Copy moves 2 arrays (read a + write c); Triad moves 3 arrays (read a, read b, write c)
        if (best_copy_ns > 0 && best_copy_ns != std::numeric_limits<std::uint64_t>::max()) {
            res.copy_gb_s =
                (2.0 * static_cast<double>(res.buffer_bytes)) / static_cast<double>(best_copy_ns);
        }
        if (best_triad_ns > 0 && best_triad_ns != std::numeric_limits<std::uint64_t>::max()) {
            res.triad_gb_s =
                (3.0 * static_cast<double>(res.buffer_bytes)) / static_cast<double>(best_triad_ns);
        }
        res.peak_gb_s = std::max(res.copy_gb_s, res.triad_gb_s);
        return res;
    }

    BandwidthCalibration calibrate_bandwidth(
        std::size_t buffer_bytes = 16U * 1024U * 1024U,
        int iterations = 5) {
        const BandwidthCalibration cal = measure_memory_bandwidth(buffer_bytes, iterations);
        set_peak_bandwidth_gb_s(cal.peak_gb_s);
        return cal;
    }

    // -------------------------------------------------------------------------
    // Process-exit auto-dump registration (via std::atexit)
    // -------------------------------------------------------------------------

    void enable_atexit_dump(std::string filepath = "", ReportOptions opts = {}) {
        detail::InternalAllocGuard guard;
        std::lock_guard<std::mutex> lock(atexit_mutex_);
        atexit_filepath_ = std::move(filepath);
        atexit_options_ = opts;
        atexit_active_ = true;
        if (!atexit_registered_) {
            atexit_registered_ = true;
            std::atexit(&Profiler::atexit_handler);
        }
    }

    void disable_atexit_dump() {
        std::lock_guard<std::mutex> lock(atexit_mutex_);
        atexit_active_ = false;
    }

private:
    Profiler()
        : session_start_ns_(detail::now_ns()) {}

    ~Profiler() noexcept {
        detail::g_profiler_destroyed.store(true, std::memory_order_release);
        detail::InternalAllocGuard guard;
        std::lock_guard<std::mutex> lock(registry_mutex_);
        threads_.clear();
    }

    std::shared_ptr<detail::ThreadContext> register_thread() {
        detail::InternalAllocGuard guard;
        std::lock_guard<std::mutex> lock(registry_mutex_);
        const std::uint32_t idx = next_thread_index_++;
        auto ctx = std::make_shared<detail::ThreadContext>(idx, detail::current_os_thread_id());
        threads_.push_back(ctx);
        return ctx;
    }

    static void atexit_handler() noexcept {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return;
        }
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
        try {
#endif
            Profiler& p = Profiler::instance();
            std::string path;
            ReportOptions opts;
            bool active = false;
            {
                std::lock_guard<std::mutex> lock(p.atexit_mutex_);
                active = p.atexit_active_;
                path = p.atexit_filepath_;
                opts = p.atexit_options_;
            }
            if (!active) {
                return;
            }
            if (path.empty()) {
                p.dump(std::cout, opts);
            } else {
                p.dump_to_file(path, opts);
            }
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
        } catch (...) {
            // Never terminate from atexit handler
        }
#endif
    }

    static void collect_children_snapshot(const detail::CallNode* parent,
                                          std::uint64_t cur_epoch,
                                          std::vector<NodeSnapshot>& out) {
        for (const detail::CallNode* c = parent->first_child.load(std::memory_order_acquire);
             c != nullptr;
             c = c->next_sibling) {
            std::vector<NodeSnapshot> child_snaps;
            collect_children_snapshot(c, cur_epoch, child_snaps);

            // Consistent multi-field read via per-node seqlock (bounded retries)
            NodeSnapshot ns;
            std::uint64_t node_epoch = 0;
            bool consistent = false;
            for (int attempt = 0; attempt < 8; ++attempt) {
                const std::uint64_t s1 = c->stats_seq.load(std::memory_order_acquire);
                if ((s1 & 1ULL) != 0) {
                    continue;
                }
                node_epoch = c->epoch.load(std::memory_order_relaxed);
                ns.calls = c->calls.load(std::memory_order_relaxed);
                ns.recursive_calls = c->recursive_calls.load(std::memory_order_relaxed);
                ns.inclusive_ns = c->inclusive_ns.load(std::memory_order_relaxed);
                ns.self_ns = c->self_ns.load(std::memory_order_relaxed);
                ns.total_call_ns = c->total_call_ns.load(std::memory_order_relaxed);
                const std::uint64_t raw_min = c->min_ns.load(std::memory_order_relaxed);
                ns.min_ns = (raw_min == std::numeric_limits<std::uint64_t>::max()) ? 0 : raw_min;
                ns.max_ns = c->max_ns.load(std::memory_order_relaxed);
                ns.bytes_processed = c->bytes_processed.load(std::memory_order_relaxed);
#ifdef PROFILING_MEMORY_ENABLED
                ns.allocs = c->allocs.load(std::memory_order_relaxed);
                ns.frees = c->frees.load(std::memory_order_relaxed);
                ns.alloc_bytes = c->alloc_bytes.load(std::memory_order_relaxed);
                ns.free_bytes = c->free_bytes.load(std::memory_order_relaxed);
                ns.self_allocs = c->self_allocs.load(std::memory_order_relaxed);
                ns.self_alloc_bytes = c->self_alloc_bytes.load(std::memory_order_relaxed);
#endif
#ifdef PROFILING_HW_COUNTERS_ENABLED
                ns.hw_cycles = c->hw_cycles.load(std::memory_order_relaxed);
                ns.hw_instructions = c->hw_instructions.load(std::memory_order_relaxed);
                ns.hw_cache_refs = c->hw_cache_refs.load(std::memory_order_relaxed);
                ns.hw_cache_misses = c->hw_cache_misses.load(std::memory_order_relaxed);
                ns.hw_branch_misses = c->hw_branch_misses.load(std::memory_order_relaxed);
#endif
                std::atomic_thread_fence(std::memory_order_acquire);
                const std::uint64_t s2 = c->stats_seq.load(std::memory_order_acquire);
                if (s1 == s2) {
                    consistent = true;
                    break;
                }
            }

            const std::uint64_t calls = (consistent && node_epoch == cur_epoch) ? ns.calls : 0;
            if (calls > 0) {
                ns.name.assign(c->name.data(), c->name.size());
                ns.children = std::move(child_snaps);
                out.push_back(std::move(ns));
            } else if (!child_snaps.empty()) {
                // Promote active children if an outer scope began before reset()
                merge_trees(out, child_snaps);
            }
        }
    }

    static void compute_percentages(std::vector<NodeSnapshot>& nodes,
                                    std::uint64_t total_ns,
                                    std::uint64_t parent_ns) {
        for (auto& n : nodes) {
            n.percent_of_total =
                total_ns > 0
                    ? 100.0 * static_cast<double>(n.inclusive_ns) / static_cast<double>(total_ns)
                    : 0.0;
            n.percent_of_parent =
                parent_ns > 0
                    ? 100.0 * static_cast<double>(n.inclusive_ns) / static_cast<double>(parent_ns)
                    : 0.0;
            compute_percentages(n.children, total_ns, n.inclusive_ns);
        }
    }

    static void sort_tree(std::vector<NodeSnapshot>& nodes, SortBy sort_by) {
        std::sort(nodes.begin(), nodes.end(),
                  [sort_by](const NodeSnapshot& a, const NodeSnapshot& b) {
                      return detail::compare_metric(a, b, sort_by);
                  });
        for (auto& n : nodes) {
            sort_tree(n.children, sort_by);
        }
    }

    static void merge_trees(std::vector<NodeSnapshot>& dst,
                            const std::vector<NodeSnapshot>& src) {
        for (const auto& s : src) {
            auto it = std::find_if(dst.begin(), dst.end(),
                                   [&](const NodeSnapshot& d) { return d.name == s.name; });
            if (it == dst.end()) {
                dst.push_back(s);
            } else {
                it->calls += s.calls;
                it->recursive_calls += s.recursive_calls;
                it->inclusive_ns += s.inclusive_ns;
                it->self_ns += s.self_ns;
                it->total_call_ns += s.total_call_ns;
                it->min_ns = std::min(it->min_ns, s.min_ns);
                it->max_ns = std::max(it->max_ns, s.max_ns);
                it->bytes_processed += s.bytes_processed;
                it->allocs += s.allocs;
                it->frees += s.frees;
                it->alloc_bytes += s.alloc_bytes;
                it->free_bytes += s.free_bytes;
                it->self_allocs += s.self_allocs;
                it->self_alloc_bytes += s.self_alloc_bytes;
                it->hw_cycles += s.hw_cycles;
                it->hw_instructions += s.hw_instructions;
                it->hw_cache_refs += s.hw_cache_refs;
                it->hw_cache_misses += s.hw_cache_misses;
                it->hw_branch_misses += s.hw_branch_misses;
                merge_trees(it->children, s.children);
            }
        }
    }

    static void accumulate_flat(const std::vector<NodeSnapshot>& nodes,
                                std::unordered_map<std::string, FlatEntry>& flat_map) {
        for (const auto& n : nodes) {
            auto it = flat_map.find(n.name);
            if (it == flat_map.end()) {
                FlatEntry e;
                e.name = n.name;
                e.calls = n.calls;
                e.recursive_calls = n.recursive_calls;
                e.inclusive_ns = n.inclusive_ns;
                e.self_ns = n.self_ns;
                e.total_call_ns = n.total_call_ns;
                e.min_ns = n.min_ns;
                e.max_ns = n.max_ns;
                e.bytes_processed = n.bytes_processed;
                e.allocs = n.allocs;
                e.frees = n.frees;
                e.alloc_bytes = n.alloc_bytes;
                e.free_bytes = n.free_bytes;
                e.self_allocs = n.self_allocs;
                e.self_alloc_bytes = n.self_alloc_bytes;
                e.hw_cycles = n.hw_cycles;
                e.hw_instructions = n.hw_instructions;
                e.hw_cache_refs = n.hw_cache_refs;
                e.hw_cache_misses = n.hw_cache_misses;
                e.hw_branch_misses = n.hw_branch_misses;
                flat_map.emplace(n.name, std::move(e));
            } else {
                FlatEntry& e = it->second;
                e.calls += n.calls;
                e.recursive_calls += n.recursive_calls;
                e.inclusive_ns += n.inclusive_ns;
                e.self_ns += n.self_ns;
                e.total_call_ns += n.total_call_ns;
                e.min_ns = std::min(e.min_ns, n.min_ns);
                e.max_ns = std::max(e.max_ns, n.max_ns);
                e.bytes_processed += n.bytes_processed;
                e.allocs += n.allocs;
                e.frees += n.frees;
                e.alloc_bytes += n.alloc_bytes;
                e.free_bytes += n.free_bytes;
                e.self_allocs += n.self_allocs;
                e.self_alloc_bytes += n.self_alloc_bytes;
                e.hw_cycles += n.hw_cycles;
                e.hw_instructions += n.hw_instructions;
                e.hw_cache_refs += n.hw_cache_refs;
                e.hw_cache_misses += n.hw_cache_misses;
                e.hw_branch_misses += n.hw_branch_misses;
            }
            accumulate_flat(n.children, flat_map);
        }
    }

    struct ExtraCols {
        bool mem = false;
        bool bw = false;
        bool hw = false;
    };

    template <typename Range>
    static ExtraCols detect_extra_cols(const Range& entries) noexcept {
        ExtraCols cols;
        for (const auto& e : entries) {
            if (e.allocs > 0 || e.frees > 0 || e.alloc_bytes > 0 || e.free_bytes > 0) {
                cols.mem = true;
            }
            if (e.bytes_processed > 0) {
                cols.bw = true;
            }
            if (e.hw_cycles > 0 || e.hw_instructions > 0 || e.hw_cache_misses > 0) {
                cols.hw = true;
            }
        }
        return cols;
    }

    static const char* sort_label(SortBy sort_by) noexcept {
        switch (sort_by) {
            case SortBy::InclusiveTime: return "Inclusive Time";
            case SortBy::SelfTime:      return "Self Time";
            case SortBy::Calls:         return "Calls";
            case SortBy::AvgTime:       return "Avg Time";
            case SortBy::MaxTime:       return "Max Time";
            case SortBy::Name:          return "Name";
            case SortBy::AllocBytes:    return "Allocated Bytes";
            case SortBy::Bandwidth:     return "Bandwidth (GB/s)";
            case SortBy::CacheMisses:   return "Cache Misses";
        }
        return "Inclusive Time";
    }

    static void render_header(std::ostringstream& oss, const Snapshot& snap,
                              const ReportOptions& opts) {
        const std::string sep(104, '=');
        oss << sep << '\n';
        oss << " PROFILER REPORT  |  Threads: " << snap.threads.size()
            << "  |  Wall: "
            << detail::format_duration(static_cast<double>(snap.wall_time_ns),
                                       opts.unit, opts.use_unicode)
            << "  |  Profiled: "
            << detail::format_duration(static_cast<double>(snap.total_profiled_ns),
                                       opts.unit, opts.use_unicode);
        if (snap.wall_time_ns > 0 && snap.threads.size() > 1) {
            const double util = static_cast<double>(snap.total_profiled_ns) /
                                static_cast<double>(snap.wall_time_ns);
            oss << " (" << std::fixed << std::setprecision(2) << util << "x)";
        }
        oss << '\n';
        if (snap.process_memory.rss_bytes > 0 || snap.process_memory.peak_rss_bytes > 0 ||
            snap.peak_bandwidth_gb_s > 0.0) {
            oss << " ";
            bool need_sep = false;
            if (snap.process_memory.rss_bytes > 0 || snap.process_memory.peak_rss_bytes > 0) {
                oss << "RSS: "
                    << detail::format_bytes(static_cast<double>(snap.process_memory.rss_bytes))
                    << " (Peak: "
                    << detail::format_bytes(static_cast<double>(snap.process_memory.peak_rss_bytes))
                    << ")";
                need_sep = true;
            }
            if (snap.peak_bandwidth_gb_s > 0.0) {
                if (need_sep) oss << "  |  ";
                oss << "Peak BW: " << std::fixed << std::setprecision(2)
                    << snap.peak_bandwidth_gb_s << " GB/s";
            }
            oss << '\n';
        }
        oss << sep << '\n';
    }

    struct TreeRow {
        std::string label;
        const NodeSnapshot* node = nullptr;
    };

    static void flatten_tree_rows(const std::vector<NodeSnapshot>& nodes,
                                  const std::string& prefix,
                                  int depth,
                                  const ReportOptions& opts,
                                  std::vector<TreeRow>& rows) {
        if (opts.max_depth >= 0 && depth > opts.max_depth) {
            return;
        }

        // Collect visible indices first so last-sibling connector is accurate after filtering
        std::vector<std::size_t> visible;
        visible.reserve(nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].percent_of_total >= opts.min_percent) {
                visible.push_back(i);
            }
        }

        for (std::size_t vi = 0; vi < visible.size(); ++vi) {
            const NodeSnapshot& n = nodes[visible[vi]];
            const bool is_last = (vi + 1 == visible.size());

            std::string label;
            if (depth == 0) {
                label = n.name;
            } else {
                const char* branch = opts.use_unicode
                                         ? (is_last ? "\xE2\x94\x94\xE2\x94\x80 "
                                                    : "\xE2\x94\x9C\xE2\x94\x80 ")
                                         : (is_last ? "\\- " : "|- ");
                label = prefix + branch + n.name;
            }
            if (n.recursive_calls > 0) {
                label += " [rec]";
            }

            rows.push_back(TreeRow{std::move(label), &n});

            std::string child_prefix = prefix;
            if (depth > 0) {
                child_prefix += opts.use_unicode
                                    ? (is_last ? "   " : "\xE2\x94\x82  ")
                                    : (is_last ? "   " : "|  ");
            }
            flatten_tree_rows(n.children, child_prefix, depth + 1, opts, rows);
        }
    }

    static void render_tree_section(std::ostringstream& oss,
                                    const std::vector<NodeSnapshot>& roots,
                                    double peak_bw_gb_s,
                                    const ReportOptions& opts) {
        std::vector<TreeRow> rows;
        flatten_tree_rows(roots, "", 0, opts, rows);

        if (rows.empty()) {
            oss << "(All entries filtered out by min_percent threshold.)\n";
            return;
        }

        ExtraCols cols;
        std::size_t name_col = 28;
        for (const auto& r : rows) {
            name_col = std::max(name_col, detail::utf8_display_width(r.label) + 2);
            const NodeSnapshot& n = *r.node;
            if (n.allocs > 0 || n.frees > 0 || n.alloc_bytes > 0 || n.free_bytes > 0) {
                cols.mem = true;
            }
            if (n.bytes_processed > 0) {
                cols.bw = true;
            }
            if (n.hw_cycles > 0 || n.hw_instructions > 0 || n.hw_cache_misses > 0) {
                cols.hw = true;
            }
        }
        name_col = std::min<std::size_t>(name_col, 64);

        const std::size_t bw_col = peak_bw_gb_s > 0.0 ? 18 : 13;
        const std::size_t bar_col =
            opts.show_bars ? static_cast<std::size_t>(std::max(0, opts.bar_width)) + 4 : 0;

        oss << detail::pad_right_utf8("Scope", name_col)
            << detail::pad_left_utf8("Calls", 9)
            << detail::pad_left_utf8("Incl.", 12)
            << detail::pad_left_utf8("Self", 12)
            << detail::pad_left_utf8("%Total", 9)
            << detail::pad_left_utf8("%Parent", 9)
            << detail::pad_left_utf8("Avg", 12)
            << detail::pad_left_utf8("Min", 12)
            << detail::pad_left_utf8("Max", 12);
        if (cols.mem) {
            oss << detail::pad_left_utf8("Allocs", 9)
                << detail::pad_left_utf8("Alloc", 12)
                << detail::pad_left_utf8("Net", 12);
        }
        if (cols.bw) {
            oss << detail::pad_left_utf8("BW", bw_col);
        }
        if (cols.hw) {
            oss << detail::pad_left_utf8("IPC", 7)
                << detail::pad_left_utf8("CacheMiss", 11)
                << detail::pad_left_utf8("Miss%", 8);
        }
        if (opts.show_bars) {
            oss << "  Graph";
        }
        oss << '\n';

        std::size_t line_w = name_col + 9 + 12 + 12 + 9 + 9 + 12 + 12 + 12 + bar_col;
        if (cols.mem) line_w += 9 + 12 + 12;
        if (cols.bw)  line_w += bw_col;
        if (cols.hw)  line_w += 7 + 11 + 8;
        oss << std::string(line_w, '-') << '\n';

        for (const auto& r : rows) {
            const NodeSnapshot& n = *r.node;
            oss << detail::pad_right_utf8(r.label, name_col)
                << detail::pad_left_utf8(std::to_string(n.calls), 9)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(n.inclusive_ns),
                                               opts.unit, opts.use_unicode),
                       12)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(n.self_ns),
                                               opts.unit, opts.use_unicode),
                       12)
                << detail::pad_left_utf8(detail::format_percent(n.percent_of_total), 9)
                << detail::pad_left_utf8(detail::format_percent(n.percent_of_parent), 9)
                << detail::pad_left_utf8(
                       detail::format_duration(n.avg_ns(), opts.unit, opts.use_unicode), 12)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(n.min_ns),
                                               opts.unit, opts.use_unicode),
                       12)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(n.max_ns),
                                               opts.unit, opts.use_unicode),
                       12);
            if (cols.mem) {
                oss << detail::pad_left_utf8(std::to_string(n.allocs), 9)
                    << detail::pad_left_utf8(
                           detail::format_bytes(static_cast<double>(n.alloc_bytes)), 12)
                    << detail::pad_left_utf8(detail::format_signed_bytes(n.net_bytes()), 12);
            }
            if (cols.bw) {
                oss << detail::pad_left_utf8(
                       detail::format_bandwidth(n.bandwidth_gb_s(), peak_bw_gb_s), bw_col);
            }
            if (cols.hw) {
                std::ostringstream ipc_ss;
                ipc_ss << std::fixed << std::setprecision(2) << n.ipc();
                oss << detail::pad_left_utf8(n.hw_cycles > 0 ? ipc_ss.str() : "-", 7)
                    << detail::pad_left_utf8(detail::format_compact_u64(n.hw_cache_misses), 11)
                    << detail::pad_left_utf8(
                           n.hw_cache_refs > 0
                               ? detail::format_percent(n.cache_miss_rate_percent())
                               : "-",
                           8);
            }
            if (opts.show_bars) {
                oss << "  " << detail::make_bar(n.percent_of_total, opts.bar_width, opts.use_unicode);
            }
            oss << '\n';
        }
    }

    static void render_flat_section(std::ostringstream& oss,
                                    const std::vector<FlatEntry>& entries,
                                    double peak_bw_gb_s,
                                    const ReportOptions& opts) {
        std::size_t name_col = 28;
        std::size_t visible_count = 0;
        ExtraCols cols;
        for (const auto& e : entries) {
            if (e.percent_of_total < opts.min_percent) {
                continue;
            }
            ++visible_count;
            std::size_t w = detail::utf8_display_width(e.name) + (e.recursive_calls > 0 ? 6 : 0);
            name_col = std::max(name_col, w + 2);
            if (e.allocs > 0 || e.frees > 0 || e.alloc_bytes > 0 || e.free_bytes > 0) {
                cols.mem = true;
            }
            if (e.bytes_processed > 0) {
                cols.bw = true;
            }
            if (e.hw_cycles > 0 || e.hw_instructions > 0 || e.hw_cache_misses > 0) {
                cols.hw = true;
            }
        }

        if (visible_count == 0) {
            oss << "(All entries filtered out by min_percent threshold.)\n";
            return;
        }

        name_col = std::min<std::size_t>(name_col, 64);
        const std::size_t bw_col = peak_bw_gb_s > 0.0 ? 18 : 13;

        oss << detail::pad_right_utf8("Function", name_col)
            << detail::pad_left_utf8("Calls", 9)
            << detail::pad_left_utf8("Incl.", 12)
            << detail::pad_left_utf8("Self", 12)
            << detail::pad_left_utf8("%Total", 9)
            << detail::pad_left_utf8("%Self", 9)
            << detail::pad_left_utf8("Avg", 12)
            << detail::pad_left_utf8("Min", 12)
            << detail::pad_left_utf8("Max", 12);
        if (cols.mem) {
            oss << detail::pad_left_utf8("Allocs", 9)
                << detail::pad_left_utf8("Alloc", 12)
                << detail::pad_left_utf8("Net", 12);
        }
        if (cols.bw) {
            oss << detail::pad_left_utf8("BW", bw_col);
        }
        if (cols.hw) {
            oss << detail::pad_left_utf8("IPC", 7)
                << detail::pad_left_utf8("CacheMiss", 11)
                << detail::pad_left_utf8("Miss%", 8);
        }
        oss << '\n';

        std::size_t line_w = name_col + 9 + 12 + 12 + 9 + 9 + 12 + 12 + 12;
        if (cols.mem) line_w += 9 + 12 + 12;
        if (cols.bw)  line_w += bw_col;
        if (cols.hw)  line_w += 7 + 11 + 8;
        oss << std::string(line_w, '-') << '\n';

        for (const auto& e : entries) {
            if (e.percent_of_total < opts.min_percent) {
                continue;
            }
            std::string label = e.name;
            if (e.recursive_calls > 0) {
                label += " [rec]";
            }
            oss << detail::pad_right_utf8(label, name_col)
                << detail::pad_left_utf8(std::to_string(e.calls), 9)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(e.inclusive_ns),
                                               opts.unit, opts.use_unicode),
                       12)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(e.self_ns),
                                               opts.unit, opts.use_unicode),
                       12)
                << detail::pad_left_utf8(detail::format_percent(e.percent_of_total), 9)
                << detail::pad_left_utf8(detail::format_percent(e.percent_self), 9)
                << detail::pad_left_utf8(
                       detail::format_duration(e.avg_ns(), opts.unit, opts.use_unicode), 12)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(e.min_ns),
                                               opts.unit, opts.use_unicode),
                       12)
                << detail::pad_left_utf8(
                       detail::format_duration(static_cast<double>(e.max_ns),
                                               opts.unit, opts.use_unicode),
                       12);
            if (cols.mem) {
                oss << detail::pad_left_utf8(std::to_string(e.allocs), 9)
                    << detail::pad_left_utf8(
                           detail::format_bytes(static_cast<double>(e.alloc_bytes)), 12)
                    << detail::pad_left_utf8(detail::format_signed_bytes(e.net_bytes()), 12);
            }
            if (cols.bw) {
                oss << detail::pad_left_utf8(
                       detail::format_bandwidth(e.bandwidth_gb_s(), peak_bw_gb_s), bw_col);
            }
            if (cols.hw) {
                std::ostringstream ipc_ss;
                ipc_ss << std::fixed << std::setprecision(2) << e.ipc();
                oss << detail::pad_left_utf8(e.hw_cycles > 0 ? ipc_ss.str() : "-", 7)
                    << detail::pad_left_utf8(detail::format_compact_u64(e.hw_cache_misses), 11)
                    << detail::pad_left_utf8(
                           e.hw_cache_refs > 0
                               ? detail::format_percent(e.cache_miss_rate_percent())
                               : "-",
                           8);
            }
            oss << '\n';
        }
    }

    std::atomic<bool> enabled_{true};
    std::atomic<std::uint64_t> epoch_{0};
    std::atomic<std::uint64_t> session_start_ns_{0};
    std::atomic<double> peak_bandwidth_gb_s_{0.0};

    mutable std::mutex registry_mutex_;
    std::vector<std::shared_ptr<detail::ThreadContext>> threads_;
    std::uint32_t next_thread_index_ = 0;

    mutable std::mutex atexit_mutex_;
    bool atexit_registered_ = false;
    bool atexit_active_ = false;
    std::string atexit_filepath_;
    ReportOptions atexit_options_;
};

// =============================================================================
// RAII Scoped Timer & Auto-Dump Guard
// =============================================================================

class ScopedTimer {
public:
    explicit ScopedTimer(detail::StaticString name) {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return;
        }
        Profiler& p = Profiler::instance();
        if (!p.is_enabled()) {
            return;
        }
        ctx_ = p.thread_context();
        if (ctx_ != nullptr) {
            ctx_->enter_static(name, p.current_epoch());
        }
    }

    explicit ScopedTimer(std::string_view name, std::uint64_t initial_bytes = 0) {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return;
        }
        Profiler& p = Profiler::instance();
        if (!p.is_enabled()) {
            return;
        }
        ctx_ = p.thread_context();
        if (ctx_ != nullptr) {
            ctx_->enter_view(name, p.current_epoch());
            if (initial_bytes > 0) {
                ctx_->add_bytes(initial_bytes);
            }
        }
    }

    explicit ScopedTimer(const char* name, std::uint64_t initial_bytes = 0)
        : ScopedTimer(name ? std::string_view(name) : std::string_view("<null>"), initial_bytes) {}

    ~ScopedTimer() noexcept {
        if (ctx_ != nullptr && !detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            ctx_->exit_scope(Profiler::instance().current_epoch());
        }
    }

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;
    ScopedTimer(ScopedTimer&&) = delete;
    ScopedTimer& operator=(ScopedTimer&&) = delete;

private:
    detail::ThreadContext* ctx_ = nullptr;
};

class AutoDumpGuard {
public:
    explicit AutoDumpGuard(std::ostream& os = std::cout, ReportOptions opts = {})
        : os_(&os), opts_(opts) {}

    explicit AutoDumpGuard(std::string filepath, ReportOptions opts = {})
        : filepath_(std::move(filepath)), opts_(opts) {}

    explicit AutoDumpGuard(const char* filepath, ReportOptions opts = {})
        : filepath_(filepath ? filepath : ""), opts_(opts) {}

    ~AutoDumpGuard() noexcept {
        if (detail::g_profiler_destroyed.load(std::memory_order_acquire)) {
            return;
        }
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
        try {
#endif
            if (!filepath_.empty()) {
                Profiler::instance().dump_to_file(filepath_, opts_);
            } else if (os_ != nullptr) {
                Profiler::instance().dump(*os_, opts_);
            }
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
        } catch (...) {
            // Never throw from destructor
        }
#endif
    }

    AutoDumpGuard(const AutoDumpGuard&) = delete;
    AutoDumpGuard& operator=(const AutoDumpGuard&) = delete;
    AutoDumpGuard(AutoDumpGuard&&) = delete;
    AutoDumpGuard& operator=(AutoDumpGuard&&) = delete;

private:
    std::ostream* os_ = nullptr;
    std::string filepath_;
    ReportOptions opts_;
};

// =============================================================================
// Convenience Free Functions
// =============================================================================

inline void reset() { Profiler::instance().reset(); }
inline void set_enabled(bool enabled) noexcept { Profiler::instance().set_enabled(enabled); }
inline bool is_enabled() noexcept { return Profiler::instance().is_enabled(); }
inline void set_thread_name(std::string_view name) { Profiler::instance().set_thread_name(name); }
inline Snapshot snapshot(SortBy sort_by = SortBy::InclusiveTime) {
    return Profiler::instance().snapshot(sort_by);
}
inline std::string report(const ReportOptions& opts = {}) {
    return Profiler::instance().report(opts);
}
inline std::string report_tree(const ReportOptions& opts = {}) {
    return Profiler::instance().report_tree(opts);
}
inline std::string report_flat(const ReportOptions& opts = {}) {
    return Profiler::instance().report_flat(opts);
}
inline std::string report_markdown(const ReportOptions& opts = {}) {
    return Profiler::instance().report_markdown(opts);
}
inline std::string report_csv(const ReportOptions& opts = {}) {
    return Profiler::instance().report_csv(opts);
}
inline void dump(std::ostream& os = std::cout, const ReportOptions& opts = {}) {
    Profiler::instance().dump(os, opts);
}
inline bool dump_to_file(const std::string& filepath, const ReportOptions& opts = {}) {
    return Profiler::instance().dump_to_file(filepath, opts);
}
inline bool export_chrome_trace(std::ostream& os) {
    return Profiler::instance().export_chrome_trace(os);
}
inline bool export_chrome_trace(const std::string& filepath) {
    return Profiler::instance().export_chrome_trace(filepath);
}
inline CalibrationResult measure_overhead(std::size_t iterations = 20000) {
    return Profiler::measure_overhead(iterations);
}
inline BandwidthCalibration measure_memory_bandwidth(
    std::size_t buffer_bytes = 16U * 1024U * 1024U,
    int iterations = 5) {
    return Profiler::measure_memory_bandwidth(buffer_bytes, iterations);
}
inline BandwidthCalibration calibrate_bandwidth(
    std::size_t buffer_bytes = 16U * 1024U * 1024U,
    int iterations = 5) {
    return Profiler::instance().calibrate_bandwidth(buffer_bytes, iterations);
}
inline void set_peak_bandwidth_gb_s(double gb_s) noexcept {
    Profiler::instance().set_peak_bandwidth_gb_s(gb_s);
}
inline double peak_bandwidth_gb_s() noexcept {
    return Profiler::instance().peak_bandwidth_gb_s();
}
inline void add_bytes(std::uint64_t num_bytes) {
    Profiler::instance().add_bytes_to_current_scope(num_bytes);
}
inline ProcessMemoryInfo current_process_memory() noexcept {
    return detail::query_process_memory();
}
inline void record_alloc(std::size_t bytes) noexcept {
    detail::record_alloc(bytes);
}
inline void record_free(std::size_t bytes) noexcept {
    detail::record_free(bytes);
}
inline bool is_hw_counters_available() {
    return Profiler::instance().is_hw_counters_available();
}
inline void enable_atexit_dump(std::string filepath = "", ReportOptions opts = {}) {
    Profiler::instance().enable_atexit_dump(std::move(filepath), opts);
}
inline void disable_atexit_dump() {
    Profiler::instance().disable_atexit_dump();
}

} // namespace profiler

// =============================================================================
// Instrumentation Macros (Zero-overhead when PROFILING_ENABLED is not defined)
// =============================================================================

#define PROFILER_DETAIL_CONCAT_IMPL(a, b) a##b
#define PROFILER_DETAIL_CONCAT(a, b) PROFILER_DETAIL_CONCAT_IMPL(a, b)

#ifdef __COUNTER__
#define PROFILER_DETAIL_UNIQUE_NAME(prefix) PROFILER_DETAIL_CONCAT(prefix, __COUNTER__)
#else
#define PROFILER_DETAIL_UNIQUE_NAME(prefix) PROFILER_DETAIL_CONCAT(prefix, __LINE__)
#endif

#if defined(PROFILING_USE_PRETTY_FUNCTION)
    #if defined(_MSC_VER)
        #define PROFILER_DETAIL_FUNC_NAME __FUNCSIG__
    #elif defined(__GNUC__) || defined(__clang__)
        #define PROFILER_DETAIL_FUNC_NAME __PRETTY_FUNCTION__
    #else
        #define PROFILER_DETAIL_FUNC_NAME __func__
    #endif
#else
    #define PROFILER_DETAIL_FUNC_NAME __func__
#endif

#ifdef PROFILING_ENABLED

    #define PROFILE_FUNCTION()                                                              \
        ::profiler::ScopedTimer PROFILER_DETAIL_UNIQUE_NAME(_profiler_fn_scope_)(           \
            ::profiler::detail::StaticString(PROFILER_DETAIL_FUNC_NAME))

    #define PROFILE_SCOPE(name)                                                             \
        ::profiler::ScopedTimer PROFILER_DETAIL_UNIQUE_NAME(_profiler_named_scope_)(name)

    #define PROFILE_BYTES(num_bytes)                                                        \
        ::profiler::add_bytes(static_cast<std::uint64_t>(num_bytes))

    #define PROFILE_SCOPE_BYTES(name, num_bytes)                                            \
        ::profiler::ScopedTimer PROFILER_DETAIL_UNIQUE_NAME(_profiler_bw_scope_)(           \
            name, static_cast<std::uint64_t>(num_bytes))

    #define PROFILE_THREAD(name)                                                            \
        ::profiler::set_thread_name(name)

    #define PROFILE_DUMP_ON_EXIT(...)                                                       \
        ::profiler::AutoDumpGuard PROFILER_DETAIL_UNIQUE_NAME(_profiler_auto_dump_)(__VA_ARGS__)

    #define PROFILE_RESET()                                                                 \
        ::profiler::reset()

    #define PROFILE_SET_ENABLED(flag)                                                       \
        ::profiler::set_enabled(flag)

#else

    #define PROFILE_FUNCTION()                   ((void)0)
    #define PROFILE_SCOPE(name)                  ((void)0)
    #define PROFILE_BYTES(num_bytes)             ((void)0)
    #define PROFILE_SCOPE_BYTES(name, num_bytes) ((void)0)
    #define PROFILE_THREAD(name)                 ((void)0)
    #define PROFILE_DUMP_ON_EXIT(...)            ((void)0)
    #define PROFILE_RESET()                      ((void)0)
    #define PROFILE_SET_ENABLED(flag)            ((void)0)

#endif

#if defined(PROFILING_ENABLED) && defined(PROFILING_MEMORY_ENABLED)
    #define PROFILE_ALLOC(bytes) ::profiler::record_alloc(static_cast<std::size_t>(bytes))
    #define PROFILE_FREE(bytes)  ::profiler::record_free(static_cast<std::size_t>(bytes))
#else
    #define PROFILE_ALLOC(bytes) ((void)0)
    #define PROFILE_FREE(bytes)  ((void)0)
#endif

// =============================================================================
// Optional Global operator new / delete Hooks
// =============================================================================
// Define PROFILING_MEMORY_ENABLED and PROFILING_DEFINE_GLOBAL_NEW_DELETE in
// EXACTLY ONE .cpp translation unit (e.g., main.cpp) to automatically track
// all C++ heap allocations per profiled scope.
// =============================================================================

#if defined(PROFILING_MEMORY_ENABLED) && defined(PROFILING_DEFINE_GLOBAL_NEW_DELETE)

namespace profiler {
namespace detail {

inline void* hooked_alloc(std::size_t size) {
    const std::size_t alloc_sz = (size == 0) ? 1U : size;
    for (;;) {
        void* ptr = std::malloc(alloc_sz);
        if (ptr != nullptr) {
            record_alloc(usable_alloc_size_or(ptr, size));
            return ptr;
        }
        std::new_handler handler = std::get_new_handler();
        if (handler != nullptr) {
            handler();
        } else {
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
            throw std::bad_alloc();
#else
            std::abort();
#endif
        }
    }
}

inline void* hooked_alloc_nothrow(std::size_t size) noexcept {
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
    try {
        return hooked_alloc(size);
    } catch (...) {
        return nullptr;
    }
#else
    const std::size_t alloc_sz = (size == 0) ? 1U : size;
    for (;;) {
        void* ptr = std::malloc(alloc_sz);
        if (ptr != nullptr) {
            record_alloc(usable_alloc_size_or(ptr, size));
            return ptr;
        }
        std::new_handler handler = std::get_new_handler();
        if (handler != nullptr) {
            handler();
        } else {
            return nullptr;
        }
    }
#endif
}

inline void* hooked_aligned_alloc(std::size_t size, std::size_t align) {
    const std::size_t alloc_sz = (size == 0) ? 1U : size;
    for (;;) {
        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(alloc_sz, align);
#else
        const std::size_t eff_align = (align < sizeof(void*)) ? sizeof(void*) : align;
        if (posix_memalign(&ptr, eff_align, alloc_sz) != 0) {
            ptr = nullptr;
        }
#endif
        if (ptr != nullptr) {
            record_alloc(usable_aligned_alloc_size_or(ptr, align, size));
            return ptr;
        }
        std::new_handler handler = std::get_new_handler();
        if (handler != nullptr) {
            handler();
        } else {
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
            throw std::bad_alloc();
#else
            std::abort();
#endif
        }
    }
}

inline void* hooked_aligned_alloc_nothrow(std::size_t size, std::size_t align) noexcept {
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
    try {
        return hooked_aligned_alloc(size, align);
    } catch (...) {
        return nullptr;
    }
#else
    const std::size_t alloc_sz = (size == 0) ? 1U : size;
    for (;;) {
        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(alloc_sz, align);
#else
        const std::size_t eff_align = (align < sizeof(void*)) ? sizeof(void*) : align;
        if (posix_memalign(&ptr, eff_align, alloc_sz) != 0) {
            ptr = nullptr;
        }
#endif
        if (ptr != nullptr) {
            record_alloc(usable_aligned_alloc_size_or(ptr, align, size));
            return ptr;
        }
        std::new_handler handler = std::get_new_handler();
        if (handler != nullptr) {
            handler();
        } else {
            return nullptr;
        }
    }
#endif
}

inline void hooked_free(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
    record_free(usable_alloc_size_or(ptr, 0));
    std::free(ptr);
}

inline void hooked_free_sized(void* ptr, std::size_t size) noexcept {
    if (ptr == nullptr) {
        return;
    }
    record_free(usable_alloc_size_or(ptr, size));
    std::free(ptr);
}

inline void hooked_aligned_free(void* ptr, std::size_t align) noexcept {
    if (ptr == nullptr) {
        return;
    }
    record_free(usable_aligned_alloc_size_or(ptr, align, 0));
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline void hooked_aligned_free_sized(void* ptr, std::size_t size, std::size_t align) noexcept {
    if (ptr == nullptr) {
        return;
    }
    record_free(usable_aligned_alloc_size_or(ptr, align, size));
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace detail
} // namespace profiler

void* operator new(std::size_t size) {
    return ::profiler::detail::hooked_alloc(size);
}
void* operator new[](std::size_t size) {
    return ::profiler::detail::hooked_alloc(size);
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return ::profiler::detail::hooked_alloc_nothrow(size);
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return ::profiler::detail::hooked_alloc_nothrow(size);
}
void operator delete(void* ptr) noexcept {
    ::profiler::detail::hooked_free(ptr);
}
void operator delete[](void* ptr) noexcept {
    ::profiler::detail::hooked_free(ptr);
}
void operator delete(void* ptr, std::size_t size) noexcept {
    ::profiler::detail::hooked_free_sized(ptr, size);
}
void operator delete[](void* ptr, std::size_t size) noexcept {
    ::profiler::detail::hooked_free_sized(ptr, size);
}
void operator delete(void* ptr, const std::nothrow_t&) noexcept {
    ::profiler::detail::hooked_free(ptr);
}
void operator delete[](void* ptr, const std::nothrow_t&) noexcept {
    ::profiler::detail::hooked_free(ptr);
}
void* operator new(std::size_t size, std::align_val_t align) {
    return ::profiler::detail::hooked_aligned_alloc(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align) {
    return ::profiler::detail::hooked_aligned_alloc(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return ::profiler::detail::hooked_aligned_alloc_nothrow(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return ::profiler::detail::hooked_aligned_alloc_nothrow(size, static_cast<std::size_t>(align));
}
void operator delete(void* ptr, std::align_val_t align) noexcept {
    ::profiler::detail::hooked_aligned_free(ptr, static_cast<std::size_t>(align));
}
void operator delete[](void* ptr, std::align_val_t align) noexcept {
    ::profiler::detail::hooked_aligned_free(ptr, static_cast<std::size_t>(align));
}
void operator delete(void* ptr, std::size_t size, std::align_val_t align) noexcept {
    ::profiler::detail::hooked_aligned_free_sized(ptr, size, static_cast<std::size_t>(align));
}
void operator delete[](void* ptr, std::size_t size, std::align_val_t align) noexcept {
    ::profiler::detail::hooked_aligned_free_sized(ptr, size, static_cast<std::size_t>(align));
}
void operator delete(void* ptr, std::align_val_t align, const std::nothrow_t&) noexcept {
    ::profiler::detail::hooked_aligned_free(ptr, static_cast<std::size_t>(align));
}
void operator delete[](void* ptr, std::align_val_t align, const std::nothrow_t&) noexcept {
    ::profiler::detail::hooked_aligned_free(ptr, static_cast<std::size_t>(align));
}

#endif
