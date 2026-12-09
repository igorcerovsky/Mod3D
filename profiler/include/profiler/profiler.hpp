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
//   - Built-in overhead self-calibration helper
//
// Compile-time configuration macros:
//   PROFILING_ENABLED              Enable PROFILE_* instrumentation macros
//   PROFILING_TRACE_ENABLED        Enable fixed-size ring buffer for Chrome/Perfetto JSON trace
//   PROFILING_TRACE_BUFFER_SIZE    Per-thread trace ring buffer capacity (default: 16384)
//   PROFILING_NODE_POOL_BLOCK_SIZE Nodes allocated per pool chunk (default: 256)
//   PROFILING_USE_PRETTY_FUNCTION  Use full function signature in PROFILE_FUNCTION()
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
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef PROFILING_NODE_POOL_BLOCK_SIZE
#define PROFILING_NODE_POOL_BLOCK_SIZE 256
#endif

#ifndef PROFILING_TRACE_BUFFER_SIZE
#define PROFILING_TRACE_BUFFER_SIZE 16384
#endif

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

// =============================================================================
// Report configuration & snapshot data types
// =============================================================================

enum class SortBy {
    InclusiveTime,
    SelfTime,
    Calls,
    AvgTime,
    MaxTime,
    Name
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
    std::vector<NodeSnapshot> children;

    double avg_ns() const noexcept {
        return calls > 0 ? static_cast<double>(total_call_ns) / static_cast<double>(calls) : 0.0;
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

    double avg_ns() const noexcept {
        return calls > 0 ? static_cast<double>(total_call_ns) / static_cast<double>(calls) : 0.0;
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
    std::vector<ThreadSnapshot> threads;
    std::vector<NodeSnapshot> merged_roots;
    std::vector<FlatEntry> flat_entries;
};

struct CalibrationResult {
    double ns_per_scope = 0.0;
    double ns_per_clock_read = 0.0;
    std::size_t iterations = 0;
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

inline std::uint64_t fnv1a_64(std::string_view sv) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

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

    // Per-epoch statistics (single-writer owning thread, multi-reader reporter)
    std::atomic<std::uint64_t> epoch{0};
    std::atomic<std::uint64_t> calls{0};
    std::atomic<std::uint64_t> recursive_calls{0};
    std::atomic<std::uint64_t> inclusive_ns{0};
    std::atomic<std::uint64_t> self_ns{0};
    std::atomic<std::uint64_t> total_call_ns{0};
    std::atomic<std::uint64_t> min_ns{std::numeric_limits<std::uint64_t>::max()};
    std::atomic<std::uint64_t> max_ns{0};

    // Accessed only by owning thread
    std::uint32_t active_depth = 0;

    void reset_stats_for_epoch(std::uint64_t new_epoch) noexcept {
        calls.store(0, std::memory_order_relaxed);
        recursive_calls.store(0, std::memory_order_relaxed);
        inclusive_ns.store(0, std::memory_order_relaxed);
        self_ns.store(0, std::memory_order_relaxed);
        total_call_ns.store(0, std::memory_order_relaxed);
        min_ns.store(std::numeric_limits<std::uint64_t>::max(), std::memory_order_relaxed);
        max_ns.store(0, std::memory_order_relaxed);
        epoch.store(new_epoch, std::memory_order_release);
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

struct TraceRingBuffer {
    static constexpr std::size_t kCapacity = PROFILING_TRACE_BUFFER_SIZE;
    std::unique_ptr<TraceEvent[]> events = std::make_unique<TraceEvent[]>(kCapacity);
    std::atomic<std::uint64_t> write_count{0}; // Monotonically increasing total events written

    void push(const char* name, std::uint64_t start_ns, std::uint64_t dur_ns,
              std::uint32_t depth, std::uint64_t epoch) noexcept {
        const std::uint64_t idx = write_count.load(std::memory_order_relaxed);
        TraceEvent& ev = events[idx % kCapacity];
        ev.name = name;
        ev.start_ns = start_ns;
        ev.duration_ns = dur_ns;
        ev.depth = depth;
        ev.epoch = epoch;
        write_count.store(idx + 1, std::memory_order_release);
    }
};
#endif

struct ActiveFrame {
    CallNode* node = nullptr;
    std::uint64_t start_ns = 0;
    std::uint64_t child_time_ns = 0;
    std::uint64_t start_epoch = 0;
    std::uint32_t depth_on_enter = 0; // node->active_depth BEFORE entering (0 = non-recursive)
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

    ThreadContext(std::uint32_t idx, std::uint64_t os_tid)
        : thread_index(idx),
          os_thread_id(os_tid),
          thread_name("Thread-" + std::to_string(idx)) {
        root.name = "<root>";
        stack.reserve(64);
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
        const ActiveFrame frame = stack.back();
        stack.pop_back();

        CallNode* node = frame.node;
        if (node->active_depth > 0) {
            --node->active_depth;
        }

        const std::uint64_t dt = (end_ns >= frame.start_ns) ? (end_ns - frame.start_ns) : 0;

        // Always propagate elapsed time to the immediate caller frame so its self time stays accurate
        if (!stack.empty()) {
            stack.back().child_time_ns += dt;
        }

        // Discard timing for scopes that started before a reset()
        if (frame.start_epoch != cur_epoch) {
            return;
        }

        if (node->epoch.load(std::memory_order_relaxed) != cur_epoch) {
            node->reset_stats_for_epoch(cur_epoch);
        }

        const std::uint64_t self_dt = (dt >= frame.child_time_ns) ? (dt - frame.child_time_ns) : 0;

        // Single-writer relaxed updates (zero RMW instructions, TSan-clean)
        const std::uint64_t prev_calls = node->calls.load(std::memory_order_relaxed);
        node->calls.store(prev_calls + 1, std::memory_order_relaxed);

        if (frame.depth_on_enter > 0) {
            const std::uint64_t prev_rec = node->recursive_calls.load(std::memory_order_relaxed);
            node->recursive_calls.store(prev_rec + 1, std::memory_order_relaxed);
        } else {
            // Only the outermost invocation adds to inclusive_ns (prevents >100% double-counting)
            const std::uint64_t prev_incl = node->inclusive_ns.load(std::memory_order_relaxed);
            node->inclusive_ns.store(prev_incl + dt, std::memory_order_relaxed);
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
        const std::uint32_t prev_depth = node->active_depth;
        ++node->active_depth;

        ActiveFrame frame;
        frame.node = node;
        frame.child_time_ns = 0;
        frame.start_epoch = cur_epoch;
        frame.depth_on_enter = prev_depth;
        frame.start_ns = now_ns(); // Read clock as late as possible before user code
        stack.push_back(frame);
        return node;
    }
};

// =============================================================================
// Formatting helpers
// =============================================================================

inline std::size_t utf8_display_width(std::string_view sv) noexcept {
    std::size_t width = 0;
    for (unsigned char c : sv) {
        if ((c & 0xC0U) != 0x80U) {
            ++width;
        }
    }
    return width;
}

inline std::string pad_right_utf8(const std::string& s, std::size_t target_width) {
    const std::size_t w = utf8_display_width(s);
    if (w >= target_width) {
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
    for (unsigned char c : sv) {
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
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        session_start_ns_.store(detail::now_ns(), std::memory_order_release);

        std::lock_guard<std::mutex> lock(registry_mutex_);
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
        thread_context()->set_name(name);
    }

    // -------------------------------------------------------------------------
    // Thread-local access (lock-free after first call per thread)
    // -------------------------------------------------------------------------

    detail::ThreadContext* thread_context() {
        struct ThreadHandle {
            std::shared_ptr<detail::ThreadContext> ctx;

            ThreadHandle() : ctx(Profiler::instance().register_thread()) {}

            ~ThreadHandle() noexcept {
                // Safe even if Profiler::instance() has already been destroyed!
                if (ctx) {
                    ctx->alive.store(false, std::memory_order_release);
                }
            }
        };

        thread_local ThreadHandle handle;
        return handle.ctx.get();
    }

    // -------------------------------------------------------------------------
    // Snapshot extraction
    // -------------------------------------------------------------------------

    Snapshot snapshot(SortBy sort_by = SortBy::InclusiveTime) const {
        const std::uint64_t cur_epoch = epoch_.load(std::memory_order_acquire);
        const std::uint64_t now = detail::now_ns();
        const std::uint64_t start = session_start_ns_.load(std::memory_order_acquire);

        std::vector<std::shared_ptr<detail::ThreadContext>> contexts;
        {
            std::lock_guard<std::mutex> lock(registry_mutex_);
            contexts = threads_;
        }

        Snapshot snap;
        snap.wall_time_ns = (now >= start) ? (now - start) : 0;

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
            render_tree_section(oss, snap.merged_roots, opts);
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
                render_tree_section(oss, ts.roots, opts);
            }
        }

        if (opts.include_flat_table) {
            const char* dash = opts.use_unicode ? "\xE2\x80\x94" : "-";
            oss << "\n[Flat Summary " << dash << " Sorted by " << sort_label(opts.sort_by) << "]\n";
            render_flat_section(oss, snap.flat_entries, opts);
        }

        return oss.str();
    }

    std::string report_tree(const ReportOptions& opts = {}) const {
        ReportOptions tree_opts = opts;
        tree_opts.include_flat_table = false;
        return report(tree_opts);
    }

    std::string report_flat(const ReportOptions& opts = {}) const {
        const Snapshot snap = snapshot(opts.sort_by);
        std::ostringstream oss;
        render_header(oss, snap, opts);
        if (snap.flat_entries.empty()) {
            oss << "\n(No profiling data recorded.)\n";
            return oss.str();
        }
        const char* dash = opts.use_unicode ? "\xE2\x80\x94" : "-";
        oss << "\n[Flat Summary " << dash << " Sorted by " << sort_label(opts.sort_by) << "]\n";
        render_flat_section(oss, snap.flat_entries, opts);
        return oss.str();
    }

    std::string report_markdown(const ReportOptions& opts = {}) const {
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
            << "\n\n";

        if (snap.threads.empty()) {
            oss << "_No profiling data recorded._\n";
            return oss.str();
        }

        oss << "## Nested Call Graph\n\n```text\n";
        render_tree_section(oss, snap.merged_roots, opts);
        oss << "```\n\n";

        oss << "## Flat Summary\n\n";
        oss << "| Function | Calls | Inclusive | Self | %Total | %Self | Avg | Min | Max |\n";
        oss << "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n";
        for (const auto& e : snap.flat_entries) {
            if (e.percent_of_total < opts.min_percent) {
                continue;
            }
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
                << " |\n";
        }
        return oss.str();
    }

    std::string report_csv(const ReportOptions& opts = {}) const {
        const Snapshot snap = snapshot(opts.sort_by);
        std::ostringstream oss;
        oss << "name,calls,recursive_calls,inclusive_ns,self_ns,percent_total,percent_self,avg_ns,min_ns,max_ns\n";
        oss << std::fixed << std::setprecision(3);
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
                << e.max_ns << '\n';
        }
        return oss.str();
    }

    void dump(std::ostream& os = std::cout, const ReportOptions& opts = {}) const {
        os << report(opts);
        os.flush();
    }

    bool dump_to_file(const std::string& filepath, const ReportOptions& opts = {}) const {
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
#ifndef PROFILING_TRACE_ENABLED
        os << "{\"traceEvents\":[],\"metadata\":{\"traceEnabled\":false}}\n";
        return false;
#else
        const std::uint64_t cur_epoch = epoch_.load(std::memory_order_acquire);
        const std::uint64_t origin_ns = session_start_ns_.load(std::memory_order_acquire);

        std::vector<std::shared_ptr<detail::ThreadContext>> contexts;
        {
            std::lock_guard<std::mutex> lock(registry_mutex_);
            contexts = threads_;
        }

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

        // Emit recorded complete ("X") events from each thread's fixed ring buffer
        os << std::fixed << std::setprecision(3);
        for (const auto& ctx : contexts) {
            const std::uint64_t total_written =
                ctx->trace_buffer.write_count.load(std::memory_order_acquire);
            const std::uint64_t cap = detail::TraceRingBuffer::kCapacity;
            const std::uint64_t count = std::min(total_written, cap);
            const std::uint64_t start_idx = (total_written > cap) ? (total_written - cap) : 0;

            for (std::uint64_t i = 0; i < count; ++i) {
                const detail::TraceEvent& ev =
                    ctx->trace_buffer.events[(start_idx + i) % cap];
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
        return os.good();
#endif
    }

    bool export_chrome_trace(const std::string& filepath) const {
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
        detail::ThreadContext isolated(0, 0);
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

    // -------------------------------------------------------------------------
    // Process-exit auto-dump registration (via std::atexit)
    // -------------------------------------------------------------------------

    void enable_atexit_dump(std::string filepath = "", ReportOptions opts = {}) {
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

    std::shared_ptr<detail::ThreadContext> register_thread() {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        const std::uint32_t idx = next_thread_index_++;
        auto ctx = std::make_shared<detail::ThreadContext>(idx, detail::current_os_thread_id());
        threads_.push_back(ctx);
        return ctx;
    }

    static void atexit_handler() {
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
    }

    static void collect_children_snapshot(const detail::CallNode* parent,
                                          std::uint64_t cur_epoch,
                                          std::vector<NodeSnapshot>& out) {
        for (const detail::CallNode* c = parent->first_child.load(std::memory_order_acquire);
             c != nullptr;
             c = c->next_sibling) {
            std::vector<NodeSnapshot> child_snaps;
            collect_children_snapshot(c, cur_epoch, child_snaps);

            const bool same_epoch = (c->epoch.load(std::memory_order_acquire) == cur_epoch);
            const std::uint64_t calls =
                same_epoch ? c->calls.load(std::memory_order_relaxed) : 0;

            if (calls > 0) {
                NodeSnapshot ns;
                ns.name.assign(c->name.data(), c->name.size());
                ns.calls = calls;
                ns.recursive_calls = c->recursive_calls.load(std::memory_order_relaxed);
                ns.inclusive_ns = c->inclusive_ns.load(std::memory_order_relaxed);
                ns.self_ns = c->self_ns.load(std::memory_order_relaxed);
                ns.total_call_ns = c->total_call_ns.load(std::memory_order_relaxed);
                const std::uint64_t raw_min = c->min_ns.load(std::memory_order_relaxed);
                ns.min_ns = (raw_min == std::numeric_limits<std::uint64_t>::max()) ? 0 : raw_min;
                ns.max_ns = c->max_ns.load(std::memory_order_relaxed);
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
            }
            accumulate_flat(n.children, flat_map);
        }
    }

    static const char* sort_label(SortBy sort_by) noexcept {
        switch (sort_by) {
            case SortBy::InclusiveTime: return "Inclusive Time";
            case SortBy::SelfTime:      return "Self Time";
            case SortBy::Calls:         return "Calls";
            case SortBy::AvgTime:       return "Avg Time";
            case SortBy::MaxTime:       return "Max Time";
            case SortBy::Name:          return "Name";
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
        oss << '\n' << sep << '\n';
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
                                    const ReportOptions& opts) {
        std::vector<TreeRow> rows;
        flatten_tree_rows(roots, "", 0, opts, rows);

        if (rows.empty()) {
            oss << "(All entries filtered out by min_percent threshold.)\n";
            return;
        }

        std::size_t name_col = 28;
        for (const auto& r : rows) {
            name_col = std::max(name_col, detail::utf8_display_width(r.label) + 2);
        }
        name_col = std::min<std::size_t>(name_col, 64);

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
        if (opts.show_bars) {
            oss << "  Graph";
        }
        oss << '\n';

        const std::size_t line_w = name_col + 9 + 12 + 12 + 9 + 9 + 12 + 12 + 12 + bar_col;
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
            if (opts.show_bars) {
                oss << "  " << detail::make_bar(n.percent_of_total, opts.bar_width, opts.use_unicode);
            }
            oss << '\n';
        }
    }

    static void render_flat_section(std::ostringstream& oss,
                                    const std::vector<FlatEntry>& entries,
                                    const ReportOptions& opts) {
        std::size_t name_col = 28;
        std::size_t visible_count = 0;
        for (const auto& e : entries) {
            if (e.percent_of_total < opts.min_percent) {
                continue;
            }
            ++visible_count;
            std::size_t w = detail::utf8_display_width(e.name) + (e.recursive_calls > 0 ? 6 : 0);
            name_col = std::max(name_col, w + 2);
        }

        if (visible_count == 0) {
            oss << "(All entries filtered out by min_percent threshold.)\n";
            return;
        }

        name_col = std::min<std::size_t>(name_col, 64);

        oss << detail::pad_right_utf8("Function", name_col)
            << detail::pad_left_utf8("Calls", 9)
            << detail::pad_left_utf8("Incl.", 12)
            << detail::pad_left_utf8("Self", 12)
            << detail::pad_left_utf8("%Total", 9)
            << detail::pad_left_utf8("%Self", 9)
            << detail::pad_left_utf8("Avg", 12)
            << detail::pad_left_utf8("Min", 12)
            << detail::pad_left_utf8("Max", 12)
            << '\n';

        const std::size_t line_w = name_col + 9 + 12 + 12 + 9 + 9 + 12 + 12 + 12;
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
                       12)
                << '\n';
        }
    }

    std::atomic<bool> enabled_{true};
    std::atomic<std::uint64_t> epoch_{0};
    std::atomic<std::uint64_t> session_start_ns_{0};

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
        Profiler& p = Profiler::instance();
        if (!p.is_enabled()) {
            return;
        }
        ctx_ = p.thread_context();
        ctx_->enter_static(name, p.current_epoch());
    }

    explicit ScopedTimer(std::string_view name) {
        Profiler& p = Profiler::instance();
        if (!p.is_enabled()) {
            return;
        }
        ctx_ = p.thread_context();
        ctx_->enter_view(name, p.current_epoch());
    }

    explicit ScopedTimer(const char* name)
        : ScopedTimer(name ? std::string_view(name) : std::string_view("<null>")) {}

    ~ScopedTimer() noexcept {
        if (ctx_ != nullptr) {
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

    #define PROFILE_THREAD(name)                                                            \
        ::profiler::set_thread_name(name)

    #define PROFILE_DUMP_ON_EXIT(...)                                                       \
        ::profiler::AutoDumpGuard PROFILER_DETAIL_UNIQUE_NAME(_profiler_auto_dump_)(__VA_ARGS__)

    #define PROFILE_RESET()                                                                 \
        ::profiler::reset()

    #define PROFILE_SET_ENABLED(flag)                                                       \
        ::profiler::set_enabled(flag)

#else

    #define PROFILE_FUNCTION()        ((void)0)
    #define PROFILE_SCOPE(name)       ((void)0)
    #define PROFILE_THREAD(name)      ((void)0)
    #define PROFILE_DUMP_ON_EXIT(...) ((void)0)
    #define PROFILE_RESET()           ((void)0)
    #define PROFILE_SET_ENABLED(flag) ((void)0)

#endif
