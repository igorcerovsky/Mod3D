#include <profiler/profiler.hpp>

#include <chrono>
#include <thread>

namespace profiler_test_helper {

void cross_tu_leaf(int work_us) {
    PROFILE_FUNCTION();
    if (work_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(work_us));
    }
}

void cross_tu_work(int iterations) {
    PROFILE_FUNCTION();
    for (int i = 0; i < iterations; ++i) {
        PROFILE_SCOPE("cross_tu_inner_scope");
        cross_tu_leaf(50);
    }
}

} // namespace profiler_test_helper
