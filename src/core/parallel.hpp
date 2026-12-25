#pragma once

#include <algorithm>
#include <atomic>
#include <sched.h>
#include <thread>
#include <vector>

namespace sierra {

// Logical CPUs that this thread may run on. hardware_concurrency also counts those that taskset or a container withholds.
inline unsigned usable_cpus() {
    cpu_set_t set;
    return sched_getaffinity(0, sizeof set, &set) ? std::max(1u, std::thread::hardware_concurrency()) : unsigned(CPU_COUNT(&set));
}

inline std::atomic<unsigned> loop_helpers{0}; // threads that help with the loops below, in the whole process

// Run f(0) .. f(count - 1) in any order, on this thread and on others while the process has a logical CPU to spare for
// them. Loops may nest: this thread looks for a spare CPU before every step, so an inner loop gets the threads that an
// outer one no longer has work for. f must not throw.
template <class F> void parallel_for(size_t count, const F& f) {
    const unsigned most = usable_cpus() - 1;
    std::atomic<size_t> next{0};
    auto help = [&] {
        for (size_t i; (i = next.fetch_add(1)) < count;) f(i);
        --loop_helpers;
    };
    std::vector<std::jthread> pool;
    for (size_t i; (i = next.fetch_add(1)) < count; f(i))
        for (size_t left = count - std::min<size_t>(count, next); left; --left) {
            if (loop_helpers.fetch_add(1) >= most) {
                --loop_helpers;
                break;
            }
            pool.emplace_back(help);
        }
}

} // namespace sierra
