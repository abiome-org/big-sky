#pragma once

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace sierra::render {

template <class F>
void parallel_for(int count, int threads, F&& task) {
    if (count <= 0) return;
    int n = std::min(count, std::max(1, threads ? threads : int(std::thread::hardware_concurrency())));
    if (n <= 1) {
        for (int i = 0; i < count; ++i) task(i);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::jthread> pool;
    pool.reserve(n);
    for (int t = 0; t < n; ++t) {
        pool.emplace_back([&] {
            for (;;) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                task(i);
            }
        });
    }
}

} // namespace sierra::render
