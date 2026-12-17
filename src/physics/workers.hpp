#pragma once

#include <algorithm>
#include <functional>
#include <vector>
#include <atomic>
#include <semaphore>
#include <thread>

namespace sierra::physics {

// Independent chunks write disjoint ranges. The caller participates, and
// small coarse levels need neither a team barrier nor a new set of threads.
class Workers {
    struct alignas(64) Worker {
        std::binary_semaphore start{0};
        std::jthread thread;
    };
    std::vector<Worker> pool;
    using Task = std::function<void(int, int)>;
    const Task* task = nullptr;
    int count = 0, chunk = 0;
    std::atomic<int> next{0}, pending{0};
    void consume() {
        for (;;) {
            int i = next.fetch_add(chunk, std::memory_order_relaxed);
            if (i >= count) return;
            (*task)(i, std::min(count, i + chunk));
        }
    }

  public:
    explicit Workers(int n) : pool(std::max(1, n > 0 ? n : int(std::thread::hardware_concurrency())) - 1) {}
    ~Workers() {
        task = nullptr;
        for (auto& w : pool)
            if (w.thread.joinable()) w.start.release();
        for (auto& w : pool)
            if (w.thread.joinable()) w.thread.join();
    }
    int size() const { return int(pool.size()) + 1; }
    void run(int n, int grain, const Task& fn) {
        int team = std::min(size(), n / grain);
        if (team < 2) {
            if (n) fn(0, n);
            return;
        }
        count = n;
        chunk = std::max(grain, n / (team * 4));
        next = 0;
        pending = team - 1;
        task = &fn;
        for (int i = 0; i < team - 1; ++i) {
            auto& w = pool[i];
            if (!w.thread.joinable())
                w.thread = std::jthread([this, &w] {
                    for (;;) {
                        w.start.acquire();
                        if (!task) return;
                        consume();
                        if (--pending == 0) pending.notify_one();
                    }
                });
            w.start.release();
        }
        consume();
        for (int left; (left = pending.load()) != 0;) pending.wait(left);
    }
};

} // namespace sierra::physics
