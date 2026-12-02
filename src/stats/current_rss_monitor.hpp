// Watches the memory used by one step in a side thread. For information only.
#pragma once

#include "util/mem_time.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>

namespace bubblefinder::stats
{
    // Samples the memory use (RSS) of this step, for diagnostics
    // It gives a lower bound, not the true peak of the process
    class CurrentRssMonitor
    {
        std::mutex mutex_;
        std::condition_variable changed_;
        bool stop_ = false;
        std::atomic<std::size_t> peak_{0};
        std::thread worker_;
        void sample()
        {
            const auto current = memtime::currentRSSBytes();
            auto previous = peak_.load(std::memory_order_relaxed);
            while (current > previous && !peak_.compare_exchange_weak(previous, current))
            {
            }
        }

      public:
        CurrentRssMonitor()
        {
            sample();
            worker_ = std::thread(
                [this]
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    while (!changed_.wait_for(lock, std::chrono::milliseconds(1),
                                              [this] { return stop_; }))
                        sample();
                });
        }
        CurrentRssMonitor(const CurrentRssMonitor &) = delete;
        CurrentRssMonitor &operator=(const CurrentRssMonitor &) = delete;
        std::size_t finish()
        {
            if (worker_.joinable())
            {
                sample();
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    stop_ = true;
                }
                changed_.notify_one();
                worker_.join();
            }
            return peak_.load(std::memory_order_relaxed);
        }
        ~CurrentRssMonitor() { finish(); }
    };
}
