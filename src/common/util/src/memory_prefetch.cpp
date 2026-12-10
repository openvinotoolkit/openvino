// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "memory_prefetch.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include "openvino/util/math_util.hpp"
#include "openvino/util/memory.hpp"

namespace ov::util {

namespace {

// FIFO job queue feeding the shared page-toucher pool: a small pool of long-lived worker threads
// is reused across calls instead of spawning/joining threads per prefetch request. Shared by both
// the Linux and Windows vm_prefetch_async() implementations (see submit_page_toucher_tasks()
// below).
class TaskQueue {
public:
    void push(std::list<std::function<void()>>&& batch) noexcept {
        {
            std::lock_guard lock(m_mutex);
            m_queue.splice(m_queue.end(), batch);
        }
        m_cv.notify_all();
    }

    // Blocks until a job is available, or returns false once the queue is stopped and drained.
    bool wait_and_pop(std::function<void()>& job) noexcept {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] {
            return m_stop || !m_queue.empty();
        });
        if (m_queue.empty()) {
            return false;
        }
        job = std::move(m_queue.front());
        m_queue.pop_front();
        return true;
    }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_cv.notify_all();
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::list<std::function<void()>> m_queue;
    bool m_stop = false;
};

class ThreadPool {
public:
    static ThreadPool& instance() {
        static ThreadPool pool;
        return pool;
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    void submit(std::list<std::function<void()>>&& jobs) noexcept {
        m_queue.push(std::move(jobs));
    }

private:
    ThreadPool() {
        const auto workers_count =
            std::max<size_t>(1, std::min<size_t>(max_prefetch_threads, std::thread::hardware_concurrency()));
        m_workers.reserve(workers_count);
        for (size_t i = 0; i < workers_count; ++i) {
            m_workers.emplace_back([this]() {
                worker_loop();
            });
        }
    }

    ~ThreadPool() {
        m_queue.stop();
        for (auto& worker : m_workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    void worker_loop() noexcept {
        std::function<void()> job;
        while (m_queue.wait_and_pop(job)) {
            job();
        }
    }

    TaskQueue m_queue;
    std::vector<std::thread> m_workers;
};

// Counts the page-population chunks of one request down to zero; the last chunk to finish fulfills
// the promise, so the whole region is reported through a single handle without parking a pool
// worker on a join.
class CompletionLatch {
public:
    CompletionLatch(size_t chunk_count, std::shared_ptr<void> keep_alive)
        : m_remaining(chunk_count),
          m_keep_alive(std::move(keep_alive)) {}

    void count_down() noexcept {
        if (m_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            m_keep_alive.reset();
            m_promise.set_value();
        }
    }

    PrefetchToken get_future() {
        return m_promise.get_future().share();
    }

private:
    std::atomic<size_t> m_remaining;
    std::shared_ptr<void> m_keep_alive;
    std::promise<void> m_promise;
};

}  // namespace

PrefetchToken submit_page_toucher_tasks(void* ptr,
                                        size_t size,
                                        size_t num_threads,
                                        std::shared_ptr<void> keep_alive) noexcept {
    try {
        const auto page_size = static_cast<size_t>(get_system_page_size());
        const auto chunk_size =
            std::max<size_t>(align_size_up(size / num_threads, page_size), default_parallel_io_min_chunk);
        const auto chunk_count = ceil_div(size, chunk_size);
        if (chunk_count == 0) {
            return {};
        }

        auto latch = std::make_shared<CompletionLatch>(chunk_count, std::move(keep_alive));
        std::list<std::function<void()>> jobs;
        for (auto first = static_cast<const std::byte*>(ptr), last = first + size; first < last; first += chunk_size) {
            const auto chunk = MemoryView{first, std::min(chunk_size, static_cast<size_t>(last - first))};
            jobs.emplace_back([latch, toucher = PageToucher{chunk, page_size}]() {
                toucher();
                latch->count_down();
            });
        }
        // Taken before the jobs can run: std::promise forbids concurrent get_future()/set_value().
        auto future = latch->get_future();
        ThreadPool::instance().submit(std::move(jobs));
        return future;
    } catch (const std::exception&) {
        return {};
    }
}

}  // namespace ov::util
