// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ov {
namespace mp {

/// Runs one function per rank on threads that live as long as the compiled model.
/// Every rank has its own thread, rank 0 included, and the caller only hands the
/// work out and waits: rank 0 on the caller's thread measured about 2.5 ms
/// slower to first token on short prompts.
class RankWorkers {
public:
    explicit RankWorkers(std::size_t num_ranks) {
        m_workers.reserve(num_ranks);
        for (std::size_t i = 0; i < num_ranks; ++i) {
            m_workers.push_back(std::make_unique<Worker>());
        }
        try {
            for (std::size_t i = 0; i < num_ranks; ++i) {
                m_workers[i]->thread = std::thread([this, i] {
                    worker_loop(i);
                });
            }
        } catch (...) {
            // The destructor does not run for a half-built object, and a joinable thread would terminate.
            stop_and_join();
            throw;
        }
    }

    RankWorkers(const RankWorkers&) = delete;
    RankWorkers& operator=(const RankWorkers&) = delete;

    ~RankWorkers() {
        stop_and_join();
    }

    /// Calls `body(rank)` for every rank and returns once all of them have
    /// finished. If several ranks throw, the lowest rank's failure is rethrown
    /// and the rest are dropped: a rank that fails aborts the group, so the
    /// failures of its peers carry its reason.
    void run(const std::function<void(std::size_t)>& body) {
        m_body = &body;

        for (auto& w : m_workers) {
            {
                std::lock_guard<std::mutex> lock(w->mtx);
                w->error = nullptr;
                w->busy = true;
            }
            w->cv.notify_one();
        }

        std::exception_ptr first_error;
        for (auto& w : m_workers) {
            std::unique_lock<std::mutex> lock(w->mtx);
            w->cv.wait(lock, [&] {
                return !w->busy;
            });
            if (w->error && !first_error) {
                first_error = w->error;
            }
        }

        m_body = nullptr;
        if (first_error) {
            std::rethrow_exception(first_error);
        }
    }

private:
    struct Worker {
        std::thread thread;
        std::mutex mtx;
        std::condition_variable cv;
        bool busy{false};
        bool stop{false};
        std::exception_ptr error;
    };

    void stop_and_join() {
        for (auto& w : m_workers) {
            {
                std::lock_guard<std::mutex> lock(w->mtx);
                w->stop = true;
            }
            w->cv.notify_one();
        }
        for (auto& w : m_workers) {
            if (w->thread.joinable()) {
                w->thread.join();
            }
        }
    }

    void worker_loop(std::size_t index) {
        Worker& w = *m_workers[index];
        while (true) {
            std::unique_lock<std::mutex> lock(w.mtx);
            w.cv.wait(lock, [&] {
                return w.busy || w.stop;
            });
            if (w.stop) {
                return;
            }
            lock.unlock();

            try {
                // m_body was published before busy was set under this same
                // mutex, so acquiring it above is what makes it visible here.
                (*m_body)(index);
            } catch (...) {
                w.error = std::current_exception();
            }

            lock.lock();
            w.busy = false;
            lock.unlock();
            w.cv.notify_one();
        }
    }

    std::vector<std::unique_ptr<Worker>> m_workers;
    const std::function<void(std::size_t)>* m_body{nullptr};
};

}  // namespace mp
}  // namespace ov
