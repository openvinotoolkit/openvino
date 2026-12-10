// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <common/dnnl_thread.hpp>
#include <cstdint>
#include <functional>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_threadpool.hpp>
#include <oneapi/dnnl/dnnl_threadpool_iface.hpp>

#include "cpu_parallel.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"

namespace ov::intel_cpu {

class ThreadPool : public dnnl::threadpool_interop::threadpool_iface {
public:
    ThreadPool() = delete;
    ThreadPool(ThreadPool&) = delete;
    ThreadPool& operator=(ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    explicit ThreadPool(const CpuParallel& cpu_parallel) : m_cpu_parallel(cpu_parallel) {}

    [[nodiscard]] int get_num_threads() const override {
        return m_cpu_parallel.get_num_threads();
    }
    [[nodiscard]] bool get_in_parallel() const override {
        return false;
    }
    [[nodiscard]] uint64_t get_flags() const override {
        return 0;
    }
    void parallel_for(int n, const std::function<void(int, int)>& fn) override {
        m_cpu_parallel.parallel_simple(n, fn);
    }
    void wait() override {}

private:
    const CpuParallel& m_cpu_parallel;
};

// oneDNN thread pool that runs all work on the calling thread. A primitive that executes on a stream over this
// pool never starts a parallel region of its own, so a caller can run many such primitives in one parallel region.
class SingleThreadPool : public dnnl::threadpool_interop::threadpool_iface {
public:
    [[nodiscard]] int get_num_threads() const override {
        return 1;
    }
    [[nodiscard]] bool get_in_parallel() const override {
        return true;
    }
    [[nodiscard]] uint64_t get_flags() const override {
        return 0;
    }
    void parallel_for(int n, const std::function<void(int, int)>& fn) override {
        for (int i = 0; i < n; i++) {
            fn(i, n);
        }
    }
    void wait() override {}
};

// Sets the oneDNN max concurrency of the calling thread (a thread-local value that CpuParallel::activate() also
// sets) for the lifetime of the object, and restores the previous value on destruction. oneDNN reads this value
// when it creates a primitive descriptor and a primitive, so create both inside the scope. Without the oneDNN
// threadpool runtime the object does nothing.
class ScopedOneDnnMaxConcurrency {
public:
    explicit ScopedOneDnnMaxConcurrency(int max_concurrency);
    ~ScopedOneDnnMaxConcurrency();

    ScopedOneDnnMaxConcurrency() = delete;
    ScopedOneDnnMaxConcurrency(const ScopedOneDnnMaxConcurrency&) = delete;
    ScopedOneDnnMaxConcurrency& operator=(const ScopedOneDnnMaxConcurrency&) = delete;
    ScopedOneDnnMaxConcurrency(ScopedOneDnnMaxConcurrency&&) = delete;
    ScopedOneDnnMaxConcurrency& operator=(ScopedOneDnnMaxConcurrency&&) = delete;

#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
private:
    int m_prev_concurrency = 0;
#endif
};

dnnl::stream make_stream(const dnnl::engine& engine, const std::shared_ptr<ThreadPool>& thread_pool = nullptr);

// True when get_single_thread_stream() can make a stream, that is, when oneDNN uses the threadpool runtime.
[[nodiscard]] constexpr bool single_thread_stream_supported() {
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
    return true;
#else
    return false;
#endif
}

// A new stream over a SingleThreadPool: a primitive executed on it runs on the calling thread only. The stream has
// no lock, so each thread that executes at the same time needs its own stream. Throws when
// single_thread_stream_supported() is false.
dnnl::stream get_single_thread_stream(const dnnl::engine& engine);

}  // namespace ov::intel_cpu
