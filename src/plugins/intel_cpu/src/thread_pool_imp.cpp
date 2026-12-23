// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "thread_pool_imp.hpp"

#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>

#include "openvino/core/parallel.hpp"
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
#    include <oneapi/dnnl/dnnl_threadpool.h>

#    include <oneapi/dnnl/dnnl_threadpool.hpp>

#    include "cpu_parallel.hpp"
#    include "openvino/runtime/intel_cpu/properties.hpp"
#else
#    include "openvino/core/except.hpp"
#endif

namespace ov::intel_cpu {

dnnl::stream make_stream(const dnnl::engine& engine, const std::shared_ptr<ThreadPool>& thread_pool) {  // NOLINT
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
    static auto g_cpu_parallel = std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC);
    auto stream = dnnl::threadpool_interop::make_stream(
        engine,
        thread_pool ? thread_pool.get() : g_cpu_parallel->get_thread_pool().get());
#else
    auto stream = dnnl::stream(engine);
#endif
    return stream;
}

dnnl::stream get_single_thread_stream(const dnnl::engine& engine) {
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
    // The pool has no state, so all single-thread streams share one pool.
    static SingleThreadPool g_single_thread_pool;
    return dnnl::threadpool_interop::make_stream(engine, &g_single_thread_pool);
#else
    (void)engine;
    OPENVINO_THROW("A single-thread stream needs the oneDNN threadpool runtime");
#endif
}

ScopedOneDnnMaxConcurrency::ScopedOneDnnMaxConcurrency(int max_concurrency) {
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
    // Both calls cannot fail: the getter rejects only a null pointer, and m_prev_concurrency is a member,
    // and the setter only stores a thread-local value and always returns success.
    static_cast<void>(dnnl_threadpool_interop_get_max_concurrency(&m_prev_concurrency));
    static_cast<void>(dnnl_threadpool_interop_set_max_concurrency(max_concurrency));
#else
    (void)max_concurrency;
#endif
}

ScopedOneDnnMaxConcurrency::~ScopedOneDnnMaxConcurrency() {
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
    // The setter always returns success (see the constructor).
    static_cast<void>(dnnl_threadpool_interop_set_max_concurrency(m_prev_concurrency));
#endif
}

}  // namespace ov::intel_cpu
