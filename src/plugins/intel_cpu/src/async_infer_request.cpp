// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "async_infer_request.h"

#include <exception>
#include <memory>
#include <utility>
#include <vector>

#include "config.h"
#include "infer_request.h"
#include "openvino/core/parallel.hpp"
#include "openvino/core/visibility.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/iinfer_request.hpp"
#include "openvino/runtime/threading/istreams_executor.hpp"
#include "openvino/runtime/threading/itask_executor.hpp"

// MXCSR intrinsics need SSE, which OPENVINO_ARCH_X86 alone doesn't guarantee (e.g. wasm32); mirror
// denormals.hpp's own guard condition.
#if defined(OPENVINO_ARCH_X86_64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#    define OV_CPU_HAS_MXCSR_INTRINSICS 1
#    include <immintrin.h>

#    include "utils/denormals.hpp"
#    if defined(OPENVINO_ARCH_X86_64)
#        include "xbyak/xbyak_util.h"
#    endif
#else
#    define OV_CPU_HAS_MXCSR_INTRINSICS 0
#endif

// Only the OpenMP path uses MULTI_APP_THREAD_SYNC_THREADS_PER_STREAM; keep the include conditional so
// non-OMP builds don't flag it as unused (misc-include-cleaner).
#if OV_THREAD == OV_THREAD_OMP
#    include "cpu_streams_calculation.hpp"
#endif

namespace {

// Whether this host can execute the MXCSR intrinsics. Same predicate as compile_model()'s FTZ/DAZ path
// (plugin.cpp, Plugin::compile_model): some ATOM machines are x86-64 but lack SSE, so a runtime check is needed
// there. Other targets only get OV_CPU_HAS_MXCSR_INTRINSICS when SSE is guaranteed at compile time.
bool caller_thread_mxcsr_available() {
#if OV_CPU_HAS_MXCSR_INTRINSICS && defined(OPENVINO_ARCH_X86_64)
    static const bool has_sse = Xbyak::util::Cpu().has(Xbyak::util::Cpu::tSSE);
    return has_sse;
#else
    return OV_CPU_HAS_MXCSR_INTRINSICS != 0;
#endif
}

// RAII guard: snapshots this thread's MXCSR (FTZ/DAZ) and OpenMP max-thread count on entry, applies
// denormals_opt_mode, and restores both on scope exit. Protects a caller application thread from
// having its own state mutated by lazy Stream construction when inference runs inline on it.
class CallerThreadStateGuard {
public:
    // apply_mxcsr == false (no SSE on this host) skips both applying and restoring FTZ/DAZ.
    CallerThreadStateGuard(ov::intel_cpu::Config::DenormalsOptMode denormals_opt_mode,
                           [[maybe_unused]] bool apply_mxcsr)
#if OV_CPU_HAS_MXCSR_INTRINSICS
        // Snapshot MXCSR before the body mutates it.
        : m_apply_mxcsr(apply_mxcsr),
          m_mxcsr(apply_mxcsr ? _mm_getcsr() : 0U)
#endif
    {
#if OV_CPU_HAS_MXCSR_INTRINSICS
        if (m_apply_mxcsr) {
            if (denormals_opt_mode == ov::intel_cpu::Config::DenormalsOptMode::DO_On) {
                ov::intel_cpu::flush_to_zero(true);
                ov::intel_cpu::denormals_as_zero(true);
            } else if (denormals_opt_mode == ov::intel_cpu::Config::DenormalsOptMode::DO_Off) {
                ov::intel_cpu::flush_to_zero(false);
                ov::intel_cpu::denormals_as_zero(false);
            }
            // DO_Keep: leave this thread's current FTZ/DAZ bits untouched, matching compile_model()'s own behavior.
        }
#endif
#if OV_THREAD == OV_THREAD_OMP
        // Reapplies the forced thread count on every entry; Stream's own lazy omp_set_num_threads()
        // (cpu_streams_executor.cpp) only fires on the first execute() call per thread.
        omp_set_num_threads(ov::intel_cpu::MULTI_APP_THREAD_SYNC_THREADS_PER_STREAM);
#endif
    }

    CallerThreadStateGuard(const CallerThreadStateGuard&) = delete;
    CallerThreadStateGuard& operator=(const CallerThreadStateGuard&) = delete;

    ~CallerThreadStateGuard() {
#if OV_CPU_HAS_MXCSR_INTRINSICS
        if (m_apply_mxcsr) {
            _mm_setcsr(m_mxcsr);
        }
#endif
#if OV_THREAD == OV_THREAD_OMP
        omp_set_num_threads(m_omp_max_threads);
#endif
    }

private:
#if OV_CPU_HAS_MXCSR_INTRINSICS
    bool m_apply_mxcsr;
    unsigned int m_mxcsr;
#endif
    // Member initializers run before the constructor body, so state is captured before any mutation.
#if OV_THREAD == OV_THREAD_OMP
    int m_omp_max_threads = omp_get_max_threads();
#endif
};

// Always runs the stage task on the calling thread (unlike the default executor, which may hand
// off to a worker via run_and_wait()) -- required for caller-thread-sync dispatch.
class CallerThreadStageExecutor : public ov::threading::ITaskExecutor {
public:
    CallerThreadStageExecutor(std::shared_ptr<ov::threading::IStreamsExecutor> stream_executor,
                              ov::intel_cpu::Config::DenormalsOptMode denormals_opt_mode)
        : m_stream_executor(std::move(stream_executor)),
          m_denormals_opt_mode(denormals_opt_mode),
          m_apply_mxcsr(caller_thread_mxcsr_available()) {}

    void run(ov::threading::Task task) override {
        // Apply denormals handling and restore the caller thread's own OpenMP/MXCSR state afterwards.
        CallerThreadStateGuard state_guard(m_denormals_opt_mode, m_apply_mxcsr);
        // The task must not throw through execute(): CPUStreamsExecutor's Defer() pops a task only after it ran and
        // swallows exceptions, so a throwing task would stay at the head of this application thread's queue and be
        // re-run by its next infer(). Catch here and rethrow after execute() returns, instead of relying on
        // make_next_stage_task() to wrap the task.
        // Owned by the lambda too, so nothing dangles even if a re-entrant Defer() runs the task after return.
        auto task_exception = std::make_shared<std::exception_ptr>();
        m_stream_executor->execute([task = std::move(task), task_exception] {
            try {
                task();
            } catch (...) {
                *task_exception = std::current_exception();
            }
        });
        if (*task_exception) {
            std::rethrow_exception(*task_exception);
        }
    }

private:
    std::shared_ptr<ov::threading::IStreamsExecutor> m_stream_executor;
    ov::intel_cpu::Config::DenormalsOptMode m_denormals_opt_mode;
    bool m_apply_mxcsr;
};

}  // namespace

ov::intel_cpu::AsyncInferRequest::AsyncInferRequest(
    const std::shared_ptr<IInferRequest>& request,
    const std::shared_ptr<ov::threading::ITaskExecutor>& task_executor,
    const std::shared_ptr<ov::threading::ITaskExecutor>& callback_executor,
    const bool is_optimized_single_stream,
    const bool run_sync_in_caller_thread,
    const Config::DenormalsOptMode denormals_opt_mode)
    : ov::IAsyncInferRequest(request, task_executor, callback_executor),
      m_internal_request(request) {
    static_cast<SyncInferRequest*>(request.get())->set_async_request(this);
    // CPU_MULTI_APP_THREAD_SYNC_EXECUTION dispatch: takes priority over is_optimized_single_stream below.
    if (run_sync_in_caller_thread) {
        if (auto stream_executor = std::dynamic_pointer_cast<ov::threading::IStreamsExecutor>(task_executor)) {
            m_sync_pipeline = {
                {std::make_shared<CallerThreadStageExecutor>(std::move(stream_executor), denormals_opt_mode), [this]() {
                     m_internal_request->infer();
                 }}};
        }
    }

    m_stream_executor = std::dynamic_pointer_cast<ov::threading::IStreamsExecutor>(task_executor);
    m_infer_func = [this]() {
        ov::IAsyncInferRequest::infer();
    };
    if (is_optimized_single_stream && !run_sync_in_caller_thread) {
        m_infer_func = [this]() {
            check_tensors();
            m_stream_executor->execute([this]() {
                m_internal_request->infer();
            });
        };
    }
}

ov::intel_cpu::AsyncInferRequest::~AsyncInferRequest() {
    if (m_has_sub_infers) {
        m_sub_infer_requests.clear();
    }
    stop_and_wait();
}

void ov::intel_cpu::AsyncInferRequest::infer() {
    m_infer_func();
}

void ov::intel_cpu::AsyncInferRequest::throw_if_canceled() const {
    check_cancelled_state();
}

void ov::intel_cpu::AsyncInferRequest::setSubInferRequest(
    const std::vector<std::shared_ptr<IAsyncInferRequest>>& requests) {
    m_sub_infer_requests = requests;
}
