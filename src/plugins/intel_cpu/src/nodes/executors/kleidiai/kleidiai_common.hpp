// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <oneapi/dnnl/dnnl.hpp>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(__linux__)
#    include <sys/prctl.h>
#    ifndef PR_SME_SET_VL
#        define PR_SME_SET_VL 63
#    endif
#    ifndef PR_SME_GET_VL
#        define PR_SME_GET_VL 64
#    endif
#    ifndef PR_SME_VL_LEN_MASK
#        define PR_SME_VL_LEN_MASK 0xffff
#    endif
#endif

#include "arm_neon.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "kai/kai_common.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4cxp_qs4cxs1s0.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/acl/acl_fullyconnected_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/cpu_utils.hpp"
#include "utils/debug_capabilities.h"
#include "utils/precision_support.h"

// Headers for F32 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_f32_f32p/kai_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32_f32p/kai_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32_f32p/kai_matmul_clamp_f32_f32_f32p_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32p_f32p/kai_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32p_f32p/kai_matmul_clamp_f32_f32p_f32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_pack_f32p2vlx1_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_f32p8x1biasf32_f32_f32_neon.h"

// Headers for INT8 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod.h"
#if !defined(_MSC_VER)
#    include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod.h"
#    include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod.h"
#endif
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp_qsi8cxp_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi8cxp_qsi8cx_neon.h"

// Headers for INT4 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp_qsi4cxp_interface.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.h"

// Headers for INT4 group symmetric KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp_qsi4c32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.h"

// Headers for INT4 group asymmetric KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p_qai4c32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qsi8d32pscalef32_f32_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon.h"

namespace ov::intel_cpu::kai_common {
inline constexpr float FLOAT_MAX = std::numeric_limits<float>::max();
inline constexpr float FLOAT_MIN = (-std::numeric_limits<float>::max());

inline size_t getCurrentSmeSvL() noexcept {
#if defined(__linux__)
    const int currentSvl = ::prctl(PR_SME_GET_VL, 0, 0, 0, 0);
    return currentSvl < 0 ? 0 : static_cast<size_t>(currentSvl) & PR_SME_VL_LEN_MASK;
#else
    return 0;
#endif
}

#if defined(__linux__)
class SmeSvlWorker {
public:
    using Callback = void (*)(void*);

    SmeSvlWorker() : m_thread(&SmeSvlWorker::workerLoop, this) {}

    ~SmeSvlWorker() {
        requestStop();
        join();
    }

    SmeSvlWorker(const SmeSvlWorker&) = delete;
    SmeSvlWorker& operator=(const SmeSvlWorker&) = delete;

    bool execute(size_t expectedSvl, Callback callback, void* context, std::exception_ptr& exception) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_expectedSvl = expectedSvl;
            m_callback = callback;
            m_context = context;
            m_exception = nullptr;
            m_taskDone = false;
            m_hasTask = true;
        }
        m_taskCondition.notify_one();

        std::unique_lock<std::mutex> lock(m_mutex);
        m_doneCondition.wait(lock, [&] {
            return m_taskDone;
        });
        exception = m_exception;
        return m_taskSuccess;
    }

    void requestStop() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_taskCondition.notify_one();
    }

    void join() {
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

private:
    bool configure(size_t expectedSvl) {
        if (m_configuredValid && m_configuredSvl == expectedSvl && getCurrentSmeSvL() == expectedSvl) {
            return true;
        }

        m_configuredValid = false;
        const int currentSvl = ::prctl(PR_SME_GET_VL, 0, 0, 0, 0);
        if (currentSvl < 0) {
            return false;
        }
        const auto requestedSvl = static_cast<uint64_t>(expectedSvl) |
                                  (static_cast<uint64_t>(currentSvl) & ~static_cast<uint64_t>(PR_SME_VL_LEN_MASK));
        if (::prctl(PR_SME_SET_VL, requestedSvl, 0, 0, 0) < 0 || getCurrentSmeSvL() != expectedSvl) {
            return false;
        }
        m_configuredSvl = expectedSvl;
        m_configuredValid = true;
        return true;
    }

    void workerLoop() {
        std::unique_lock<std::mutex> lock(m_mutex);
        while (true) {
            m_taskCondition.wait(lock, [&] {
                return m_hasTask || m_stop;
            });
            if (m_stop) {
                return;
            }

            const auto expectedSvl = m_expectedSvl;
            const auto callback = m_callback;
            void* const context = m_context;
            lock.unlock();

            bool taskSuccess = false;
            std::exception_ptr exception;
            try {
                if (configure(expectedSvl)) {
                    callback(context);
                    taskSuccess = true;
                }
            } catch (...) {
                exception = std::current_exception();
            }

            lock.lock();
            m_taskSuccess = taskSuccess;
            m_exception = exception;
            m_hasTask = false;
            m_taskDone = true;
            lock.unlock();
            m_doneCondition.notify_one();
            lock.lock();
        }
    }

    Callback m_callback = nullptr;
    void* m_context = nullptr;
    std::exception_ptr m_exception;
    size_t m_expectedSvl = 0;
    size_t m_configuredSvl = 0;
    bool m_configuredValid = false;
    bool m_hasTask = false;
    bool m_taskDone = false;
    bool m_taskSuccess = false;
    bool m_stop = false;
    std::mutex m_mutex;
    std::condition_variable m_taskCondition;
    std::condition_variable m_doneCondition;
    std::thread m_thread;
};

class SmeSvlWorkerPool {
public:
    SmeSvlWorkerPool() : m_maxWorkers(std::max<size_t>(1, std::thread::hardware_concurrency())) {}

    ~SmeSvlWorkerPool() {
        for (const auto& worker : m_workers) {
            worker->requestStop();
        }
        for (const auto& worker : m_workers) {
            worker->join();
        }
    }

    SmeSvlWorkerPool(const SmeSvlWorkerPool&) = delete;
    SmeSvlWorkerPool& operator=(const SmeSvlWorkerPool&) = delete;

    SmeSvlWorker* acquire() {
        std::unique_lock<std::mutex> lock(m_mutex);
        while (m_idleWorkers.empty() && m_workers.size() >= m_maxWorkers) {
            m_condition.wait(lock);
        }
        if (!m_idleWorkers.empty()) {
            auto* worker = m_idleWorkers.front();
            m_idleWorkers.pop_front();
            return worker;
        }

        m_workers.push_back(std::make_unique<SmeSvlWorker>());
        return m_workers.back().get();
    }

    void release(SmeSvlWorker* worker) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_idleWorkers.push_back(worker);
        }
        m_condition.notify_one();
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_condition;
    std::deque<std::unique_ptr<SmeSvlWorker>> m_workers;
    std::deque<SmeSvlWorker*> m_idleWorkers;
    const size_t m_maxWorkers;
};
#endif

template <typename Fn>
bool runWithSmeSvL(size_t expectedSvl, Fn&& fn) {
#if defined(__linux__)
    if (expectedSvl == 0) {
        return false;
    }
    if (getCurrentSmeSvL() == expectedSvl) {
        std::invoke(std::forward<Fn>(fn));
        return true;
    }

    auto* fnPointer = std::addressof(fn);
    const auto callback = [](void* context) {
        std::invoke(*static_cast<std::remove_reference_t<Fn>*>(context));
    };
    static SmeSvlWorkerPool workerPool;
    SmeSvlWorker* worker = nullptr;
    try {
        worker = workerPool.acquire();
    } catch (const std::system_error&) {
        return false;
    }
    struct WorkerLease {
        SmeSvlWorkerPool& pool;
        SmeSvlWorker* worker;
        ~WorkerLease() {
            pool.release(worker);
        }
    } workerLease{workerPool, worker};
    std::exception_ptr exception;
    const bool success = worker->execute(expectedSvl, callback, fnPointer, exception);
    if (exception) {
        std::rethrow_exception(exception);
    }
    return success;
#else
    static_cast<void>(expectedSvl);
    std::invoke(std::forward<Fn>(fn));
    return true;
#endif
}

enum class KAIKernelTag : std::uint8_t {
    F32_NEON_MLA,
    F32_SME2_MOPA,
    I8_NEON_DOTPROD,
    I8_NEON_IMM,
    I4_NEON_DOTPROD,
    I4_NEON_IMM,
    I4_NEON_IMM_GROUP,
    I4_NEON_DOTPROD_GROUP,
    I4_NEON_IMM_GROUP_ASYM,
    I4_NEON_DOTPROD_GROUP_ASYM
};

using KernelInterface = std::variant<kai_matmul_clamp_f32_f32_f32p_ukernel,
                                     kai_matmul_clamp_f32_f32p_f32p_ukernel,
                                     kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel,
                                     kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel,
                                     kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel,
                                     kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel>;

class uKernelBase {
protected:
    size_t M = 0UL, N = 0UL, K = 0UL;
    size_t BLOCK_SIZE = 0UL, sr = 0UL, kr = 0UL, mr = 0UL, nr = 0UL;
    size_t packedlhs_block_in_bytes = 0UL;

public:
    uKernelBase() = default;
    virtual ~uKernelBase() = default;

    /// @brief Returns the kernelTag associated with the object
    /// @return kai_common::KAIKernelTag
    virtual KAIKernelTag getKernelTag() = 0;

    /// @brief Return the micro-kernel interface associated with the object
    /// @return
    virtual KernelInterface getuKernelInterface() = 0;

    /// @brief Execute function to run matmul
    /// @param cpu_parallel
    /// @param M
    /// @param K
    /// @param dstMem
    /// @param srcMem
    virtual void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                         ov::intel_cpu::Dim M,
                         ov::intel_cpu::Dim K,
                         ov::intel_cpu::MemoryPtr dstMem,
                         ov::intel_cpu::MemoryPtr srcMem) = 0;

    /// @brief Returns the size required for RHS packing
    /// @return
    virtual size_t get_rhsPackedSize() {
        return 0;
    }

    /// @brief Pack the kernel data
    /// @param isTransposed [true/false] specify if tranposed or not
    /// @param weightsMemory MemoryPtr to weights
    /// @param biasMem
    /// @param hasBias
    /// @param rhs_scales
    /// @param rhsPackedMemory
    virtual void packData(bool isTransposed,
                          MemoryCPtr weightsMemory,
                          MemoryPtr biasMem,
                          bool hasBias,
                          float* rhs_scales,
                          MemoryPtr rhsPackedMemory) = 0;

    /// @brief Returns the size of LHS packing
    /// @param m
    /// @return
    virtual size_t getLHSPackedSize([[maybe_unused]] size_t m) {
        return 0;
    }
};

template <KAIKernelTag tag>
class uKernel;

// uKernel specialized for FP32
template <>
class uKernel<KAIKernelTag::F32_SME2_MOPA> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_f32p_f32p_ukernel mopaInterface{
        kai_get_m_step_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_n_step_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_mr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_nr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_kr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_sr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_lhs_packed_offset_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_rhs_packed_offset_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_dst_offset_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_get_dst_size_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,
        kai_run_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa};
    static constexpr kai_matmul_clamp_f32_f32_f32p_ukernel mlaInterface{
        kai_get_m_step_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_n_step_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_nr_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_kr_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_sr_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_lhs_offset_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_rhs_packed_offset_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_dst_offset_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_get_dst_size_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla,
        kai_run_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla};
    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;
    size_t m_packed_n_step = 0;
    size_t m_packed_m_step = 0;
    size_t m_packed_svl = 0;

    [[nodiscard]] bool hasCompatiblePackedLayout(size_t activeNStep) const {
        return m_packed_n_step != 0 && m_packed_m_step != 0 && activeNStep == m_packed_n_step &&
               mopaInterface.get_n_step() == m_packed_n_step && mopaInterface.get_m_step() == m_packed_m_step;
    }

    static void restoreNonFiniteF32Sme2Outputs(const float* lhsTile,
                                               size_t lhsStrideBytes,
                                               const uint8_t* rhsPackedTile,
                                               float* dstTile,
                                               size_t dstStrideRowBytes,
                                               size_t dstStrideColBytes,
                                               size_t mIter,
                                               size_t nIter,
                                               size_t K,
                                               size_t nr) {
        if (nr == 0 || mIter == 0 || nIter == 0) {
            return;
        }

        const size_t rhsBlockStrideFloats = nr * (K + 1);
        const auto* lhsBytes = reinterpret_cast<const uint8_t*>(lhsTile);
        auto* dstBytes = reinterpret_cast<uint8_t*>(dstTile);

        for (size_t r = 0; r < mIter; ++r) {
            const auto* lhsRow = reinterpret_cast<const float*>(lhsBytes + r * lhsStrideBytes);
            auto* dstRowBytes = dstBytes + r * dstStrideRowBytes;

            for (size_t c = 0; c < nIter; ++c) {
                auto* outPtr = reinterpret_cast<float*>(dstRowBytes + c * dstStrideColBytes);
                // Unclamped [-inf, +inf] fclamp turns NaN into -inf, so !isfinite catches NaN, +inf, and -inf.
                if (std::isfinite(*outPtr)) {
                    continue;
                }

                const size_t blockIdx = c / nr;
                const size_t colInBlock = c % nr;
                const float* block = reinterpret_cast<const float*>(rhsPackedTile) + blockIdx * rhsBlockStrideFloats;

                // Keep FP32 accumulation so FiniteOverflowCancellation produces NaN rather than cancelling in FP64.
                float acc = 0.0F;
                for (size_t k = 0; k < K; ++k) {
                    const float prod = lhsRow[k] * block[(k + 1) * nr + colInBlock];
                    acc += prod;
                }
                acc += block[colInBlock];
                *outPtr = acc;
            }
        }
    }

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        this->mr = kai_get_mr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa();
        this->nr = kai_get_nr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa();
        this->kr = kai_get_kr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa();
        this->sr = kai_get_sr_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa();
    }

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme(N, K);
    }

    void packData([[maybe_unused]] bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  [[maybe_unused]] float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        rhsPackedMem = rhsPackedMemory;
        m_packed_svl = getCurrentSmeSvL();
        m_packed_n_step = kai_get_n_step_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme();
        m_packed_m_step = mopaInterface.get_m_step();

        std::vector<float> zeroBias;
        const void* biasData = nullptr;
        if (hasBias && biasMem != nullptr && biasMem->getData() != nullptr) {
            biasData = biasMem->getData();
        } else {
            zeroBias.assign(N, 0.0F);
            biasData = zeroBias.data();
        }

        kai_run_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme(1,
                                                          N,
                                                          K,
                                                          m_packed_n_step,
                                                          1,
                                                          1,
                                                          N * sizeof(float),
                                                          weightsMemory->getData(),
                                                          biasData,
                                                          nullptr,
                                                          rhsPackedMem->getData(),
                                                          0,
                                                          nullptr);
    }

    KernelInterface getuKernelInterface() override {
        return mopaInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::F32_SME2_MOPA;
    }

    size_t getLHSPackedSize(size_t m) override {
        if (m <= 1) {
            return 0;
        }
        bool layoutValid = false;
        if (!runWithSmeSvL(m_packed_svl,
                           [&] {
                               layoutValid = m_packed_m_step != 0 && m_packed_n_step != 0 &&
                                             hasCompatiblePackedLayout(mopaInterface.get_n_step());
                               if (!layoutValid) {
                                   return;
                               }
                               packedlhs_block_in_bytes =
                                   kai_get_lhs_packed_size_lhs_pack_f32p2vlx1_f32_sme(m, K, m_packed_m_step, kr, sr);
                           }) ||
            !layoutValid) {
            return 0;
        }
        return packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();
        auto* rhs_packed = rhsPackedMem->getDataAs<uint8_t>();
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        OPENVINO_ASSERT(m_packed_n_step != 0 && m_packed_m_step != 0,
                        "KleidiAI SME2 packed step sizes are uninitialized");

        if (M == 1) {
            size_t n_step = 0;
            size_t n_blocks = 0;
            bool layoutValid = false;
            const bool svlValid = runWithSmeSvL(m_packed_svl, [&] {
                n_step = mlaInterface.get_n_step();
                layoutValid = n_step != 0 && hasCompatiblePackedLayout(mlaInterface.get_nr());
                if (!layoutValid) {
                    return;
                }
                n_blocks = (N + n_step - 1) / n_step;
            });
            OPENVINO_ASSERT(svlValid, "Failed to set SME streaming vector length");
            OPENVINO_ASSERT(layoutValid, "Incompatible KleidiAI SME2 GEMV layout");
            constexpr size_t kMinGemvParallelWork = 1ULL << 20;  // 1M MACs (~4 MB weights)
            const size_t raw_threads = std::max<size_t>(1, static_cast<size_t>(cpu_parallel->get_num_threads()));
            const size_t num_threads =
                K * N >= kMinGemvParallelWork ? std::min(raw_threads, std::max<size_t>(1, n_blocks / 2)) : 1;
            const size_t num_chunks = std::min(n_blocks, num_threads);
            cpu_parallel->parallel_for(num_chunks, [&](size_t chunk_idx) {
                const size_t start_block = (chunk_idx * n_blocks) / num_chunks;
                const size_t end_block = ((chunk_idx + 1) * n_blocks) / num_chunks;
                size_t n_iter = 0;
                size_t rhs_offset = 0;
                size_t dst_offset = 0;
                bool layoutValid = false;
                const bool svlValid = runWithSmeSvL(m_packed_svl, [&] {
                    layoutValid =
                        hasCompatiblePackedLayout(mlaInterface.get_nr()) && mlaInterface.get_n_step() == n_step;
                    if (!layoutValid) {
                        return;
                    }
                    const size_t n_start = start_block * n_step;
                    n_iter = std::min(N, end_block * n_step) - n_start;
                    rhs_offset = mlaInterface.get_rhs_packed_offset(n_start, K);
                    dst_offset = mlaInterface.get_dst_offset(0, n_start, dst_stride_row);
                    kai_run_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla(1,
                                                                            n_iter,
                                                                            K,
                                                                            lhs,
                                                                            K * sizeof(float),
                                                                            rhs_packed + rhs_offset,
                                                                            dst + dst_offset / sizeof(float),
                                                                            dst_stride_row,
                                                                            dst_stride_col,
                                                                            -std::numeric_limits<float>::infinity(),
                                                                            std::numeric_limits<float>::infinity());
                });
                OPENVINO_ASSERT(svlValid && layoutValid, "Incompatible KleidiAI SME2 GEMV worker state");
                restoreNonFiniteF32Sme2Outputs(lhs,
                                               static_cast<size_t>(K) * sizeof(float),
                                               rhs_packed + rhs_offset,
                                               dst + dst_offset / sizeof(float),
                                               dst_stride_row,
                                               dst_stride_col,
                                               1,
                                               n_iter,
                                               K,
                                               m_packed_n_step);
            });
        } else {
            const size_t m_blocks = (M + m_packed_m_step - 1) / m_packed_m_step;
            const size_t n_blocks = (N + m_packed_n_step - 1) / m_packed_n_step;
            std::vector<uint8_t> fallback_lhs_buf;
            uint8_t* lhs_packed = nullptr;
            bool layoutValid = false;
            const bool svlValid = runWithSmeSvL(m_packed_svl, [&] {
                layoutValid = hasCompatiblePackedLayout(mopaInterface.get_n_step());
                if (!layoutValid) {
                    return;
                }
                const size_t req_lhs_bytes =
                    kai_get_lhs_packed_size_lhs_pack_f32p2vlx1_f32_sme(M, K, m_packed_m_step, kr, sr);
                if (lhsPackedMem && lhsPackedMem->getSize() >= req_lhs_bytes) {
                    lhs_packed = lhsPackedMem->getDataAs<uint8_t>();
                } else {
                    fallback_lhs_buf.resize(req_lhs_bytes);
                    lhs_packed = fallback_lhs_buf.data();
                }
                kai_run_lhs_pack_f32p2vlx1_f32_sme(M,
                                                   K,
                                                   kai_get_m_step_lhs_pack_f32p2vlx1_f32_sme(mr),
                                                   kr,
                                                   sr,
                                                   0,
                                                   lhs,
                                                   K * sizeof(float),
                                                   lhs_packed);
            });
            OPENVINO_ASSERT(svlValid, "Failed to set SME streaming vector length");
            OPENVINO_ASSERT(layoutValid, "Incompatible KleidiAI SME2 MOPA layout");

            const size_t num_threads = std::max<size_t>(1, static_cast<size_t>(cpu_parallel->get_num_threads()));
            // Do not split a MOPA rectangle smaller than the workload's fixed row/column granularity.
            constexpr size_t mopaMinRowsPerSplit = 512;
            constexpr size_t mopaMinColumnsPerSplit = 3072;
            const size_t max_m_chunks = std::max<size_t>(1, M / mopaMinRowsPerSplit);
            const size_t max_n_chunks = std::max<size_t>(1, N / mopaMinColumnsPerSplit);
            const size_t m_chunks = std::min({m_blocks, max_m_chunks, num_threads});
            const size_t n_chunks = std::min({n_blocks, max_n_chunks, std::max<size_t>(1, num_threads / m_chunks)});
            const size_t total_chunks = m_chunks * n_chunks;
            cpu_parallel->parallel_for(total_chunks, [&](size_t chunk_idx) {
                const size_t m_chunk = chunk_idx / n_chunks;
                const size_t n_chunk = chunk_idx % n_chunks;
                const size_t start_m_block = (m_chunk * m_blocks) / m_chunks;
                const size_t end_m_block = ((m_chunk + 1) * m_blocks) / m_chunks;
                const size_t start_n_block = (n_chunk * n_blocks) / n_chunks;
                const size_t end_n_block = ((n_chunk + 1) * n_blocks) / n_chunks;
                const size_t m_start = start_m_block * m_packed_m_step;
                const size_t m_iter = std::min(M, end_m_block * m_packed_m_step) - m_start;
                const size_t n_start = start_n_block * m_packed_n_step;
                const size_t n_iter = std::min(N, end_n_block * m_packed_n_step) - n_start;
                size_t rhs_offset = 0;
                size_t dst_offset = 0;
                bool layoutValid = false;
                const bool svlValid = runWithSmeSvL(m_packed_svl, [&] {
                    layoutValid = hasCompatiblePackedLayout(mopaInterface.get_n_step());
                    if (!layoutValid) {
                        return;
                    }
                    const size_t lhs_offset = mopaInterface.get_lhs_packed_offset(m_start, K);
                    rhs_offset = mopaInterface.get_rhs_packed_offset(n_start, K);
                    dst_offset = mopaInterface.get_dst_offset(m_start, n_start, dst_stride_row);
                    mopaInterface.run_matmul(m_iter,
                                             n_iter,
                                             K,
                                             lhs_packed + lhs_offset,
                                             rhs_packed + rhs_offset,
                                             dst + dst_offset / sizeof(float),
                                             dst_stride_row,
                                             dst_stride_col,
                                             -std::numeric_limits<float>::infinity(),
                                             std::numeric_limits<float>::infinity());
                });
                OPENVINO_ASSERT(svlValid && layoutValid, "Incompatible KleidiAI SME2 MOPA worker state");
                restoreNonFiniteF32Sme2Outputs(lhs + static_cast<size_t>(m_start) * static_cast<size_t>(K),
                                               static_cast<size_t>(K) * sizeof(float),
                                               rhs_packed + rhs_offset,
                                               dst + dst_offset / sizeof(float),
                                               dst_stride_row,
                                               dst_stride_col,
                                               m_iter,
                                               n_iter,
                                               K,
                                               m_packed_n_step);
            });
        }
    }
};

template <>
class uKernel<KAIKernelTag::F32_NEON_MLA> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_f32_f32p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_n_step_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_nr_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_kr_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_sr_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_lhs_offset_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_rhs_packed_offset_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_dst_offset_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_dst_size_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_run_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla};
    MemoryPtr rhsPackedMem;

public:
    uKernel(size_t N, size_t K) {
        this->N = N;
        this->K = K;
        this->BLOCK_SIZE = 8;
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }  // end of uKernel()...

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_f32p8x1biasf32_f32_f32_neon(N, K);
    }

    void packData([[maybe_unused]] bool isTransposed,
                  MemoryCPtr packedWeights,
                  MemoryPtr biasMem,
                  [[maybe_unused]] bool hasBias,
                  [[maybe_unused]] float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        auto* rhs = static_cast<float*>(packedWeights->getData());
        rhsPackedMem = rhsPackedMemory;
        const size_t rhs_stride = N * sizeof(float);
        auto* bias = biasMem->getDataAs<float>();
        auto* rhs_packed = static_cast<float*>(rhsPackedMemory->getData());
        kai_run_rhs_pack_kxn_f32p8x1biasf32_f32_f32_neon(1,
                                                         N,
                                                         K,
                                                         nr,
                                                         kr,
                                                         sr,
                                                         rhs_stride,
                                                         rhs,
                                                         bias,
                                                         nullptr,
                                                         rhs_packed,
                                                         0,
                                                         nullptr);
    }

    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::F32_NEON_MLA;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto _ukernel = std::get<kai_matmul_clamp_f32_f32_f32p_ukernel>(getuKernelInterface());
        size_t n_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
        auto* rhs_packed = static_cast<float*>(rhsPackedMem->getData());
        const size_t dst_stride_row = N * sizeof(float);
        auto* dst = dstMem->getDataAs<float>();
        auto* lhs = srcMem->getDataAs<float>();
        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        cpu_parallel->parallel_for(n_blocks, [&](size_t n_block) {
            size_t n_start = (n_block * BLOCK_SIZE);
            size_t n_end = std::min(n_start + BLOCK_SIZE, N);
            size_t n_block_size = n_end - n_start;
            const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_start, K);
            const size_t dst_offset = _ukernel.get_dst_offset(0, n_start, dst_stride_row);
            const float* rhs_ptr = (rhs_packed + rhs_packed_offset / sizeof(float));
            float* dst_ptr = (dst + dst_offset / (sizeof(float)));

            _ukernel.run_matmul(M,
                                n_block_size,
                                K,
                                lhs,
                                lhs_stride,
                                rhs_ptr,
                                dst_ptr,
                                dst_stride_row,
                                dst_stride_col,
                                FLOAT_MIN,
                                FLOAT_MAX);
        });
    }  // end of execute()...
};

// Kernel interfaces for the INT8 per-channel symmetric path (qai8dxp LHS, qsi8cxp RHS).
// gemv runs single-row calls when the CPU allows it, gemm everything else (see selectKernel()).
// Both kernels must read the same packed RHS. Under MSVC each pair falls back to a single kernel.
template <KAIKernelTag tag>
struct Qai8dxpQsi8cxpKernels;

template <>
struct Qai8dxpQsi8cxpKernels<KAIKernelTag::I8_NEON_DOTPROD> {
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel gemv{
        kai_get_m_step_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4x4_1x4_neon_dotprod};
#if !defined(_MSC_VER)
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel gemm{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod};
#else
    // MSVC builds only the KleidiAI assembly kernels, which do not include the 16x4 dotprod GEMM
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel gemm = gemv;
#endif
};

template <>
struct Qai8dxpQsi8cxpKernels<KAIKernelTag::I8_NEON_IMM> {
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel gemm{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm};
#if !defined(_MSC_VER)
    // dotprod GEMV sharing the qsi8cxp4x8 packed RHS of the i8mm GEMM
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel gemv{
        kai_get_m_step_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod};
#else
    // MSVC builds only the KleidiAI assembly kernels, which do not include the 1x8 dotprod GEMV
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel gemv = gemm;
#endif
};

// Common implementation of the INT8 per-channel symmetric uKernels
template <KAIKernelTag tag>
class uKernelQai8dxpQsi8cxp : public uKernelBase {
private:
    using Kernels = Qai8dxpQsi8cxpKernels<tag>;
    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;
    // Whether single-row calls may run Kernels::gemv
    bool useGemv;

public:
    uKernelQai8dxpQsi8cxp(size_t N, size_t K, MemoryPtr& lhsPackedMem, bool useGemv)
        : lhsPackedMem(lhsPackedMem),
          useGemv(useGemv) {
        this->N = N;
        this->K = K;
        this->BLOCK_SIZE = 16;
        this->nr = Kernels::gemm.get_nr();
        this->kr = Kernels::gemm.get_kr();
        this->sr = Kernels::gemm.get_sr();
        OPENVINO_ASSERT(Kernels::gemv.get_nr() == nr && Kernels::gemv.get_kr() == kr && Kernels::gemv.get_sr() == sr,
                        "INT8 GEMV and GEMM kernels must share the packed RHS layout");
        OPENVINO_ASSERT(BLOCK_SIZE % Kernels::gemm.get_m_step() == 0 && BLOCK_SIZE % Kernels::gemm.get_mr() == 0 &&
                            BLOCK_SIZE % Kernels::gemv.get_mr() == 0,
                        "INT8 LHS block size must be a multiple of the GEMM m_step and of the GEMV and GEMM mr");
    }  // end of uKernelQai8dxpQsi8cxp()...

    /// @brief Kernel used by execute() for a call with M rows
    /// @param M number of LHS rows of the call
    /// @param gemvAllowed whether the GEMV kernel may run on this CPU
    /// @return GEMV for single-row calls when allowed, GEMM otherwise
    static const kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel& selectKernel(size_t M, bool gemvAllowed) noexcept {
        return (gemvAllowed && M == 1) ? Kernels::gemv : Kernels::gemm;
    }

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_qsi8cxp_qsi8cx_neon(N, K, nr, kr, sr);
    }

    void packData([[maybe_unused]] bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  [[maybe_unused]] bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        rhsPackedMem = rhsPackedMemory;
        auto* rhs_native_qs8cx = weightsMemory->getDataAs<int8_t>();
        auto* bias = biasMem->getDataAs<float>();
        auto* rhs_packed_qs8cx = static_cast<int8_t*>(rhsPackedMem->getData());
        kai_rhs_pack_qsi8cx_params params{};
        params.lhs_zero_point = 1;
        kai_run_rhs_pack_kxn_qsi8cxp_qsi8cx_neon(1,
                                                 N,
                                                 K,
                                                 nr,
                                                 kr,
                                                 sr,
                                                 rhs_native_qs8cx,
                                                 bias,
                                                 rhs_scales,
                                                 rhs_packed_qs8cx,
                                                 0,
                                                 &params);
    }

    // The GEMM; execute() picks the kernel per call with selectKernel()
    KernelInterface getuKernelInterface() override {
        return Kernels::gemm;
    }

    KAIKernelTag getKernelTag() override {
        return tag;
    }

    // Fits the packed LHS layout of either kernel, so one scratchpad serves both
    size_t getLHSPackedSize(size_t m) override {
        const size_t _m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const size_t gemv_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(BLOCK_SIZE,
                                                                                              K,
                                                                                              Kernels::gemv.get_mr(),
                                                                                              Kernels::gemv.get_kr(),
                                                                                              Kernels::gemv.get_sr());
        const size_t gemm_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(BLOCK_SIZE,
                                                                                              K,
                                                                                              Kernels::gemm.get_mr(),
                                                                                              Kernels::gemm.get_kr(),
                                                                                              Kernels::gemm.get_sr());
        const size_t lhsPackedSize = std::max(gemv_block_in_bytes, gemm_block_in_bytes) * _m_blocks;
        return lhsPackedSize;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        const auto& _ukernel = selectKernel(M, useGemv);
        const size_t m_step = BLOCK_SIZE;
        const size_t n_step = _ukernel.get_n_step();
        const size_t M_BLOCKS = (M + m_step - 1) / m_step;
        const size_t N_BLOCKS = (N + n_step - 1) / n_step;
        const size_t lhs_packed_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step,
                                                                                                    K,
                                                                                                    _ukernel.get_mr(),
                                                                                                    _ukernel.get_kr(),
                                                                                                    _ukernel.get_sr());
        const size_t lhs_packed_offset = _ukernel.get_lhs_packed_offset(0, K);
        const size_t lhs_stride = K * sizeof(float);

        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed_lowp = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed_lowp = rhsPackedMem->getDataAs<int8_t>();

        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;
        cpu_parallel->parallel_for(M_BLOCKS, [&](size_t m_blk) {
            const size_t M_iter = std::min(M - m_blk * m_step, m_step);
            auto* lhs_packed_block = lhs_packed_lowp + m_blk * lhs_packed_block_in_bytes;

            kai_run_lhs_quant_pack_qai8dxp_f32(M_iter,
                                               K,
                                               _ukernel.get_mr(),
                                               _ukernel.get_kr(),
                                               _ukernel.get_sr(),
                                               0,
                                               lhs + m_blk * m_step * K,  // LHS (F32)
                                               lhs_stride,
                                               lhs_packed_block  // lhs packed output
            );
            cpu_parallel->parallel_for(N_BLOCKS, [&](size_t n_blk) {
                //  matmul exec
                const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_blk * n_step, K);
                const size_t dst_offset = _ukernel.get_dst_offset(m_blk * m_step, n_blk * n_step, dst_stride_row);
                const auto* rhs_ptr = static_cast<const void*>(rhs_packed_lowp + rhs_packed_offset);
                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);
                float* dst_ptr = (dst + dst_offset / sizeof(float));
                const size_t N_iter = std::min(N - n_blk * n_step, n_step);
                _ukernel.run_matmul(M_iter,
                                    N_iter,
                                    K,
                                    lhs_ptr,
                                    rhs_ptr,
                                    dst_ptr,
                                    dst_stride_row,
                                    dst_stride_col,
                                    FLOAT_MIN,
                                    FLOAT_MAX);
            });
        });
    }  // end of execute()...
};

template <>
class uKernel<KAIKernelTag::I8_NEON_DOTPROD> : public uKernelQai8dxpQsi8cxp<KAIKernelTag::I8_NEON_DOTPROD> {
public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem) : uKernelQai8dxpQsi8cxp(N, K, lhsPackedMem, true) {}
};

template <>
class uKernel<KAIKernelTag::I8_NEON_IMM> : public uKernelQai8dxpQsi8cxp<KAIKernelTag::I8_NEON_IMM> {
public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem, bool hasDotprod)
        : uKernelQai8dxpQsi8cxp(N, K, lhsPackedMem, hasDotprod) {}
};

template <>
class uKernel<KAIKernelTag::I4_NEON_DOTPROD> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod};
    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        this->BLOCK_SIZE = uKernelInterface.get_m_step();
        this->mr = uKernelInterface.get_mr();
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }  // end of uKernel()...

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(N, K, nr, kr, sr);
    }

    void packData(bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        rhsPackedMem = rhsPackedMemory;
        kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 0;
        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto* bias_ptr = (hasBias) ? biasMem->getDataAs<float>() : nullptr;
        auto* rhs_packed_qs4cx = static_cast<int8_t*>(rhsPackedMem->getData());
        if (isTransposed) {
            kai_run_rhs_pack_kxn_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   bias_ptr,
                                                   rhs_scales,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        } else {
            kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   bias_ptr,
                                                   rhs_scales,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        }
    }

    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::I4_NEON_DOTPROD;
    }

    size_t getLHSPackedSize(size_t m) override {
        const size_t _m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
        this->packedlhs_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(BLOCK_SIZE, K, mr, kr, sr);
        const size_t lhsPackedSize = packedlhs_block_in_bytes * _m_blocks;
        return lhsPackedSize;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel _ukernel =
            std::get<kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel>(getuKernelInterface());
        auto* lhs_packed_lowp = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed_lowp = rhsPackedMem->getDataAs<int8_t>();
        size_t m_step = _ukernel.get_m_step();
        size_t n_step = _ukernel.get_n_step();
        const size_t M_BLOCKS = (M + m_step - 1) / m_step;
        const size_t N_BLOCKS = (N + n_step - 1) / n_step;
        const size_t lhs_packed_offset = _ukernel.get_lhs_packed_offset(0, K);
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();
        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;
        cpu_parallel->parallel_for(M_BLOCKS, [&](size_t m_blk) {
            const size_t M_iter = std::min(M - m_blk * m_step, m_step);
            auto* lhs_packed_block = lhs_packed_lowp + m_blk * packedlhs_block_in_bytes;
            kai_run_lhs_quant_pack_qai8dxp_f32(M_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_blk * m_step * K,  // LHS (F32)
                                               lhs_stride,
                                               lhs_packed_block  // lhs packed output
            );
            cpu_parallel->parallel_for(N_BLOCKS, [&](size_t n_blk) {
                //  matmul exec
                const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_blk * n_step, K);
                const size_t dst_offset = _ukernel.get_dst_offset(m_blk * m_step, n_blk * n_step, dst_stride_row);
                const auto* rhs_ptr = static_cast<const void*>(rhs_packed_lowp + rhs_packed_offset);
                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);
                float* dst_ptr = (dst + dst_offset / sizeof(float));
                const size_t N_iter = std::min(N - n_blk * n_step, n_step);
                _ukernel.run_matmul(M_iter,
                                    N_iter,
                                    K,
                                    lhs_ptr,
                                    rhs_ptr,
                                    dst_ptr,
                                    dst_stride_row,
                                    dst_stride_col,
                                    FLOAT_MIN,
                                    FLOAT_MAX);
            });
        });

    }  // end of execute()...
};

template <>
class uKernel<KAIKernelTag::I4_NEON_IMM> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm};
    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        this->BLOCK_SIZE = uKernelInterface.get_m_step();
        this->mr = uKernelInterface.get_mr();
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }  // end of uKernel()...

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(N, K, nr, kr, sr);
    }

    void packData(bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        rhsPackedMem = rhsPackedMemory;
        kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 0;
        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto* bias_ptr = (hasBias) ? biasMem->getDataAs<float>() : nullptr;
        auto* rhs_packed_qs4cx = static_cast<int8_t*>(rhsPackedMem->getData());
        if (isTransposed) {
            kai_run_rhs_pack_kxn_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   bias_ptr,
                                                   rhs_scales,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        } else {
            kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   bias_ptr,
                                                   rhs_scales,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        }
    }

    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::I4_NEON_IMM;
    }

    size_t getLHSPackedSize(size_t m) override {
        const size_t _m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
        this->packedlhs_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(BLOCK_SIZE, K, mr, kr, sr);
        const size_t lhsPackedSize = packedlhs_block_in_bytes * _m_blocks;
        return lhsPackedSize;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel _ukernel =
            std::get<kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel>(getuKernelInterface());
        auto* lhs_packed_lowp = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed_lowp = rhsPackedMem->getDataAs<int8_t>();
        size_t m_step = _ukernel.get_m_step();
        size_t n_step = _ukernel.get_n_step();
        const size_t M_BLOCKS = (M + m_step - 1) / m_step;
        const size_t N_BLOCKS = (N + n_step - 1) / n_step;
        const size_t lhs_packed_offset = _ukernel.get_lhs_packed_offset(0, K);
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();
        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(M_BLOCKS, [&](size_t m_blk) {
            const size_t M_iter = std::min(M - m_blk * m_step, m_step);
            auto* lhs_packed_block = lhs_packed_lowp + m_blk * packedlhs_block_in_bytes;
            kai_run_lhs_quant_pack_qai8dxp_f32(M_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_blk * m_step * K,  // LHS (F32)
                                               lhs_stride,
                                               lhs_packed_block  // lhs packed output
            );
            cpu_parallel->parallel_for(N_BLOCKS, [&](size_t n_blk) {
                //  matmul exec
                const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_blk * n_step, K);
                const size_t dst_offset = _ukernel.get_dst_offset(m_blk * m_step, n_blk * n_step, dst_stride_row);
                const auto* rhs_ptr = static_cast<const void*>(rhs_packed_lowp + rhs_packed_offset);
                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);
                float* dst_ptr = (dst + dst_offset / sizeof(float));
                const size_t N_iter = std::min(N - n_blk * n_step, n_step);
                _ukernel.run_matmul(M_iter,
                                    N_iter,
                                    K,
                                    lhs_ptr,
                                    rhs_ptr,
                                    dst_ptr,
                                    dst_stride_row,
                                    dst_stride_col,
                                    FLOAT_MIN,
                                    FLOAT_MAX);
            });
        });

    }  // end of execute()...
};

template <>
class uKernel<KAIKernelTag::I4_NEON_IMM_GROUP> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm};
    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;
    size_t group_size;

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem, const MemoryArgs& memory) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        auto scales = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        OPENVINO_ASSERT(scales.size() > 1,
                        "Group quantization requires the scales tensor to have at least 2 dimensions.Got ",
                        scales.size(),
                        " dimension(s).");
        group_size = K / scales[1];
        OPENVINO_ASSERT(group_size % 32 == 0, "Group_size must be a multiple of 32");
        this->BLOCK_SIZE = uKernelInterface.get_m_step();
        this->mr = uKernelInterface.get_mr();
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(N, K, nr, kr, sr, group_size, kai_dt_bf16);
    }

    void packData(bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        rhsPackedMem = rhsPackedMemory;
        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto* bias_ptr = (hasBias) ? biasMem->getDataAs<float>() : nullptr;
        auto scale_stride = (K / group_size) * sizeof(uint16_t);
        auto* rhs_packed = rhsPackedMem->getData();

        // KAI packing kernel qsu4c32s1s0 - expects unsigned 4bit values, OpenVINO generates signed 2's complement,
        // hence the conversion is requied
        const size_t weightBytes = N * K / 2;
        std::vector<uint8_t> convertedRhs(weightBytes);
        for (size_t i = 0; i < weightBytes; i++) {
            convertedRhs[i] = rhs_native_qs4cx[i] ^ 0x88U;
        }

        // Convert F32 scales to bf16 as KAI kernel accepts only BF16
        const size_t numScales = N * (K / group_size);
        std::vector<uint16_t> scalesBf16(numScales);
        for (size_t i = 0; i < numScales; i++) {
            scalesBf16[i] = ov::bfloat16(rhs_scales[i]).to_bits();
        }

        if (isTransposed) {
            kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0_params params_kxn{};
            params_kxn.lhs_zero_point = 1;
            params_kxn.rhs_zero_point = 8;
            params_kxn.scale_dt = kai_dt_bf16;
            kai_run_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0(1,
                                                      N,
                                                      K,
                                                      nr,
                                                      kr,
                                                      sr,
                                                      group_size,
                                                      convertedRhs.data(),
                                                      N / 2,
                                                      bias_ptr,
                                                      scalesBf16.data(),
                                                      scale_stride,
                                                      rhs_packed,
                                                      0,
                                                      &params_kxn);
        } else {
            kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params_nxk{};
            params_nxk.lhs_zero_point = 1;
            params_nxk.rhs_zero_point = 8;
            params_nxk.scale_dt = kai_dt_bf16;
            kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(1,
                                                      N,
                                                      K,
                                                      nr,
                                                      kr,
                                                      sr,
                                                      group_size,
                                                      convertedRhs.data(),
                                                      K / 2,
                                                      bias_ptr,
                                                      scalesBf16.data(),
                                                      scale_stride,
                                                      rhs_packed,
                                                      0,
                                                      &params_nxk);
        }
    }

    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::I4_NEON_IMM_GROUP;
    }

    size_t getLHSPackedSize(size_t m) override {
        const size_t _m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
        this->packedlhs_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(BLOCK_SIZE, K, mr, kr, sr);
        const size_t lhsPackedSize = packedlhs_block_in_bytes * _m_blocks;
        return lhsPackedSize;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel _ukernel =
            std::get<kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel>(getuKernelInterface());

        auto* lhs_packed_lowp = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed_lowp = rhsPackedMem->getDataAs<int8_t>();
        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();
        size_t m_step = BLOCK_SIZE;
        size_t n_step = _ukernel.get_n_step();
        const size_t M_BLOCKS = (M + m_step - 1) / m_step;
        const size_t N_BLOCKS = (N + n_step - 1) / n_step;
        const size_t lhs_packed_offset = _ukernel.get_lhs_packed_offset(0, K);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(M_BLOCKS, [&](size_t m_blk) {
            const size_t M_iter = std::min(M - m_blk * m_step, m_step);
            auto* lhs_packed_block = lhs_packed_lowp + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qai8dxp_f32(M_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_blk * m_step * K,  // LHS (F32)
                                               lhs_stride,
                                               lhs_packed_block  // lhs packed output
            );
            cpu_parallel->parallel_for(N_BLOCKS, [&](size_t n_blk) {
                //  matmul exec
                const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_blk * n_step, K, group_size);
                const size_t dst_offset = _ukernel.get_dst_offset(m_blk * m_step, n_blk * n_step, dst_stride_row);
                const auto* rhs_ptr = static_cast<const void*>(rhs_packed_lowp + rhs_packed_offset);
                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);
                float* dst_ptr = (dst + dst_offset / sizeof(float));
                const size_t N_iter = std::min(N - n_blk * n_step, n_step);

                _ukernel.run_matmul(M_iter,
                                    N_iter,
                                    K,
                                    group_size,
                                    lhs_ptr,
                                    rhs_ptr,
                                    dst_ptr,
                                    dst_stride_row,
                                    dst_stride_col,
                                    FLOAT_MIN,
                                    FLOAT_MAX);
            });
        });
    }  // end of execute()...
};

template <>
class uKernel<KAIKernelTag::I4_NEON_DOTPROD_GROUP> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp4x4_qsi4c32p8x4_4x8_neon_dotprod};
    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;
    size_t group_size;

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem, const MemoryArgs& memory) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        auto scales = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        OPENVINO_ASSERT(scales.size() > 1,
                        "Group quantization requires the scales tensor to have at least 2 dimensions. Got ",
                        scales.size(),
                        " dimension(s).");
        group_size = K / scales[1];
        OPENVINO_ASSERT(group_size % 32 == 0, "Group_size must be a multiple of 32");
        this->BLOCK_SIZE = uKernelInterface.get_m_step();
        this->mr = uKernelInterface.get_mr();
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(N, K, nr, kr, sr, group_size, kai_dt_bf16);
    }

    void packData(bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        rhsPackedMem = rhsPackedMemory;
        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto* bias_ptr = (hasBias) ? biasMem->getDataAs<float>() : nullptr;
        auto scale_stride = (K / group_size) * sizeof(uint16_t);
        auto* rhs_packed = rhsPackedMem->getData();

        // KAI packing kernel qsu4c32s1s0 - expects unsigned 4bit values, OpenVINO generates signed 2's complement,
        // hence the conversion is requied
        const size_t weightBytes = N * K / 2;
        std::vector<uint8_t> convertedRhs(weightBytes);
        for (size_t i = 0; i < weightBytes; i++) {
            convertedRhs[i] = rhs_native_qs4cx[i] ^ 0x88U;
        }

        // Convert F32 scales to bf16 as KAI kernel accepts only BF16
        const size_t numScales = N * (K / group_size);
        std::vector<uint16_t> scalesBf16(numScales);
        for (size_t i = 0; i < numScales; i++) {
            scalesBf16[i] = ov::bfloat16(rhs_scales[i]).to_bits();
        }

        if (isTransposed) {
            kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0_params params_kxn{};
            params_kxn.lhs_zero_point = 1;
            params_kxn.rhs_zero_point = 8;
            params_kxn.scale_dt = kai_dt_bf16;
            kai_run_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0(1,
                                                      N,
                                                      K,
                                                      nr,
                                                      kr,
                                                      sr,
                                                      group_size,
                                                      convertedRhs.data(),
                                                      N / 2,
                                                      bias_ptr,
                                                      scalesBf16.data(),
                                                      scale_stride,
                                                      rhs_packed,
                                                      0,
                                                      &params_kxn);
        } else {
            kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params_nxk{};
            params_nxk.lhs_zero_point = 1;
            params_nxk.rhs_zero_point = 8;
            params_nxk.scale_dt = kai_dt_bf16;
            kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(1,
                                                      N,
                                                      K,
                                                      nr,
                                                      kr,
                                                      sr,
                                                      group_size,
                                                      convertedRhs.data(),
                                                      K / 2,
                                                      bias_ptr,
                                                      scalesBf16.data(),
                                                      scale_stride,
                                                      rhs_packed,
                                                      0,
                                                      &params_nxk);
        }
    }

    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::I4_NEON_DOTPROD_GROUP;
    }

    size_t getLHSPackedSize(size_t m) override {
        const size_t _m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
        this->packedlhs_block_in_bytes = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(BLOCK_SIZE, K, mr, kr, sr);
        const size_t lhsPackedSize = packedlhs_block_in_bytes * _m_blocks;
        return lhsPackedSize;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel _ukernel =
            std::get<kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel>(getuKernelInterface());

        auto* lhs_packed_lowp = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed_lowp = rhsPackedMem->getDataAs<int8_t>();
        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();
        size_t m_step = BLOCK_SIZE;
        size_t n_step = _ukernel.get_n_step();
        const size_t M_BLOCKS = (M + m_step - 1) / m_step;
        const size_t N_BLOCKS = (N + n_step - 1) / n_step;
        const size_t lhs_packed_offset = _ukernel.get_lhs_packed_offset(0, K);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(M_BLOCKS, [&](size_t m_blk) {
            const size_t M_iter = std::min(M - m_blk * m_step, m_step);
            auto* lhs_packed_block = lhs_packed_lowp + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qai8dxp_f32(M_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_blk * m_step * K,  // LHS (F32)
                                               lhs_stride,
                                               lhs_packed_block  // lhs packed output
            );
            cpu_parallel->parallel_for(N_BLOCKS, [&](size_t n_blk) {
                //  matmul exec
                const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_blk * n_step, K, group_size);
                const size_t dst_offset = _ukernel.get_dst_offset(m_blk * m_step, n_blk * n_step, dst_stride_row);
                const auto* rhs_ptr = static_cast<const void*>(rhs_packed_lowp + rhs_packed_offset);
                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);
                float* dst_ptr = (dst + dst_offset / sizeof(float));
                const size_t N_iter = std::min(N - n_blk * n_step, n_step);

                _ukernel.run_matmul(M_iter,
                                    N_iter,
                                    K,
                                    group_size,
                                    lhs_ptr,
                                    rhs_ptr,
                                    dst_ptr,
                                    dst_stride_row,
                                    dst_stride_col,
                                    FLOAT_MIN,
                                    FLOAT_MAX);
            });
        });
    }  // end of execute()...
};
template <>
class uKernel<KAIKernelTag::I4_NEON_DOTPROD_GROUP_ASYM> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod,
        kai_run_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod};

    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;
    MemoryCPtr rhsZeroPointsMem;
    size_t group_size = 0;

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem, const MemoryArgs& memory) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        const auto scalesDims = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        OPENVINO_ASSERT(scalesDims.size() > 1,
                        "Group quantization requires scales with at least two dimensions. Got ",
                        scalesDims.size(),
                        ".");
        OPENVINO_ASSERT(scalesDims[1] != 0 && K % scalesDims[1] == 0, "Invalid scales shape for group quantization.");
        group_size = K / scalesDims[1];
        OPENVINO_ASSERT(group_size % 32 == 0, "Group size must be a multiple of 32. Got ", group_size);
        rhsZeroPointsMem = memory.at(ARG_WEI | ARG_ATTR_ZERO_POINTS);
        OPENVINO_ASSERT(rhsZeroPointsMem, "INT4 asymmetric group quantization requires weight zero-points.");

        const auto zeroPointDims = rhsZeroPointsMem->getDesc().getShape().getDims();

        OPENVINO_ASSERT(zeroPointDims == scalesDims, "Zero-point and scale tensors must have the same shape.");
        const auto zpPrec = rhsZeroPointsMem->getDescPtr()->getPrecision();
        OPENVINO_ASSERT(zpPrec == ov::element::u4 || zpPrec == ov::element::f32,
                        "INT4 asymmetric group KleidiAI kernel expects u4 or f32 "
                        "zero-points. Got ",
                        zpPrec,
                        ".");
        this->BLOCK_SIZE = uKernelInterface.get_m_step();
        this->mr = uKernelInterface.get_mr();
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(N, K, nr, kr, group_size);
    }

    void packData(bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        OPENVINO_ASSERT(rhs_scales != nullptr, "INT4 asymmetric group quantization requires scales.");

        OPENVINO_ASSERT(!isTransposed, "ASYM qai4c32p path currently supports non-transposed NxK weights.");

        OPENVINO_ASSERT(rhsZeroPointsMem, "INT4 asymmetric group quantization requires zero-points.");

        rhsPackedMem = rhsPackedMemory;

        const auto* bias_ptr = hasBias ? biasMem->getDataAs<float>() : nullptr;

        const size_t groups_per_row = K / group_size;
        const size_t num_zero_points = N * groups_per_row;
        const size_t weight_bytes = N * K / 2;

        const auto* rhs_qau4_s1s0 = weightsMemory->getDataAs<uint8_t>();

        std::vector<uint8_t> rhs_qau4_s0s1(weight_bytes);
        for (size_t i = 0; i < weight_bytes; ++i) {
            const uint8_t b = rhs_qau4_s1s0[i];

            rhs_qau4_s0s1[i] = static_cast<uint8_t>(((b & 0x0FU) << 4) | ((b & 0xF0U) >> 4));
        }

        // Read a logical U4 value from OpenVINO's packed s1s0 storage.
        auto read_u4_s1s0 = [](const uint8_t* data, size_t index) -> uint8_t {
            const uint8_t b = data[index / 2];

            return (index & 1U) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
        };

        const auto* zp_qau4_s1s0 = rhsZeroPointsMem->getDataAs<uint8_t>();

        std::vector<float> zero_points_f32(num_zero_points);

        for (size_t i = 0; i < num_zero_points; ++i) {
            const int32_t zp_signed = static_cast<int32_t>(read_u4_s1s0(zp_qau4_s1s0, i)) - 8;

            zero_points_f32[i] = -static_cast<float>(zp_signed) * rhs_scales[i];
        }

        kai_rhs_pack_nxk_qai4c32p_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 8;

        kai_run_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(1,
                                                                   N,
                                                                   K,
                                                                   nr,
                                                                   kr,
                                                                   sr,
                                                                   group_size,
                                                                   rhs_qau4_s0s1.data(),
                                                                   zero_points_f32.data(),
                                                                   bias_ptr,
                                                                   rhs_scales,
                                                                   rhsPackedMem->getData(),
                                                                   0,
                                                                   &params);
    }
    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::I4_NEON_DOTPROD_GROUP_ASYM;
    }

    size_t getLHSPackedSize(size_t m) override {
        const size_t m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;

        packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f32_neon(BLOCK_SIZE, K, group_size, mr, kr, sr);

        return m_blocks * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        const auto ukernel = std::get<kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel>(getuKernelInterface());

        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();

        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;

        const size_t lhs_packed_offset = ukernel.get_lhs_packed_offset(0, K, group_size);

        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_iter = std::min(M - m_blk * m_step, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qsi8d32pscalef32_f32_neon(m_iter,
                                                             K,
                                                             group_size,
                                                             mr,
                                                             kr,
                                                             sr,
                                                             0,
                                                             lhs + m_blk * m_step * K,
                                                             lhs_stride,
                                                             lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K, group_size);

                const size_t dst_offset = ukernel.get_dst_offset(m_blk * m_step, n_start, dst_stride_row);

                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);

                auto* dst_ptr = dst + dst_offset / sizeof(float);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   group_size,
                                   lhs_ptr,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   FLOAT_MIN,
                                   FLOAT_MAX);
            });
        });
    }
};

template <>
class uKernel<KAIKernelTag::I4_NEON_IMM_GROUP_ASYM> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_run_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm};

    MemoryPtr rhsPackedMem;
    MemoryPtr& lhsPackedMem;
    MemoryCPtr rhsZeroPointsMem;
    size_t group_size = 0;

public:
    uKernel(size_t N, size_t K, MemoryPtr& lhsPackedMem, const MemoryArgs& memory) : lhsPackedMem(lhsPackedMem) {
        this->N = N;
        this->K = K;
        const auto scalesDims = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        OPENVINO_ASSERT(scalesDims.size() > 1,
                        "Group quantization requires scales with at least two dimensions. Got ",
                        scalesDims.size(),
                        ".");
        OPENVINO_ASSERT(scalesDims[1] != 0 && K % scalesDims[1] == 0, "Invalid scales shape for group quantization.");
        group_size = K / scalesDims[1];
        OPENVINO_ASSERT(group_size % 32 == 0, "Group size must be a multiple of 32. Got ", group_size);
        rhsZeroPointsMem = memory.at(ARG_WEI | ARG_ATTR_ZERO_POINTS);
        OPENVINO_ASSERT(rhsZeroPointsMem, "INT4 asymmetric group quantization requires weight zero-points.");

        const auto zeroPointDims = rhsZeroPointsMem->getDesc().getShape().getDims();

        OPENVINO_ASSERT(zeroPointDims == scalesDims, "Zero-point and scale tensors must have the same shape.");
        const auto zpPrec = rhsZeroPointsMem->getDescPtr()->getPrecision();
        OPENVINO_ASSERT(zpPrec == ov::element::u4 || zpPrec == ov::element::f32,
                        "INT4 asymmetric group KleidiAI kernel expects u4 or f32 "
                        "zero-points. Got ",
                        zpPrec,
                        ".");
        this->BLOCK_SIZE = uKernelInterface.get_m_step();
        this->mr = uKernelInterface.get_mr();
        this->nr = uKernelInterface.get_nr();
        this->kr = uKernelInterface.get_kr();
        this->sr = uKernelInterface.get_sr();
    }

    size_t get_rhsPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(N, K, nr, kr, group_size);
    }

    void packData(bool isTransposed,
                  MemoryCPtr weightsMemory,
                  MemoryPtr biasMem,
                  bool hasBias,
                  float* rhs_scales,
                  MemoryPtr rhsPackedMemory) override {
        OPENVINO_ASSERT(rhs_scales != nullptr, "INT4 asymmetric group quantization requires scales.");

        OPENVINO_ASSERT(!isTransposed, "ASYM qai4c32p path currently supports non-transposed NxK weights.");

        OPENVINO_ASSERT(rhsZeroPointsMem, "INT4 asymmetric group quantization requires zero-points.");

        rhsPackedMem = rhsPackedMemory;

        const auto* bias_ptr = hasBias ? biasMem->getDataAs<float>() : nullptr;

        const size_t groups_per_row = K / group_size;
        const size_t num_zero_points = N * groups_per_row;
        const size_t weight_bytes = N * K / 2;

        const auto* rhs_qau4_s1s0 = weightsMemory->getDataAs<uint8_t>();

        std::vector<uint8_t> rhs_qau4_s0s1(weight_bytes);
        for (size_t i = 0; i < weight_bytes; ++i) {
            const uint8_t b = rhs_qau4_s1s0[i];

            rhs_qau4_s0s1[i] = static_cast<uint8_t>(((b & 0x0FU) << 4) | ((b & 0xF0U) >> 4));
        }

        // Read a logical U4 value from OpenVINO's packed s1s0 storage.
        auto read_u4_s1s0 = [](const uint8_t* data, size_t index) -> uint8_t {
            const uint8_t b = data[index / 2];

            return (index & 1U) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
        };

        const auto* zp_qau4_s1s0 = rhsZeroPointsMem->getDataAs<uint8_t>();

        std::vector<float> zero_points_f32(num_zero_points);

        for (size_t i = 0; i < num_zero_points; ++i) {
            const int32_t zp_signed = static_cast<int32_t>(read_u4_s1s0(zp_qau4_s1s0, i)) - 8;

            zero_points_f32[i] = -static_cast<float>(zp_signed) * rhs_scales[i];
        }

        kai_rhs_pack_nxk_qai4c32p_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 8;

        kai_run_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(1,
                                                                   N,
                                                                   K,
                                                                   nr,
                                                                   kr,
                                                                   sr,
                                                                   group_size,
                                                                   rhs_qau4_s0s1.data(),
                                                                   zero_points_f32.data(),
                                                                   bias_ptr,
                                                                   rhs_scales,
                                                                   rhsPackedMem->getData(),
                                                                   0,
                                                                   &params);
    }
    KernelInterface getuKernelInterface() override {
        return uKernelInterface;
    }

    KAIKernelTag getKernelTag() override {
        return KAIKernelTag::I4_NEON_IMM_GROUP_ASYM;
    }

    size_t getLHSPackedSize(size_t m) override {
        const size_t m_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;

        packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f32_neon(BLOCK_SIZE, K, group_size, mr, kr, sr);

        return m_blocks * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        const auto ukernel = std::get<kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel>(getuKernelInterface());

        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();

        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;

        const size_t lhs_packed_offset = ukernel.get_lhs_packed_offset(0, K, group_size);

        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_iter = std::min(M - m_blk * m_step, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qsi8d32pscalef32_f32_neon(m_iter,
                                                             K,
                                                             group_size,
                                                             mr,
                                                             kr,
                                                             sr,
                                                             0,
                                                             lhs + m_blk * m_step * K,
                                                             lhs_stride,
                                                             lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K, group_size);

                const size_t dst_offset = ukernel.get_dst_offset(m_blk * m_step, n_start, dst_stride_row);

                const auto* lhs_ptr = static_cast<const void*>(lhs_packed_block + lhs_packed_offset);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);

                auto* dst_ptr = dst + dst_offset / sizeof(float);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   group_size,
                                   lhs_ptr,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   FLOAT_MIN,
                                   FLOAT_MAX);
            });
        });
    }
};
}  // namespace ov::intel_cpu::kai_common
