// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "philox_uniform_jit_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "common/utils.hpp"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "nodes/executors/common/philox_uniform_executor_base.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "nodes/kernels/x64/jit_kernel_base.hpp"
#include "nodes/kernels/x64/random_uniform.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"

namespace x64 = dnnl::impl::cpu::x64;

namespace ov::intel_cpu {

namespace {

struct PhiloxUniformJitKey {
    ov::element::Type precision;

    [[nodiscard]] size_t hash() const {
        return dnnl::impl::hash_combine(0, precision.hash());
    }

    bool operator==(const PhiloxUniformJitKey& rhs) const {
        return precision == rhs.precision;
    }
};

}  // namespace

PhiloxUniformJitExecutor::PhiloxUniformJitExecutor(const PhiloxUniformAttrs& attrs,
                                                   const MemoryArgs& memory,
                                                   ExecutorContext::CPtr context)
    : PhiloxUniformExecutorBase(attrs, memory, std::move(context)) {
    updateKernelAndScratchpad(memory);
}

bool PhiloxUniformJitExecutor::updateKernelAndScratchpad(const MemoryArgs& memory) {
    const auto precision = memory.at(ARG_PHILOX_OUT)->getDescPtr()->getPrecision();

    PhiloxUniformJitKey key{precision};

    auto builder = [](const PhiloxUniformJitKey& compile_key) -> std::shared_ptr<kernel::JitKernelBase> {
        kernel::random_uniform::PhiloxGeneratorCompileParams jcp;
        jcp.out_data_type = compile_key.precision;
        return kernel::JitKernel<kernel::random_uniform::PhiloxGeneratorCompileParams,
                                 kernel::random_uniform::PhiloxGeneratorCallArgs>::
            createInstance<kernel::random_uniform::PhiloxGenerator>(jcp);
    };

    auto cache = m_context->getRuntimeCache();
    auto result = cache->getOrCreate(key, builder);
    m_jitKernel = result.first;

    if (!m_tmpBuffer) {
        const auto numWorkerThreads = m_context->getCpuParallel()->get_num_worker_threads();
        auto newMemDesc = std::make_shared<CpuBlockedMemoryDesc>(
            ov::element::u8,
            ov::intel_cpu::Shape{static_cast<size_t>(numWorkerThreads), SCRATCH_BYTES_PER_THREAD});
        m_tmpBuffer = m_context->getScratchPad()->createScratchPadMem(newMemDesc);
    }

    return m_jitKernel != nullptr;
}

bool PhiloxUniformJitExecutor::update(const MemoryArgs& memory) {
    return updateKernelAndScratchpad(memory) && PhiloxUniformExecutorBase::update(memory);
}

impl_desc_type PhiloxUniformJitExecutor::implType() const {
    if (!m_jitKernel) {
        return impl_desc_type::undef;
    }
    if (m_jitKernel->getIsa() == x64::avx512_core) {
        return impl_desc_type::jit_avx512;
    }
    if (m_jitKernel->getIsa() == x64::avx2) {
        return impl_desc_type::jit_avx2;
    }
    return impl_desc_type::jit_sse42;
}

size_t PhiloxUniformJitExecutor::blockElements() const {
    return (m_jitKernel->getVectorLen() / m_out_prc.size()) * 2;
}

void PhiloxUniformJitExecutor::generate(size_t ithr,
                                        const ThreadParams& params,
                                        uint8_t* dst,
                                        const void* min,
                                        const void* range,
                                        uint64_t n,
                                        uint64_t counter) const {
    OPENVINO_ASSERT(m_jitKernel != nullptr, "Philox uniform JIT executor kernel is not initialized");
    OPENVINO_ASSERT(m_tmpBuffer != nullptr, "Philox uniform JIT executor scratchpad is not initialized");

    // One row per worker thread: AVX2 and SSE4.1 kernels spill the broadcast min of a call there.
    auto* scratch = static_cast<uint8_t*>(m_tmpBuffer->getData()) + ithr * SCRATCH_BYTES_PER_THREAD;

    kernel::random_uniform::PhiloxGeneratorCallArgs args;
    args.dst_ptr = dst;
    args.key_ptr = &m_global_seed;
    args.counter_ptr = &counter;
    args.n_ptr = &n;
    args.min_ptr = min;
    args.range_ptr = range;
    args.scratch_ptr = scratch;
    args.work_amount = params.work_amount;

    (*m_jitKernel)(&args);
}

}  // namespace ov::intel_cpu
