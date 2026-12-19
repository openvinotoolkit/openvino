// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cpu_memory.h"
#include "nodes/executors/common/philox_uniform_executor_base.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu::kernel {
class JitKernelBase;
}

namespace ov::intel_cpu {

class PhiloxUniformJitExecutor final : public PhiloxUniformExecutorBase {
public:
    PhiloxUniformJitExecutor(const PhiloxUniformAttrs& attrs, const MemoryArgs& memory, ExecutorContext::CPtr context);

    bool update(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override;

private:
    bool updateKernelAndScratchpad(const MemoryArgs& memory);

    [[nodiscard]] size_t blockElements() const override;

    void generate(size_t ithr,
                  const ThreadParams& params,
                  uint8_t* dst,
                  const void* min,
                  const void* range,
                  uint64_t n,
                  uint64_t counter) const override;

    // Bytes per thread in the scratchpad: the kernel spills the broadcast min of AVX2 and SSE4.1 there.
    static constexpr size_t SCRATCH_BYTES_PER_THREAD = 64LU;

    std::shared_ptr<kernel::JitKernelBase> m_jitKernel;
    MemoryPtr m_tmpBuffer;
};

}  // namespace ov::intel_cpu
