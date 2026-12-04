// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <mutex>

#include "mask_i8mm_kernel.hpp"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"

namespace ov::intel_cpu::aarch64 {

bool maskInt8LptExperimentEnabled();

class MaskI8mmConvolution : public Executor {
public:
    MaskI8mmConvolution(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);
    static bool supports(const ConvConfig& config);

    bool update(const MemoryArgs&) override {
        return true;
    }

    void execute(const MemoryArgs& memory) override;

    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::jit_asimd;
    }

private:
    std::shared_ptr<CpuParallel> m_parallel;
    MaskI8mmKernel m_kernel;
    std::once_flag m_packWeights;
};

}  // namespace ov::intel_cpu::aarch64
