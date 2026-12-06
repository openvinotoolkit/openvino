// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/kernels/aarch64/jit_sdot_convolution.hpp"

namespace ov::intel_cpu::aarch64 {

class U8Oc16DotConvolution : public Executor {
public:
    U8Oc16DotConvolution(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);

    static bool supports(const ConvConfig& config);
    static bool supportsGeometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);
    bool update(const MemoryArgs& /*memory*/) override {
        return true;
    }
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::jit_asimd;
    }

private:
    std::shared_ptr<CpuParallel> m_parallel;
    U8Oc16DotKernel::InputLayout m_inputLayout;
    U8Oc16DotKernel m_kernel;
    std::once_flag m_packWeights;
    std::vector<std::array<int8_t, U8Oc16DotKernel::packedWeightBytes>> m_packedWeights;
    std::vector<std::array<int32_t, U8Oc16DotKernel::outputChannels>> m_corrections;
    std::vector<uint8_t> m_zeroRow;
};

}  // namespace ov::intel_cpu::aarch64
