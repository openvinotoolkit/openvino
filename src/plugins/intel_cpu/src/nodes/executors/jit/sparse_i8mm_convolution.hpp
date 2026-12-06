// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <mutex>

#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "sparse_i8mm_kernel.hpp"

namespace ov::intel_cpu::aarch64 {

class SparseI8mmConvolution : public Executor {
public:
    SparseI8mmConvolution(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);

    static bool supports(const ConvConfig& config);
    static bool supportsGeometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);
    static bool supportsF32Geometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);

    bool update(const MemoryArgs& /*memory*/) override {
        return true;
    }

    void execute(const MemoryArgs& memory) override;

    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::jit_asimd;
    }

private:
    std::shared_ptr<CpuParallel> m_parallel;
    SparseI8mmKernel m_kernel;
    bool m_withBias = false;
    std::once_flag m_packWeights;
};

}  // namespace ov::intel_cpu::aarch64
