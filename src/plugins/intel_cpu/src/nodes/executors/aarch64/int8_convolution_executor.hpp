// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::aarch64 {

class Int8ConvolutionExecutor : public Executor {
public:
    struct KernelRunner;

    Int8ConvolutionExecutor(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);
    ~Int8ConvolutionExecutor() override;

    static bool supports(const ConvConfig& config, LayoutType srcLayout);
    static bool supportsU8Oc16Geometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);
    static bool supportsOc1Geometry(const VectorDims& src,
                                    const VectorDims& weights,
                                    const VectorDims& dst,
                                    const std::vector<size_t>& strides,
                                    const std::vector<size_t>& dilations,
                                    const std::vector<ptrdiff_t>& padsBegin,
                                    const std::vector<ptrdiff_t>& padsEnd);
    static bool supportsSparseI8mmU8Geometry(const VectorDims& input,
                                             const VectorDims& weights,
                                             const VectorDims& output);
    static bool supportsSparseI8mmF32Geometry(const VectorDims& input,
                                              const VectorDims& weights,
                                              const VectorDims& output);
    static bool supportsZeroPointFusion(ov::element::Type activationPrecision,
                                        ov::element::Type subtractOutPrecision,
                                        ov::element::Type weightsPrecision,
                                        bool constantWeights,
                                        ov::element::Type dstPrecision,
                                        const VectorDims& src,
                                        const VectorDims& weights,
                                        const VectorDims& dst,
                                        const std::vector<size_t>& strides,
                                        const std::vector<size_t>& dilations,
                                        const std::vector<ptrdiff_t>& padsBegin,
                                        const std::vector<ptrdiff_t>& padsEnd);
    // Native ARM64 U8->F32 executors consume scalar PerTensor zero points without fused post-ops;
    // ACL only handles U8 PerTensor zero points with a U8 FakeQuantize output, and Dnnl fallback ignores them.
    static bool hasU8PerTensorZeroPoint(ov::element::Type srcPrecision, ZeroPointsType zeroPointsType) {
        return srcPrecision == ov::element::u8 && zeroPointsType == ZeroPointsType::PerTensor;
    }

    bool update(const MemoryArgs& /*memory*/) override {
        return true;
    }
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::jit_asimd;
    }

private:
    std::unique_ptr<KernelRunner> m_runner;
};

}  // namespace ov::intel_cpu::aarch64
