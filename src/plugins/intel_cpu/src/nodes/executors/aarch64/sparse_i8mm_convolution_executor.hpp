// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/aarch64/sparse_i8mm_kernel.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::aarch64 {

class SparseI8mmConvolutionExecutor final : public Executor {
public:
    SparseI8mmConvolutionExecutor(const ConvAttrs& attrs,
                                  const MemoryArgs& memory,
                                  const ExecutorContext::CPtr& context);

    static bool supports(const ConvConfig& config);
    static bool supportsU8Geometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);
    static bool supportsF32Geometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);
    [[nodiscard]] static bool supportsU8Requantization(float fqInputLow,
                                                       float fqInputHigh,
                                                       const std::vector<float>& dqScales);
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

    bool update(const MemoryArgs& /*memory*/) override {
        return true;
    }
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::jit_asimd;
    }

private:
    struct Requantization {
        std::vector<int32_t> multiplier;
        std::vector<int32_t> rightShift;
        int32_t zeroPoint = 0;
        uint8_t min = 0;
        uint8_t max = 255;
    };

    struct ScratchLayout {
        size_t a4Offset = 0;
        size_t k4Offset = 0;
        size_t nz4Offset = 0;
        size_t a1Offset = 0;
        size_t k1Offset = 0;
        size_t nz1Offset = 0;
        size_t accOffset = 0;
        size_t workerStride = 0;
    };

    [[nodiscard]] SparseI8mmScratchBuffers makeScratchBuffers(uint8_t* workerBase) const;
    void packWeights(const int8_t* weightsOhwi);

    SparseI8mmKernels m_kernels;
    SparseI8mmStripParams m_params;
    ScratchLayout m_scratchLayout;
    MemoryPtr m_scratchMem;
    size_t m_rowsPerStrip = 1;
    size_t m_numWorkers = 1;
    bool m_isU8Dst = false;
    bool m_withBias = false;
    Requantization m_rq;
    std::vector<float> m_dqScales;
    std::vector<int8_t> m_packedWeights;
    std::vector<int32_t> m_borderCorr;
    std::vector<uint8_t> m_padPixel;
};

}  // namespace ov::intel_cpu::aarch64
