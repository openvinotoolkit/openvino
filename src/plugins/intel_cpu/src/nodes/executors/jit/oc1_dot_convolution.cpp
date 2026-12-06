// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "oc1_dot_convolution.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "arm_int8_conv_utils.hpp"
#include "cpu_types.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/arm_isa_support.h"

namespace ov::intel_cpu::aarch64 {

Oc1DotConvolution::Oc1DotConvolution(const ConvAttrs& attrs,
                                     const MemoryArgs& memory,
                                     const ExecutorContext::CPtr& context)
    : m_parallel(context->getCpuParallel()),
      m_channels(memory.at(ARG_SRC)->getStaticDims()[1]),
      m_unsigned_input(memory.at(ARG_SRC)->getPrecision() == ov::element::u8),
      m_zero_point(attrs.inputZeroPoint),
      m_pad_top(static_cast<size_t>(attrs.paddingL[0])),
      m_pad_left(static_cast<size_t>(attrs.paddingL[1])),
      m_scale(attrs.dqScales.empty() ? 1.F : attrs.dqScales.front()),
      m_with_bias(attrs.withBias),
      m_kernel(m_channels, m_unsigned_input, armInt8ConvUseI8mm()) {}

bool Oc1DotConvolution::supportsGeometry(const VectorDims& src,
                                         const VectorDims& weights,
                                         const VectorDims& dst,
                                         const std::vector<size_t>& strides,
                                         const std::vector<size_t>& dilations,
                                         const std::vector<ptrdiff_t>& padsBegin,
                                         const std::vector<ptrdiff_t>& padsEnd) {
    // The JIT loads channels in groups of four. Cap the unrolled code size at 128 channels and
    // require enough spatial work to amortize layout changes and row setup.
    return hasArmISASupport(ArmISA::DOTPROD) && src.size() == 4 && weights.size() == 4 && dst.size() == 4 &&
           std::all_of(src.begin(),
                       src.end(),
                       [](size_t dim) {
                           return dim > 0;
                       }) &&
           src[0] == dst[0] && src[1] >= 4 && src[1] <= 128 && src[1] % 4 == 0 && weights[0] == 1 &&
           weights[1] == src[1] && weights[2] == 3 && weights[3] == 3 && dst[1] == 1 && dst[3] >= 16 &&
           dst[2] * dst[3] >= 1024 && strides == std::vector<size_t>{1, 1} && dilations == std::vector<size_t>{0, 0} &&
           hasNonNegativePads(padsBegin, padsEnd);
}

bool Oc1DotConvolution::supports(const ConvConfig& config) {
    const auto& attrs = config.attrs;
    const auto& src = *config.descs.at(ARG_SRC);
    const auto& weights = *config.descs.at(ARG_WEI);
    const auto& dst = *config.descs.at(ARG_DST);
    const bool signedInput = src.getPrecision() == ov::element::i8 && isSupportedArmInputZeroPoint(attrs, false);
    const bool unsignedInput = src.getPrecision() == ov::element::u8 &&
                               attrs.inputZeroPointsType == ZeroPointsType::PerTensor &&
                               isSupportedArmInputZeroPoint(attrs, true);
    return (signedInput || unsignedInput) && isDense3x3UnitStrideDilation(attrs) && attrs.postOps.empty() &&
           attrs.dqScales.size() <= 1 && weights.getPrecision() == ov::element::i8 &&
           dst.getPrecision() == ov::element::f32 &&
           (!attrs.withBias || config.descs.at(ARG_BIAS)->getPrecision() == ov::element::f32) &&
           hasStatic4DConvShapes(src, weights, dst) &&
           supportsGeometry(src.getShape().getStaticDims(),
                            weights.getShape().getStaticDims(),
                            dst.getShape().getStaticDims(),
                            attrs.stride,
                            attrs.dilation,
                            attrs.paddingL,
                            attrs.paddingR);
}

void Oc1DotConvolution::execute(const MemoryArgs& memory) {
    const auto& srcMemory = memory.at(ARG_SRC);
    const auto& dstMemory = memory.at(ARG_DST);
    const auto* src = static_cast<const int8_t*>(srcMemory->getData());
    const auto* weights = memory.at(ARG_WEI)->getDataAs<const int8_t>();
    auto* dst = dstMemory->getDataAs<float>();
    const float bias = m_with_bias ? *memory.at(ARG_BIAS)->getDataAs<const float>() : 0.F;
    const auto& srcDims = srcMemory->getStaticDims();
    const auto& dstDims = dstMemory->getStaticDims();
    const auto inputWidth = srcDims[3];
    const auto inputHeight = srcDims[2];
    const auto outputWidth = dstDims[3];
    const auto outputHeight = dstDims[2];
    const size_t ic = m_channels;

    std::call_once(m_initWeights, [&] {
        m_rowCorrection.fill(0);
        if (!m_unsigned_input) {
            return;
        }
        // USDOT (I8MM) multiplies raw u8 * i8 directly -> needs -zp * sum(w).
        // SDOT (DotProd) rebases u8 by 128 via eor -> needs (128 - zp) * sum(w).
        // Out-of-bounds ky rows are skipped (contributing 0 == (zp - zp) * w), so sum only valid ky rows.
        const int32_t factor = m_kernel.usesI8mm() ? -m_zero_point : (128 - m_zero_point);
        std::array<int32_t, 3> rowWeightSum{};
        for (size_t ky = 0; ky < 3; ++ky) {
            const int8_t* rowW = weights + ky * 3 * ic;
            rowWeightSum[ky] = std::accumulate(rowW, rowW + 3 * ic, int32_t{0});
        }
        for (size_t mask = 0; mask < 8; ++mask) {
            int32_t sum = 0;
            for (size_t ky = 0; ky < 3; ++ky) {
                if ((mask & (size_t{1} << ky)) != 0) {
                    sum += rowWeightSum[ky];
                }
            }
            m_rowCorrection[mask] = factor * sum;
        }
    });

    constexpr size_t mr = Oc1DotKernel::mr;
    // Interior Mr=4 starts at x = m_pad_left (ix = 0) and reads 6 input pixels per group (4 * count4 + 2 <=
    // inputWidth).
    const size_t interiorStart = std::min(outputWidth, m_pad_left);
    const size_t maxByOutput = (outputWidth - interiorStart) / mr;
    const size_t maxByInput = inputWidth >= 2 ? (inputWidth - 2) / mr : 0;
    const size_t interiorCount4 = (interiorStart == m_pad_left) ? std::min(maxByOutput, maxByInput) : 0;
    const size_t interiorEnd = interiorStart + interiorCount4 * mr;
    const auto padByte = static_cast<int8_t>(m_unsigned_input ? m_zero_point : 0);

    const size_t totalRows = srcDims[0] * outputHeight;
    ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int ithr, const int nthr) {
        size_t rowBegin = 0;
        size_t rowEnd = 0;
        ov::splitter(totalRows, static_cast<size_t>(nthr), static_cast<size_t>(ithr), rowBegin, rowEnd);
        for (size_t row = rowBegin; row < rowEnd; ++row) {
            const size_t y = row % outputHeight;
            const auto* image = src + (row / outputHeight) * inputHeight * inputWidth * ic;
            float* dstRow = dst + row * outputWidth;

            std::array<const int8_t*, 3> rows{};
            size_t validMask = 0;
            for (size_t ky = 0; ky < 3; ++ky) {
                const ptrdiff_t iy = static_cast<ptrdiff_t>(y + ky) - static_cast<ptrdiff_t>(m_pad_top);
                if (iy >= 0 && static_cast<size_t>(iy) < inputHeight) {
                    rows[ky] = image + static_cast<size_t>(iy) * inputWidth * ic;
                    validMask |= (size_t{1} << ky);
                }
            }
            const int32_t corr = m_rowCorrection[validMask];

            auto runBorder = [&](size_t xStart, size_t count) {
                // 3 rows x 6 pixels x up to 128 channels = max 2304 bytes on stack.
                alignas(16) std::array<int8_t, 3 * 6 * 128> mini{};
                alignas(16) std::array<float, mr> tmpOut{};
                std::array<const int8_t*, 3> miniPtrs{};
                for (size_t ky = 0; ky < 3; ++ky) {
                    if (rows[ky] == nullptr) {
                        continue;
                    }
                    int8_t* dstMini = mini.data() + ky * 6 * ic;
                    miniPtrs[ky] = dstMini;
                    for (size_t p = 0; p < 6; ++p) {
                        const ptrdiff_t ix = static_cast<ptrdiff_t>(xStart + p) - static_cast<ptrdiff_t>(m_pad_left);
                        if (ix >= 0 && static_cast<size_t>(ix) < inputWidth) {
                            std::memcpy(dstMini + p * ic, rows[ky] + static_cast<size_t>(ix) * ic, ic);
                        } else {
                            std::memset(dstMini + p * ic, static_cast<unsigned char>(padByte), ic);
                        }
                    }
                }
                m_kernel(miniPtrs[0], miniPtrs[1], miniPtrs[2], weights, tmpOut.data(), 1, corr, m_scale, bias);
                std::memcpy(dstRow + xStart, tmpOut.data(), count * sizeof(float));
            };

            for (size_t x = 0; x < interiorStart; x += mr) {
                runBorder(x, std::min(mr, interiorStart - x));
            }
            if (interiorCount4 > 0) {
                m_kernel(rows[0],
                         rows[1],
                         rows[2],
                         weights,
                         dstRow + interiorStart,
                         interiorCount4,
                         corr,
                         m_scale,
                         bias);
            }
            for (size_t x = interiorEnd; x < outputWidth; x += mr) {
                runBorder(x, std::min(mr, outputWidth - x));
            }
        }
    });
}

}  // namespace ov::intel_cpu::aarch64
