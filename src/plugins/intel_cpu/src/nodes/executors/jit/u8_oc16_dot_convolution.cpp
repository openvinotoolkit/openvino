// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "u8_oc16_dot_convolution.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "arm_int8_conv_utils.hpp"
#include "cpu_types.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/aarch64/jit_sdot_convolution.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/arm_isa_support.h"

namespace ov::intel_cpu::aarch64 {
namespace {

constexpr auto oc16Channels = U8Oc16DotKernel::outputChannels;
constexpr auto ic3Channels = U8Oc16DotKernel::inputChannels;
constexpr auto mr4 = U8Oc16DotKernel::mr;

U8Oc16DotKernel::InputLayout resolveInputLayout(const MemoryArgs& memory) {
    const auto& srcDesc = memory.at(ARG_SRC)->getDescPtr();
    return srcDesc->hasLayoutType(LayoutType::ncsp) ? U8Oc16DotKernel::InputLayout::Ncsp
                                                    : U8Oc16DotKernel::InputLayout::Nspc;
}

}  // namespace

U8Oc16DotConvolution::U8Oc16DotConvolution(const ConvAttrs& /*attrs*/,
                                           const MemoryArgs& memory,
                                           const ExecutorContext::CPtr& context)
    : m_parallel(context->getCpuParallel()),
      m_inputLayout(resolveInputLayout(memory)),
      m_kernel(armInt8ConvUseI8mm(), m_inputLayout) {}

bool U8Oc16DotConvolution::supportsGeometry(const VectorDims& input,
                                            const VectorDims& weights,
                                            const VectorDims& output) {
    // Specialized for 3 input channels and 16-aligned output channels (RGB first-layer convolutions).
    // Minimum width and area gate layout/setup amortization.
    return hasArmISASupport(ArmISA::DOTPROD) && input.size() == 4 && weights.size() == 4 && output.size() == 4 &&
           input[0] != 0 && input[1] == ic3Channels && output[1] >= oc16Channels && output[1] % oc16Channels == 0 &&
           weights == VectorDims{output[1], ic3Channels, 3, 3} && input[0] == output[0] && input[2] == output[2] &&
           input[3] == output[3] && output[3] >= 16 && output[2] * output[3] >= 1024;
}

bool U8Oc16DotConvolution::supports(const ConvConfig& config) {
    const auto& attrs = config.attrs;
    const auto& src = *config.descs.at(ARG_SRC);
    const auto& weights = *config.descs.at(ARG_WEI);
    const auto& dst = *config.descs.at(ARG_DST);
    if (!isDense3x3UnitStrideDilation(attrs) || !hasSymmetricPadOne(attrs) || attrs.withBias ||
        !attrs.postOps.empty() || !attrs.dqScales.empty() || !isSupportedArmInputZeroPoint(attrs, false) ||
        src.getPrecision() != ov::element::u8 || weights.getPrecision() != ov::element::i8 ||
        dst.getPrecision() != ov::element::f32 || !hasStatic4DConvShapes(src, weights, dst)) {
        return false;
    }

    return supportsGeometry(src.getShape().getStaticDims(),
                            weights.getShape().getStaticDims(),
                            dst.getShape().getStaticDims());
}

void U8Oc16DotConvolution::execute(const MemoryArgs& memory) {
    const auto& srcMemory = memory.at(ARG_SRC);
    const auto& dstMemory = memory.at(ARG_DST);
    const auto* src = srcMemory->getDataAs<const uint8_t>();
    auto* dst = dstMemory->getDataAs<float>();
    const auto& dims = srcMemory->getStaticDims();
    const auto batch = dims[0];
    const auto height = dims[2];
    const auto width = dims[3];
    const auto outChannels = dstMemory->getStaticDims()[1];
    const size_t ocBlocks = outChannels / oc16Channels;
    const size_t dstPixelStrideBytes = outChannels * sizeof(float);
    const size_t totalRows = batch * height;

    std::call_once(m_packWeights, [&] {
        const auto* wei = memory.at(ARG_WEI)->getDataAs<const int8_t>();
        m_packedWeights.resize(ocBlocks);
        m_corrections.resize(ocBlocks);
        for (size_t ob = 0; ob < ocBlocks; ++ob) {
            U8Oc16DotKernel::packWeights(wei + ob * oc16Channels * U8Oc16DotKernel::filterElements,
                                         m_inputLayout,
                                         m_packedWeights[ob],
                                         m_corrections[ob]);
        }
        const size_t zeroRowBytes =
            m_inputLayout == U8Oc16DotKernel::InputLayout::Nspc ? (width * ic3Channels + 16) : (width + 16);
        m_zeroRow.assign(zeroRowBytes, 0);
    });

    const auto* zeroRow = m_zeroRow.data();

    if (m_inputLayout == U8Oc16DotKernel::InputLayout::Nspc) {
        // Interior Mr=4 reads 18 bytes from row + (x - 1) * 3, requiring x >= 1 and 4 * count4 + 2 <= width.
        const size_t interiorCount4 = width >= 6 ? (width - 2) / mr4 : 0;
        const size_t rightStart = 1 + interiorCount4 * mr4;

        ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int ithr, const int nthr) {
            size_t rowBegin = 0;
            size_t rowEnd = 0;
            ov::splitter(totalRows, static_cast<size_t>(nthr), static_cast<size_t>(ithr), rowBegin, rowEnd);
            for (size_t row = rowBegin; row < rowEnd; ++row) {
                const size_t y = row % height;
                const auto* image = src + (row / height) * height * width * ic3Channels;
                const uint8_t* r0 = y > 0 ? image + (y - 1) * width * ic3Channels : zeroRow;
                const uint8_t* r1 = image + y * width * ic3Channels;
                const uint8_t* r2 = (y + 1 < height) ? image + (y + 1) * width * ic3Channels : zeroRow;
                float* dstRow = dst + row * width * outChannels;

                auto runBorder = [&](size_t xStart, size_t count) {
                    alignas(16) std::array<uint8_t, 3 * 24> mini{};
                    alignas(16) std::array<float, mr4 * oc16Channels> tmpOut{};
                    const std::array<const uint8_t*, 3> rows{r0, r1, r2};
                    for (size_t ky = 0; ky < 3; ++ky) {
                        if (rows[ky] == zeroRow) {
                            continue;
                        }
                        uint8_t* dstMini = mini.data() + ky * 24;
                        for (size_t p = 0; p < count + 2; ++p) {
                            const ptrdiff_t ix = static_cast<ptrdiff_t>(xStart + p) - 1;
                            if (ix >= 0 && static_cast<size_t>(ix) < width) {
                                std::memcpy(dstMini + p * ic3Channels,
                                            rows[ky] + static_cast<size_t>(ix) * ic3Channels,
                                            ic3Channels);
                            }
                        }
                    }
                    for (size_t ob = 0; ob < ocBlocks; ++ob) {
                        m_kernel.runNspc(mini.data(),
                                         mini.data() + 24,
                                         mini.data() + 48,
                                         m_packedWeights[ob].data(),
                                         tmpOut.data(),
                                         1,
                                         m_corrections[ob].data());
                        for (size_t p = 0; p < count; ++p) {
                            std::memcpy(dstRow + (xStart + p) * outChannels + ob * oc16Channels,
                                        tmpOut.data() + p * oc16Channels,
                                        oc16Channels * sizeof(float));
                        }
                    }
                };

                runBorder(0, 1);
                if (interiorCount4 > 0) {
                    for (size_t ob = 0; ob < ocBlocks; ++ob) {
                        m_kernel.runNspc(r0,
                                         r1,
                                         r2,
                                         m_packedWeights[ob].data(),
                                         dstRow + outChannels + ob * oc16Channels,
                                         interiorCount4,
                                         m_corrections[ob].data(),
                                         dstPixelStrideBytes);
                    }
                }
                for (size_t x = rightStart; x < width; x += mr4) {
                    runBorder(x, std::min(mr4, width - x));
                }
            }
        });
    } else {
        // Planar NCSP: Mr=4 loads 8 bytes from row + (x - 1), requiring x >= 1 and 4 * count4 + 4 <= width.
        const size_t interiorCount4 = width >= 8 ? (width - 4) / mr4 : 0;
        const size_t rightStart = 1 + interiorCount4 * mr4;
        const size_t planeStride = height * width;

        ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int ithr, const int nthr) {
            size_t rowBegin = 0;
            size_t rowEnd = 0;
            ov::splitter(totalRows, static_cast<size_t>(nthr), static_cast<size_t>(ithr), rowBegin, rowEnd);
            for (size_t row = rowBegin; row < rowEnd; ++row) {
                const size_t y = row % height;
                const auto* image = src + (row / height) * ic3Channels * planeStride;
                std::array<const uint8_t*, 9> rows9{};
                for (size_t ky = 0; ky < 3; ++ky) {
                    const size_t iy = y + ky - 1;
                    for (size_t c = 0; c < ic3Channels; ++c) {
                        rows9[ky * ic3Channels + c] = iy < height ? image + c * planeStride + iy * width : zeroRow;
                    }
                }
                float* dstRow = dst + row * width * outChannels;

                auto runBorder = [&](size_t xStart, size_t count) {
                    alignas(16) std::array<uint8_t, 9 * 8> mini{};
                    std::array<const uint8_t*, 9> miniPtrs{};
                    alignas(16) std::array<float, mr4 * oc16Channels> tmpOut{};
                    for (size_t r = 0; r < 9; ++r) {
                        miniPtrs[r] = mini.data() + r * 8;
                        if (rows9[r] == zeroRow) {
                            continue;
                        }
                        for (size_t p = 0; p < count + 2; ++p) {
                            const ptrdiff_t ix = static_cast<ptrdiff_t>(xStart + p) - 1;
                            if (ix >= 0 && static_cast<size_t>(ix) < width) {
                                mini[r * 8 + p] = rows9[r][static_cast<size_t>(ix)];
                            }
                        }
                    }
                    for (size_t ob = 0; ob < ocBlocks; ++ob) {
                        m_kernel.runNcsp(miniPtrs.data(),
                                         m_packedWeights[ob].data(),
                                         tmpOut.data(),
                                         1,
                                         m_corrections[ob].data());
                        for (size_t p = 0; p < count; ++p) {
                            std::memcpy(dstRow + (xStart + p) * outChannels + ob * oc16Channels,
                                        tmpOut.data() + p * oc16Channels,
                                        oc16Channels * sizeof(float));
                        }
                    }
                };

                runBorder(0, 1);
                if (interiorCount4 > 0) {
                    for (size_t ob = 0; ob < ocBlocks; ++ob) {
                        m_kernel.runNcsp(rows9.data(),
                                         m_packedWeights[ob].data(),
                                         dstRow + outChannels + ob * oc16Channels,
                                         interiorCount4,
                                         m_corrections[ob].data(),
                                         dstPixelStrideBytes);
                    }
                }
                for (size_t x = rightStart; x < width; x += mr4) {
                    runBorder(x, std::min(mr4, width - x));
                }
            }
        });
    }
}

}  // namespace ov::intel_cpu::aarch64
