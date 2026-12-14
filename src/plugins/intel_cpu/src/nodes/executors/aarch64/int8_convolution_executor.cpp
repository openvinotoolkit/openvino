// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "int8_convolution_executor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/aarch64/jit_sdot_convolution.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/arm_isa_support.h"

namespace ov::intel_cpu::aarch64 {

struct Int8ConvolutionExecutor::KernelRunner {
    virtual ~KernelRunner() = default;
    virtual void execute(const MemoryArgs& memory) = 0;
};

namespace {

constexpr auto oc16Channels = U8Oc16DotKernel::outputChannels;
constexpr auto ic3Channels = U8Oc16DotKernel::inputChannels;
constexpr auto mr4 = U8Oc16DotKernel::mr;
constexpr size_t oc1MaxChannels = 128;

bool hasNonNegativePads(const std::vector<ptrdiff_t>& padsBegin, const std::vector<ptrdiff_t>& padsEnd) {
    const auto nonNegative = [](ptrdiff_t pad) {
        return pad >= 0;
    };
    return padsBegin.size() == 2 && padsEnd.size() == 2 &&
           std::all_of(padsBegin.begin(), padsBegin.end(), nonNegative) &&
           std::all_of(padsEnd.begin(), padsEnd.end(), nonNegative);
}

bool isDense3x3UnitStrideDilation(const ConvAttrs& attrs) {
    return !attrs.isGrouped && attrs.constantWeights && attrs.stride == std::vector<size_t>{1, 1} &&
           attrs.dilation == std::vector<size_t>{0, 0};
}

bool hasSymmetricPadOne(const ConvAttrs& attrs) {
    return attrs.paddingL == std::vector<ptrdiff_t>{1, 1} && attrs.paddingR == std::vector<ptrdiff_t>{1, 1};
}

bool hasStatic4DConvShapes(const MemoryDesc& src, const MemoryDesc& weights, const MemoryDesc& dst) {
    if (!src.getShape().isStatic() || !weights.getShape().isStatic() || !dst.getShape().isStatic()) {
        return false;
    }
    const auto& srcDims = src.getShape().getStaticDims();
    const auto& weiDims = weights.getShape().getStaticDims();
    const auto& dstDims = dst.getShape().getStaticDims();
    const auto positive = [](size_t dim) {
        return dim > 0;
    };
    return srcDims.size() == 4 && weiDims.size() == 4 && dstDims.size() == 4 &&
           std::all_of(srcDims.begin(), srcDims.end(), positive) &&
           std::all_of(dstDims.begin(), dstDims.end(), positive) && srcDims[0] == dstDims[0] &&
           weiDims[0] == dstDims[1] && weiDims[1] == srcDims[1] && weiDims[2] == 3 && weiDims[3] == 3;
}

bool isSupportedArmInputZeroPoint(const ConvAttrs& attrs, bool allowPerTensor) {
    if (attrs.inputZeroPointsType == ZeroPointsType::None) {
        return attrs.inputZeroPoint == 0;
    }
    return allowPerTensor && attrs.inputZeroPointsType == ZeroPointsType::PerTensor && attrs.inputZeroPoint >= 0 &&
           attrs.inputZeroPoint <= 255;
}

bool hasSupportedF32Bias(const ConvConfig& config, size_t outChannels) {
    if (!config.attrs.withBias) {
        return true;
    }
    const auto biasIt = config.descs.find(ARG_BIAS);
    if (biasIt == config.descs.end() || biasIt->second->empty()) {
        return false;
    }
    const auto& bias = *biasIt->second;
    return bias.getPrecision() == ov::element::f32 && bias.getShape().isStatic() &&
           bias.getShape().getStaticDims() == VectorDims{outChannels};
}

U8Oc16DotKernel::InputLayout resolveU8Oc16InputLayout(const MemoryArgs& memory) {
    const auto& srcDesc = memory.at(ARG_SRC)->getDescPtr();
    return srcDesc->hasLayoutType(LayoutType::ncsp) ? U8Oc16DotKernel::InputLayout::Ncsp
                                                    : U8Oc16DotKernel::InputLayout::Nspc;
}

bool supportsU8Oc16(const ConvConfig& config) {
    const auto& attrs = config.attrs;
    const auto& src = *config.descs.at(ARG_SRC);
    const auto& weights = *config.descs.at(ARG_WEI);
    const auto& dst = *config.descs.at(ARG_DST);
    if (!isDense3x3UnitStrideDilation(attrs) || !hasSymmetricPadOne(attrs) || !attrs.postOps.empty() ||
        attrs.inputZeroPointsType != ZeroPointsType::None || attrs.inputZeroPoint != 0 ||
        src.getPrecision() != ov::element::u8 || weights.getPrecision() != ov::element::i8 ||
        dst.getPrecision() != ov::element::f32 || !hasStatic4DConvShapes(src, weights, dst)) {
        return false;
    }

    const auto outChannels = dst.getShape().getStaticDims()[1];
    if (!attrs.dqScales.empty() && attrs.dqScales.size() != 1 && attrs.dqScales.size() != outChannels) {
        return false;
    }
    if (!hasSupportedF32Bias(config, outChannels)) {
        return false;
    }

    return Int8ConvolutionExecutor::supportsU8Oc16Geometry(src.getShape().getStaticDims(),
                                                           weights.getShape().getStaticDims(),
                                                           dst.getShape().getStaticDims());
}

class U8Oc16DotRunner final : public Int8ConvolutionExecutor::KernelRunner {
public:
    U8Oc16DotRunner(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context)
        : m_parallel(context->getCpuParallel()),
          m_inputLayout(resolveU8Oc16InputLayout(memory)),
          m_kernel(hasArmISASupport(ArmISA::I8MM), m_inputLayout),
          m_withBias(attrs.withBias),
          m_dqScales(attrs.dqScales) {
        const auto outChannels = memory.at(ARG_DST)->getStaticDims()[1];
        const auto width = memory.at(ARG_SRC)->getStaticDims()[3];
        const size_t ocBlocks = outChannels / oc16Channels;
        if (m_dqScales.size() == 1) {
            const float scale = m_dqScales.front();
            m_dqScales.assign(outChannels, scale);
        }

        const auto* wei = memory.at(ARG_WEI)->getDataAs<const int8_t>();
        m_packedWeights.resize(ocBlocks);
        m_corrections.resize(ocBlocks);
        for (size_t ob = 0; ob < ocBlocks; ++ob) {
            U8Oc16DotKernel::packWeights(wei + ob * oc16Channels * U8Oc16DotKernel::filterElements,
                                         m_inputLayout,
                                         m_packedWeights[ob],
                                         m_corrections[ob]);
        }
        const bool isNspc = m_inputLayout == U8Oc16DotKernel::InputLayout::Nspc;
        const size_t zeroRowBytes = isNspc ? (width * ic3Channels + 16) : (width + 16);
        m_zeroRow.assign(zeroRowBytes, 0);
    }

    void execute(const MemoryArgs& memory) override {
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
        const bool isNspc = m_inputLayout == U8Oc16DotKernel::InputLayout::Nspc;
        const auto* zeroRow = m_zeroRow.data();
        // supportsU8Oc16Geometry guarantees width >= 16.
        // NSPC Mr=4 reads 18 bytes from row + (x - 1) * 3 -> 4 * count4 + 2 <= width.
        // NCSP Mr=4 loads 8 bytes from row + (x - 1) -> 4 * count4 + 4 <= width.
        const size_t interiorCount4 = (width - (isNspc ? 2 : 4)) / mr4;
        const size_t rightStart = 1 + interiorCount4 * mr4;
        const size_t planeStride = height * width;
        const float* biasData = m_withBias ? memory.at(ARG_BIAS)->getDataAs<const float>() : nullptr;
        const float* scaleData = m_dqScales.empty() ? nullptr : m_dqScales.data();

        ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int ithr, const int nthr) {
            size_t rowBegin = 0;
            size_t rowEnd = 0;
            ov::splitter(totalRows, static_cast<size_t>(nthr), static_cast<size_t>(ithr), rowBegin, rowEnd);
            for (size_t row = rowBegin; row < rowEnd; ++row) {
                const size_t y = row % height;
                const size_t b = row / height;
                float* dstRow = dst + row * width * outChannels;

                std::array<const uint8_t*, 3> nspcRows{};
                std::array<const uint8_t*, 9> ncspRows{};
                if (isNspc) {
                    const auto* image = src + b * planeStride * ic3Channels;
                    nspcRows[0] = y > 0 ? image + (y - 1) * width * ic3Channels : zeroRow;
                    nspcRows[1] = image + y * width * ic3Channels;
                    nspcRows[2] = (y + 1 < height) ? image + (y + 1) * width * ic3Channels : zeroRow;
                } else {
                    const auto* image = src + b * ic3Channels * planeStride;
                    for (size_t ky = 0; ky < 3; ++ky) {
                        const size_t iy = y + ky - 1;
                        for (size_t c = 0; c < ic3Channels; ++c) {
                            ncspRows[ky * ic3Channels + c] =
                                iy < height ? image + c * planeStride + iy * width : zeroRow;
                        }
                    }
                }

                auto runBorder = [&](size_t xStart, size_t count) {
                    alignas(16) std::array<uint8_t, 9 * 8> mini{};
                    std::array<const uint8_t*, 9> miniPtrs{};
                    alignas(16) std::array<float, mr4 * oc16Channels> tmpOut{};
                    if (isNspc) {
                        for (size_t ky = 0; ky < 3; ++ky) {
                            if (nspcRows[ky] == zeroRow) {
                                continue;
                            }
                            uint8_t* dstMini = mini.data() + ky * 24;
                            for (size_t p = 0; p < count + 2; ++p) {
                                const ptrdiff_t ix = static_cast<ptrdiff_t>(xStart + p) - 1;
                                if (ix >= 0 && static_cast<size_t>(ix) < width) {
                                    std::memcpy(dstMini + p * ic3Channels,
                                                nspcRows[ky] + static_cast<size_t>(ix) * ic3Channels,
                                                ic3Channels);
                                }
                            }
                        }
                    } else {
                        for (size_t r = 0; r < 9; ++r) {
                            miniPtrs[r] = mini.data() + r * 8;
                            if (ncspRows[r] == zeroRow) {
                                continue;
                            }
                            for (size_t p = 0; p < count + 2; ++p) {
                                const ptrdiff_t ix = static_cast<ptrdiff_t>(xStart + p) - 1;
                                if (ix >= 0 && static_cast<size_t>(ix) < width) {
                                    mini[r * 8 + p] = ncspRows[r][static_cast<size_t>(ix)];
                                }
                            }
                        }
                    }
                    for (size_t ob = 0; ob < ocBlocks; ++ob) {
                        if (isNspc) {
                            m_kernel.runNspc(mini.data(),
                                             mini.data() + 24,
                                             mini.data() + 48,
                                             m_packedWeights[ob].data(),
                                             tmpOut.data(),
                                             1,
                                             m_corrections[ob].data());
                        } else {
                            m_kernel.runNcsp(miniPtrs.data(),
                                             m_packedWeights[ob].data(),
                                             tmpOut.data(),
                                             1,
                                             m_corrections[ob].data());
                        }
                        for (size_t p = 0; p < count; ++p) {
                            std::memcpy(dstRow + (xStart + p) * outChannels + ob * oc16Channels,
                                        tmpOut.data() + p * oc16Channels,
                                        oc16Channels * sizeof(float));
                        }
                    }
                };

                runBorder(0, 1);
                for (size_t ob = 0; ob < ocBlocks; ++ob) {
                    float* dstInterior = dstRow + outChannels + ob * oc16Channels;
                    if (isNspc) {
                        m_kernel.runNspc(nspcRows[0],
                                         nspcRows[1],
                                         nspcRows[2],
                                         m_packedWeights[ob].data(),
                                         dstInterior,
                                         interiorCount4,
                                         m_corrections[ob].data(),
                                         dstPixelStrideBytes);
                    } else {
                        m_kernel.runNcsp(ncspRows.data(),
                                         m_packedWeights[ob].data(),
                                         dstInterior,
                                         interiorCount4,
                                         m_corrections[ob].data(),
                                         dstPixelStrideBytes);
                    }
                }
                for (size_t x = rightStart; x < width; x += mr4) {
                    runBorder(x, std::min(mr4, width - x));
                }

                // Apply optional fused bias and dequantization scales in ARM's bias-then-scale order
                // (used when Snippets does not tokenize the trailing Add/Multiply, e.g. on Android).
                if (biasData != nullptr || scaleData != nullptr) {
                    for (size_t x = 0; x < width; ++x) {
                        float* px = dstRow + x * outChannels;
                        for (size_t oc = 0; oc < outChannels; ++oc) {
                            float val = px[oc];
                            if (biasData != nullptr) {
                                val += biasData[oc];
                            }
                            if (scaleData != nullptr) {
                                val *= scaleData[oc];
                            }
                            px[oc] = val;
                        }
                    }
                }
            }
        });
    }

private:
    std::shared_ptr<CpuParallel> m_parallel;
    U8Oc16DotKernel::InputLayout m_inputLayout;
    U8Oc16DotKernel m_kernel;
    bool m_withBias;
    std::vector<float> m_dqScales;
    std::vector<std::array<int8_t, U8Oc16DotKernel::packedWeightBytes>> m_packedWeights;
    std::vector<std::array<int32_t, U8Oc16DotKernel::outputChannels>> m_corrections;
    std::vector<uint8_t> m_zeroRow;
};

bool supportsOc1(const ConvConfig& config) {
    const auto& attrs = config.attrs;
    const auto& src = *config.descs.at(ARG_SRC);
    const auto& weights = *config.descs.at(ARG_WEI);
    const auto& dst = *config.descs.at(ARG_DST);
    const bool signedInput = src.getPrecision() == ov::element::i8 && isSupportedArmInputZeroPoint(attrs, false);
    const bool unsignedInput = src.getPrecision() == ov::element::u8 && isSupportedArmInputZeroPoint(attrs, true);
    return (signedInput || unsignedInput) && isDense3x3UnitStrideDilation(attrs) && attrs.postOps.empty() &&
           attrs.dqScales.size() <= 1 && weights.getPrecision() == ov::element::i8 &&
           dst.getPrecision() == ov::element::f32 && hasSupportedF32Bias(config, 1) &&
           hasStatic4DConvShapes(src, weights, dst) &&
           Int8ConvolutionExecutor::supportsOc1Geometry(src.getShape().getStaticDims(),
                                                        weights.getShape().getStaticDims(),
                                                        dst.getShape().getStaticDims(),
                                                        attrs.stride,
                                                        attrs.dilation,
                                                        attrs.paddingL,
                                                        attrs.paddingR);
}

class Oc1DotRunner final : public Int8ConvolutionExecutor::KernelRunner {
public:
    Oc1DotRunner(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context)
        : m_parallel(context->getCpuParallel()),
          m_channels(memory.at(ARG_SRC)->getStaticDims()[1]),
          m_unsignedInput(memory.at(ARG_SRC)->getPrecision() == ov::element::u8),
          m_zeroPoint(attrs.inputZeroPoint),
          m_padTop(static_cast<size_t>(attrs.paddingL[0])),
          m_padLeft(static_cast<size_t>(attrs.paddingL[1])),
          m_scale(attrs.dqScales.empty() ? 1.F : attrs.dqScales.front()),
          m_withBias(attrs.withBias),
          m_kernel(m_channels, m_unsignedInput, hasArmISASupport(ArmISA::I8MM)) {
        if (!m_unsignedInput) {
            return;
        }
        // USDOT (I8MM) multiplies raw u8 * i8 directly -> needs -zp * sum(w).
        // SDOT (DotProd) rebases u8 by 128 via eor -> needs (128 - zp) * sum(w).
        // Out-of-bounds ky rows are skipped (contributing 0 == (zp - zp) * w), so sum only valid ky rows.
        const auto* weights = memory.at(ARG_WEI)->getDataAs<const int8_t>();
        const int32_t factor = m_kernel.usesI8mm() ? -m_zeroPoint : (128 - m_zeroPoint);
        std::array<int32_t, 3> rowWeightSum{};
        for (size_t ky = 0; ky < 3; ++ky) {
            const int8_t* rowW = weights + ky * 3 * m_channels;
            rowWeightSum[ky] = std::accumulate(rowW, rowW + 3 * m_channels, int32_t{0});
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
    }

    void execute(const MemoryArgs& memory) override {
        const auto& srcMemory = memory.at(ARG_SRC);
        const auto& dstMemory = memory.at(ARG_DST);
        const auto* src = static_cast<const int8_t*>(srcMemory->getData());
        const auto* weights = memory.at(ARG_WEI)->getDataAs<const int8_t>();
        auto* dst = dstMemory->getDataAs<float>();
        const float bias = m_withBias ? *memory.at(ARG_BIAS)->getDataAs<const float>() : 0.F;
        const auto& srcDims = srcMemory->getStaticDims();
        const auto& dstDims = dstMemory->getStaticDims();
        const auto inputWidth = srcDims[3];
        const auto inputHeight = srcDims[2];
        const auto outputWidth = dstDims[3];
        const auto outputHeight = dstDims[2];
        const size_t ic = m_channels;

        constexpr size_t mr = Oc1DotKernel::mr;
        // Interior Mr=4 starts at x = m_padLeft (ix = 0) and reads 6 input pixels per group (4 * count4 + 2 <=
        // inputWidth).
        const size_t interiorStart = std::min(outputWidth, m_padLeft);
        const size_t maxByOutput = (outputWidth - interiorStart) / mr;
        const size_t maxByInput = inputWidth >= 2 ? (inputWidth - 2) / mr : 0;
        const size_t interiorCount4 = (interiorStart == m_padLeft) ? std::min(maxByOutput, maxByInput) : 0;
        const size_t interiorEnd = interiorStart + interiorCount4 * mr;
        const auto padByte = static_cast<int8_t>(m_unsignedInput ? m_zeroPoint : 0);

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
                    const ptrdiff_t iy = static_cast<ptrdiff_t>(y + ky) - static_cast<ptrdiff_t>(m_padTop);
                    if (iy >= 0 && static_cast<size_t>(iy) < inputHeight) {
                        rows[ky] = image + static_cast<size_t>(iy) * inputWidth * ic;
                        validMask |= (size_t{1} << ky);
                    }
                }
                const int32_t corr = m_rowCorrection[validMask];

                auto runBorder = [&](size_t xStart, size_t count) {
                    // 3 rows x 6 pixels x up to oc1MaxChannels channels = max 2304 bytes on stack.
                    alignas(16) std::array<int8_t, 3 * 6 * oc1MaxChannels> mini{};
                    alignas(16) std::array<float, mr> tmpOut{};
                    std::array<const int8_t*, 3> miniPtrs{};
                    for (size_t ky = 0; ky < 3; ++ky) {
                        if (rows[ky] == nullptr) {
                            continue;
                        }
                        int8_t* dstMini = mini.data() + ky * 6 * ic;
                        miniPtrs[ky] = dstMini;
                        for (size_t p = 0; p < 6; ++p) {
                            const ptrdiff_t ix = static_cast<ptrdiff_t>(xStart + p) - static_cast<ptrdiff_t>(m_padLeft);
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

private:
    std::shared_ptr<CpuParallel> m_parallel;
    size_t m_channels;
    bool m_unsignedInput;
    int32_t m_zeroPoint;
    size_t m_padTop;
    size_t m_padLeft;
    float m_scale;
    bool m_withBias;
    Oc1DotKernel m_kernel;
    std::array<int32_t, 8> m_rowCorrection{};
};

}  // namespace

Int8ConvolutionExecutor::Int8ConvolutionExecutor(const ConvAttrs& attrs,
                                                 const MemoryArgs& memory,
                                                 const ExecutorContext::CPtr& context) {
    const auto& srcDims = memory.at(ARG_SRC)->getStaticDims();
    const auto& dstDims = memory.at(ARG_DST)->getStaticDims();
    if (dstDims[1] == 1) {
        m_runner = std::make_unique<Oc1DotRunner>(attrs, memory, context);
        return;
    }
    if (srcDims[1] == ic3Channels) {
        m_runner = std::make_unique<U8Oc16DotRunner>(attrs, memory, context);
        return;
    }
    OPENVINO_THROW("Int8ConvolutionExecutor: unsupported convolution configuration");
}

Int8ConvolutionExecutor::~Int8ConvolutionExecutor() = default;

bool Int8ConvolutionExecutor::supportsU8Oc16Geometry(const VectorDims& input,
                                                     const VectorDims& weights,
                                                     const VectorDims& output) {
    // Specialized for 3 input channels and 16-aligned output channels (RGB first-layer convolutions).
    // Border handling requires width >= 2; the width >= 16 and area >= 1024 gates amortize layout/setup cost.
    return hasArmISASupport(ArmISA::DOTPROD) && input.size() == 4 && weights.size() == 4 && output.size() == 4 &&
           input[0] != 0 && input[1] == ic3Channels && output[1] >= oc16Channels && output[1] % oc16Channels == 0 &&
           weights == VectorDims{output[1], ic3Channels, 3, 3} && input[0] == output[0] && input[2] == output[2] &&
           input[3] == output[3] && output[3] >= 16 && output[2] * output[3] >= 1024;
}

bool Int8ConvolutionExecutor::supportsOc1Geometry(const VectorDims& src,
                                                  const VectorDims& weights,
                                                  const VectorDims& dst,
                                                  const std::vector<size_t>& strides,
                                                  const std::vector<size_t>& dilations,
                                                  const std::vector<ptrdiff_t>& padsBegin,
                                                  const std::vector<ptrdiff_t>& padsEnd) {
    // The JIT loads channels in groups of four. Cap the unrolled code size (and execute() padding buffer)
    // at oc1MaxChannels and require enough spatial work to amortize layout changes and row setup.
    return hasArmISASupport(ArmISA::DOTPROD) && src.size() == 4 && weights.size() == 4 && dst.size() == 4 &&
           std::all_of(src.begin(),
                       src.end(),
                       [](size_t dim) {
                           return dim > 0;
                       }) &&
           src[0] == dst[0] && src[1] >= 4 && src[1] <= oc1MaxChannels && src[1] % 4 == 0 && weights[0] == 1 &&
           weights[1] == src[1] && weights[2] == 3 && weights[3] == 3 && dst[1] == 1 && dst[3] >= 16 &&
           dst[2] * dst[3] >= 1024 && strides == std::vector<size_t>{1, 1} && dilations == std::vector<size_t>{0, 0} &&
           hasNonNegativePads(padsBegin, padsEnd);
}

bool Int8ConvolutionExecutor::supportsZeroPointFusion(ov::element::Type activationPrecision,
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
                                                      const std::vector<ptrdiff_t>& padsEnd) {
    return activationPrecision == ov::element::u8 && subtractOutPrecision == ov::element::f32 &&
           weightsPrecision == ov::element::i8 && constantWeights && dstPrecision == ov::element::f32 &&
           supportsOc1Geometry(src, weights, dst, strides, dilations, padsBegin, padsEnd);
}

bool Int8ConvolutionExecutor::supports(const ConvConfig& config, LayoutType srcLayout) {
    if (srcLayout == LayoutType::ncsp) {
        return supportsU8Oc16(config);
    }
    if (srcLayout == LayoutType::nspc) {
        return supportsOc1(config) || supportsU8Oc16(config);
    }
    return false;
}

void Int8ConvolutionExecutor::execute(const MemoryArgs& memory) {
    m_runner->execute(memory);
}

}  // namespace ov::intel_cpu::aarch64
