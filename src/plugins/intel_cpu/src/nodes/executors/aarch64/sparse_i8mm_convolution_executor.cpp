// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sparse_i8mm_convolution_executor.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "cpu_shape.h"
#include "cpu_types.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/aarch64/sparse_i8mm_kernel.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "post_ops.hpp"

namespace ov::intel_cpu::aarch64 {

namespace {

constexpr size_t maxInputChannels = 4096;
constexpr size_t scratchBufferAlignment = 64;
constexpr size_t workerSliceAlignment = 128;

constexpr size_t alignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

const SparseI8mmKernels& sparseI8mmKernels() {
    static const auto kernels = ov::Extensions::Cpu::XARCH::get_sparse_i8mm_kernels();
    return kernels;
}

bool isSparseI8mmAvailable() {
    const auto& kernels = sparseI8mmKernels();
    return kernels.runStripU8 != nullptr && kernels.runStripF32 != nullptr;
}

bool isDense3x3PadOne(const ConvAttrs& attrs) {
    return !attrs.isGrouped && attrs.constantWeights && attrs.stride == std::vector<size_t>{1, 1} &&
           attrs.dilation == std::vector<size_t>{0, 0} && attrs.paddingL == std::vector<ptrdiff_t>{1, 1} &&
           attrs.paddingR == std::vector<ptrdiff_t>{1, 1};
}

bool isSupportedInputZeroPoint(const ConvAttrs& attrs) {
    if (attrs.inputZeroPointsType == ZeroPointsType::None) {
        return attrs.inputZeroPoint == 0;
    }
    return attrs.inputZeroPointsType == ZeroPointsType::PerTensor && attrs.inputZeroPoint >= 0 &&
           attrs.inputZeroPoint <= std::numeric_limits<uint8_t>::max();
}

bool hasSupportedBias(const ConvConfig& config, size_t outChannels, ov::element::Type precision) {
    if (!config.attrs.withBias) {
        return true;
    }
    const auto biasIt = config.descs.find(ARG_BIAS);
    if (biasIt == config.descs.end() || biasIt->second->empty()) {
        return false;
    }
    const auto& bias = *biasIt->second;
    return bias.getPrecision() == precision && bias.getShape().isStatic() &&
           bias.getShape().getStaticDims() == VectorDims{outChannels};
}

bool supportsCommonGeometry(const VectorDims& input,
                            const VectorDims& weights,
                            const VectorDims& output,
                            size_t minInputChannels) {
    // Kernel requirements: IC % 16 == 0 (NEON packs 4 k4 steps = 16 channels per iteration),
    // IC <= 4096 (bounds worst-case int32_t accumulation: 9 * 4096 * 255 * 128 < INT32_MAX and fits k4 in uint16_t),
    // and OC % 16 == 0 (Nr = 16 microkernel block size).
    return isSparseI8mmAvailable() && input.size() == 4 && weights.size() == 4 && output.size() == 4 && input[0] > 0 &&
           input[2] > 0 && input[3] > 0 && input[0] == output[0] && input[2] == output[2] && input[3] == output[3] &&
           weights[0] == output[1] && weights[1] == input[1] && weights[2] == 3 && weights[3] == 3 &&
           input[1] >= minInputChannels && input[1] <= maxInputChannels && input[1] % 16 == 0 &&
           output[1] >= SparseI8mmStripParams::ocBlock && output[1] % SparseI8mmStripParams::ocBlock == 0;
}

size_t chooseRowsPerStrip(size_t batch, size_t height, size_t width) {
    size_t rows = std::max<size_t>(4, (11 * 33) / std::max<size_t>(1, width));
    if (batch < 4 && height >= 24) {
        rows = std::min(rows, std::max<size_t>(4, height / 18));
    }
    return std::min(height, rows);
}

struct RequantizationParams {
    std::vector<int32_t> multiplier;
    std::vector<int32_t> rightShift;
    int32_t zeroPoint = 0;
    uint8_t min = 0;
    uint8_t max = 255;
};

std::optional<int32_t> getU8OutputZeroPoint(float inputScale, float inputShift) {
    if (!std::isfinite(inputScale) || inputScale <= 0.F || !std::isfinite(inputShift)) {
        return {};
    }
    constexpr float shiftIntTolerance = 1e-4F;
    const float roundedShift = std::round(inputShift);
    if (std::fabs(inputShift - roundedShift) > shiftIntTolerance || roundedShift < 0.F || roundedShift > 255.F) {
        return {};
    }
    return static_cast<int32_t>(roundedShift);
}

std::optional<float> getU8InputScale(float low, float high) {
    if (!std::isfinite(low) || !std::isfinite(high) || low >= high) {
        return {};
    }
    const float range = high - low;
    const float inputScale = 255.F / range;
    const float inputShift = -low * 255.F / range;
    if (!getU8OutputZeroPoint(inputScale, inputShift) || !std::isfinite(1.F / inputScale)) {
        return {};
    }
    return inputScale;
}

// Decompose ratio in (0, 1) into Q0.31 fixed-point multiplier and right shift for vqdmulhq_s32 + vrshlq_s32.
bool calculateQuantizedMultiplier(float ratio, int32_t& quantMultiplier, int32_t& rightShift) {
    if (!std::isfinite(ratio) || ratio <= 0.F || ratio >= 1.F) {
        return false;
    }
    constexpr int64_t fixedPointOneQ0 = int64_t{1} << 31;
    int shiftExp = 0;
    const double q = std::frexp(static_cast<double>(ratio), &shiftExp);
    int32_t shift = -shiftExp;
    auto qFixed = static_cast<int64_t>(std::round(q * static_cast<double>(fixedPointOneQ0)));
    if (qFixed == fixedPointOneQ0) {
        qFixed /= 2;
        --shift;
    }
    if (shift < 0 || shift > 31 || qFixed <= 0 || qFixed > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    quantMultiplier = static_cast<int32_t>(qFixed);
    rightShift = shift;
    return true;
}

std::optional<RequantizationParams> buildRequantization(const ConvAttrs& attrs, size_t outputChannels) {
    using FQ = FakeQuantizePostOp;
    if (attrs.postOps.empty() || attrs.postOps.size() > 2 ||
        (!attrs.dqScales.empty() && attrs.dqScales.size() != 1 && attrs.dqScales.size() != outputChannels)) {
        return {};
    }
    if (attrs.postOps.size() == 2) {
        const auto* act = std::any_cast<ActivationPostOp>(&attrs.postOps.front());
        if (act == nullptr || act->type() != ActivationPostOp::Type::relu || act->alpha() != 0.F) {
            return {};
        }
    }
    const auto* fq = std::any_cast<FQ>(&attrs.postOps.back());
    if (fq == nullptr || fq->levels() != 256 || fq->inputScale().size() != 1 || fq->inputShift().size() != 1 ||
        fq->cropLow().size() != 1 || fq->cropHigh().size() != 1 || fq->outputScale().size() != 1 ||
        fq->outputScale().front() != 1.0F || fq->outputShift().size() != 1 || fq->outputShift().front() != 0.0F) {
        return {};
    }
    const auto inputScale = fq->inputScale().front();
    const auto shift = fq->inputShift().front();
    const auto cropLow = fq->cropLow().front();
    const auto cropHigh = fq->cropHigh().front();
    const auto zeroPoint = getU8OutputZeroPoint(inputScale, shift);
    if (!zeroPoint || !std::isfinite(cropLow) || !std::isfinite(cropHigh) || cropLow > cropHigh) {
        return {};
    }
    const float scale = 1.0F / inputScale;
    if (!std::isfinite(scale) || scale <= 0.F) {
        return {};
    }
    const float qLow = cropLow * inputScale + shift;
    const float qHigh = cropHigh * inputScale + shift;
    if (!std::isfinite(qLow) || !std::isfinite(qHigh)) {
        return {};
    }
    const auto cropMin = static_cast<int32_t>(std::nearbyint(std::clamp(qLow, 0.F, 255.F)));
    const auto cropMax = static_cast<int32_t>(std::nearbyint(std::clamp(qHigh, 0.F, 255.F)));

    RequantizationParams result;
    result.multiplier.resize(outputChannels);
    result.rightShift.resize(outputChannels);
    result.zeroPoint = *zeroPoint;
    const int32_t clampMin = attrs.postOps.size() == 2 ? std::max(cropMin, result.zeroPoint) : cropMin;
    result.min = static_cast<uint8_t>(std::min(clampMin, cropMax));
    result.max = static_cast<uint8_t>(cropMax);
    for (size_t oc = 0; oc < outputChannels; ++oc) {
        float dq = 1.0F;
        if (attrs.dqScales.size() == 1) {
            dq = attrs.dqScales[0];
        } else if (!attrs.dqScales.empty()) {
            dq = attrs.dqScales[oc];
        }
        int32_t rightShift = 0;
        if (!calculateQuantizedMultiplier(dq / scale, result.multiplier[oc], rightShift)) {
            return {};
        }
        result.rightShift[oc] = -rightShift;
    }
    return result;
}

}  // namespace

SparseI8mmConvolutionExecutor::SparseI8mmConvolutionExecutor(const ConvAttrs& attrs,
                                                             const MemoryArgs& memory,
                                                             const ExecutorContext::CPtr& context)
    : m_kernels(sparseI8mmKernels()),
      m_isU8Dst(memory.at(ARG_DST)->getPrecision() == ov::element::u8),
      m_withBias(attrs.withBias) {
    OPENVINO_ASSERT(m_kernels.runStripU8 != nullptr && m_kernels.runStripF32 != nullptr,
                    "SparseI8mmConvolutionExecutor: ARM I8MM kernel is unavailable on this host/build");
    const auto& srcDims = memory.at(ARG_SRC)->getStaticDims();
    const auto& dstDims = memory.at(ARG_DST)->getStaticDims();
    m_params.height = srcDims[2];
    m_params.width = srcDims[3];
    m_params.inputChannels = srcDims[1];
    m_params.outputChannels = dstDims[1];
    OPENVINO_ASSERT(m_params.inputChannels % 16 == 0 && m_params.outputChannels % SparseI8mmStripParams::ocBlock == 0,
                    "SparseI8mmConvolutionExecutor: requires 16-aligned input and output channels");
    m_params.k4PerTap = m_params.inputChannels / 4;
    OPENVINO_ASSERT(m_params.k4PerTap <= std::numeric_limits<uint16_t>::max(),
                    "SparseI8mmConvolutionExecutor: k4PerTap exceeds uint16_t index range");
    m_params.ocBlocks = m_params.outputChannels / SparseI8mmStripParams::ocBlock;
    m_params.groupsPerRow = m_params.width / SparseI8mmStripParams::mr;
    m_params.tailPixels = m_params.width % SparseI8mmStripParams::mr;
    OPENVINO_ASSERT(attrs.inputZeroPoint >= 0 && attrs.inputZeroPoint <= std::numeric_limits<uint8_t>::max(),
                    "SparseI8mmConvolutionExecutor: inputZeroPoint out of uint8_t range: ",
                    attrs.inputZeroPoint);
    m_params.inputZeroPoint = static_cast<uint8_t>(attrs.inputZeroPoint);
    m_rowsPerStrip = chooseRowsPerStrip(srcDims[0], m_params.height, m_params.width);

    const size_t stripsPerImg = (m_params.height + m_rowsPerStrip - 1) / m_rowsPerStrip;
    const size_t totalStrips = srcDims[0] * stripsPerImg;
    m_numWorkers = std::min<size_t>(static_cast<size_t>(std::max(1, parallel_get_max_threads())), totalStrips);

    const size_t k4Stride = m_params.k4PerTap + 1;
    size_t offset = 0;
    auto alloc = [&](size_t bytes) {
        const size_t current = offset;
        offset = alignUp(offset + bytes, scratchBufferAlignment);
        return current;
    };
    m_scratchLayout.a4Offset = alloc(m_params.groupsPerRow * k4Stride * 16);
    m_scratchLayout.k4Offset = alloc(m_params.groupsPerRow * k4Stride * sizeof(uint16_t));
    m_scratchLayout.nz4Offset = alloc(m_params.groupsPerRow * sizeof(uint16_t));
    m_scratchLayout.a1Offset = alloc(m_params.tailPixels * k4Stride * sizeof(uint32_t));
    m_scratchLayout.k1Offset = alloc(m_params.tailPixels * k4Stride * sizeof(uint16_t));
    m_scratchLayout.nz1Offset = alloc(3 * sizeof(uint16_t));
    m_scratchLayout.accOffset = alloc(m_rowsPerStrip * m_params.width * m_params.outputChannels * sizeof(int32_t));
    m_scratchLayout.workerStride = alignUp(std::max<size_t>(offset, 1), workerSliceAlignment);

    const auto scratchDesc =
        std::make_shared<CpuBlockedMemoryDesc>(ov::element::u8, Shape{m_numWorkers * m_scratchLayout.workerStride});
    m_scratchMem = context->getScratchPad()->createScratchPadMem(scratchDesc);
    OPENVINO_ASSERT(m_scratchMem != nullptr, "SparseI8mmConvolutionExecutor: failed to allocate scratchpad memory");
    m_padPixel.assign(m_params.inputChannels, 0);

    if (m_isU8Dst) {
        auto req = buildRequantization(attrs, m_params.outputChannels);
        OPENVINO_ASSERT(req.has_value(), "SparseI8mmConvolutionExecutor: invalid U8 requantization parameters");
        m_rq.multiplier = std::move(req->multiplier);
        m_rq.rightShift = std::move(req->rightShift);
        m_rq.zeroPoint = req->zeroPoint;
        m_rq.min = req->min;
        m_rq.max = req->max;
    } else {
        m_dqScales = attrs.dqScales;
        if (m_dqScales.size() == 1) {
            const float scale = m_dqScales.front();
            m_dqScales.assign(m_params.outputChannels, scale);
        }
    }
    packWeights(memory.at(ARG_WEI)->getDataAs<const int8_t>());
}

SparseI8mmScratchBuffers SparseI8mmConvolutionExecutor::makeScratchBuffers(uint8_t* workerBase) const {
    return {.a4 = workerBase + m_scratchLayout.a4Offset,
            .k4 = reinterpret_cast<uint16_t*>(workerBase + m_scratchLayout.k4Offset),
            .nz4 = reinterpret_cast<uint16_t*>(workerBase + m_scratchLayout.nz4Offset),
            .a1 = reinterpret_cast<uint32_t*>(workerBase + m_scratchLayout.a1Offset),
            .k1 = reinterpret_cast<uint16_t*>(workerBase + m_scratchLayout.k1Offset),
            .nz1 = reinterpret_cast<uint16_t*>(workerBase + m_scratchLayout.nz1Offset),
            .padPixel = m_padPixel.data(),
            .acc = reinterpret_cast<int32_t*>(workerBase + m_scratchLayout.accOffset)};
}

void SparseI8mmConvolutionExecutor::packWeights(const int8_t* weightsOhwi) {
    // Prepack OHWI weights [OC, 3, 3, IC] into [9 taps][OC/16][IC/4][4 groups of 4 OC x 4 K].
    m_packedWeights.resize(9 * m_params.ocBlocks * m_params.k4PerTap * 64);
    int8_t* dst = m_packedWeights.data();
    for (size_t tap = 0; tap < 9; ++tap) {
        for (size_t ob = 0; ob < m_params.outputChannels; ob += SparseI8mmStripParams::ocBlock) {
            for (size_t k4 = 0; k4 < m_params.k4PerTap; ++k4) {
                for (size_t g = 0; g < 4; ++g) {
                    const size_t oc0 = ob + g * 4;
                    for (size_t i = 0; i < 4; ++i) {
                        std::memcpy(dst + i * 4,
                                    weightsOhwi + ((oc0 + i) * 9 + tap) * m_params.inputChannels + k4 * 4,
                                    4);
                    }
                    dst += 16;
                }
            }
        }
    }
    m_params.packedWeights = m_packedWeights.data();

    if (m_params.inputZeroPoint != 0) {
        std::array<std::vector<int32_t>, 9> tapSum;
        for (size_t tap = 0; tap < 9; ++tap) {
            tapSum[tap].assign(m_params.outputChannels, 0);
        }
        for (size_t oc = 0; oc < m_params.outputChannels; ++oc) {
            for (size_t tap = 0; tap < 9; ++tap) {
                const auto* w = weightsOhwi + (oc * 9 + tap) * m_params.inputChannels;
                int32_t sum = 0;
                for (size_t c = 0; c < m_params.inputChannels; ++c) {
                    sum += w[c];
                }
                tapSum[tap][oc] = sum;
            }
        }
        // Precompute exact -zp * sum(valid_tap_weights) for all 16 (yMask, xMask) border classes.
        // Bit 0: top/left padded (ky==0 / kx==0 excluded); Bit 1: bottom/right padded (ky==2 / kx==2 excluded).
        m_borderCorr.assign(16 * m_params.outputChannels, 0);
        for (size_t ym = 0; ym < 4; ++ym) {
            for (size_t xm = 0; xm < 4; ++xm) {
                int32_t* corr = m_borderCorr.data() + (ym * 4 + xm) * m_params.outputChannels;
                for (size_t ky = 0; ky < 3; ++ky) {
                    if (((ym & 1U) != 0 && ky == 0) || ((ym & 2U) != 0 && ky == 2)) {
                        continue;
                    }
                    for (size_t kx = 0; kx < 3; ++kx) {
                        if (((xm & 1U) != 0 && kx == 0) || ((xm & 2U) != 0 && kx == 2)) {
                            continue;
                        }
                        const size_t tap = ky * 3 + kx;
                        for (size_t oc = 0; oc < m_params.outputChannels; ++oc) {
                            corr[oc] -= static_cast<int32_t>(m_params.inputZeroPoint) * tapSum[tap][oc];
                        }
                    }
                }
            }
        }
        m_params.borderCorr = m_borderCorr.data();
    }
}

void SparseI8mmConvolutionExecutor::execute(const MemoryArgs& memory) {
    const auto& srcMemory = memory.at(ARG_SRC);
    const auto* src = srcMemory->getDataAs<const uint8_t>();

    const size_t batch = srcMemory->getStaticDims()[0];
    const size_t height = m_params.height;
    const size_t width = m_params.width;
    const size_t ic = m_params.inputChannels;
    const size_t oc = m_params.outputChannels;
    const size_t rowsPerStrip = m_rowsPerStrip;
    const size_t stripsPerImg = (height + rowsPerStrip - 1) / rowsPerStrip;
    const size_t totalStrips = batch * stripsPerImg;
    const size_t area = height * width;
    auto* const scratchBase = m_scratchMem->getDataAs<uint8_t>();
    std::atomic<size_t> nextStrip{0};

    uint8_t* dstU8 = nullptr;
    float* dstF32 = nullptr;
    SparseI8mmU8Epilogue u8Epilogue{};
    SparseI8mmF32Epilogue f32Epilogue{};
    if (m_isU8Dst) {
        dstU8 = memory.at(ARG_DST)->getDataAs<uint8_t>();
        u8Epilogue = {.bias = m_withBias ? memory.at(ARG_BIAS)->getDataAs<const int32_t>() : nullptr,
                      .multiplier = m_rq.multiplier.data(),
                      .rightShift = m_rq.rightShift.data(),
                      .zeroPoint = m_rq.zeroPoint,
                      .clampMin = m_rq.min,
                      .clampMax = m_rq.max};
    } else {
        dstF32 = memory.at(ARG_DST)->getDataAs<float>();
        f32Epilogue = {.bias = m_withBias ? memory.at(ARG_BIAS)->getDataAs<const float>() : nullptr,
                       .dqScales = m_dqScales.empty() ? nullptr : m_dqScales.data()};
    }

    ov::parallel_nt_static(static_cast<int>(m_numWorkers), [&](const int ithr, const int /*nthr*/) {
        size_t task = nextStrip.fetch_add(1, std::memory_order_relaxed);
        if (task >= totalStrips) {
            return;
        }
        const auto scratchBufs =
            makeScratchBuffers(scratchBase + static_cast<size_t>(ithr) * m_scratchLayout.workerStride);
        do {
            const size_t roi = task / stripsPerImg;
            const size_t strip = task % stripsPerImg;
            const size_t yStart = strip * rowsPerStrip;
            const size_t yEnd = std::min(height, yStart + rowsPerStrip);
            if (m_isU8Dst) {
                m_kernels.runStripU8(m_params,
                                     scratchBufs,
                                     u8Epilogue,
                                     src + roi * area * ic,
                                     dstU8 + roi * area * oc,
                                     yStart,
                                     yEnd);
            } else {
                m_kernels.runStripF32(m_params,
                                      scratchBufs,
                                      f32Epilogue,
                                      src + roi * area * ic,
                                      dstF32 + roi * area * oc,
                                      yStart,
                                      yEnd);
            }
            task = nextStrip.fetch_add(1, std::memory_order_relaxed);
        } while (task < totalStrips);
    });
}

bool SparseI8mmConvolutionExecutor::supportsU8Geometry(const VectorDims& input,
                                                       const VectorDims& weights,
                                                       const VectorDims& output) {
    // Performance gates: IC >= 64, H * W >= 256, and N * H * W >= 1024 amortize sparse k4 packing and L1D weight
    // blocking (excluding tiny 7x7 / 13x13 spatial maps where ACL GEMM already wins).
    constexpr size_t minInputChannels = 64;
    return supportsCommonGeometry(input, weights, output, minInputChannels) && output[2] * output[3] >= 256 &&
           output[0] * output[2] * output[3] >= 1024;
}

bool SparseI8mmConvolutionExecutor::supportsF32Geometry(const VectorDims& input,
                                                        const VectorDims& weights,
                                                        const VectorDims& output) {
    // Performance gates: (IC < 64 || OC < 64) targets the ACL FP16 GEMM regime where ACL does not use Winograd
    // and 64 MAC/cycle SUDOT beats 32 MAC/cycle FP16 GEMM; H * W >= 1024 amortizes strip packing and setup.
    constexpr size_t minInputChannels = 16;
    return supportsCommonGeometry(input, weights, output, minInputChannels) && (input[1] < 64 || output[1] < 64) &&
           output[2] * output[3] >= 1024;
}

bool SparseI8mmConvolutionExecutor::supportsU8Requantization(float fqInputLow,
                                                                                                                         float fqInputHigh,
                                                                                                                         const std::vector<float>& dqScales) {
    const auto inputScale = getU8InputScale(fqInputLow, fqInputHigh);
    if (!inputScale) {
        return false;
    }
    const float scale = 1.0F / *inputScale;
    auto checkRatio = [scale](float dq) {
        int32_t multiplier = 0;
        int32_t rightShift = 0;
        return calculateQuantizedMultiplier(dq / scale, multiplier, rightShift);
    };
    if (dqScales.empty()) {
        return checkRatio(1.0F);
    }
    return std::all_of(dqScales.begin(), dqScales.end(), checkRatio);
}

bool SparseI8mmConvolutionExecutor::supportsZeroPointFusion(ov::element::Type activationPrecision,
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
           strides == std::vector<size_t>{1, 1} && dilations == std::vector<size_t>{0, 0} &&
           padsBegin == std::vector<ptrdiff_t>{1, 1} && padsEnd == std::vector<ptrdiff_t>{1, 1} &&
           supportsF32Geometry(src, weights, dst);
}

bool SparseI8mmConvolutionExecutor::supports(const ConvConfig& config) {
    if (!isSparseI8mmAvailable()) {
        return false;
    }
    const auto& attrs = config.attrs;
    const auto srcIt = config.descs.find(ARG_SRC);
    const auto weiIt = config.descs.find(ARG_WEI);
    const auto dstIt = config.descs.find(ARG_DST);
    if (srcIt == config.descs.end() || weiIt == config.descs.end() || dstIt == config.descs.end() ||
        srcIt->second->empty() || weiIt->second->empty() || dstIt->second->empty()) {
        return false;
    }
    const auto& src = *srcIt->second;
    const auto& weights = *weiIt->second;
    const auto& dst = *dstIt->second;
    if (!isDense3x3PadOne(attrs) || !isSupportedInputZeroPoint(attrs) || src.getPrecision() != ov::element::u8 ||
        weights.getPrecision() != ov::element::i8 || !src.getShape().isStatic() || !weights.getShape().isStatic() ||
        !dst.getShape().isStatic()) {
        return false;
    }

    const auto& srcDims = src.getShape().getStaticDims();
    const auto& weiDims = weights.getShape().getStaticDims();
    const auto& dstDims = dst.getShape().getStaticDims();

    if (dst.getPrecision() == ov::element::u8) {
        return dstDims.size() == 4 && hasSupportedBias(config, dstDims[1], ov::element::i32) &&
               supportsU8Geometry(srcDims, weiDims, dstDims) && buildRequantization(attrs, dstDims[1]).has_value();
    }

    if (dst.getPrecision() == ov::element::f32) {
        return dstDims.size() == 4 && attrs.postOps.empty() &&
               (attrs.dqScales.empty() || attrs.dqScales.size() == 1 || attrs.dqScales.size() == dstDims[1]) &&
               hasSupportedBias(config, dstDims[1], ov::element::f32) && supportsF32Geometry(srcDims, weiDims, dstDims);
    }

    return false;
}

}  // namespace ov::intel_cpu::aarch64
