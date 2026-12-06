// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/visibility.hpp"

#if defined(OV_CPU_WITH_ACL) && defined(OPENVINO_ARCH_ARM64)

#    include <arm_compute/core/utils/quantization/AsymmHelpers.h>

#    include <algorithm>
#    include <any>
#    include <atomic>
#    include <cmath>
#    include <cstdlib>
#    include <memory>
#    include <optional>
#    include <string_view>

#    include "arm_int8_conv_utils.hpp"
#    include "nodes/executors/acl/acl_utils.hpp"
#    include "openvino/core/parallel.hpp"
#    include "sparse_i8mm_convolution.hpp"
#    include "utils/arm_isa_support.h"

namespace ov::intel_cpu::aarch64 {
namespace {

std::optional<SparseI8mmKernel::Requantization> buildRequantization(const ConvAttrs& attrs, size_t outputChannels) {
    using FQ = FakeQuantizePostOp;
    if (attrs.postOps.empty() || attrs.postOps.size() > 2 ||
        (attrs.dqScales.size() != 1 && attrs.dqScales.size() != outputChannels)) {
        return {};
    }
    if (attrs.postOps.size() == 2) {
        const auto* act = std::any_cast<ActivationPostOp>(&attrs.postOps.front());
        if (!act || act->type() != ActivationPostOp::Type::relu || act->alpha() != 0.F) {
            return {};
        }
    }
    const auto* fq = std::any_cast<FQ>(&attrs.postOps.back());
    if (!fq || fq->levels() != 256 || fq->inputScale().size() != 1 || fq->inputShift().size() != 1 ||
        fq->outputScale() != std::vector<float>{1.0F} || fq->outputShift() != std::vector<float>{0.0F}) {
        return {};
    }
    const auto shift = fq->inputShift().front();
    if (!std::isfinite(shift) || shift != std::round(shift) || shift < 0.F || shift > 255.F) {
        return {};
    }
    const auto dstQ = getDstQuantizationInfo(fq->inputScale(), fq->inputShift(), ov::element::u8);
    const auto scale = dstQ.uniform().scale;
    if (!std::isfinite(scale) || scale <= 0.F) {
        return {};
    }
    if (dstQ.uniform().offset < 0 || dstQ.uniform().offset > 255) {
        return {};
    }
    SparseI8mmKernel::Requantization result;
    result.multiplier.resize(outputChannels);
    result.rightShift.resize(outputChannels);
    result.zeroPoint = dstQ.uniform().offset;
    result.min = attrs.postOps.size() == 2 ? static_cast<uint8_t>(result.zeroPoint) : 0;
    for (size_t oc = 0; oc < outputChannels; ++oc) {
        const auto dq = attrs.dqScales.size() == 1 ? attrs.dqScales[0] : attrs.dqScales[oc];
        const auto ratio = dq / scale;
        int32_t rightShift = 0;
        if (!std::isfinite(ratio) || ratio <= 0.F || ratio >= 1.F ||
            !arm_compute::quantization::calculate_quantized_multiplier(ratio, &result.multiplier[oc], &rightShift) ||
            rightShift < 0 || rightShift > 31) {
            return {};
        }
        result.rightShift[oc] = -rightShift;
    }
    return result;
}

}  // namespace

bool SparseI8mmConvolution::supportsGeometry(const VectorDims& input,
                                             const VectorDims& weights,
                                             const VectorDims& output) {
    // Sparse SUDOT amortizes sparse k4 packing and L1D weight blocking when IC >= 64 and
    // spatial work is substantial (excludes tiny 7x7 / 13x13 spatial maps where ACL GEMM already wins).
    constexpr size_t minInputChannels = 64;
    constexpr size_t maxInputChannels =
        4096;  // bounds worst-case int32_t accumulation: 9 * 4096 * 255 * 128 < INT32_MAX
    return SparseI8mmKernel::isCompiled() && armInt8ConvUseI8mm() && input.size() == 4 && weights.size() == 4 &&
           output.size() == 4 && input[0] > 0 && input[2] > 0 && input[3] > 0 && input[0] == output[0] &&
           input[2] == output[2] && input[3] == output[3] && weights[0] == output[1] && weights[1] == input[1] &&
           weights[2] == 3 && weights[3] == 3 && input[1] >= minInputChannels && input[1] <= maxInputChannels &&
           input[1] % 16 == 0 && output[1] >= SparseI8mmKernel::ocBlock && output[1] % SparseI8mmKernel::ocBlock == 0 &&
           output[2] * output[3] >= 256 && output[0] * output[2] * output[3] >= 1024;
}

bool SparseI8mmConvolution::supportsF32Geometry(const VectorDims& input,
                                                const VectorDims& weights,
                                                const VectorDims& output) {
    // FP32-destination sparse/direct SUDOT targets the ACL FP16 GEMM regime (IC < 64 or OC < 64)
    // where ACL FP16 does not use Winograd and 64 MAC/cycle SUDOT beats 32 MAC/cycle FP16 GEMM
    // even on dense inputs.
    constexpr size_t minInputChannels = 16;
    constexpr size_t maxInputChannels = 4096;  // bounds worst-case int32_t accumulation
    return SparseI8mmKernel::isCompiled() && armInt8ConvUseI8mm() && input.size() == 4 && weights.size() == 4 &&
           output.size() == 4 && input[0] > 0 && input[2] > 0 && input[3] > 0 && input[0] == output[0] &&
           input[2] == output[2] && input[3] == output[3] && weights[0] == output[1] && weights[1] == input[1] &&
           weights[2] == 3 && weights[3] == 3 && input[1] >= minInputChannels && input[1] <= maxInputChannels &&
           input[1] % 16 == 0 && output[1] >= SparseI8mmKernel::ocBlock && output[1] % SparseI8mmKernel::ocBlock == 0 &&
           (input[1] < 64 || output[1] < 64) && output[2] * output[3] >= 1024;
}

bool SparseI8mmConvolution::supports(const ConvConfig& config) {
    if (!SparseI8mmKernel::isCompiled() || !armInt8ConvUseI8mm()) {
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
    if (!isDense3x3UnitStrideDilation(attrs) || !hasSymmetricPadOne(attrs) ||
        !isSupportedArmInputZeroPoint(attrs, true) || src.getPrecision() != ov::element::u8 ||
        weights.getPrecision() != ov::element::i8 || !hasStatic4DConvShapes(src, weights, dst)) {
        return false;
    }
    const auto& srcDims = src.getShape().getStaticDims();
    const auto& weiDims = weights.getShape().getStaticDims();
    const auto& dstDims = dst.getShape().getStaticDims();

    if (dst.getPrecision() == ov::element::u8) {
        const auto biasIt = config.descs.find(ARG_BIAS);
        if (!attrs.withBias || biasIt == config.descs.end() || biasIt->second->empty()) {
            return false;
        }
        const auto& bias = *biasIt->second;
        if (bias.getPrecision() != ov::element::i32 || !bias.getShape().isStatic() ||
            bias.getShape().getStaticDims() != VectorDims{dstDims[1]}) {
            return false;
        }
        return supportsGeometry(srcDims, weiDims, dstDims) && buildRequantization(attrs, dstDims[1]).has_value();
    }

    if (dst.getPrecision() == ov::element::f32) {
        if (!attrs.postOps.empty() ||
            (!attrs.dqScales.empty() && attrs.dqScales.size() != 1 && attrs.dqScales.size() != dstDims[1])) {
            return false;
        }
        if (attrs.withBias) {
            const auto biasIt = config.descs.find(ARG_BIAS);
            if (biasIt == config.descs.end() || biasIt->second->empty()) {
                return false;
            }
            const auto& bias = *biasIt->second;
            if (bias.getPrecision() != ov::element::f32 || !bias.getShape().isStatic() ||
                bias.getShape().getStaticDims() != VectorDims{dstDims[1]}) {
                return false;
            }
        }
        return supportsF32Geometry(srcDims, weiDims, dstDims);
    }

    return false;
}

SparseI8mmConvolution::SparseI8mmConvolution(const ConvAttrs& attrs,
                                             const MemoryArgs& memory,
                                             const ExecutorContext::CPtr& context)
    : m_parallel(context->getCpuParallel()),
      m_kernel(memory.at(ARG_DST)->getPrecision() == ov::element::u8
                   ? SparseI8mmKernel(memory.at(ARG_SRC)->getStaticDims()[0],
                                      memory.at(ARG_SRC)->getStaticDims()[2],
                                      memory.at(ARG_SRC)->getStaticDims()[3],
                                      memory.at(ARG_SRC)->getStaticDims()[1],
                                      memory.at(ARG_DST)->getStaticDims()[1],
                                      static_cast<uint8_t>(attrs.inputZeroPoint),
                                      buildRequantization(attrs, memory.at(ARG_DST)->getStaticDims()[1]).value())
                   : SparseI8mmKernel(memory.at(ARG_SRC)->getStaticDims()[0],
                                      memory.at(ARG_SRC)->getStaticDims()[2],
                                      memory.at(ARG_SRC)->getStaticDims()[3],
                                      memory.at(ARG_SRC)->getStaticDims()[1],
                                      memory.at(ARG_DST)->getStaticDims()[1],
                                      static_cast<uint8_t>(attrs.inputZeroPoint),
                                      attrs.dqScales)),
      m_withBias(attrs.withBias) {}

void SparseI8mmConvolution::execute(const MemoryArgs& memory) {
    const auto& srcMemory = memory.at(ARG_SRC);
    const auto* src = srcMemory->getDataAs<const uint8_t>();
    std::call_once(m_packWeights, [&] {
        m_kernel.packWeights(memory.at(ARG_WEI)->getDataAs<const int8_t>());
    });

    const size_t batch = srcMemory->getStaticDims()[0];
    const size_t height = m_kernel.height();
    const size_t width = m_kernel.width();
    const size_t ic = m_kernel.inputChannels();
    const size_t oc = m_kernel.outputChannels();
    const size_t rowsPerStrip = m_kernel.rowsPerStrip();
    const size_t stripsPerImg = m_kernel.stripsPerImage();
    const size_t totalStrips = batch * stripsPerImg;
    const size_t area = height * width;
    std::atomic<size_t> nextStrip{0};

    if (m_kernel.dstMode() == SparseI8mmKernel::DstMode::U8) {
        auto* dst = memory.at(ARG_DST)->getDataAs<uint8_t>();
        const auto* bias = memory.at(ARG_BIAS)->getDataAs<const int32_t>();
        ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int /*ithr*/, const int /*nthr*/) {
            thread_local std::unique_ptr<SparseI8mmKernel::StripScratch> scratch;
            if (!scratch) {
                scratch = std::make_unique<SparseI8mmKernel::StripScratch>();
            }
            scratch->ensureCapacity(rowsPerStrip, width, ic, oc);
            while (true) {
                const size_t task = nextStrip.fetch_add(1, std::memory_order_relaxed);
                if (task >= totalStrips) {
                    break;
                }
                const size_t roi = task / stripsPerImg;
                const size_t strip = task % stripsPerImg;
                const size_t yStart = strip * rowsPerStrip;
                const size_t yEnd = std::min(height, yStart + rowsPerStrip);
                m_kernel.runStrip(src + roi * area * ic, bias, dst + roi * area * oc, yStart, yEnd, *scratch);
            }
        });
    } else {
        auto* dst = memory.at(ARG_DST)->getDataAs<float>();
        const float* bias = m_withBias ? memory.at(ARG_BIAS)->getDataAs<const float>() : nullptr;
        ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int /*ithr*/, const int /*nthr*/) {
            thread_local std::unique_ptr<SparseI8mmKernel::StripScratch> scratch;
            if (!scratch) {
                scratch = std::make_unique<SparseI8mmKernel::StripScratch>();
            }
            scratch->ensureCapacity(rowsPerStrip, width, ic, oc);
            while (true) {
                const size_t task = nextStrip.fetch_add(1, std::memory_order_relaxed);
                if (task >= totalStrips) {
                    break;
                }
                const size_t roi = task / stripsPerImg;
                const size_t strip = task % stripsPerImg;
                const size_t yStart = strip * rowsPerStrip;
                const size_t yEnd = std::min(height, yStart + rowsPerStrip);
                m_kernel.runStripF32(src + roi * area * ic, bias, dst + roi * area * oc, yStart, yEnd, *scratch);
            }
        });
    }
}

}  // namespace ov::intel_cpu::aarch64

#endif
