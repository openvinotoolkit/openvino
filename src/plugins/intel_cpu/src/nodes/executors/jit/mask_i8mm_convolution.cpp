// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#if defined(OV_CPU_WITH_ACL) && defined(__APPLE__) && defined(__aarch64__)

#    include "mask_i8mm_convolution.hpp"

#    include <arm_compute/core/utils/quantization/AsymmHelpers.h>

#    include <algorithm>
#    include <any>
#    include <atomic>
#    include <cmath>
#    include <cstdlib>
#    include <memory>
#    include <optional>
#    include <string_view>

#    include "nodes/executors/acl/acl_utils.hpp"
#    include "openvino/core/parallel.hpp"
#    include "utils/arm_isa_support.h"

namespace ov::intel_cpu::aarch64 {
namespace {

std::string_view experimentMode() {
    const auto* mode = std::getenv("OV_CPU_EXPERIMENT_MASK_INT8");
    return mode ? mode : "";
}

bool useNativeI8mm() {
    return experimentMode() == "i8mm" && hasArmISASupport(ArmISA::I8MM);
}

constexpr size_t maxSafeInputChannels = 4096;

std::optional<MaskI8mmKernel::Requantization> requantization(const ConvAttrs& attrs, size_t oc) {
    using FQ = FakeQuantizePostOp;
    if (attrs.postOps.empty() || attrs.postOps.size() > 2 ||
        (attrs.dqScales.size() != 1 && attrs.dqScales.size() != oc)) {
        return {};
    }
    if (attrs.postOps.size() == 2) {
        const auto* act = std::any_cast<ActivationPostOp>(&attrs.postOps.front());
        if (!act || act->type() != ActivationPostOp::Type::relu || act->alpha() != 0) {
            return {};
        }
    }
    const auto* fq = std::any_cast<FQ>(&attrs.postOps.back());
    if (!fq || fq->levels() != 256 || fq->inputScale().size() != 1 || fq->inputShift().size() != 1 ||
        fq->outputScale() != std::vector<float>{1.0F} || fq->outputShift() != std::vector<float>{0.0F}) {
        return {};
    }
    const auto shift = fq->inputShift().front();
    if (!std::isfinite(shift) || shift != std::round(shift) || shift < 0 || shift > 255) {
        return {};
    }
    const auto dstQ = getDstQuantizationInfo(fq->inputScale(), fq->inputShift(), ov::element::u8);
    const auto scale = dstQ.uniform().scale;
    if (!std::isfinite(scale) || scale <= 0) {
        return {};
    }
    if (dstQ.uniform().offset < 0 || dstQ.uniform().offset > 255) {
        return {};
    }
    MaskI8mmKernel::Requantization result;
    result.multiplier.resize(oc);
    result.rightShift.resize(oc);
    result.zeroPoint = dstQ.uniform().offset;
    result.min = attrs.postOps.size() == 2 ? static_cast<uint8_t>(result.zeroPoint) : 0;
    for (size_t c = 0; c < oc; ++c) {
        const float dqScale = attrs.dqScales.size() == 1 ? attrs.dqScales.front() : attrs.dqScales[c];
        const auto ratio = dqScale / scale;
        int32_t rightShift = 0;
        if (!std::isfinite(ratio) || ratio <= 0 || ratio >= 1 ||
            !arm_compute::quantization::calculate_quantized_multiplier(ratio, &result.multiplier[c], &rightShift) ||
            rightShift < 0 || rightShift > 31) {
            return {};
        }
        result.rightShift[c] = -rightShift;
    }
    return result;
}

}  // namespace

bool maskInt8LptExperimentEnabled() {
    return experimentMode() == "acl" || useNativeI8mm();
}

bool MaskI8mmConvolution::supports(const ConvConfig& config) {
    if (!useNativeI8mm()) {
        return false;
    }
    const auto& attrs = config.attrs;
    const auto srcIt = config.descs.find(ARG_SRC);
    const auto weiIt = config.descs.find(ARG_WEI);
    const auto biasIt = config.descs.find(ARG_BIAS);
    const auto dstIt = config.descs.find(ARG_DST);
    if (!attrs.withBias || srcIt == config.descs.end() || weiIt == config.descs.end() || biasIt == config.descs.end() ||
        dstIt == config.descs.end() || srcIt->second->empty() || weiIt->second->empty() || biasIt->second->empty() ||
        dstIt->second->empty()) {
        return false;
    }
    const auto& src = *srcIt->second;
    const auto& weights = *weiIt->second;
    const auto& bias = *biasIt->second;
    const auto& dst = *dstIt->second;
    if (attrs.isGrouped || !attrs.constantWeights || attrs.inputZeroPointsType == ZeroPointsType::PerChannel ||
        (attrs.inputZeroPointsType == ZeroPointsType::None && attrs.inputZeroPoint != 0) || attrs.inputZeroPoint < 0 ||
        attrs.inputZeroPoint > 255 || attrs.stride != std::vector<size_t>{1, 1} ||
        attrs.dilation != std::vector<size_t>{0, 0} || attrs.paddingL != std::vector<ptrdiff_t>{1, 1} ||
        attrs.paddingR != std::vector<ptrdiff_t>{1, 1} || src.getPrecision() != ov::element::u8 ||
        weights.getPrecision() != ov::element::i8 || bias.getPrecision() != ov::element::i32 ||
        dst.getPrecision() != ov::element::u8 || !src.getShape().isStatic() || !weights.getShape().isStatic() ||
        !bias.getShape().isStatic() || !dst.getShape().isStatic()) {
        return false;
    }
    const auto& srcDims = src.getShape().getStaticDims();
    const auto& weiDims = weights.getShape().getStaticDims();
    const auto& biasDims = bias.getShape().getStaticDims();
    const auto& dstDims = dst.getShape().getStaticDims();
    if (srcDims.size() != 4 || weiDims.size() != 4 || biasDims.size() != 1 || dstDims.size() != 4) {
        return false;
    }
    const size_t batch = srcDims[0];
    const size_t ic = srcDims[1];
    const size_t h = srcDims[2];
    const size_t w = srcDims[3];
    const size_t oc = dstDims[1];
    // Kernel requirements:
    // - IC % 16 == 0: branchless 4x4 uint32 packer processes 16 input channels per step.
    // - IC <= 4096: bounds worst-case 9 * IC * 255 * 128 < 1.21e9 well inside signed int32_t accumulation.
    // - OC % 16 == 0: Mr=4/1, Nr=16 SUDOT microkernel and requantize16 epilogue operate on 16-channel blocks.
    if (batch == 0 || h == 0 || w == 0 || ic < 16 || ic > maxSafeInputChannels || ic % 16 != 0 ||
        oc < MaskI8mmKernel::ocBlock || oc % MaskI8mmKernel::ocBlock != 0 || weiDims != VectorDims{oc, ic, 3, 3} ||
        biasDims != VectorDims{oc} || dstDims != VectorDims{batch, oc, h, w}) {
        return false;
    }
    return requantization(attrs, oc).has_value();
}

MaskI8mmConvolution::MaskI8mmConvolution(const ConvAttrs& attrs,
                                         const MemoryArgs& memory,
                                         const ExecutorContext::CPtr& context)
    : m_parallel(context->getCpuParallel()),
      m_kernel(memory.at(ARG_SRC)->getStaticDims()[1],
               memory.at(ARG_DST)->getStaticDims()[1],
               memory.at(ARG_SRC)->getStaticDims()[2],
               memory.at(ARG_SRC)->getStaticDims()[3],
               static_cast<uint8_t>(attrs.inputZeroPoint),
               requantization(attrs, memory.at(ARG_DST)->getStaticDims()[1]).value()) {}

void MaskI8mmConvolution::execute(const MemoryArgs& memory) {
    using K = MaskI8mmKernel;
    const auto& srcMemory = memory.at(ARG_SRC);
    const auto* src = srcMemory->getDataAs<const uint8_t>();
    auto* dst = memory.at(ARG_DST)->getDataAs<uint8_t>();
    const auto* bias = memory.at(ARG_BIAS)->getDataAs<const int32_t>();
    std::call_once(m_packWeights, [&] {
        m_kernel.packWeights(memory.at(ARG_WEI)->getDataAs<const int8_t>());
    });

    const size_t batch = srcMemory->getStaticDims()[0];
    const size_t ic = m_kernel.inputChannels();
    const size_t oc = m_kernel.outputChannels();
    const size_t h = m_kernel.height();
    const size_t w = m_kernel.width();
    const size_t area = h * w;
    const size_t strips = m_kernel.stripsPerRoi();
    const size_t totalStrips = batch * strips;
    std::atomic<size_t> nextStrip{0};

    ov::parallel_nt_static(m_parallel->get_num_worker_threads(), [&](const int /*ithr*/, const int /*nthr*/) {
        thread_local std::unique_ptr<K::StripScratch> scratch;
        if (!scratch) {
            scratch = std::make_unique<K::StripScratch>();
        }
        while (true) {
            const size_t task = nextStrip.fetch_add(1, std::memory_order_relaxed);
            if (task >= totalStrips) {
                break;
            }
            const size_t roi = task / strips;
            const size_t strip = task % strips;
            const size_t yStart = strip * K::maxRowsPerStrip;
            const size_t yEnd = std::min(h, yStart + K::maxRowsPerStrip);
            m_kernel.runStrip(src + roi * area * ic, bias, dst + roi * area * oc, yStart, yEnd, *scratch);
        }
    });
}

}  // namespace ov::intel_cpu::aarch64

#endif
