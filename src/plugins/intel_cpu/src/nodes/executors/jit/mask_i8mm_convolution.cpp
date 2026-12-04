// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#if defined(OV_CPU_WITH_ACL) && defined(__APPLE__) && defined(__aarch64__)

#    include "mask_i8mm_convolution.hpp"

#    include <arm_compute/core/utils/quantization/AsymmHelpers.h>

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

std::optional<MaskI8mmKernel::Requantization> requantization(const ConvAttrs& attrs) {
    using FQ = FakeQuantizePostOp;
    if (attrs.postOps.empty() || attrs.postOps.size() > 2 || attrs.dqScales.size() != MaskI8mmKernel::outputChannels) {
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
    MaskI8mmKernel::Requantization result;
    result.zeroPoint = dstQ.uniform().offset;
    result.min = attrs.postOps.size() == 2 ? static_cast<uint8_t>(result.zeroPoint) : 0;
    for (size_t oc = 0; oc < MaskI8mmKernel::outputChannels; ++oc) {
        const auto ratio = attrs.dqScales[oc] / scale;
        int32_t rightShift = 0;
        if (!std::isfinite(ratio) || ratio <= 0 || ratio >= 1 ||
            !arm_compute::quantization::calculate_quantized_multiplier(ratio, &result.multiplier[oc], &rightShift) ||
            rightShift < 0 || rightShift > 31) {
            return {};
        }
        result.rightShift[oc] = -rightShift;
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
    const auto& src = *config.descs.at(ARG_SRC);
    const auto& weights = *config.descs.at(ARG_WEI);
    const auto& dst = *config.descs.at(ARG_DST);
    if (!attrs.withBias || config.descs.find(ARG_BIAS) == config.descs.end()) {
        return false;
    }
    const auto& bias = *config.descs.at(ARG_BIAS);
    using K = MaskI8mmKernel;
    return !attrs.isGrouped && attrs.constantWeights && attrs.inputZeroPointsType != ZeroPointsType::PerChannel &&
           (attrs.inputZeroPointsType != ZeroPointsType::None || attrs.inputZeroPoint == 0) &&
           attrs.inputZeroPoint >= 0 && attrs.inputZeroPoint <= 255 && attrs.stride == std::vector<size_t>{1, 1} &&
           attrs.dilation == std::vector<size_t>{0, 0} && attrs.paddingL == std::vector<ptrdiff_t>{1, 1} &&
           attrs.paddingR == std::vector<ptrdiff_t>{1, 1} && src.getPrecision() == ov::element::u8 &&
           weights.getPrecision() == ov::element::i8 && bias.getPrecision() == ov::element::i32 &&
           dst.getPrecision() == ov::element::u8 && src.getShape().isStatic() && weights.getShape().isStatic() &&
           bias.getShape().isStatic() && dst.getShape().isStatic() &&
           src.getShape().getStaticDims() == VectorDims{100, K::inputChannels, K::spatial, K::spatial} &&
           weights.getShape().getStaticDims() == VectorDims{K::outputChannels, K::inputChannels, 3, 3} &&
           bias.getShape().getStaticDims() == VectorDims{K::outputChannels} &&
           dst.getShape().getStaticDims() == VectorDims{100, K::outputChannels, K::spatial, K::spatial} &&
           requantization(attrs).has_value();
}

MaskI8mmConvolution::MaskI8mmConvolution(const ConvAttrs& attrs,
                                         const MemoryArgs&,
                                         const ExecutorContext::CPtr& context)
    : m_parallel(context->getCpuParallel()),
      m_kernel(static_cast<uint8_t>(attrs.inputZeroPoint), requantization(attrs).value()) {}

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
    const size_t totalStrips = batch * K::stripsPerRoi;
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
            const size_t roi = task / K::stripsPerRoi;
            const size_t strip = task % K::stripsPerRoi;
            const size_t yStart = strip * K::rowsPerStrip;
            const size_t yEnd = (strip + 1 == K::stripsPerRoi) ? K::spatial : (yStart + K::rowsPerStrip);
            m_kernel.runStrip(src + roi * K::area * K::inputChannels,
                              bias,
                              dst + roi * K::area * K::outputChannels,
                              yStart,
                              yEnd,
                              *scratch);
        }
    });
}

}  // namespace ov::intel_cpu::aarch64

#endif
