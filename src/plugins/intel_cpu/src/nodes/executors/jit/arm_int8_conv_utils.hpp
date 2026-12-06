// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(CPU_DEBUG_CAPS)
#    include <cstdlib>
#    include <string_view>
#endif
#include <vector>

#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/convolution_config.hpp"
#include "utils/arm_isa_support.h"

namespace ov::intel_cpu::aarch64 {

inline bool armInt8ConvUseI8mm() {
    if (!hasArmISASupport(ArmISA::I8MM)) {
        return false;
    }
#if defined(CPU_DEBUG_CAPS)
    const auto* disable = std::getenv("OV_CPU_ARM_DISABLE_I8MM");
    return !disable || std::string_view(disable) != "1";
#else
    return true;
#endif
}

inline bool hasNonNegativePads(const std::vector<ptrdiff_t>& padsBegin, const std::vector<ptrdiff_t>& padsEnd) {
    const auto nonNegative = [](ptrdiff_t pad) {
        return pad >= 0;
    };
    return padsBegin.size() == 2 && padsEnd.size() == 2 &&
           std::all_of(padsBegin.begin(), padsBegin.end(), nonNegative) &&
           std::all_of(padsEnd.begin(), padsEnd.end(), nonNegative);
}

inline bool isDense3x3UnitStrideDilation(const ConvAttrs& attrs) {
    return !attrs.isGrouped && attrs.constantWeights && attrs.stride == std::vector<size_t>{1, 1} &&
           attrs.dilation == std::vector<size_t>{0, 0};
}

inline bool hasSymmetricPadOne(const ConvAttrs& attrs) {
    return attrs.paddingL == std::vector<ptrdiff_t>{1, 1} && attrs.paddingR == std::vector<ptrdiff_t>{1, 1};
}

inline bool hasStatic4DConvShapes(const MemoryDesc& src, const MemoryDesc& weights, const MemoryDesc& dst) {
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

inline bool isSupportedArmInputZeroPoint(const ConvAttrs& attrs, bool allowPerTensor) {
    if (attrs.inputZeroPointsType == ZeroPointsType::None) {
        return attrs.inputZeroPoint == 0;
    }
    return allowPerTensor && attrs.inputZeroPointsType == ZeroPointsType::PerTensor && attrs.inputZeroPoint >= 0 &&
           attrs.inputZeroPoint <= 255;
}

}  // namespace ov::intel_cpu::aarch64
