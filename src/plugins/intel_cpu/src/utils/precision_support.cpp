// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "precision_support.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
#endif
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
#    include "openvino/runtime/system_conf.hpp"
#endif
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/visibility.hpp"

namespace ov::intel_cpu {

bool hasOneDnnAvx2Support() {
#if defined(OPENVINO_ARCH_X86_64)
    return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2);
#else
    return false;
#endif
}

bool hasAvx2Support() {
#if defined(OPENVINO_ARCH_X86_64)
    return ov::with_cpu_x86_avx2() && hasOneDnnAvx2Support();
#else
    return false;
#endif
}

static bool hasFP16HardwareSupport() {
#if defined(OPENVINO_ARCH_X86_64)
    return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_fp16) ||
           dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2_vnni_2);
#elif defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    return with_cpu_neon_fp16();
#else
    return false;
#endif
}

static bool hasBF16HardwareSupport() {
#if defined(OPENVINO_ARCH_X86_64)
    return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core) ||
           dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2_vnni_2);
#else
    return false;
#endif
}

bool hasHardwareSupport(const ov::element::Type& precision) {
    switch (precision) {
    case ov::element::f16:
        return hasFP16HardwareSupport();
    case ov::element::bf16:
        return hasBF16HardwareSupport();
    default:
        return true;
    }
}

bool hasFp8WeightsDecompressionSupport([[maybe_unused]] ov::element::Type activationPrecision) {
#if defined(OPENVINO_ARCH_X86_64)
    using namespace dnnl::impl::cpu::x64;
    switch (activationPrecision) {
    case ov::element::f16:
        // no native f16 compute on Sapphire Rapids, so it is excluded
        return mayiuse(avx512_core_amx_fp16) || mayiuse(avx10_2);
    case ov::element::bf16:
        return mayiuse(avx512_core_amx) || mayiuse(avx10_2);
    default:
        // oneDNN has no f32 x fp8 configuration (including ACCURACY mode's dynamic)
        return false;
    }
#else
    return false;
#endif
}

bool hasFp8NativeMatmulSupport() {
#if defined(OPENVINO_ARCH_X86_64)
    return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx10_2_amx_2);
#else
    return false;
#endif
}

ov::element::Type defaultFloatPrecision() {
    if (hasHardwareSupport(ov::element::f16)) {
        return ov::element::f16;
    }
    if (hasHardwareSupport(ov::element::bf16)) {
        return ov::element::bf16;
    }
    return ov::element::f32;
}

}  // namespace ov::intel_cpu
