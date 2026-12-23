// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_decompression_kernel.hpp"

#include <cpu/x64/cpu_isa_traits.hpp>
#include <memory>

#include "nf4_decompression_kernel.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

bool WeightDecompressionKernel::supports(ov::element::Type weiPrc, ov::element::Type dstPrc) {
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
        return false;
    }
    if (!any_of(dstPrc, ov::element::f32, ov::element::bf16)) {
        return false;
    }
    // Dispatch table for supported plugin-side decompression codecs.
    // To add a new data type, add its isolated <type>_decompression_kernel.{hpp,cpp}
    // and register it here.
    switch (weiPrc) {
    case ov::element::nf4:
        return true;
    default:
        return false;
    }
}

std::shared_ptr<WeightDecompressionKernel> WeightDecompressionKernel::create(const WeightDecompConfig& cfg) {
    switch (cfg.wei_prc) {
    case ov::element::nf4:
        return createNf4DecompressionKernel(cfg);
    default:
        OPENVINO_THROW("Unsupported weight decompression precision: ", cfg.wei_prc);
    }
}

}  // namespace ov::intel_cpu
