// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>

#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::kernel {

// Creates the AVX10.2 JIT kernel declared in quant_fp8.hpp, or returns nullptr when the CPU has no AVX10.2 or the
// precisions are not supported. Not cached: Fp8SrcQuantizer keeps the kernels in the runtime cache.
std::shared_ptr<const JitQuantFp8> createJitQuantFp8(ov::element::Type srcPrecision,
                                                     ov::element::Type dstPrecision,
                                                     size_t groupSize,
                                                     bool staticScale);

}  // namespace ov::intel_cpu::kernel
