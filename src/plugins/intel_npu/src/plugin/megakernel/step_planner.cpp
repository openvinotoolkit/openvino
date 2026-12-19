// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/step_planner.hpp"

namespace intel_npu::megakernel {

std::size_t pickKernel(const Manifest& m, std::size_t n, std::size_t pos) {
    if (n != 1) {
        return kPrefillKernel;
    }
    return m.decodeAlt && pos >= m.decodeAlt->from ? kDecodeAltKernel : kDecodeKernel;
}

}  // namespace intel_npu::megakernel
