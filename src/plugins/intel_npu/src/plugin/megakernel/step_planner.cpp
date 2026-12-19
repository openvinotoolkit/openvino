// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/step_planner.hpp"

namespace intel_npu::megakernel {

StepPlan planStep(std::size_t n, bool wantLogits, bool prefillKvOnly) {
    StepPlan plan;
    if (wantLogits && n > 1 && prefillKvOnly) {
        plan.parts[0] = {0, n - 1, false};
        plan.parts[1] = {n - 1, 1, true};
        plan.size = 2;
    } else {
        plan.parts[0] = {0, n, wantLogits};
        plan.size = 1;
    }
    return plan;
}

std::size_t pickKernel(const Manifest& m, std::size_t n, std::size_t pos) {
    if (n != 1) {
        return kPrefillKernel;
    }
    return m.decodeAlt && pos >= m.decodeAlt->from ? kDecodeAltKernel : kDecodeKernel;
}

}  // namespace intel_npu::megakernel
