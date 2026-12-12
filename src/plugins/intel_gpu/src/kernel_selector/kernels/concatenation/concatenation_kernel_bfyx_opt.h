// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "concatenation_kernel_base.h"

namespace kernel_selector {

class ConcatenationKernel_bfyx_opt : public ConcatenationKernelBase {
public:
    ConcatenationKernel_bfyx_opt() : ConcatenationKernelBase("concatenation_gpu_bfyx_opt") {}
    ~ConcatenationKernel_bfyx_opt() override = default;

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    JitConstants GetJitConstants(const concatenation_params& params) const override;
    DispatchData SetDefault(const concatenation_params& params) const override;
    bool Validate(const Params& p) const override;

protected:
    ParamsKey GetSupportedKey() const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {};
    }
};

}  // namespace kernel_selector
