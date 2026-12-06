// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "eltwise_kernel_base.h"

namespace kernel_selector {
class EltwiseKernel_vload8 : public EltwiseKernelBase {
public:
    EltwiseKernel_vload8() : EltwiseKernelBase("eltwise_simple_vload8") {}
    ~EltwiseKernel_vload8() override = default;

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {
            FusedOpType::ACTIVATION,
            FusedOpType::ELTWISE
        };
    }

protected:
    bool Validate(const Params& p) const override;
    bool ValidateDynamic(const eltwise_params& ewParams) const;
    JitConstants GetJitConstants(const eltwise_params& params) const override;
    JitConstants GetDynamicJitConstants(const eltwise_params& params) const;
    DispatchData SetDefault(const eltwise_params& params) const override;
    std::string GetVload8InputIndex(const eltwise_params& params, size_t input_idx) const override;
};
}  // namespace kernel_selector
