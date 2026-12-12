// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "swiglu_kernel_base.h"

namespace kernel_selector {
class SwiGLUKernelOpt : public SwiGLUKernelBase {
public:
    SwiGLUKernelOpt() : SwiGLUKernelBase("swiglu_gpu_opt") {}
    ~SwiGLUKernelOpt() override = default;

protected:
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {
            FusedOpType::DYNAMIC_QUANTIZE
        };
    }
    bool Validate(const Params& params) const override;
    CommonDispatchData SetDefault(const swiglu_params& params) const override;
    JitConstants GetJitConstants(const swiglu_params& params, const CommonDispatchData& dispatchData) const override;
    DeviceFeaturesKey get_required_device_features_key(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};
}  // namespace kernel_selector
