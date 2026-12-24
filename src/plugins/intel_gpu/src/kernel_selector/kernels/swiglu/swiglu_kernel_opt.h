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

    JitConstants GetJitConstants(const swiglu_params& params, const CommonDispatchData& dispatchData) const override;
    CommonDispatchData SetDefault(const swiglu_params& params) const override;
    static size_t GetVecSize(const swiglu_params& params);

protected:
    bool Validate(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};
}  // namespace kernel_selector
