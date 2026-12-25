// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "swiglu_kernel_base.h"

namespace kernel_selector {
class SwiGLUKernelRef : public SwiGLUKernelBase {
public:
    SwiGLUKernelRef() : SwiGLUKernelBase("swiglu_gpu_ref") {}
    ~SwiGLUKernelRef() override = default;

    JitConstants GetJitConstants(const swiglu_params& params, const CommonDispatchData& dispatchData) const override;

protected:
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};
}  // namespace kernel_selector
