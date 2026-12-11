// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "concatenation_kernel_base.h"

namespace kernel_selector {

class ConcatenationKernel_channels_last : public ConcatenationKernelBase {
public:
    ConcatenationKernel_channels_last() : ConcatenationKernelBase("concatenation_gpu_channels_last") {}
    ~ConcatenationKernel_channels_last() override = default;

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    DispatchData SetDefault(const concatenation_params& params) const override;
    JitConstants GetJitConstants(const concatenation_params& params) const override;
    bool Validate(const Params& p) const override;
    size_t GetAlignment(const concatenation_params& params) const override;
};
}  // namespace kernel_selector
