// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "concatenation_kernel_base.h"

namespace kernel_selector {

class ConcatenationKernel_simple_Ref : public ConcatenationKernelBase {
public:
    ConcatenationKernel_simple_Ref() : ConcatenationKernelBase("concatenation_gpu_simple_ref") {}
    ~ConcatenationKernel_simple_Ref() override = default;

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    JitConstants GetJitConstants(const concatenation_params& params) const override;
    DispatchData SetDefault(const concatenation_params& params) const override;
    bool Validate(const Params& p) const override;

protected:
    ParamsKey GetSupportedKey() const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {
            FusedOpType::REORDER,
            FusedOpType::ACTIVATION,
            FusedOpType::ELTWISE,
            FusedOpType::QUANTIZE
        };
    }
};

// Coalesced, shape-agnostic vectorized Concatenation kernel for planar bfyx/bfzyx/bfwzyx tensors
// when the contiguous innermost dimension (X, or Y when X == 1 without X padding) is static
// and divisible by the vector width (8/4/2).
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
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
    std::string GetKernelTemplateName() const override {
        return "concatenation_gpu_simple_ref";
    }
};
}  // namespace kernel_selector
