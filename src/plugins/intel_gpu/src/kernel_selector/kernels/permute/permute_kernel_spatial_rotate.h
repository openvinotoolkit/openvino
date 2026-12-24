// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "permute_kernel_base.h"

namespace kernel_selector {
// 5D spatial rotations (OV orders [0,1,4,2,3] and [0,1,3,4,2]) from dense bfzyx / bzyxf into bzyxf.
// Planar bfzyx output is left to the existing permute kernels.
// Each (b, f) spatial block is an R x C row-major matrix that is transposed through local memory.
class PermuteKernel_spatial_rotate : public PermuteKernelBase {
public:
    using Parent = PermuteKernelBase;
    using Parent::Parent;
    PermuteKernel_spatial_rotate() : PermuteKernelBase("permute_spatial_rotate") {}
    ~PermuteKernel_spatial_rotate() override = default;

    bool Validate(const Params& p) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;

protected:
    JitConstants GetJitConstants(const permute_params& params, const CommonDispatchData& dispatchData) const override;
    CommonDispatchData SetDefault(const permute_params& params) const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {
            FusedOpType::REORDER,
            FusedOpType::ACTIVATION,
            FusedOpType::QUANTIZE,
            FusedOpType::ELTWISE
        };
    }
};
}  // namespace kernel_selector
