// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "permute_kernel_base.h"

namespace kernel_selector {

// Permute of planar 4D-6D tensors that keeps the innermost axis (X) in place, i.e. moves whole
// contiguous rows (cldnn order[2] == 2; IE orders ending with the last axis, such as window
// partition/reverse {0,1,3,2,4,5} or {0,2,4,1,3,5}). Each work item copies VEC_SIZE consecutive
// X elements (up to 8 bytes) with vector loads/stores. A following reshape to another planar rank
// may be fused (the output is addressed linearly). Selected only when no specialized permute
// kernel applies.
class PermuteKernel_inner_vec : public PermuteKernelBase {
public:
    using Parent = PermuteKernelBase;
    using Parent::Parent;
    PermuteKernel_inner_vec() : PermuteKernelBase("permute_inner_vec") {}
    ~PermuteKernel_inner_vec() override = default;

    bool Validate(const Params& p) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;

protected:
    JitConstants GetJitConstants(const permute_params& params, const CommonDispatchData& dispatchData) const override;
    CommonDispatchData SetDefault(const permute_params& params) const override;
};

}  // namespace kernel_selector
