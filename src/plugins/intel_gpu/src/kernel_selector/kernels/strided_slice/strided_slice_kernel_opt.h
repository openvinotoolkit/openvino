// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "strided_slice_kernel_ref.h"

namespace kernel_selector {

class StridedSliceKernelOpt : public StridedSliceKernelRef {
public:
    StridedSliceKernelOpt() : StridedSliceKernelRef("strided_slice_opt") {}
    ~StridedSliceKernelOpt() override = default;

    JitConstants GetJitConstants(const strided_slice_params& params) const override;
    CommonDispatchData SetDefault(const strided_slice_params& params) const override;
    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;

protected:
    bool Validate(const Params& p) const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {};
    }
};

}  // namespace kernel_selector
