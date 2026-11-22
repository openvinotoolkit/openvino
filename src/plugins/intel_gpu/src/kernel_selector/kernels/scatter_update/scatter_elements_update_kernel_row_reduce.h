// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"
#include "scatter_elements_update_kernel_ref.h"

namespace kernel_selector {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ScatterElementsUpdateKernelRowReduce
//
// Destination-driven, atomic-free scatter reduction (SUM, MEAN, MIN, MAX) used when the indices
// are constant along every dimension except the scatter axis.
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
class ScatterElementsUpdateKernelRowReduce : public KernelBaseOpenCL {
public:
    ScatterElementsUpdateKernelRowReduce() : KernelBaseOpenCL("scatter_elements_update_row_reduce") {}
    ~ScatterElementsUpdateKernelRowReduce() override = default;

    virtual JitConstants GetJitConstants(const scatter_elements_update_params& params) const;
    virtual CommonDispatchData SetDefault(const scatter_elements_update_params& params) const;
    KernelsData GetKernelsData(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;

protected:
    bool Validate(const Params& p) const override;
    static bool Fits(const scatter_elements_update_params& params);
};
}  // namespace kernel_selector
