// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "kernel_base_opencl.h"
#include "scatter_elements_update_kernel_ref.h"

namespace kernel_selector {
class ScatterElementsUpdateKernelRowReduce : public KernelBaseOpenCL {
public:
    ScatterElementsUpdateKernelRowReduce() : KernelBaseOpenCL("scatter_elements_update_row_reduce") {}
    ~ScatterElementsUpdateKernelRowReduce() override = default;

    JitConstants GetJitConstants(const scatter_elements_update_params& params) const;
    static CommonDispatchData SetDefault(const scatter_elements_update_params& params);
    KernelsData GetKernelsData(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {FusedOpType::QUANTIZE, FusedOpType::ACTIVATION, FusedOpType::ELTWISE};
    }

protected:
    bool Validate(const Params& p) const override;
    static bool Fits(const scatter_elements_update_params& params);
};
}  // namespace kernel_selector
