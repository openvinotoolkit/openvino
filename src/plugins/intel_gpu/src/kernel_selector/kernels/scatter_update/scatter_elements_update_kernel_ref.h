// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <vector>

#include "kernel_base_opencl.h"

namespace kernel_selector {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// scatter_elements_update_params
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
struct scatter_elements_update_params : public base_params {
    scatter_elements_update_params() : base_params(KernelType::SCATTER_ELEMENTS_UPDATE) {}

    ScatterUpdateAxis axis{ScatterUpdateAxis::BATCH};
    ScatterUpdateReduction mode{ScatterUpdateReduction::NONE};
    bool use_init_val{true};
    bool is_inplace{false};
    size_t scratch_elements{0};
    // True when the indices are constant along every dimension other than the scatter axis,
    // the shape handled by ScatterElementsUpdateKernelRowReduce.
    bool indices_uniform_along_non_scatter_axis{false};
};

size_t GetScatterElementsUpdateChannelIndex(const scatter_elements_update_params& params);
std::vector<std::string> GetScatterElementsUpdateDefaultOrder(size_t size);

class ScatterElementsUpdateKernelRef : public KernelBaseOpenCL {
public:
    ScatterElementsUpdateKernelRef() : KernelBaseOpenCL("scatter_elements_update_ref") {}
    ~ScatterElementsUpdateKernelRef() override = default;
    virtual JitConstants GetJitConstants(const scatter_elements_update_params& params) const;
    virtual CommonDispatchData SetDefault(const scatter_elements_update_params& params, bool is_second) const;
    KernelsData GetKernelsData(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return { FusedOpType::QUANTIZE,
                 FusedOpType::ACTIVATION,
                 FusedOpType::ELTWISE };
    }

protected:
    bool Validate(const Params& p) const override;
    static bool SkipKernelExecution(const scatter_elements_update_params& params, size_t kernel_id);
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};
}  // namespace kernel_selector
