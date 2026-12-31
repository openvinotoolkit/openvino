// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "mvn_kernel_base.h"

#include <vector>

namespace kernel_selector {
// Channels-last (bzyxf) within-channel MVN: stats partials -> finalize -> normalize.
class MVNKernel_bzyxf : public MVNKernelBase {
public:
    using Parent = MVNKernelBase;
    MVNKernel_bzyxf() : MVNKernelBase("mvn_gpu_bzyxf") {}
    ~MVNKernel_bzyxf() override = default;

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    DeviceFeaturesKey get_required_device_features_key(const Params& params) const override;

protected:
    bool Validate(const Params& params) const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {
            FusedOpType::ACTIVATION,
            FusedOpType::QUANTIZE,
            FusedOpType::ELTWISE,
            FusedOpType::REORDER
        };
    }

private:
    struct StageDispatch {
        DispatchData stats;
        DispatchData finalize;
        DispatchData normalize;
        size_t groups;
    };
    StageDispatch SetStageDispatch(const mvn_params& params) const;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};
}  // namespace kernel_selector
