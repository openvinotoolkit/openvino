// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "mvn_kernel_base.h"
#include <string>
#include <vector>

namespace kernel_selector {
class MVNKernel_b_fs_yx_fsv16 : public MVNKernelBase {
public:
    using Parent = MVNKernelBase;
    MVNKernel_b_fs_yx_fsv16() : MVNKernelBase("mvn_gpu_b_fs_yx_fsv16") {}
    ~MVNKernel_b_fs_yx_fsv16() override = default;

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
    DeviceFeaturesKey get_required_device_features_key(const Params& params) const override;

protected:
    struct MultiDispatchData {
        DispatchData stage_1;
        DispatchData stage_2;
        DispatchData stage_final;

        size_t item_groups;
    };

    bool Validate(const Params& /*p*/) const override;
    DispatchData SetDefault(const mvn_params& params) const override;
    JitConstants GetJitConstants(const mvn_params& params, DispatchData dispatchData) const override;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
    std::vector<FusedOpType> GetSupportedFusedOps() const override {
        return {
            FusedOpType::ACTIVATION,
            FusedOpType::QUANTIZE,
            FusedOpType::ELTWISE,
            FusedOpType::REORDER
        };
    }

    KernelsData GetMultiStageKernelsData(const mvn_params& params) const;
    KernelsData GetSinglePassStatsKernelsData(const mvn_params& params) const;
    static bool CanUseSinglePassStats(const mvn_params& params);
    KernelsData GetDynamicMultiStageKernelsData(const mvn_params& params) const;
    static MultiDispatchData SetDefaultForMulti(const mvn_params& params);

private:
    static Datatype GetAccumulatorType(const mvn_params& params);
};
}  // namespace kernel_selector
