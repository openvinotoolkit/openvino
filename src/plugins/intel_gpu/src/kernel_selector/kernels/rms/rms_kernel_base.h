// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"

namespace kernel_selector {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// rms_params
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
struct rms_params : public base_params {
    rms_params() : base_params(KernelType::RMS) {}
    float epsilon = 0.0F;
    int32_t ov_input_rank = -1;
    int64_t axis = -1;
    bool elementwise_affine = true;
    bool has_residual_input = false;
    bool emit_residual_sum = false;
    uint64_t dq_skip_threshold = 0;
    bool dq_dynamic_node = false;
    Datatype unfused_output_dt = Datatype::F16;
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// RMSKernelBase
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
class RMSKernelBase : public KernelBaseOpenCL {
public:
    using KernelBaseOpenCL::KernelBaseOpenCL;
    ~RMSKernelBase() override = default;

    struct DispatchData : public CommonDispatchData {
        size_t dataSize;
        size_t dataCount;
        size_t maxSlmSize;
        size_t leftovers;
        size_t itemsNum;
        size_t subgroupBlockSize;

        DispatchData() : dataSize(0), dataCount(0), maxSlmSize(0), leftovers(0), itemsNum(0), subgroupBlockSize(0) {}
    };

protected:
    bool Validate(const Params& /*unused*/) const override;
    virtual JitConstants GetJitConstants(const rms_params& params, DispatchData dispatchData) const;
    virtual DispatchData SetDefault(const rms_params& params) const;
    static Tensor::DataChannelName GetNormalizationAxis(const rms_params& params);
    static const char* GetNormalizationAxisName(Tensor::DataChannelName axis);
    KernelsData GetCommonKernelsData(const Params& params) const;
    static Datatype GetAccumulatorType(const rms_params& params);
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};
}  // namespace kernel_selector
