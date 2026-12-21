// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_kernel_swiglu_mixed.h"

#include <algorithm>
#include <initializer_list>
#include <limits>

#include "common_types.h"
#include "intel_gpu/runtime/experimental_mixed_swiglu.hpp"
#include "kernel_selector_utils.h"
#include "swiglu/swiglu_kernel_base.h"

namespace kernel_selector {

namespace {
bool needs_wide_index(const Tensor::TensorBase& tensor, std::initializer_list<Tensor::Dim> dimensions) {
    const size_t max_index = std::numeric_limits<uint32_t>::max();
    auto index = tensor.GetFirstElementOffset();
    if (index > max_index) {
        return true;
    }
    for (const auto& dim : dimensions) {
        if (dim.v > 0 && dim.pitch > 0) {
            if (dim.v - 1 > (max_index - index) / dim.pitch) {
                return true;
            }
            index += (dim.v - 1) * dim.pitch;
        }
    }
    return false;
}
}  // namespace

ParamsKey FullyConnected_swiglu_mixed::GetSupportedKey() const {
    ParamsKey key;
    key.EnableInputDataType(Datatype::F32);
    key.EnableOutputDataType(Datatype::F32);
    key.EnableInputWeightsType(WeightsType::F16);
    key.EnableInputLayout(DataLayout::bfyx);
    key.EnableOutputLayout(DataLayout::bfyx);
    key.EnableDifferentInputWeightsTypes();
    key.EnableDifferentTypes();
    key.EnableNonBiasTerm();
    key.EnableTensorOffset();
    key.EnableTensorPitches();
    return key;
}

DeviceFeaturesKey FullyConnected_swiglu_mixed::get_required_device_features_key(const Params& params) const {
    auto key = get_common_subgroups_device_features_key(params);
    key.requires_subgroup_reduce();
    key.requires_reqd_subgroup_size();
    return key;
}

bool FullyConnected_swiglu_mixed::Validate(const Params& params) const {
    if (!Parent::Validate(params)) {
        return false;
    }
    const auto& fc = static_cast<const fully_connected_params&>(params);
    const auto& input = fc.inputs[0];
    const auto& output = fc.outputs[0];
    if (fc.is_shape_agnostic || input.is_dynamic() || output.is_dynamic() || fc.compressed || !fc.bias.empty() || fc.fused_ops.size() != 1 ||
        fc.fused_ops[0].GetType() != KernelType::SWIGLU || input.Batch().v != 1 || input.Feature().v != 1 || input.X().v != 1 || output.Batch().v != 1 ||
        output.Feature().v != 1 || output.X().v != 1 || input.Y().v != fc.weights.IFM().v ||
        !ov::intel_gpu::experimental_mixed_swiglu_shape_supported(input.Y().v, output.Y().v) || fc.weights.OFM().v != output.Y().v * 2) {
        return false;
    }
    const auto& supported = fc.engineInfo.supportedSimdSizes;
    if (std::find(supported.begin(), supported.end(), 32) == supported.end()) {
        return false;
    }
    const auto glu = fc.fused_ops[0].GetOpParams<swiglu_fuse_params>();
    return glu && ov::intel_gpu::experimental_mixed_swiglu_attributes_supported(output.Y().v,
                                                                                glu->glu_stride,
                                                                                glu->gate_idx,
                                                                                glu->swish_beta,
                                                                                glu->up_add_val,
                                                                                glu->scale_factor,
                                                                                glu->clamp_min,
                                                                                glu->clamp_max);
}

FullyConnected_swiglu_mixed::DispatchData FullyConnected_swiglu_mixed::SetDefault(const fully_connected_params& params,
                                                                                  int /*autoTuneIndex*/,
                                                                                  int /*kernel_number*/) const {
    auto dispatch = Parent::SetDefault(params);
    dispatch.gws = {params.outputs[0].Y().v * 32, 1, 1};
    dispatch.lws = {32, 1, 1};
    return dispatch;
}

JitConstants FullyConnected_swiglu_mixed::GetJitConstants(const fully_connected_params& params, const DispatchData& dispatchData) const {
    auto jit = Parent::GetJitConstants(params, dispatchData);
    const auto glu = params.fused_ops[0].GetOpParams<swiglu_fuse_params>();
    jit.AddConstant(MakeJitConstant("SWIGLU_LENGTH", glu->glu_stride));
    jit.AddConstant(MakeJitConstant("SWIGLU_GATE_IDX", glu->gate_idx));
    // These are the kernel parameters after any weights-layout transformation.
    jit.AddConstant(MakeJitConstant("SWIGLU_WIDE_INDEX",
                                    needs_wide_index(params.inputs[0], {params.inputs[0].Y()}) ||
                                        needs_wide_index(params.outputs[0], {params.outputs[0].Y()}) ||
                                        needs_wide_index(params.weights, {params.weights.IFM(), params.weights.OFM()})));
    return jit;
}

KernelsData FullyConnected_swiglu_mixed::GetKernelsData(const Params& params) const {
    return GetCommonKernelsData(params, DataLayout::bfyx, WeightsLayout::oiyx, EXE_MODE_DEFAULT, -1);
}

KernelsPriority FullyConnected_swiglu_mixed::GetKernelsPriority(const Params& /*unused*/) const {
    return FORCE_PRIORITY_1;
}

}  // namespace kernel_selector
