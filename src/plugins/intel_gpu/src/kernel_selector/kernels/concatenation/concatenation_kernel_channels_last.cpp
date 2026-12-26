// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "concatenation_kernel_channels_last.h"

#include "kernel_selector_utils.h"

#include <algorithm>

namespace kernel_selector {

namespace {
constexpr size_t max_vec = 8;
constexpr size_t max_one_kernel_inputs = 4;

size_t get_vec_size(size_t ifm, size_t out_offset) {
    size_t vec = max_vec;
    while (vec > 1 && (ifm % vec != 0 || out_offset % vec != 0))
        vec /= 2;
    return vec;
}

size_t get_vec_size(const concatenation_params& params) {
    // misalignment is the output feature offset modulo max_vec.
    return get_vec_size(params.inputs[0].Feature().v, params.misalignment);
}
}  // namespace

ParamsKey ConcatenationKernel_channels_last::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableInputLayout(DataLayout::bzyxf);
    k.EnableOutputLayout(DataLayout::bzyxf);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableConcatAxis(ConcatAxis::FEATURE);
    k.EnableConcatKernelPerInput();
    return k;
}

bool ConcatenationKernel_channels_last::Validate(const Params& p) const {
    if (!ConcatenationKernelBase::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const auto& params = static_cast<const concatenation_params&>(p);
    if (params.has_dynamic_tensors() || params.axis != ConcatAxis::FEATURE) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const auto& out = params.outputs[0];
    if (out.PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    for (const auto& in : params.inputs) {
        if (in.GetLayout() != out.GetLayout() || in.GetDType() != out.GetDType() || in.PitchesDifferFromLogicalDims()) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }
    return true;
}

ConcatenationKernelBase::DispatchData ConcatenationKernel_channels_last::SetDefault(const concatenation_params& params) const {
    DispatchData dispatchData;
    const auto& in = params.inputs[0];
    dispatchData.gws = {in.X().v * in.Y().v * in.Z().v, in.Batch().v, 1};
    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
    return dispatchData;
}

JitConstants ConcatenationKernel_channels_last::GetJitConstants(const concatenation_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);
    jit.AddConstant(MakeJitConstant("VEC_SIZE", get_vec_size(params)));
    return jit;
}

KernelsData ConcatenationKernel_channels_last::GetKernelsData(const Params& p) const {
    const auto& params = static_cast<const concatenation_params&>(p);
    // The single launch would be skipped as a whole if any input is empty; per-input kernels skip only that one.
    const bool has_empty_input = std::any_of(params.inputs.begin(), params.inputs.end(), [](const DataTensor& in) {
        return in.LogicalSize() == 0;
    });
    if (params.inputs.size() > max_one_kernel_inputs || has_empty_input) {
        return GetCommonKernelsData(p);
    }
    if (!Validate(p)) {
        return {};
    }

    KernelData kd = KernelData::Default<concatenation_params>(params, 1);
    DispatchData dispatchData = SetDefault(params);

    JitConstants jit = MakeBaseParamsJitConstants(params);
    jit.AddConstant(MakeJitConstant("ONE_KERNEL", 1));
    jit.AddConstant(MakeJitConstant("INPUTS_COUNT", params.inputs.size()));
    size_t offset = 0;
    for (size_t i = 0; i < params.inputs.size(); ++i) {
        const size_t ifm = params.inputs[i].Feature().v;
        jit.AddConstant(MakeJitConstant("OUT_OFFSET_" + std::to_string(i), offset));
        jit.AddConstant(MakeJitConstant("VEC_" + std::to_string(i), get_vec_size(ifm, offset)));
        offset += ifm;
    }

    auto entry_point = GetEntryPoint(kernelName, params.layerID, params);
    auto& kernel = kd.kernels[0];
    FillCLKernelData(kernel, dispatchData, params.engineInfo, kernelName, CreateJit(kernelName, jit, entry_point),
                     entry_point, "", false, false, static_cast<int>(params.inputs.size()));
    return {kd};
}

KernelsPriority ConcatenationKernel_channels_last::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}

size_t ConcatenationKernel_channels_last::GetAlignment(const concatenation_params& /*params*/) const {
    return max_vec;
}

}  // namespace kernel_selector
