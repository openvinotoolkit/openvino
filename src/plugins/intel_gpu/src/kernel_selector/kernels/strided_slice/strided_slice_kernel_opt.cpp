// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "strided_slice_kernel_opt.h"

#include <algorithm>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {
constexpr size_t kVecSize = 8;

bool IsUnitUnpaddedDim(const Tensor::Dim& d) {
    return !d.is_dynamic && d.v == 1 && d.pad.before == 0 && d.pad.after == 0 && !d.pad.is_dynamic;
}

bool HasNonZeroMask(const std::vector<uint8_t>& mask) {
    return std::any_of(mask.begin(), mask.end(), [](uint8_t v) {
        return v != 0;
    });
}

// Returns the innermost non-unit static axis index in DataTensor::GetDims() order
// (0 = X, 1 = Y, 2 = Z in 5D / FEATURE in 4D, 3 = FEATURE in 5D), or -1 if unsuitable.
int FindVecAxisIndex(const strided_slice_params& params) {
    if (params.inputs.empty() || params.outputs.empty()) {
        return -1;
    }

    const auto& in_dims = params.inputs[0].GetDims();
    const auto& out_dims = params.outputs[0].GetDims();
    if (in_dims.size() != out_dims.size() || out_dims.size() < 4 || out_dims.size() > 5) {
        return -1;
    }

    // Exclude outermost BATCH axis (out_dims.size() - 1).
    const size_t max_axis = out_dims.size() - 1;
    int c_idx = -1;
    for (size_t i = 0; i < max_axis; ++i) {
        if (!out_dims[i].is_dynamic && out_dims[i].v == 1) {
            continue;
        }
        c_idx = static_cast<int>(i);
        break;
    }

    if (c_idx < 0) {
        return -1;
    }

    const auto& out_c = out_dims[c_idx];
    const auto& in_c = in_dims[c_idx];
    if (out_c.is_dynamic || out_c.v < kVecSize || (out_c.v % kVecSize) != 0) {
        return -1;
    }
    if (out_c.pitch != 1 || in_c.pitch != 1) {
        return -1;
    }

    for (int j = 0; j < c_idx; ++j) {
        if (!IsUnitUnpaddedDim(out_dims[j]) || !IsUnitUnpaddedDim(in_dims[j])) {
            return -1;
        }
    }

    return c_idx;
}

Tensor::DataChannelName GetVecChannelName(const DataTensor& t, int c_idx) {
    if (c_idx == 0) {
        return Tensor::DataChannelName::X;
    }
    if (c_idx == 1) {
        return Tensor::DataChannelName::Y;
    }
    if (t.Dimentions() == 5 && c_idx == 2) {
        return Tensor::DataChannelName::Z;
    }
    return Tensor::DataChannelName::FEATURE;
}
}  // namespace

ParamsKey StridedSliceKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::INT64);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::INT64);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

bool StridedSliceKernelOpt::Validate(const Params& p) const {
    if (p.GetType() != KernelType::STRIDED_SLICE) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const strided_slice_params& params = static_cast<const strided_slice_params&>(p);
    if (params.inputs.empty() || params.outputs.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto layout = params.outputs[0].GetLayout();
    if ((layout != DataLayout::bfyx && layout != DataLayout::bfzyx) || params.inputs[0].GetLayout() != layout) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (params.outputs[0].Dimentions() > 5 || params.inputs[0].Dimentions() > 5 ||
        params.outputs[0].Dimentions() != params.inputs[0].Dimentions()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (!params.fused_ops.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (HasNonZeroMask(params.shrink_axis_mask) || HasNonZeroMask(params.new_axis_mask) ||
        HasNonZeroMask(params.ellipsis_mask)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const int c_idx = FindVecAxisIndex(params);
    if (c_idx < 0) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (params.stride_type == base_params::ArgType::Constant && !params.has_dynamic_tensors() &&
        !params.striding_params.empty()) {
        const auto& strides = params.striding_params.back();
        const size_t step_idx = params.outputs[0].Dimentions() - 1 - static_cast<size_t>(c_idx);
        if (step_idx < strides.size() && strides[step_idx] != 1) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    return true;
}

CommonDispatchData StridedSliceKernelOpt::SetDefault(const strided_slice_params& params) const {
    CommonDispatchData dispatchData;
    const auto& out = params.outputs[0];
    const int c_idx = FindVecAxisIndex(params);
    if (c_idx < 0) {
        dispatchData.gws = {0, 0, 0};
        dispatchData.lws = {1, 1, 1};
        return dispatchData;
    }

    const auto c_channel = GetVecChannelName(out, c_idx);
    if (c_channel == Tensor::DataChannelName::FEATURE) {
        dispatchData.gws = {out.Feature().v / kVecSize, 1, out.Batch().v};
    } else {
        const size_t spatial = out.W().v * out.Z().v * out.Y().v * out.X().v;
        dispatchData.gws = {spatial / kVecSize, out.Feature().v, out.Batch().v};
    }

    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
    return dispatchData;
}

JitConstants StridedSliceKernelOpt::GetJitConstants(const strided_slice_params& params) const {
    JitConstants jit = StridedSliceKernelRef::GetJitConstants(params);
    jit.AddConstant(MakeJitConstant("VEC_SIZE", kVecSize));
    jit.AddConstant(MakeJitConstant("HAS_LEGACY_ACTIVATION", !params.activations.empty()));

    const int c_idx = FindVecAxisIndex(params);
    OPENVINO_ASSERT(c_idx >= 0, "[GPU] Invalid vector axis for strided_slice_opt");
    const auto c_channel = GetVecChannelName(params.outputs[0], c_idx);
    switch (c_channel) {
    case Tensor::DataChannelName::X:
        jit.AddConstant(MakeJitConstant("VEC_AXIS_X", 1));
        break;
    case Tensor::DataChannelName::Y:
        jit.AddConstant(MakeJitConstant("VEC_AXIS_Y", 1));
        break;
    case Tensor::DataChannelName::Z:
        jit.AddConstant(MakeJitConstant("VEC_AXIS_Z", 1));
        break;
    case Tensor::DataChannelName::FEATURE:
        jit.AddConstant(MakeJitConstant("VEC_AXIS_FEATURE", 1));
        break;
    default:
        OPENVINO_THROW("[GPU] Unsupported vector channel for strided_slice_opt");
    }

    return jit;
}

KernelsData StridedSliceKernelOpt::GetKernelsData(const Params& params) const {
    return StridedSliceKernelRef::GetKernelsData(params);
}

KernelsPriority StridedSliceKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}

}  // namespace kernel_selector
