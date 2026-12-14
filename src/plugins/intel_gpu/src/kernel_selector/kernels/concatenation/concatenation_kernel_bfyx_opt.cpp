// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "concatenation_kernel_bfyx_opt.h"

#include <algorithm>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {
constexpr size_t kMinVecAlign = 8;

bool IsUnitUnpaddedDim(const Tensor::Dim& d) {
    return !d.is_dynamic && d.v == 1 && d.pad.before == 0 && d.pad.after == 0 && !d.pad.is_dynamic;
}

bool IsContiguousTensor(const DataTensor& t) {
    if (t.PitchesDifferFromLogicalDims() || t.has_dynamic_pad() || t.GetFirstElementOffset() != 0 ||
        t.GetViewOffset() != 0) {
        return false;
    }
    for (const auto& d : t.GetDims()) {
        if (d.pad.before != 0 || d.pad.after != 0 || d.pad.is_dynamic) {
            return false;
        }
    }
    return true;
}

size_t SelectVecSize(const DataTensor& t, int c_idx) {
    const size_t c_val = t.GetDims()[c_idx].v;
    if (c_val >= 128 && (c_val % 8 == 0)) {
        return 8;
    }
    if (c_val % 4 == 0) {
        return 4;
    }
    return 8;
}

bool ValidateTensorForVecAxis(const DataTensor& t, DataLayout expected_layout, size_t expected_ndims, int c_idx) {
    if (t.GetLayout() != expected_layout || t.Dimentions() != expected_ndims) {
        return false;
    }
    const auto& dims = t.GetDims();
    const auto& c_dim = dims[c_idx];
    if (c_dim.is_dynamic || c_dim.v < kMinVecAlign || (c_dim.v % kMinVecAlign) != 0 || c_dim.pitch != 1) {
        return false;
    }
    for (int j = 0; j < c_idx; ++j) {
        if (!IsUnitUnpaddedDim(dims[j])) {
            return false;
        }
    }
    return true;
}

int FindCommonVecAxisIndex(const concatenation_params& params) {
    if (params.inputs.empty() || params.outputs.empty()) {
        return -1;
    }

    const auto& out = params.outputs[0];
    const auto out_layout = out.GetLayout();
    if (out_layout != DataLayout::bfyx && out_layout != DataLayout::bfzyx) {
        return -1;
    }

    const auto& out_dims = out.GetDims();
    if (out_dims.size() < 4 || out_dims.size() > 5) {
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

    if (!ValidateTensorForVecAxis(out, out_layout, out_dims.size(), c_idx)) {
        return -1;
    }

    for (const auto& in : params.inputs) {
        if (!ValidateTensorForVecAxis(in, out_layout, out_dims.size(), c_idx)) {
            return -1;
        }
    }

    for (const auto& in : params.original_input_layouts) {
        if (!ValidateTensorForVecAxis(in, out_layout, out_dims.size(), c_idx)) {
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

ParamsKey ConcatenationKernel_bfyx_opt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::INT64);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::INT64);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableConcatAxis(ConcatAxis::X);
    k.EnableConcatAxis(ConcatAxis::Y);
    k.EnableConcatAxis(ConcatAxis::Z);
    k.EnableConcatAxis(ConcatAxis::FEATURE);
    k.EnableConcatAxis(ConcatAxis::BATCH);
    k.EnableConcatKernelPerInput();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

bool ConcatenationKernel_bfyx_opt::Validate(const Params& p) const {
    if (!ConcatenationKernelBase::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const concatenation_params& params = static_cast<const concatenation_params&>(p);
    if (!params.fused_ops.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (FindCommonVecAxisIndex(params) < 0) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

ConcatenationKernelBase::DispatchData ConcatenationKernel_bfyx_opt::SetDefault(const concatenation_params& params) const {
    DispatchData dispatchData;
    const auto& input = params.inputs[0];
    const int c_idx = FindCommonVecAxisIndex(params);
    if (c_idx < 0) {
        dispatchData.gws = {0, 0, 0};
        dispatchData.lws = {1, 1, 1};
        return dispatchData;
    }

    const size_t vec_size = SelectVecSize(input, c_idx);
    const auto c_channel = GetVecChannelName(input, c_idx);
    if (c_channel == Tensor::DataChannelName::FEATURE) {
        dispatchData.gws = {input.Feature().v / vec_size, 1, input.Batch().v};
    } else {
        dispatchData.gws = {(input.X().v * input.Y().v * input.Z().v) / vec_size, input.Feature().v, input.Batch().v};
    }

    const size_t max_lws = std::min<size_t>(256, params.engineInfo.maxWorkGroupSize);
    if (dispatchData.gws[0] > 0 && dispatchData.gws[1] > 0 && dispatchData.gws[2] > 0 &&
        dispatchData.gws[0] >= 16 && (dispatchData.gws[0] % 16 == 0) && max_lws >= 16) {
        const size_t lws0 = (dispatchData.gws[0] % 32 == 0 && 32 <= max_lws) ? 32 : 16;
        const size_t max_lws1 = max_lws / lws0;
        size_t lws1 = 1;
        for (size_t d = std::min(dispatchData.gws[1], max_lws1); d >= 2; --d) {
            if (dispatchData.gws[1] % d == 0) {
                lws1 = d;
                break;
            }
        }
        dispatchData.lws = {lws0, lws1, 1};
    } else {
        dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
    }
    return dispatchData;
}

JitConstants ConcatenationKernel_bfyx_opt::GetJitConstants(const concatenation_params& params) const {
    auto jit = ConcatenationKernelBase::GetJitConstants(params);
    const int c_idx = FindCommonVecAxisIndex(params);
    OPENVINO_ASSERT(c_idx >= 0, "[GPU] Invalid vector axis for concatenation_gpu_bfyx_opt");

    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    const size_t vec_size = SelectVecSize(in, c_idx);
    const size_t static_c_blocks = in.GetDims()[c_idx].v / vec_size;

    jit.AddConstant(MakeJitConstant("VEC_SIZE", vec_size));
    jit.AddConstant(MakeJitConstant("STATIC_C_BLOCKS", static_c_blocks));
    jit.AddConstant(MakeJitConstant("HAS_LEGACY_ACTIVATION", !params.activations.empty()));

    if (IsContiguousTensor(in)) {
        jit.AddConstant(MakeJitConstant("INPUT0_CONTIGUOUS", 1));
    }
    if (IsContiguousTensor(out)) {
        jit.AddConstant(MakeJitConstant("OUTPUT_CONTIGUOUS", 1));
    }

    const auto c_channel = GetVecChannelName(in, c_idx);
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
        OPENVINO_THROW("[GPU] Unsupported vector channel for concatenation_gpu_bfyx_opt");
    }

    return jit;
}

KernelsData ConcatenationKernel_bfyx_opt::GetKernelsData(const Params& params) const {
    return GetCommonKernelsData(params);
}

KernelsPriority ConcatenationKernel_bfyx_opt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_7;
}

}  // namespace kernel_selector
