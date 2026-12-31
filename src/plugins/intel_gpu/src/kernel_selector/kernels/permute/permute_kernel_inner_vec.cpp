// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "permute_kernel_inner_vec.h"

#include <limits>
#include <map>
#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {

// Wider per-work-item vectors make neighbouring lanes stride apart and lose coalescing;
// 8 bytes measured best for window-partition permutes on Xe2.
constexpr size_t kMaxBytesPerWorkItem = 8;

// Largest vector width dividing X that keeps a work item within kMaxBytesPerWorkItem; 0 if none >= 2.
// With the 8-byte cap and elements of at least 1 byte, 8 is the widest possible vector.
size_t GetVecSize(const permute_params& params) {
    const size_t x = params.inputs[0].X().v;
    const size_t elem_bytes = BytesPerElement(params.inputs[0].GetDType());
    for (const size_t vec : {8, 4, 2}) {
        if (vec * elem_bytes <= kMaxBytesPerWorkItem && x % vec == 0) {
            return vec;
        }
    }
    return 0;
}

// cldnn index names in params.order numbering (spatials mirrored: b, f, x, y, z, w).
std::vector<std::string> GetIndexNames(size_t rank) {
    std::vector<std::string> names = {"b", "f", "x", "y", "z", "w"};
    names.resize(rank);
    return names;
}

// Arguments of INPUT0_GET_INDEX: b, f, then spatials from outermost to x.
std::string GetIndexArgs(const std::vector<std::string>& idx) {
    std::string args = idx[0] + "," + idx[1];
    for (size_t i = idx.size() - 1; i > 1; --i) {
        args += "," + idx[i];
    }
    return args;
}

// Linear offset of the permuted coordinates in the (unpadded, planar) permuted shape.
// out_idx[i] names the input coordinate placed at cldnn position i of the output.
std::string GetLinearOutputIndex(const std::vector<std::string>& out_idx) {
    static const std::map<std::string, std::string> sizes = {{"b", "INPUT0_BATCH_NUM"},
                                                             {"f", "INPUT0_FEATURE_NUM"},
                                                             {"x", "INPUT0_SIZE_X"},
                                                             {"y", "INPUT0_SIZE_Y"},
                                                             {"z", "INPUT0_SIZE_Z"},
                                                             {"w", "INPUT0_SIZE_W"}};
    // Outermost to innermost: b, f, then spatials from outermost (last cldnn position) to x.
    std::vector<std::string> outer_to_inner = {out_idx[0], out_idx[1]};
    for (size_t i = out_idx.size() - 1; i > 1; --i) {
        outer_to_inner.push_back(out_idx[i]);
    }
    std::string expr = outer_to_inner[0];
    for (size_t i = 1; i < outer_to_inner.size(); ++i) {
        expr = "(" + expr + ")*" + sizes.at(outer_to_inner[i]) + "+" + outer_to_inner[i];
    }
    return "OUTPUT_OFFSET+" + expr;
}

}  // namespace

ParamsKey PermuteKernel_inner_vec::GetSupportedKey() const {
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
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableInputLayout(DataLayout::bfwzyx);
    k.EnableOutputLayout(DataLayout::bfwzyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    return k;
}

bool PermuteKernel_inner_vec::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const auto& params = static_cast<const permute_params&>(p);
    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];

    if (params.has_dynamic_tensors() || params.is_shape_agnostic || !params.fused_ops.empty() || !params.activations.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // The output may have a different (planar) rank when a following reshape is fused: it is
    // addressed by the linear offset of the permuted shape.
    if (in.GetDType() != out.GetDType() || in.LogicalSize() != out.LogicalSize()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (in.PitchesDifferFromLogicalDims() || out.PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // OUTPUT_OFFSET + linear index is computed in 32-bit uint arithmetic (size_t measured ~4% slower
    // on Xe2), so outputs reaching beyond 2^32 elements, including views with a nonzero offset,
    // are left to other kernels.
    if (out.GetFirstElementOffset() + out.LogicalSize() > std::numeric_limits<uint32_t>::max()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& order = params.order;
    if (order.size() != in.GetDims().size() || order.size() < 4 || order.size() > 6 || order[2] != 2) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    bool is_identity = true;
    for (size_t i = 0; i < order.size(); ++i) {
        is_identity &= order[i] == i;
    }
    if (is_identity || GetVecSize(params) == 0) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    return true;
}

CommonDispatchData PermuteKernel_inner_vec::SetDefault(const permute_params& params) const {
    CommonDispatchData dispatchData;
    const auto& in = params.inputs[0];
    const auto in_layout = in.GetLayout();
    const auto out_layout = params.outputs[0].GetLayout();
    std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {
        {Tensor::DataChannelName::X},
        {Tensor::DataChannelName::Y, Tensor::DataChannelName::Z, Tensor::DataChannelName::W},
        {Tensor::DataChannelName::FEATURE, Tensor::DataChannelName::BATCH}};
    dispatchData.gws = {in.X().v / GetVecSize(params), in.Y().v * in.Z().v * in.W().v, in.Feature().v * in.Batch().v};
    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo, in_layout, out_layout, dims_by_gws);
    return dispatchData;
}

JitConstants PermuteKernel_inner_vec::GetJitConstants(const permute_params& params, const CommonDispatchData& dispatchData) const {
    auto jit = Parent::GetJitConstants(params, dispatchData);
    const auto in_idx = GetIndexNames(params.order.size());
    std::vector<std::string> out_idx;
    for (const auto o : params.order) {
        out_idx.push_back(in_idx[o]);
    }
    jit.AddConstant(MakeJitConstant("VEC_SIZE", GetVecSize(params)));
    jit.AddConstant(MakeJitConstant("IN_IDX", "INPUT0_GET_INDEX(" + GetIndexArgs(in_idx) + ")"));
    jit.AddConstant(MakeJitConstant("OUT_IDX", GetLinearOutputIndex(out_idx)));
    return jit;
}

KernelsPriority PermuteKernel_inner_vec::GetKernelsPriority(const Params& /*params*/) const {
    // Above permute_ref only: specialized permute kernels keep precedence where they apply.
    return FORCE_PRIORITY_8;
}

}  // namespace kernel_selector
