// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "permute_kernel_spatial_rotate.h"

#include <algorithm>
#include <string>
#include <vector>

#include "common_tools.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {
constexpr size_t tile = 32;
constexpr size_t rows_per_item = 4;

// params.order is the inverse of the OV Transpose order: {0,1,4,2,3} is OV [0,1,3,4,2] (z,y,x -> y,x,z)
// and {0,1,3,4,2} is OV [0,1,4,2,3] (z,y,x -> x,z,y).
const std::vector<uint16_t> order_z_last = {0, 1, 4, 2, 3};
const std::vector<uint16_t> order_x_first = {0, 1, 3, 4, 2};

// Input spatial index s = r * C + c maps to output spatial index c * R + r.
std::pair<size_t, size_t> GetMatrixDims(const permute_params& params) {
    const auto& in = params.inputs[0];
    if (params.order == order_z_last) {
        return {in.Z().v, in.Y().v * in.X().v};
    }
    return {in.Z().v * in.Y().v, in.X().v};
}

// Features per work-group: all of them unless spatial tiles x batch cannot occupy every compute unit.
size_t GetFeaturesPerGroup(const permute_params& params) {
    const auto dims = GetMatrixDims(params);
    const size_t features = params.inputs[0].Feature().v;
    const size_t groups = CeilDiv(dims.first, tile) * CeilDiv(dims.second, tile) * params.inputs[0].Batch().v;
    const size_t target = std::max<size_t>(params.engineInfo.computeUnitsCount, 1);
    const size_t splits = std::min(features, CeilDiv(target, groups));
    return CeilDiv(features, splits);
}
}  // namespace

ParamsKey PermuteKernel_spatial_rotate::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableDifferentTypes();
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableInputLayout(DataLayout::bzyxf);
    k.EnableOutputLayout(DataLayout::bzyxf);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    return k;
}

bool PermuteKernel_spatial_rotate::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const auto& params = static_cast<const permute_params&>(p);
    if (params.has_dynamic_tensors()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (params.order != order_z_last && params.order != order_x_first) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (params.inputs[0].GetDims().size() != 5 || params.outputs[0].GetDims().size() != 5) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (params.inputs[0].PitchesDifferFromLogicalDims() || params.outputs[0].PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // Empty tensors would divide by zero in GetFeaturesPerGroup.
    if (params.inputs[0].LogicalSize() == 0 || params.outputs[0].LogicalSize() == 0) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // Broadcast fused-op inputs are left to permute_ref.
    for (const auto& fused_op : params.fused_ops) {
        for (const auto& t : fused_op.tensors) {
            if (t.LogicalSize() != params.outputs[0].LogicalSize()) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
        }
    }
    return true;
}

CommonDispatchData PermuteKernel_spatial_rotate::SetDefault(const permute_params& params) const {
    CommonDispatchData dispatchData;
    const auto dims = GetMatrixDims(params);
    const size_t feature_splits = CeilDiv(params.inputs[0].Feature().v, GetFeaturesPerGroup(params));
    dispatchData.gws = {Align(dims.second, tile), CeilDiv(dims.first, tile) * (tile / rows_per_item),
                        params.inputs[0].Batch().v * feature_splits};
    dispatchData.lws = {tile, tile / rows_per_item, 1};
    return dispatchData;
}

JitConstants PermuteKernel_spatial_rotate::GetJitConstants(const permute_params& params,
                                                           const CommonDispatchData& dispatchData) const {
    auto jit = Parent::GetJitConstants(params, dispatchData);
    const auto dims = GetMatrixDims(params);
    jit.AddConstant(MakeJitConstant("MATRIX_ROWS", dims.first));
    jit.AddConstant(MakeJitConstant("MATRIX_COLS", dims.second));
    jit.AddConstant(MakeJitConstant("TILE", tile));
    jit.AddConstant(MakeJitConstant("ROWS_PER_ITEM", rows_per_item));
    jit.AddConstant(MakeJitConstant("FEATURES_PER_GROUP", GetFeaturesPerGroup(params)));
    if (!params.fused_ops.empty()) {
        FusedOpsConfiguration conf = {"", {"b", "f", "oz", "oy", "ox"}, "input_var", params.inputs[0].GetDType(), 1};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf}));
    }
    return jit;
}

KernelsPriority PermuteKernel_spatial_rotate::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_3;
}

}  // namespace kernel_selector
