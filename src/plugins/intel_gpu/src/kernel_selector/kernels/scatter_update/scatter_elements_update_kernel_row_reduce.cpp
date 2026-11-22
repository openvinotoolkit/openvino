// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scatter_elements_update_kernel_row_reduce.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {
namespace {
// The row-reduce kernel reads a 4D bfyx tensor as a [rows, cols] matrix with batch as the scatter axis.
constexpr size_t RowReduceRank = 4;
constexpr size_t RowReduceMaxSrcRows = 8192;
constexpr size_t RowReduceMaxScanToWorkRatio = 2;
constexpr size_t RowReduceMaxLws = 256;
constexpr size_t RowReduceMinLws = 8;
}  // namespace

bool ScatterElementsUpdateKernelRowReduce::Fits(const scatter_elements_update_params& params) {
    if (!params.indices_uniform_along_non_scatter_axis) {
        return false;
    }
    if (params.mode != ScatterUpdateReduction::SUM && params.mode != ScatterUpdateReduction::MEAN && params.mode != ScatterUpdateReduction::MIN &&
        params.mode != ScatterUpdateReduction::MAX) {
        return false;
    }
    if (params.is_shape_agnostic || params.has_dynamic_tensors()) {
        return false;
    }
    if (std::any_of(params.fused_ops.begin(), params.fused_ops.end(), [](const auto& fused_op) {
            return std::any_of(fused_op.tensors.begin(), fused_op.tensors.end(), [](const auto& tensor) {
                return tensor.is_dynamic();
            });
        })) {
        return false;
    }
    if (params.inputs.size() != 3 || params.outputs.size() != 1) {
        return false;
    }

    const auto& data = params.inputs[0];
    const auto& indices = params.inputs[1];
    const auto& updates = params.inputs[2];
    const auto& output = params.outputs[0];

    if (data.GetLayout() != DataLayout::bfyx || indices.GetLayout() != DataLayout::bfyx || updates.GetLayout() != DataLayout::bfyx ||
        output.GetLayout() != DataLayout::bfyx) {
        return false;
    }
    if (data.GetDims().size() != RowReduceRank) {
        return false;
    }

    // The scatter axis must be BATCH; the rest of the tensor is the contiguous row that is reduced.
    if (params.axis != ScatterUpdateAxis::BATCH) {
        return false;
    }
    if (output.Y().v != 1 || output.X().v != 1 || indices.Y().v != 1 || indices.X().v != 1) {
        return false;
    }

    const size_t rows = output.Batch().v;
    const size_t cols = output.Feature().v;
    const size_t src_rows = indices.Batch().v;
    if (rows == 0 || cols == 0 || src_rows == 0) {
        return false;
    }
    if (data.Batch().v != rows || indices.Batch().v != updates.Batch().v) {
        return false;
    }
    if (output.Feature().v != updates.Feature().v || output.Feature().v != data.Feature().v) {
        return false;
    }
    // Every work-group scans the whole source-row list, so the scan cost rows * src_rows has to stay
    // proportional to the element work cols * (rows + src_rows) of the layer.
    if (src_rows > RowReduceMaxSrcRows || rows > std::numeric_limits<size_t>::max() / RowReduceMaxSrcRows) {
        return false;
    }
    const size_t scan_cost = rows * src_rows;
    const size_t work_per_col = RowReduceMaxScanToWorkRatio * (rows + src_rows);
    if (cols <= std::numeric_limits<size_t>::max() / work_per_col && scan_cost > cols * work_per_col) {
        return false;
    }

    if (data.GetDType() != Datatype::F16 || updates.GetDType() != Datatype::F16) {
        return false;
    }
    if (params.fused_ops.empty() && output.GetDType() != Datatype::F16) {
        return false;
    }

    return indices.GetDType() == Datatype::INT32;
}

ParamsKey ScatterElementsUpdateKernelRowReduce::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::INT32);

    constexpr std::array<Datatype, 5> supported_output_types{Datatype::F16, Datatype::F32, Datatype::INT32, Datatype::INT8, Datatype::UINT8};
    for (const auto dtype : supported_output_types) {
        k.EnableOutputDataType(dtype);
    }

    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    return k;
}

KernelsPriority ScatterElementsUpdateKernelRowReduce::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}

bool ScatterElementsUpdateKernelRowReduce::Validate(const Params& p) const {
    if (p.GetType() != KernelType::SCATTER_ELEMENTS_UPDATE) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& params = static_cast<const scatter_elements_update_params&>(p);
    if (!Fits(params)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (std::any_of(params.fused_ops.begin(), params.fused_ops.end(), [this](const auto& fused_op) {
            return !IsFusedPrimitiveSupported(fused_op);
        })) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    // The per-work-group list of contributing source rows lives in local memory.
    const size_t rows_local_mem = params.inputs[1].Batch().v * sizeof(int) + sizeof(int);
    if (rows_local_mem > params.engineInfo.maxLocalMemSize) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

CommonDispatchData ScatterElementsUpdateKernelRowReduce::SetDefault(const scatter_elements_update_params& params) {
    CommonDispatchData dispatch_data;
    const auto& output = params.outputs[0];

    const size_t rows = output.Batch().v;
    const size_t cols = output.Feature().v;

    size_t lws_x = RowReduceMaxLws;
    while (lws_x > RowReduceMinLws && (lws_x > cols || (params.engineInfo.maxWorkGroupSize > 0 && lws_x > params.engineInfo.maxWorkGroupSize))) {
        lws_x /= 2;
    }

    dispatch_data.gws = {lws_x, rows, 1};
    dispatch_data.lws = {lws_x, 1, 1};
    return dispatch_data;
}

JitConstants ScatterElementsUpdateKernelRowReduce::GetJitConstants(const scatter_elements_update_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);

    jit.AddConstant(MakeJitConstant("ROW_REDUCE_SRC_ROWS", params.inputs[1].Batch().v));
    jit.AddConstant(MakeJitConstant("ROW_REDUCE_COLS", params.outputs[0].Feature().v));
    jit.AddConstant(MakeJitConstant("ROW_REDUCE_AXIS_SIZE", params.inputs[0].Batch().v));
    jit.AddConstant(MakeJitConstant("REDUCE_MODE", static_cast<int>(params.mode)));
    jit.AddConstant(MakeJitConstant("USE_INIT_VAL", params.use_init_val ? 1 : 0));

    if (!params.fused_ops.empty()) {
        FusedOpsConfiguration conf = {"", {"dest", "c", "0", "0"}, "val", params.inputs[0].GetDType()};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf}));
    }

    return jit;
}

KernelsData ScatterElementsUpdateKernelRowReduce::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<scatter_elements_update_params>(params, 1);
    const auto& new_params = *static_cast<const scatter_elements_update_params*>(kd.params.get());

    const auto dispatch_data = SetDefault(new_params);
    const auto cldnn_jit = GetJitConstants(new_params);
    const auto entry_point = GetEntryPoint(kernelName, new_params.layerID, params, 0);
    const auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    clKernelData& kernel = kd.kernels[0];
    FillCLKernelData(kernel,
                     dispatch_data,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     "",
                     false,
                     false,
                     3,
                     GetFusedPrimitiveInputsCount(params),
                     1,
                     false);

    KernelsData kernels_data;
    kernels_data.push_back(std::move(kd));
    return kernels_data;
}
}  // namespace kernel_selector
