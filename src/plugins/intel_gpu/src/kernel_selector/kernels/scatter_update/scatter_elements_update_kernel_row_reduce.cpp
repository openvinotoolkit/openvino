// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scatter_elements_update_kernel_row_reduce.h"

#include <algorithm>
#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {
// The row-reduce kernel reads a 4D bfyx tensor as a [rows, cols] matrix: batch is the scatter axis.
static constexpr size_t RowReduceRank = 4;
static constexpr size_t RowReduceMaxSrcRows = 8192;
static constexpr size_t RowReduceMaxScanToWorkRatio = 2;

bool ScatterElementsUpdateKernelRowReduce::Fits(const scatter_elements_update_params& params) {
    // Only the case with identical indices along every non-scatter dimension is handled here.
    if (!params.indices_uniform_along_non_scatter_axis) {
        return false;
    }
    if (params.mode != ScatterUpdateReduction::SUM && params.mode != ScatterUpdateReduction::MEAN &&
        params.mode != ScatterUpdateReduction::MIN && params.mode != ScatterUpdateReduction::MAX) {
        return false;
    }
    if (!params.fused_ops.empty() || params.is_shape_agnostic) {
        return false;
    }
    if (params.has_dynamic_tensors()) {
        return false;
    }
    if (params.inputs.size() != 3 || params.outputs.size() != 1) {
        return false;
    }

    const auto& data = params.inputs[0];
    const auto& indices = params.inputs[1];
    const auto& updates = params.inputs[2];
    const auto& output = params.outputs[0];

    // Plain, non-blocked 4D layouts only.
    if (data.GetLayout() != DataLayout::bfyx || indices.GetLayout() != DataLayout::bfyx ||
        updates.GetLayout() != DataLayout::bfyx || output.GetLayout() != DataLayout::bfyx) {
        return false;
    }
    if (data.GetDims().size() != RowReduceRank) {
        return false;
    }

    // The scatter axis must be BATCH; the rest of the tensor is the contiguous row that is reduced.
    if (params.axis != ScatterUpdateAxis::BATCH) {
        return false;
    }
    if (output.Y().v != 1 || output.X().v != 1) {
        return false;
    }
    if (indices.Y().v != 1 || indices.X().v != 1) {
        return false;
    }

    const size_t rows = output.Batch().v;
    const size_t cols = output.Feature().v;
    const size_t src_rows = indices.Batch().v;
    if (rows == 0 || cols == 0 || src_rows == 0) {
        return false;
    }
    // Every destination row is written, so the scattered axis of `data` must match the output.
    if (data.Batch().v != rows) {
        return false;
    }
    if (indices.Batch().v != updates.Batch().v) {
        return false;
    }
    if (output.Feature().v != updates.Feature().v || output.Feature().v != data.Feature().v) {
        return false;
    }
    // Every work-group scans the whole source-row list, so the scan cost rows * src_rows has to stay
    // proportional to the element work cols * (rows + src_rows) of the layer.
    if (src_rows > RowReduceMaxSrcRows) {
        return false;
    }
    if (rows * src_rows > RowReduceMaxScanToWorkRatio * cols * (rows + src_rows)) {
        return false;
    }

    // fp16 only: SUM/MEAN reuse the reference kernel's int32 fixed-point accumulation, so they are
    // bit-exact vs the reference. MIN/MAX compare fp16 values exactly, so their result can differ
    // from the reference's fixed-point one for tiny, very large or infinite values.
    if (data.GetDType() != Datatype::F16 || updates.GetDType() != Datatype::F16 || output.GetDType() != Datatype::F16) {
        return false;
    }
    const auto idx_type = indices.GetDType();
    const bool wide_idx = idx_type == Datatype::INT32 || idx_type == Datatype::UINT32;
    const bool narrow_idx = idx_type == Datatype::INT8 || idx_type == Datatype::UINT8;

    return wide_idx || narrow_idx;
}

ParamsKey ScatterElementsUpdateKernelRowReduce::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::UINT32);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::F16);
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

    const scatter_elements_update_params& params = static_cast<const scatter_elements_update_params&>(p);
    if (!Fits(params)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    // The per-work-group list of contributing source rows lives in local memory.
    const size_t rows_local_mem = params.inputs[1].Batch().v * sizeof(int) + sizeof(int);
    if (rows_local_mem > params.engineInfo.maxLocalMemSize) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

CommonDispatchData ScatterElementsUpdateKernelRowReduce::SetDefault(const scatter_elements_update_params& params) const {
    CommonDispatchData dispatchData;
    const auto& output = params.outputs[0];

    // One work-group per destination row walks the contiguous row and shares the source-row list
    // in local memory.
    const size_t rows = output.Batch().v;
    const size_t cols = output.Feature().v;

    size_t lws_x = 256;
    while (lws_x > 8 && lws_x > cols) {
        lws_x /= 2;
    }

    dispatchData.gws = {lws_x, rows, 1};
    dispatchData.lws = {lws_x, 1, 1};
    return dispatchData;
}

JitConstants ScatterElementsUpdateKernelRowReduce::GetJitConstants(const scatter_elements_update_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);

    // Number of source rows (== number of scattered indices).
    jit.AddConstant(MakeJitConstant("ROW_REDUCE_SRC_ROWS", params.inputs[1].Batch().v));
    // Contiguous row length.
    jit.AddConstant(MakeJitConstant("ROW_REDUCE_COLS", params.outputs[0].Feature().v));
    // Size of the scattered axis, used for negative index normalization.
    jit.AddConstant(MakeJitConstant("ROW_REDUCE_AXIS_SIZE", params.inputs[0].Batch().v));
    jit.AddConstant(MakeJitConstant("REDUCE_MODE", static_cast<int>(params.mode)));
    jit.AddConstant(MakeJitConstant("USE_INIT_VAL", params.use_init_val ? 1 : 0));
    return jit;
}

KernelsData ScatterElementsUpdateKernelRowReduce::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<scatter_elements_update_params>(params, 1);
    scatter_elements_update_params& newParams = *static_cast<scatter_elements_update_params*>(kd.params.get());

    auto dispatchData = SetDefault(newParams);
    auto cldnn_jit = GetJitConstants(newParams);
    auto entry_point = GetEntryPoint(kernelName, newParams.layerID, params, 0);
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    clKernelData& kernel = kd.kernels[0];
    // inputs: data, indices, updates; no fused primitives are supported by this kernel.
    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     "",
                     false,
                     false,
                     3,
                     0,
                     1,
                     false);

    return {kd};
}
}  // namespace kernel_selector
