// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scatter_elements_update_kernel_row_reduce.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "kernel_selector_utils.h"
#include "openvino/core/except.hpp"

namespace kernel_selector {
namespace {
constexpr size_t RowReduceMaxSrcRows = 8192;
// Reserve 4 KiB SLM for work_group_scan_exclusive_add internal storage.
constexpr size_t RowReduceReservedLocalMemBytes = 4096;
constexpr size_t RowReduceMaxScanToWorkRatio = 1;
constexpr size_t RowReduceMaxLws = 256;
constexpr size_t RowReduceMinLws = 8;

size_t get_max_local_src_rows(const scatter_elements_update_params& params) {
    if (params.engineInfo.maxLocalMemSize <= RowReduceReservedLocalMemBytes) {
        return 0;
    }
    const size_t device_cap = (params.engineInfo.maxLocalMemSize - RowReduceReservedLocalMemBytes) / sizeof(int);
    return std::min(RowReduceMaxSrcRows, device_cap);
}

size_t compute_lws_x(size_t cols, size_t max_work_group_size) {
    size_t lws_x = RowReduceMaxLws;
    while (lws_x > RowReduceMinLws && (lws_x > cols || (max_work_group_size > 0 && lws_x > max_work_group_size))) {
        lws_x /= 2;
    }
    return lws_x;
}

Tensor::Dim get_axis_dim(const DataTensor& tensor, ScatterUpdateAxis axis) {
    switch (axis) {
    case ScatterUpdateAxis::BATCH:
        return tensor.Batch();
    case ScatterUpdateAxis::FEATURE:
        return tensor.Feature();
    case ScatterUpdateAxis::W:
        return tensor.W();
    case ScatterUpdateAxis::Z:
        return tensor.Z();
    case ScatterUpdateAxis::Y:
        return tensor.Y();
    case ScatterUpdateAxis::X:
        return tensor.X();
    default:
        OPENVINO_THROW("[GPU] Unsupported scatter update axis");
    }
}

size_t get_axis_size(const DataTensor& tensor, ScatterUpdateAxis axis) {
    return get_axis_dim(tensor, axis).v;
}

std::optional<size_t> get_static_non_scatter_cols(const DataTensor& output, ScatterUpdateAxis axis) {
    const std::array<std::pair<ScatterUpdateAxis, Tensor::Dim>, 6> dims{{
        {ScatterUpdateAxis::BATCH, output.Batch()},
        {ScatterUpdateAxis::FEATURE, output.Feature()},
        {ScatterUpdateAxis::W, output.W()},
        {ScatterUpdateAxis::Z, output.Z()},
        {ScatterUpdateAxis::Y, output.Y()},
        {ScatterUpdateAxis::X, output.X()},
    }};

    size_t cols = 1;
    for (const auto& [dim_axis, dim] : dims) {
        if (dim_axis == axis) {
            continue;
        }
        if (dim.is_dynamic) {
            return std::nullopt;
        }
        cols *= dim.v;
    }
    return cols;
}

}  // namespace

bool ScatterElementsUpdateKernelRowReduce::Fits(const scatter_elements_update_params& params) {
    if (!params.indices_uniform_along_non_scatter_axis || params.mode == ScatterUpdateReduction::NONE) {
        return false;
    }

    const auto& data = params.inputs[0];
    const auto& indices = params.inputs[1];
    const auto& updates = params.inputs[2];
    const auto& output = params.outputs[0];

    const auto out_layout = output.GetLayout();
    if (data.GetLayout() != out_layout || indices.GetLayout() != out_layout || updates.GetLayout() != out_layout) {
        return false;
    }

    if (indices.GetDType() != Datatype::INT32) {
        return false;
    }

    const size_t local_cap = get_max_local_src_rows(params);
    if (local_cap == 0) {
        return false;
    }

    const auto rows_dim = get_axis_dim(output, params.axis);
    const auto src_rows_dim = get_axis_dim(indices, params.axis);
    const auto static_cols = get_static_non_scatter_cols(output, params.axis);

    if ((!rows_dim.is_dynamic && rows_dim.v == 0) || (!src_rows_dim.is_dynamic && src_rows_dim.v == 0) || (static_cols.has_value() && *static_cols == 0)) {
        return false;
    }

    if (!rows_dim.is_dynamic && !src_rows_dim.is_dynamic && static_cols.has_value()) {
        const size_t rows = rows_dim.v;
        const size_t src_rows = src_rows_dim.v;
        const size_t cols = *static_cols;
        const size_t lws_x = compute_lws_x(cols, params.engineInfo.maxWorkGroupSize);
        const size_t scan_passes = (src_rows <= local_cap) ? 1 : CeilDiv(cols, lws_x);
        // Every work-group scans the source-row list once (or once per column tile when chunking exceeds local_cap),
        // so total scan work has to stay proportional to the element work cols * (rows + src_rows) of the layer.
        return scan_passes * rows * src_rows <= RowReduceMaxScanToWorkRatio * cols * (rows + src_rows);
    }

    // For partially dynamic shapes with statically known non-scatter slice width, reject narrow slices and
    // asymptotic scan-cost violations. Fully dynamic shapes (unknown cols, or both axes dynamic) cannot be
    // bounded statically and rely on the uniform-broadcast precondition plus chunked SLM for safety.
    if (static_cols.has_value()) {
        const size_t cols = *static_cols;
        if (cols < RowReduceMinLws) {
            return false;
        }
        if (!rows_dim.is_dynamic && rows_dim.v > RowReduceMaxScanToWorkRatio * cols) {
            return false;
        }
        if (!src_rows_dim.is_dynamic) {
            const size_t lws_x = compute_lws_x(cols, params.engineInfo.maxWorkGroupSize);
            const size_t scan_passes = (src_rows_dim.v <= local_cap) ? 1 : CeilDiv(cols, lws_x);
            if (scan_passes * src_rows_dim.v > RowReduceMaxScanToWorkRatio * cols) {
                return false;
            }
        }
    }

    return true;
}

ParamsKey ScatterElementsUpdateKernelRowReduce::GetSupportedKey() const {
    ParamsKey k;
    constexpr std::array<Datatype, 3> supported_input_types{Datatype::F16, Datatype::F32, Datatype::INT32};
    for (const auto dtype : supported_input_types) {
        k.EnableInputDataType(dtype);
    }

    constexpr std::array<Datatype, 5> supported_output_types{Datatype::F16, Datatype::F32, Datatype::INT32, Datatype::INT8, Datatype::UINT8};
    for (const auto dtype : supported_output_types) {
        k.EnableOutputDataType(dtype);
    }

    constexpr std::array<DataLayout, 3> supported_layouts{DataLayout::bfyx, DataLayout::bfzyx, DataLayout::bfwzyx};
    for (const auto layout : supported_layouts) {
        k.EnableInputLayout(layout);
        k.EnableOutputLayout(layout);
    }

    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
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

    return true;
}

CommonDispatchData ScatterElementsUpdateKernelRowReduce::SetDefault(const scatter_elements_update_params& params) {
    CommonDispatchData dispatch_data;
    const auto& output = params.outputs[0];
    if (output.is_dynamic() || output.LogicalSize() == 0) {
        return dispatch_data;
    }

    const size_t rows = get_axis_size(output, params.axis);
    const size_t cols = output.LogicalSize() / rows;
    const size_t lws_x = compute_lws_x(cols, params.engineInfo.maxWorkGroupSize);

    dispatch_data.gws = {lws_x, rows, 1};
    dispatch_data.lws = {lws_x, 1, 1};
    return dispatch_data;
}

JitConstants ScatterElementsUpdateKernelRowReduce::GetJitConstants(const scatter_elements_update_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);
    const auto& output = params.outputs[0];

    jit.AddConstant(MakeJitConstant("AXIS_VALUE", GetScatterElementsUpdateChannelIndex(params)));
    jit.AddConstant(MakeJitConstant("ROW_REDUCE_LOCAL_CAP", get_max_local_src_rows(params)));
    jit.AddConstant(MakeJitConstant("REDUCE_MODE", static_cast<int>(params.mode)));
    jit.AddConstant(MakeJitConstant("USE_INIT_VAL", params.use_init_val ? 1 : 0));

    if (!params.fused_ops.empty()) {
        FusedOpsConfiguration conf = {"", GetScatterElementsUpdateDefaultOrder(output.GetDims().size()), "val", params.inputs[0].GetDType()};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf}));
    }

    return jit;
}

void ScatterElementsUpdateKernelRowReduce::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const scatter_elements_update_params&>(params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for scatter_elements_update_row_reduce update dispatch data func");

        const auto& output = prim_params.outputs[0];
        auto& kernel = kd.kernels[0];
        if (output.LogicalSize() == 0) {
            kernel.skip_execution = true;
            return;
        }

        const auto dispatch_data = SetDefault(prim_params);
        kernel.params.workGroups.global = dispatch_data.gws;
        kernel.params.workGroups.local = dispatch_data.lws;
        kernel.skip_execution = false;

        const size_t local_cap = get_max_local_src_rows(prim_params);
        const size_t src_rows = get_axis_size(prim_params.inputs[1], prim_params.axis);
        const size_t local_elems = std::max<size_t>(1, std::min(src_rows, local_cap));
        kernel.params.local_memory_args = {local_elems * sizeof(int)};
    };
}

KernelsData ScatterElementsUpdateKernelRowReduce::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<scatter_elements_update_params>(params, 1);
    const auto& new_params = *static_cast<const scatter_elements_update_params*>(kd.params.get());

    GetUpdateDispatchDataFunc(kd);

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
                     params.is_shape_agnostic);

    kernel.params.arguments.push_back({ArgumentDescriptor::Types::LOCAL_MEMORY_SIZE, 0});
    if (!params.is_shape_agnostic) {
        const size_t local_cap = get_max_local_src_rows(new_params);
        const size_t src_rows = get_axis_size(new_params.inputs[1], new_params.axis);
        const size_t local_elems = std::max<size_t>(1, std::min(src_rows, local_cap));
        kernel.params.local_memory_args = {local_elems * sizeof(int)};
    }

    KernelsData kernels_data;
    kernels_data.push_back(std::move(kd));
    return kernels_data;
}
}  // namespace kernel_selector
