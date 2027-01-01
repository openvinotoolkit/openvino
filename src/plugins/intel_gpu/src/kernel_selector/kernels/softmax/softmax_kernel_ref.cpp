// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "softmax_kernel_ref.h"
#include "kernel_selector_utils.h"
#include "common_tools.h"

namespace kernel_selector {
ParamsKey SoftmaxKernelRef::GetSupportedKey() const {
    auto k = GetDefaultSupportedKey();

    k.EnableInputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableInputLayout(DataLayout::byxf);
    k.EnableOutputLayout(DataLayout::byxf);
    k.EnableInputLayout(DataLayout::b_fs_yx_fsv16);
    k.EnableOutputLayout(DataLayout::b_fs_yx_fsv16);
    k.EnableInputLayout(DataLayout::b_fs_yx_fsv32);
    k.EnableOutputLayout(DataLayout::b_fs_yx_fsv32);
    k.EnableInputLayout(DataLayout::bs_fs_yx_bsv16_fsv16);
    k.EnableOutputLayout(DataLayout::bs_fs_yx_bsv16_fsv16);
    k.EnableInputLayout(DataLayout::bs_fs_yx_bsv32_fsv16);
    k.EnableOutputLayout(DataLayout::bs_fs_yx_bsv32_fsv16);
    k.EnableInputLayout(DataLayout::bs_fs_yx_bsv32_fsv32);
    k.EnableOutputLayout(DataLayout::bs_fs_yx_bsv32_fsv32);
    k.EnableInputLayout(DataLayout::b_fs_zyx_fsv16);
    k.EnableInputLayout(DataLayout::bs_fs_zyx_bsv16_fsv16);
    k.EnableOutputLayout(DataLayout::b_fs_zyx_fsv16);
    k.EnableOutputLayout(DataLayout::bs_fs_zyx_bsv16_fsv16);
    k.EnableDynamicShapesSupport();

    return k;
}

static bool is_long_contiguous_fp32_row(const DataTensor& tensor, SoftmaxDim dim) {
    if (tensor.GetDType() != Datatype::F32 || !SimpleLayout(tensor.GetLayout())) {
        return false;
    }

    const auto is_long_contiguous = [](const Tensor::Dim& axis) {
        return axis.pitch == 1 && axis.v >= 1024;
    };
    switch (dim) {
    case SoftmaxDim::X:
        return is_long_contiguous(tensor.X());
    case SoftmaxDim::Y:
        return is_long_contiguous(tensor.Y());
    case SoftmaxDim::Z:
        return is_long_contiguous(tensor.Z());
    case SoftmaxDim::FEATURE:
        return is_long_contiguous(tensor.Feature());
    default:
        return false;
    }
}

static bool can_parallelize_rows(const softmax_params& params, size_t workers) {
    return !params.is_shape_agnostic && !params.has_dynamic_tensors() && !params.log_softmax && params.fused_ops.empty() &&
           params.engineInfo.GetMaxWorkItemSize(0) >= workers && params.engineInfo.maxLocalMemSize >= 2 * workers * sizeof(float) &&
           is_long_contiguous_fp32_row(params.inputs[0], params.dim) && is_long_contiguous_fp32_row(params.outputs[0], params.dim);
}

SoftmaxKernelRef::Parent::DispatchData SoftmaxKernelRef::SetDefault(const softmax_params& params) const {
    auto dispatchData = Parent::SetDefault(params);

    dispatchData.gws = GetSoftmaxDimGlobalSizes(params.dim, params.outputs[0]);

    assert(dispatchData.gws.size() == 3);

    // The local max and sum reductions halve the number of workers at each step.
    constexpr size_t workers = 128;
    if (can_parallelize_rows(params, workers)) {
        dispatchData.rowWorkers = workers;
        dispatchData.gws[0] *= workers;
        dispatchData.lws = {workers, 1, 1};
    } else {
        dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
    }

    return dispatchData;
}

KernelsPriority SoftmaxKernelRef::GetKernelsPriority(const Params& /*params*/) const {
    return DONT_USE_IF_HAVE_SOMETHING_ELSE;
}

void SoftmaxKernelRef::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const softmax_params&>(params);
        auto dispatchData = SetDefault(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
        auto acc_dt = GetAccumulatorType(prim_params);
        kd.internalBuffers.clear();
        kd.internalBuffers.push_back(prim_params.inputs[0].PhysicalSize() * BytesPerElement(acc_dt));
        kd.internalBufferDataType = acc_dt;
    };
}

KernelsData SoftmaxKernelRef::GetKernelsData(const Params& params) const {
    KernelsData kds = GetCommonKernelsData(params);
    if (!kds.empty()) {
        const softmax_params& orgParams = static_cast<const softmax_params&>(params);
        bool is_dynamic = orgParams.outputs[0].is_dynamic();

        GetUpdateDispatchDataFunc(kds[0]);

        if (is_dynamic) {
            auto& args = kds[0].kernels[0].params.arguments;
            args.clear();
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
            args.push_back({ArgumentDescriptor::Types::INPUT, 0});
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
            args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

            auto acc_dt = GetAccumulatorType(orgParams);
            kds[0].internalBuffers.clear();
            kds[0].internalBuffers.push_back(orgParams.inputs[0].PhysicalSize() * BytesPerElement(acc_dt));
            kds[0].internalBufferDataType = acc_dt;
        }
    }
    return kds;
}

JitConstants SoftmaxKernelRef::GetJitConstants(const softmax_params& params, DispatchData dispatchData) const {
    auto jit = Parent::GetJitConstants(params, dispatchData);
    jit.AddConstant(MakeJitConstant("ROW_WORKERS", dispatchData.rowWorkers));
    if (!SimpleLayout(params.inputs[0].GetLayout())) {
        jit.AddConstant(MakeJitConstant("SOFTMAX_DIM_" + toString(params.dim), "1"));
    }
    return jit;
}
}  // namespace kernel_selector
