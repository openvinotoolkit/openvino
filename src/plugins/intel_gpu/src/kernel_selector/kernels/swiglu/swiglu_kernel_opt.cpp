// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "swiglu_kernel_opt.h"

#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {
ParamsKey SwiGLUKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

KernelsPriority SwiGLUKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}

size_t SwiGLUKernelOpt::GetVecSize(const swiglu_params& params) {
    if (params.glu_stride > 2 && (params.glu_stride % 8) == 0 && params.axis >= 2) {
        return 8;
    }
    return 1;
}

bool SwiGLUKernelOpt::Validate(const Params& params) const {
    if (!SwiGLUKernelBase::Validate(params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& swigluParams = static_cast<const swiglu_params&>(params);
    auto has_padding_or_offset = [](const DataTensor& t) {
        if (t.PitchesDifferFromLogicalDims() || t.GetFirstElementOffset() != 0) {
            return true;
        }
        for (const auto& dim : t.GetDims()) {
            if (dim.pad.is_dynamic || dim.pad.before != 0 || dim.pad.after != 0) {
                return true;
            }
        }
        return false;
    };

    const auto& in = swigluParams.inputs[0];
    const auto& out = swigluParams.outputs[0];
    if (has_padding_or_offset(in) || has_padding_or_offset(out)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // SwiGLUKernelOpt uses flat contiguous indexing along the innermost active dimension.
    const size_t dims_count = out.GetDims().size();
    bool innermost_axis_ok = false;
    if (dims_count == 5) {
        innermost_axis_ok = (swigluParams.axis == 4);
    } else if (dims_count == 4) {
        if (swigluParams.axis == 3) {
            innermost_axis_ok = true;
        } else if (swigluParams.axis == 2) {
            innermost_axis_ok = !in.X().is_dynamic && in.X().v == 1 &&
                                ((!out.X().is_dynamic && out.X().v == 1) ||
                                 (!out.Y().is_dynamic && out.Y().v == 1));
        } else if (swigluParams.axis == 1) {
            innermost_axis_ok = !in.X().is_dynamic && in.X().v == 1 &&
                                !in.Y().is_dynamic && in.Y().v == 1 &&
                                !out.X().is_dynamic && out.X().v == 1 &&
                                !out.Y().is_dynamic && out.Y().v == 1;
        } else if (swigluParams.axis == 0) {
            innermost_axis_ok = !in.X().is_dynamic && in.X().v == 1 &&
                                !in.Y().is_dynamic && in.Y().v == 1 &&
                                !in.Feature().is_dynamic && in.Feature().v == 1 &&
                                !out.X().is_dynamic && out.X().v == 1 &&
                                !out.Y().is_dynamic && out.Y().v == 1 &&
                                !out.Feature().is_dynamic && out.Feature().v == 1;
        }
    }
    if (!innermost_axis_ok) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    return true;
}

CommonDispatchData SwiGLUKernelOpt::SetDefault(const swiglu_params& params) const {
    CommonDispatchData dispatchData;
    dispatchData.gws = GetTensorFriendlyWorkGroups(params.outputs[0]);
    const size_t vec_size = GetVecSize(params);
    if (vec_size > 1) {
        OPENVINO_ASSERT(dispatchData.gws[0] % vec_size == 0,
                        "[GPU] SwiGLUKernelOpt gws[0] (", dispatchData.gws[0], ") must be divisible by vec_size (", vec_size, ")");
        dispatchData.gws[0] /= vec_size;
    }
    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
    return dispatchData;
}

JitConstants SwiGLUKernelOpt::GetJitConstants(const swiglu_params& params,
                                              const CommonDispatchData& dispatchData) const {
    JitConstants jit = SwiGLUKernelBase::GetJitConstants(params, dispatchData);
    jit.AddConstant(MakeJitConstant("VEC_SIZE", GetVecSize(params)));

    if (!params.fused_ops.empty()) {
        std::vector<std::string> idx_order;
        if (params.outputs[0].GetDims().size() == 5) {
            idx_order = {"b", "f", "cur_z", "cur_y", "cur_x"};
        } else {
            idx_order = {"b", "f", "cur_y", "cur_x"};
        }
        FusedOpsConfiguration conf("",
                                   idx_order,
                                   "elem_res",
                                   GetAccumulatorType(params),
                                   1,
                                   LoadType::LT_UNALIGNED,
                                   BoundaryCheck::ENABLED);
        jit.Merge(MakeSwigluFusedOpsJitConstants(params, {conf}));
    }

    return jit;
}
}  // namespace kernel_selector
