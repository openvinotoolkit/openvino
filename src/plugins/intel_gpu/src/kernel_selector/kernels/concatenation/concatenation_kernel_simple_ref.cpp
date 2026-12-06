// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "concatenation_kernel_simple_ref.h"

#include <algorithm>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

ParamsKey ConcatenationKernel_simple_Ref::GetSupportedKey() const {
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
    k.EnableInputLayout(DataLayout::yxfb);
    k.EnableOutputLayout(DataLayout::yxfb);
    k.EnableInputLayout(DataLayout::fyxb);
    k.EnableOutputLayout(DataLayout::fyxb);
    k.EnableInputLayout(DataLayout::byxf);
    k.EnableOutputLayout(DataLayout::byxf);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableInputLayout(DataLayout::bfwzyx);
    k.EnableOutputLayout(DataLayout::bfwzyx);
    k.EnableInputLayout(DataLayout::bfuwzyx);
    k.EnableOutputLayout(DataLayout::bfuwzyx);
    k.EnableInputLayout(DataLayout::bfvuwzyx);
    k.EnableOutputLayout(DataLayout::bfvuwzyx);
    k.EnableInputLayout(DataLayout::b_fs_zyx_fsv16);
    k.EnableOutputLayout(DataLayout::b_fs_zyx_fsv16);
    k.EnableInputLayout(DataLayout::b_fs_zyx_fsv32);
    k.EnableOutputLayout(DataLayout::b_fs_zyx_fsv32);
    k.EnableInputLayout(DataLayout::bs_fs_zyx_bsv16_fsv16);
    k.EnableOutputLayout(DataLayout::bs_fs_zyx_bsv16_fsv16);
    k.EnableInputLayout(DataLayout::bs_fs_yx_bsv16_fsv16);
    k.EnableOutputLayout(DataLayout::bs_fs_yx_bsv16_fsv16);
    k.EnableInputLayout(DataLayout::bs_fs_yx_bsv32_fsv32);
    k.EnableOutputLayout(DataLayout::bs_fs_yx_bsv32_fsv32);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableConcatAxis(ConcatAxis::X);
    k.EnableConcatAxis(ConcatAxis::Y);
    k.EnableConcatAxis(ConcatAxis::Z);
    k.EnableConcatAxis(ConcatAxis::W);
    k.EnableConcatAxis(ConcatAxis::U);
    k.EnableConcatAxis(ConcatAxis::V);
    k.EnableConcatAxis(ConcatAxis::FEATURE);
    k.EnableConcatAxis(ConcatAxis::BATCH);
    k.EnableConcatKernelPerInput();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

bool ConcatenationKernel_simple_Ref::Validate(const Params& p) const {
    if (!ConcatenationKernelBase::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const concatenation_params& params = static_cast<const concatenation_params&>(p);

    // all inputs have to have same layout (exept 3D: bfzyx, b_fs_zyx_fsv16, and bs_fs_zyx_bsv16_fsv16)
    auto same_layout = params.inputs[0].GetLayout();
    if (!std::all_of(params.inputs.begin(), params.inputs.end(), [same_layout](const auto& lt) {
            auto cur_layout = lt.GetLayout();
            if ((cur_layout == DataLayout::bfzyx || cur_layout == DataLayout::b_fs_zyx_fsv16 || cur_layout == DataLayout::b_fs_zyx_fsv32 ||
                 cur_layout == DataLayout::bs_fs_zyx_bsv16_fsv16) &&
                (same_layout == DataLayout::bfzyx || same_layout == DataLayout::b_fs_zyx_fsv16 || same_layout == DataLayout::b_fs_zyx_fsv32 ||
                 same_layout == DataLayout::bs_fs_zyx_bsv16_fsv16 || same_layout == DataLayout::bs_fs_yx_bsv32_fsv32)) {
                return true;
            }
            return cur_layout == same_layout;
        })) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

ConcatenationKernelBase::DispatchData ConcatenationKernel_simple_Ref::SetDefault(const concatenation_params& params) const {
    DispatchData dispatchData;
    const auto& input = params.inputs[0];

    dispatchData.gws = { input.X().v * input.Y().v,
                         input.Z().v * input.W().v * input.U().v * input.V().v,
                         input.Feature().v * input.Batch().v };

    auto in_layout = params.inputs[0].GetLayout();
    auto out_layout = params.outputs[0].GetLayout();
    std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {{ Tensor::DataChannelName::X, Tensor::DataChannelName::Y },
                                                                     { Tensor::DataChannelName::Z, Tensor::DataChannelName::W,
                                                                       Tensor::DataChannelName::U, Tensor::DataChannelName::V },
                                                                     { Tensor::DataChannelName::FEATURE, Tensor::DataChannelName::BATCH }};

    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo, in_layout, out_layout, dims_by_gws);

    return dispatchData;
}

JitConstants ConcatenationKernel_simple_Ref::GetJitConstants(const concatenation_params& params) const {
    auto jit = ConcatenationKernelBase::GetJitConstants(params);

    if (!params.fused_ops.empty()) {
        const auto& output = params.outputs[0];
        std::vector<std::string> idx_order;

        if (output.Dimentions() == 8) {
            idx_order = { "out_b", "out_f", "out_v", "out_u", "out_w", "out_z", "out_y", "out_x" };
        } else if (output.Dimentions() == 7) {
            idx_order = { "out_b", "out_f", "out_u", "out_w", "out_z", "out_y", "out_x" };
        } else if (output.Dimentions() == 6) {
            idx_order = { "out_b", "out_f", "out_w", "out_z", "out_y", "out_x" };
        } else if (output.Dimentions() == 5) {
            idx_order = { "out_b", "out_f", "out_z", "out_y", "out_x" };
        } else {
            idx_order = { "out_b", "out_f", "out_y", "out_x" };
        }
        auto conf = FusedOpsConfiguration("", idx_order, "result", params.inputs[0].GetDType());
        jit.Merge(MakeFusedOpsJitConstants(params, { conf }));
    }
    return jit;
}

KernelsData ConcatenationKernel_simple_Ref::GetKernelsData(const Params& params) const {
    KernelsData kd = GetCommonKernelsData(params);
    return kd;
}

KernelsPriority ConcatenationKernel_simple_Ref::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_9;
}

namespace {
struct ConcatVecConfig {
    size_t vec_size = 1;
    bool vec_axis_x = true;
};

size_t PickConcatVecSize(size_t dim, size_t max_elem_bytes) {
    const size_t max_vec = (max_elem_bytes <= 2) ? 8 : ((max_elem_bytes <= 4) ? 4 : 2);
    const size_t min_vec = (max_elem_bytes >= 8) ? 2 : 4;
    for (size_t v = max_vec; v >= min_vec; v /= 2) {
        if (dim >= v && (dim % v == 0)) {
            return v;
        }
    }
    return 1;
}

ConcatVecConfig GetConcatVecConfig(const concatenation_params& params, bool multi_input_mode) {
    if (!multi_input_mode) {
        const auto& in = params.inputs[0];
        const auto& out = params.outputs[0];
        const size_t max_elem_bytes = std::max<size_t>(in.ElementSize(), out.ElementSize());

        if (!in.X().is_dynamic && in.X().v >= 2) {
            const size_t v = PickConcatVecSize(in.X().v, max_elem_bytes);
            if (v >= 2) {
                return {v, true};
            }
        }
        if (!in.X().is_dynamic && in.X().v == 1 && !in.Y().is_dynamic && in.Y().v >= 2) {
            const size_t v = PickConcatVecSize(in.Y().v, max_elem_bytes);
            if (v >= 2) {
                return {v, false};
            }
        }
        return {1, true};
    }

    const auto& out = params.outputs[0];
    const size_t elem_bytes = out.ElementSize();
    const bool all_static_x = !out.X().is_dynamic && out.X().v >= 2 &&
                              std::all_of(params.inputs.begin(), params.inputs.end(), [](const DataTensor& in) {
                                  return !in.X().is_dynamic && in.X().v >= 2;
                              });
    if (all_static_x) {
        size_t vec_size = PickConcatVecSize(out.X().v, elem_bytes);
        for (const auto& in : params.inputs) {
            vec_size = std::min(vec_size, PickConcatVecSize(in.X().v, elem_bytes));
        }
        if (vec_size >= 2 && (out.X().v % vec_size == 0)) {
            return {vec_size, true};
        }
    }

    const bool all_unit_x_static_y = !out.X().is_dynamic && out.X().v == 1 && !out.Y().is_dynamic && out.Y().v >= 2 &&
                                     std::all_of(params.inputs.begin(), params.inputs.end(), [](const DataTensor& in) {
                                         return !in.X().is_dynamic && in.X().v == 1 && !in.Y().is_dynamic && in.Y().v >= 2;
                                     });
    if (all_unit_x_static_y) {
        size_t vec_size = PickConcatVecSize(out.Y().v, elem_bytes);
        for (const auto& in : params.inputs) {
            vec_size = std::min(vec_size, PickConcatVecSize(in.Y().v, elem_bytes));
        }
        if (vec_size >= 2 && (out.Y().v % vec_size == 0)) {
            return {vec_size, false};
        }
    }

    return {1, true};
}

bool IsConcatDimDynamic(const DataTensor& t, ConcatAxis axis) {
    switch (axis) {
    case ConcatAxis::X:       return t.X().is_dynamic;
    case ConcatAxis::Y:       return t.Y().is_dynamic;
    case ConcatAxis::Z:       return t.Z().is_dynamic;
    case ConcatAxis::W:       return t.W().is_dynamic;
    case ConcatAxis::FEATURE: return t.Feature().is_dynamic;
    case ConcatAxis::BATCH:   return t.Batch().is_dynamic;
    default:                  return true;
    }
}

bool CanUseMultiInputSingleKernel(const concatenation_params& params) {
    if (params.inputs.size() < 2 || params.inputs.size() > 4) {
        return false;
    }
    if (!params.activations.empty() || !params.fused_ops.empty()) {
        return false;
    }
    if (IsConcatDimDynamic(params.outputs[0], params.axis) ||
        std::any_of(params.inputs.begin(), params.inputs.end(), [&](const DataTensor& in) {
            return IsConcatDimDynamic(in, params.axis);
        })) {
        return false;
    }
    const auto out_dt = params.outputs[0].GetDType();
    if (!std::all_of(params.inputs.begin(), params.inputs.end(), [out_dt](const DataTensor& in) {
            return in.GetDType() == out_dt;
        })) {
        return false;
    }
    return GetConcatVecConfig(params, true).vec_size >= 2;
}
}  // namespace

ParamsKey ConcatenationKernel_bfyx_opt::GetSupportedKey() const {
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
    k.EnableConcatAxis(ConcatAxis::X);
    k.EnableConcatAxis(ConcatAxis::Y);
    k.EnableConcatAxis(ConcatAxis::Z);
    k.EnableConcatAxis(ConcatAxis::W);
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

    const auto& params = static_cast<const concatenation_params&>(p);
    if (!params.fused_ops.empty() || params.inputs.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& out = params.outputs[0];
    const auto out_layout = out.GetLayout();
    if (out_layout != DataLayout::bfyx && out_layout != DataLayout::bfzyx && out_layout != DataLayout::bfwzyx) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (out.Dimentions() > 6) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    for (const auto& in : params.inputs) {
        if (in.GetLayout() != out_layout || in.Dimentions() != out.Dimentions()) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    // Defer dynamic-shape homogeneous unpadded planar 4D bfyx INT8/UINT8 feature-axis concats on immad GPUs
    // to ConcatenationKernel_simple_Ref so primitive_inst::should_compile_impls() can asynchronously
    // switch them to a single-dispatch static oneDNN concat implementation.
    const bool is_dyn_concat = params.is_shape_agnostic || params.has_dynamic_tensors();
    if (is_dyn_concat && params.engineInfo.supports_immad &&
        params.axis == ConcatAxis::FEATURE && out_layout == DataLayout::bfyx &&
        (out.GetDType() == Datatype::INT8 || out.GetDType() == Datatype::UINT8)) {
        const auto out_dt = out.GetDType();
        const auto eligible_for_static_onednn = [out_dt](const DataTensor& t) {
            if (t.GetDType() != out_dt || t.GetLayout() != DataLayout::bfyx || t.Dimentions() != 4) {
                return false;
            }
            if (t.Feature().is_dynamic || t.Y().is_dynamic || t.X().is_dynamic) {
                return false;
            }
            if (t.GetViewOffset() != 0) {
                return false;
            }
            return std::all_of(t.GetDims().begin(), t.GetDims().end(), [](const Tensor::Dim& d) {
                return !d.pad.is_dynamic && d.pad.before == 0 && d.pad.after == 0;
            });
        };
        if (eligible_for_static_onednn(out) &&
            std::all_of(params.inputs.begin(), params.inputs.end(), eligible_for_static_onednn)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    const bool can_vec_x = !out.X().is_dynamic && out.X().v >= 2 && (out.is_dynamic() || out.X().pitch == 1) &&
                           std::all_of(params.inputs.begin(), params.inputs.end(), [&](const DataTensor& in) {
                               if (in.X().is_dynamic || in.X().v < 2 || (!in.is_dynamic() && in.X().pitch != 1)) {
                                   return false;
                               }
                               const size_t max_elem_bytes = std::max<size_t>(in.ElementSize(), out.ElementSize());
                               return PickConcatVecSize(in.X().v, max_elem_bytes) >= 2;
                           });

    // When X == 1 without static or dynamic X padding on any input/output (e.g. 3D [B, F, Y] tensors),
    // Y has pitch 1 and can be vectorized safely.
    const bool out_x_unit_unpadded = !out.X().is_dynamic && out.X().v == 1 &&
                                     !out.X().pad.is_dynamic && out.X().pad.before == 0 && out.X().pad.after == 0;
    const bool can_vec_y = !can_vec_x && (params.axis != ConcatAxis::X) && out_x_unit_unpadded &&
                           !out.Y().is_dynamic && out.Y().v >= 2 && (out.is_dynamic() || out.Y().pitch == 1) &&
                           std::all_of(params.inputs.begin(), params.inputs.end(), [&](const DataTensor& in) {
                               const bool in_x_unit_unpadded = !in.X().is_dynamic && in.X().v == 1 &&
                                                               !in.X().pad.is_dynamic && in.X().pad.before == 0 && in.X().pad.after == 0;
                               if (!in_x_unit_unpadded || in.Y().is_dynamic || in.Y().v < 2 || (!in.is_dynamic() && in.Y().pitch != 1)) {
                                   return false;
                               }
                               const size_t max_elem_bytes = std::max<size_t>(in.ElementSize(), out.ElementSize());
                               return PickConcatVecSize(in.Y().v, max_elem_bytes) >= 2;
                           });

    if (!can_vec_x && !can_vec_y) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

ConcatenationKernelBase::DispatchData ConcatenationKernel_bfyx_opt::SetDefault(const concatenation_params& params) const {
    DispatchData dispatchData;
    const bool multi_input = CanUseMultiInputSingleKernel(params);
    const auto cfg = GetConcatVecConfig(params, multi_input);
    OPENVINO_ASSERT(cfg.vec_size >= 2, "[GPU] Invalid vector size in ConcatenationKernel_bfyx_opt::SetDefault");

    const auto& work_tensor = multi_input ? params.outputs[0] : params.inputs[0];
    const size_t vec_blocks = cfg.vec_axis_x ? (work_tensor.X().v / cfg.vec_size) : (work_tensor.Y().v / cfg.vec_size);
    const size_t other_spatial = cfg.vec_axis_x ? (work_tensor.W().v * work_tensor.Z().v * work_tensor.Y().v)
                                                : (work_tensor.W().v * work_tensor.Z().v);
    const size_t total_vec_blocks = work_tensor.Batch().v * work_tensor.Feature().v * other_spatial * vec_blocks;

    if (total_vec_blocks == 0) {
        dispatchData.gws = {0, 1, 1};
        dispatchData.lws = {1, 1, 1};
        return dispatchData;
    }

    const size_t max_wgs = std::min<size_t>(params.engineInfo.maxWorkGroupSize, 256);
    size_t lws0 = 16;
    if (total_vec_blocks >= 256 * 128) {
        lws0 = 256;
    } else if (total_vec_blocks >= 64 * 64) {
        lws0 = 128;
    } else if (total_vec_blocks >= 64) {
        lws0 = 64;
    } else if (total_vec_blocks >= 32) {
        lws0 = 32;
    } else {
        lws0 = 16;
    }
    lws0 = std::max<size_t>(1, std::min(lws0, max_wgs));

    dispatchData.gws = {Align(total_vec_blocks, lws0), 1, 1};
    dispatchData.lws = {lws0, 1, 1};
    return dispatchData;
}

JitConstants ConcatenationKernel_bfyx_opt::GetJitConstants(const concatenation_params& params) const {
    if (CanUseMultiInputSingleKernel(params)) {
        concatenation_params jit_params = params;
        jit_params.is_shape_agnostic = params.is_shape_agnostic || params.has_dynamic_tensors();

        auto jit = MakeBaseParamsJitConstants(jit_params, true);
        const auto cfg = GetConcatVecConfig(params, true);

        jit.AddConstant(MakeJitConstant("CONCAT_" + toString(params.axis), 1));
        jit.AddConstant(MakeJitConstant("CONCAT_AXIS_INDEX", GetConcatChannelIndex(params)));
        jit.AddConstant(MakeJitConstant("CONCAT_VEC_OPT", 1));
        jit.AddConstant(MakeJitConstant("CONCAT_MULTI_INPUT", 1));
        jit.AddConstant(MakeJitConstant("CONCAT_INPUTS_COUNT", params.inputs.size()));
        jit.AddConstant(MakeJitConstant("VEC_SIZE", cfg.vec_size));
        jit.AddConstant(MakeJitConstant("VEC_AXIS_X", cfg.vec_axis_x ? 1 : 0));
        jit.AddConstant(MakeJitConstant("PURE_VECTOR_COPY", 1));
        return jit;
    }

    auto jit = ConcatenationKernelBase::GetJitConstants(params);
    const auto cfg = GetConcatVecConfig(params, false);
    const bool pure_copy = params.activations.empty() && params.fused_ops.empty() &&
                           (params.inputs[0].GetDType() == params.outputs[0].GetDType());

    jit.AddConstant(MakeJitConstant("CONCAT_VEC_OPT", 1));
    jit.AddConstant(MakeJitConstant("CONCAT_MULTI_INPUT", 0));
    jit.AddConstant(MakeJitConstant("VEC_SIZE", cfg.vec_size));
    jit.AddConstant(MakeJitConstant("VEC_AXIS_X", cfg.vec_axis_x ? 1 : 0));
    jit.AddConstant(MakeJitConstant("PURE_VECTOR_COPY", pure_copy ? 1 : 0));
    return jit;
}

void ConcatenationKernel_bfyx_opt::GetUpdateDispatchDataFunc(KernelData& kd) const {
    ConcatenationKernelBase::GetUpdateDispatchDataFunc(kd);
    auto base_update_func = kd.update_dispatch_data_func;

    kd.update_dispatch_data_func = [this, base_update_func](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const concatenation_params&>(params);
        if (kd.kernels.size() == 1 && prim_params.inputs.size() > 1) {
            auto& kernel = kd.kernels[0];
            DispatchData dispatchData = SetDefault(prim_params);
            kernel.params.workGroups.global = dispatchData.gws;
            kernel.params.workGroups.local = dispatchData.lws;
            kernel.skip_execution = (prim_params.outputs[0].LogicalSize() == 0);
            kernel.params.scalars.clear();

            if (!kernel.skip_execution && !kernel.params.arguments.empty()) {
                uint32_t valid_in_idx = 0;
                for (size_t i = 0; i < prim_params.inputs.size(); ++i) {
                    if (prim_params.inputs[i].LogicalSize() > 0) {
                        valid_in_idx = static_cast<uint32_t>(i);
                        break;
                    }
                }
                const size_t in_arg_base =
                    (kernel.params.arguments[0].t == ArgumentDescriptor::Types::SHAPE_INFO) ? 1 : 0;
                for (size_t i = 0; i < prim_params.inputs.size() && (in_arg_base + i) < kernel.params.arguments.size(); ++i) {
                    if (kernel.params.arguments[in_arg_base + i].t == ArgumentDescriptor::Types::INPUT) {
                        kernel.params.arguments[in_arg_base + i].index =
                            (prim_params.inputs[i].LogicalSize() > 0) ? static_cast<uint32_t>(i) : valid_in_idx;
                    }
                }
            }
            return;
        }

        base_update_func(params, kd);
    };
}

KernelsData ConcatenationKernel_bfyx_opt::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    const auto& orgParams = static_cast<const concatenation_params&>(params);
    if (!CanUseMultiInputSingleKernel(orgParams)) {
        return GetCommonKernelsData(params);
    }

    KernelData kd = KernelData::Default<concatenation_params>(params, 1);
    concatenation_params& newParams = *static_cast<concatenation_params*>(kd.params.get());
    const bool is_dynamic = newParams.is_shape_agnostic || newParams.has_dynamic_tensors();
    newParams.is_shape_agnostic = is_dynamic;
    kd.needs_sub_kernels_sync = false;
    GetUpdateDispatchDataFunc(kd);

    DispatchData dispatchData = SetDefault(newParams);
    auto cldnnJit = GetJitConstants(newParams);
    const auto templateName = GetKernelTemplateName();
    auto entryPoint = GetEntryPoint(kernelName, newParams.layerID, newParams, 0);
    auto jit = CreateJit(templateName, cldnnJit, entryPoint);

    auto& kernel = kd.kernels[0];
    kernel.skip_execution = (newParams.outputs[0].LogicalSize() == 0);
    if (!is_dynamic && !kernel.skip_execution) {
        KernelBase::CheckDispatchData(kernelName, dispatchData, newParams.engineInfo);
    }
    kernel.code.kernelString = GetKernelString(templateName, jit, entryPoint, newParams.engineInfo);
    kernel.params.workGroups.global = dispatchData.gws;
    kernel.params.workGroups.local = dispatchData.lws;

    if (is_dynamic) {
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
    }

    uint32_t valid_in_idx = 0;
    if (!is_dynamic) {
        for (size_t i = 0; i < newParams.inputs.size(); ++i) {
            if (newParams.inputs[i].LogicalSize() > 0) {
                valid_in_idx = static_cast<uint32_t>(i);
                break;
            }
        }
    }
    for (size_t i = 0; i < newParams.inputs.size(); ++i) {
        const uint32_t arg_idx = (!is_dynamic && newParams.inputs[i].LogicalSize() == 0)
                                     ? valid_in_idx
                                     : static_cast<uint32_t>(i);
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INPUT, arg_idx});
    }
    kernel.params.arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

    return {kd};
}

KernelsPriority ConcatenationKernel_bfyx_opt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_7;
}
}  // namespace kernel_selector
