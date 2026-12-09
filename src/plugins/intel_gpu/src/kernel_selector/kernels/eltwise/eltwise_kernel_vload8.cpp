// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "eltwise_kernel_vload8.h"

#include <algorithm>
#include <string>
#include <vector>

#include "activation/activation_kernel_base.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {

bool HasAnyPaddingOrOffset(const DataTensor& tensor) {
    if (tensor.PitchesDifferFromLogicalDims() || tensor.has_dynamic_pad() || tensor.GetFirstElementOffset() != 0 ||
        tensor.GetViewOffset() != 0) {
        return true;
    }
    for (const auto& d : tensor.GetDims()) {
        if (d.pad.before != 0 || d.pad.after != 0) {
            return true;
        }
    }
    return false;
}

bool IsStaticScalar(const DataTensor& tensor) {
    return !tensor.is_dynamic() && !HasAnyPaddingOrOffset(tensor) && tensor.LogicalSize() == 1 && tensor.PhysicalSize() == 1;
}

bool IsStaticUnitNoPad(const Tensor::Dim& d) {
    return !d.is_dynamic && d.v == 1 && d.pad.before == 0 && d.pad.after == 0 && !d.pad.is_dynamic;
}

// Identifies output's innermost non-unit static axis c_axis (in inner-to-outer order X, Y, [Z,] Feature)
// where out_c >= 8 && (out_c % 8 == 0), while all axes strictly inner to c_axis are static 1.
bool FindDynamicVectorAxis(const DataTensor& output, size_t& c_dim_idx, size_t& out_c) {
    const auto layout = output.GetLayout();
    if (layout != DataLayout::bfyx && layout != DataLayout::bfzyx) {
        return false;
    }

    const auto& dims = output.GetDims();
    // In bfyx: dims = [X(0), Y(1), Feature(2), Batch(3)] -> check indices 0..2
    // In bfzyx: dims = [X(0), Y(1), Z(2), Feature(3), Batch(4)] -> check indices 0..3
    const size_t max_candidate_idx = (layout == DataLayout::bfzyx) ? 3 : 2;
    if (dims.size() <= max_candidate_idx) {
        return false;
    }

    for (size_t idx = 0; idx <= max_candidate_idx; ++idx) {
        const auto& d = dims[idx];
        if (!d.is_dynamic && d.v >= 8 && (d.v % 8) == 0) {
            c_dim_idx = idx;
            out_c = d.v;
            return true;
        }
        if (!d.is_dynamic && d.v == 1) {
            continue;
        }
        return false;
    }

    return false;
}

bool CanMatchOutputDimsAtRuntime(const DataTensor& input, const DataTensor& output) {
    const auto& in_dims = input.GetDims();
    const auto& out_dims = output.GetDims();
    if (in_dims.size() != out_dims.size()) {
        return false;
    }
    for (size_t idx = 0; idx < out_dims.size(); ++idx) {
        if (!in_dims[idx].is_dynamic && !out_dims[idx].is_dynamic && in_dims[idx].v != out_dims[idx].v) {
            return false;
        }
    }
    return true;
}

Tensor::DataChannelName DimIdxToChannelName(DataLayout layout, size_t c_dim_idx) {
    if (layout == DataLayout::bfzyx) {
        switch (c_dim_idx) {
        case 0:
            return Tensor::DataChannelName::X;
        case 1:
            return Tensor::DataChannelName::Y;
        case 2:
            return Tensor::DataChannelName::Z;
        case 3:
            return Tensor::DataChannelName::FEATURE;
        default:
            break;
        }
    } else if (layout == DataLayout::bfyx) {
        switch (c_dim_idx) {
        case 0:
            return Tensor::DataChannelName::X;
        case 1:
            return Tensor::DataChannelName::Y;
        case 2:
            return Tensor::DataChannelName::FEATURE;
        default:
            break;
        }
    }
    return Tensor::DataChannelName::COUNT;
}

std::string MakeNamedSameShapeExpr(const std::string& prefix, bool is_5d) {
    std::string cond = "(" + prefix + "_BATCH_NUM == OUTPUT_BATCH_NUM && " + prefix + "_FEATURE_NUM == OUTPUT_FEATURE_NUM && ";
    if (is_5d) {
        cond += prefix + "_SIZE_Z == OUTPUT_SIZE_Z && ";
    }
    cond += prefix + "_SIZE_Y == OUTPUT_SIZE_Y && " + prefix + "_SIZE_X == OUTPUT_SIZE_X)";
    return cond;
}

std::string MakeSameShapeExpr(size_t input_idx, bool is_5d) {
    return MakeNamedSameShapeExpr("INPUT" + toCodeString(input_idx), is_5d);
}

std::string MakeInputVecAxisDimExpr(size_t input_idx, size_t c_dim_idx, bool is_5d) {
    const std::string prefix = "INPUT" + toCodeString(input_idx);
    switch (c_dim_idx) {
    case 0:
        return prefix + "_SIZE_X";
    case 1:
        return prefix + "_SIZE_Y";
    case 2:
        return is_5d ? (prefix + "_SIZE_Z") : (prefix + "_FEATURE_NUM");
    case 3:
        return prefix + "_FEATURE_NUM";
    default:
        OPENVINO_THROW("[GPU] Unsupported vector axis index in EltwiseKernel_vload8");
    }
}

std::string MakeDecomposeOutputCoords(bool is_5d, const std::string& indent, const std::string& suffix = "") {
    const std::string elem_var = "elem_idx" + suffix;
    std::string code;
    code += "\\\n" + indent + "size_t " + elem_var + " = global_id * 8;";
    code += "\\\n" + indent + "const size_t x" + suffix + " = " + elem_var + " % (size_t)OUTPUT_SIZE_X;";
    code += "\\\n" + indent + elem_var + " /= (size_t)OUTPUT_SIZE_X;";
    code += "\\\n" + indent + "const size_t y" + suffix + " = " + elem_var + " % (size_t)OUTPUT_SIZE_Y;";
    code += "\\\n" + indent + elem_var + " /= (size_t)OUTPUT_SIZE_Y;";
    if (is_5d) {
        code += "\\\n" + indent + "const size_t z" + suffix + " = " + elem_var + " % (size_t)OUTPUT_SIZE_Z;";
        code += "\\\n" + indent + elem_var + " /= (size_t)OUTPUT_SIZE_Z;";
    }
    code += "\\\n" + indent + "const size_t f" + suffix + " = " + elem_var + " % (size_t)OUTPUT_FEATURE_NUM;";
    code += "\\\n" + indent + "const size_t b" + suffix + " = " + elem_var + " / (size_t)OUTPUT_FEATURE_NUM;";
    return code;
}

bool IsSupportedVload8Datatype(Datatype dt) {
    return dt == Datatype::F16 || dt == Datatype::BF16 || dt == Datatype::F32;
}

bool IsSupportedFusedEltwiseMode(EltwiseMode mode) {
    return mode == EltwiseMode::ADD || mode == EltwiseMode::SUB || mode == EltwiseMode::MUL || mode == EltwiseMode::DIV;
}

bool IsFeatureBroadcast(const DataTensor& input, const DataTensor& output) {
    if (input.GetLayout() != DataLayout::bfyx || output.GetLayout() != DataLayout::bfyx) {
        return false;
    }

    if (input.PitchesDifferFromLogicalDims() || output.PitchesDifferFromLogicalDims() || input.GetFirstElementOffset() != 0 ||
        output.GetFirstElementOffset() != 0) {
        return false;
    }

    const size_t feature_plane_size = input.Y().v * input.X().v;
    return input.Batch().v == output.Batch().v && input.Feature().v == 1 && output.Feature().v > 1 && input.Y().v == output.Y().v &&
           input.X().v == output.X().v && feature_plane_size != 0 && feature_plane_size % 8 == 0;
}

}  // namespace

ParamsKey EltwiseKernel_vload8::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableAllInputLayout();
    k.EnableAllOutputLayout();
    k.EnableBatching();
    k.EnableEltwiseBroadcast();
    k.EnableDynamicShapesSupport();
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    return k;
}

EltwiseKernelBase::DispatchData EltwiseKernel_vload8::SetDefault(const eltwise_params& params) const {
    DispatchData dispatchData;
    dispatchData.gws = {std::max(params.outputs[0].LogicalSize() / 8, static_cast<size_t>(1)), 1, 1};
    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
    return dispatchData;
}

JitConstants EltwiseKernel_vload8::GetJitConstants(const eltwise_params& params) const {
    auto jit = GetJitConstantsCommon(params, true);
    const auto& output = params.outputs[0];
    const bool is_5d = output.GetLayout() == DataLayout::bfzyx;

    if (params.fused_ops.empty()) {
        std::string section =
            "\\\n\tMAKE_VECTOR_TYPE(OUTPUT_COMPUTE_TYPE, 8) act_in = CAT(convert_, MAKE_VECTOR_TYPE(OUTPUT_COMPUTE_TYPE, 8))(res);"
            "\\\n\tMAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out = TO_OUTPUT_VECTOR_TYPE(ACTIVATION(act_in, ACTIVATION_PARAMS), 8);";
        jit.AddConstant(MakeJitConstant("FUSED_OPS_SECTION", section));
    } else {
        size_t c_dim_idx = 0;
        size_t out_c = 0;
        const bool found_axis = FindDynamicVectorAxis(output, c_dim_idx, out_c);
        OPENVINO_ASSERT(found_axis, "[GPU] EltwiseKernel_vload8 fused_ops axis validation mismatch");

        const auto vec_axis = DimIdxToChannelName(output.GetLayout(), c_dim_idx);
        const auto acc_dt = GetAccumulatorType(params);
        const std::vector<std::string> coord_order =
            is_5d ? std::vector<std::string>{"b_fo", "f_fo", "z_fo", "y_fo", "x_fo"} : std::vector<std::string>{"b_fo", "f_fo", "y_fo", "x_fo"};

        size_t num_ext_tensors = 0;
        bool all_ext_can_linear = true;
        std::string all_ext_same_cond;

        for (const auto& fo : params.fused_ops) {
            for (size_t t_idx = 0; t_idx < fo.tensors.size(); ++t_idx) {
                const auto& t = fo.tensors[t_idx];
                ++num_ext_tensors;
                if (!HasAnyPaddingOrOffset(t) && !IsStaticScalar(t) && t.GetDims()[c_dim_idx].v == out_c && CanMatchOutputDimsAtRuntime(t, output)) {
                    if (!all_ext_same_cond.empty()) {
                        all_ext_same_cond += " && ";
                    }
                    all_ext_same_cond += MakeNamedSameShapeExpr("FUSED_OP_" + toCodeString(fo.op_id) + "_INPUT" + toCodeString(t_idx), is_5d);
                } else {
                    all_ext_can_linear = false;
                }
            }
        }

        std::string section;
        if (num_ext_tensors == 0 || (!params.has_dynamic_tensors() && all_ext_can_linear)) {
            FusedOpsConfiguration conf_linear = {"_LINEAR",
                                                 {"(global_id * 8)"},
                                                 "res",
                                                 acc_dt,
                                                 8,
                                                 LoadType::LT_UNALIGNED,
                                                 BoundaryCheck::DISABLED,
                                                 IndexType::LINEAR_OFFSET,
                                                 vec_axis};
            jit.Merge(MakeFusedOpsJitConstants(params, {conf_linear}));
            section = "\\\n\tMAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out;"
                      "\\\n\t{"
                      "\\\n\t\tFUSED_OPS_LINEAR;"
                      "\\\n\t\tout = FUSED_OPS_RESULT_LINEAR;"
                      "\\\n\t}";
        } else if (params.has_dynamic_tensors() && all_ext_can_linear) {
            FusedOpsConfiguration conf_linear = {"_LINEAR",
                                                 {"(global_id * 8)"},
                                                 "res",
                                                 acc_dt,
                                                 8,
                                                 LoadType::LT_UNALIGNED,
                                                 BoundaryCheck::DISABLED,
                                                 IndexType::LINEAR_OFFSET,
                                                 vec_axis};
            FusedOpsConfiguration conf_coord = {"_COORD",
                                                coord_order,
                                                "res",
                                                acc_dt,
                                                8,
                                                LoadType::LT_UNALIGNED,
                                                BoundaryCheck::ENABLED,
                                                IndexType::TENSOR_COORD,
                                                vec_axis};
            jit.Merge(MakeFusedOpsJitConstants(params, {conf_linear, conf_coord}));
            section = "\\\n\tMAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out;"
                      "\\\n\tif (" + all_ext_same_cond + ") {"
                      "\\\n\t\tFUSED_OPS_LINEAR;"
                      "\\\n\t\tout = FUSED_OPS_RESULT_LINEAR;"
                      "\\\n\t} else {" +
                      MakeDecomposeOutputCoords(is_5d, "\t\t", "_fo") +
                      "\\\n\t\tFUSED_OPS_COORD;"
                      "\\\n\t\tout = FUSED_OPS_RESULT_COORD;"
                      "\\\n\t}";
        } else {
            FusedOpsConfiguration conf_coord = {"_COORD",
                                                coord_order,
                                                "res",
                                                acc_dt,
                                                8,
                                                LoadType::LT_UNALIGNED,
                                                BoundaryCheck::ENABLED,
                                                IndexType::TENSOR_COORD,
                                                vec_axis};
            jit.Merge(MakeFusedOpsJitConstants(params, {conf_coord}));
            section = "\\\n\tMAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out;"
                      "\\\n\t{" +
                      MakeDecomposeOutputCoords(is_5d, "\t\t", "_fo") +
                      "\\\n\t\tFUSED_OPS_COORD;"
                      "\\\n\t\tout = FUSED_OPS_RESULT_COORD;"
                      "\\\n\t}";
        }
        jit.AddConstant(MakeJitConstant("FUSED_OPS_SECTION", section));
    }

    if (params.has_dynamic_tensors() && HasAnyPaddingOrOffset(output)) {
        const std::string coord_args = is_5d ? "(b, f, z, y, x)" : "(b, f, y, x)";
        std::string unpadded_cond = "(OUTPUT_OFFSET == 0 && OUTPUT_PAD_AFTER_SIZE_X == 0 && OUTPUT_PAD_AFTER_SIZE_Y == 0 && ";
        if (is_5d) {
            unpadded_cond += "OUTPUT_PAD_AFTER_SIZE_Z == 0 && ";
        }
        unpadded_cond += "OUTPUT_PAD_AFTER_FEATURE_NUM == 0)";
        std::string vstore_decl = "\\\n\tif (" + unpadded_cond + ") {"
                                  "\\\n\t\tvstore8(out, global_id, output);"
                                  "\\\n\t} else {"
                                  "\\\n\t\tvstore8(out, 0, output + (size_t)(OUTPUT_GET_INDEX" + coord_args + "));"
                                  "\\\n\t}";
        jit.AddConstant(MakeJitConstant("VSTORE_DECL", vstore_decl));
    } else {
        jit.AddConstant(MakeJitConstant("VSTORE_DECL", "\\\n\tvstore8(out, global_id, output);"));
    }

    return jit;
}

std::string EltwiseKernel_vload8::GetVloadDecls(const eltwise_params& params) const {
    if (!params.has_dynamic_tensors()) {
        return EltwiseKernelBase::GetVloadDecls(params);
    }

    const auto& output = params.outputs[0];
    const bool is_5d = output.GetLayout() == DataLayout::bfzyx;
    const std::string coord_args = is_5d ? "(b, f, z, y, x)" : "(b, f, y, x)";
    const bool is_dynamic_crop =
        params.is_shape_agnostic && params.operations.size() == 1 && params.operations[0].mode == EltwiseMode::ASSIGN && params.inputs.size() == 1;

    size_t c_dim_idx = 0;
    size_t out_c = 0;
    const bool found_axis = FindDynamicVectorAxis(output, c_dim_idx, out_c);
    OPENVINO_ASSERT(found_axis, "[GPU] EltwiseKernel_vload8 dynamic axis validation mismatch");

    const size_t num_inputs = params.inputs.size();
    std::vector<bool> is_scalar(num_inputs, false);
    std::vector<bool> is_compile_time_direct(num_inputs, false);
    std::vector<bool> can_runtime_direct(num_inputs, false);

    bool any_needs_coords = false;
    bool all_coords_can_runtime_direct = true;

    for (size_t i = 0; i < num_inputs; ++i) {
        const auto& input = params.inputs[i];
        if (!is_dynamic_crop && IsStaticScalar(input)) {
            is_scalar[i] = true;
            continue;
        }
        const auto& in_c_dim = input.GetDims()[c_dim_idx];
        const size_t in_c_v = in_c_dim.v;
        if (!params.broadcast && !is_dynamic_crop && !HasAnyPaddingOrOffset(input) && !in_c_dim.is_dynamic && in_c_v == out_c) {
            is_compile_time_direct[i] = true;
            continue;
        }
        any_needs_coords = true;
        if (!is_dynamic_crop && !HasAnyPaddingOrOffset(input) && (in_c_dim.is_dynamic || in_c_v == out_c) &&
            CanMatchOutputDimsAtRuntime(input, output)) {
            can_runtime_direct[i] = true;
        } else {
            all_coords_can_runtime_direct = false;
        }
    }

    std::string vload_decls;
    if (!any_needs_coords) {
        for (size_t i = 0; i < num_inputs; ++i) {
            const std::string vec_t = toCLType(params.inputs[i].GetDType()) + "8";
            const std::string in_ptr = "input" + toCodeString(i);
            vload_decls += "\\\n\tconst " + vec_t + " in" + toCodeString(i) + " = ";
            if (is_scalar[i]) {
                vload_decls += "(" + vec_t + ")(" + in_ptr + "[0]);";
            } else {
                vload_decls += "vload8(global_id, " + in_ptr + ");";
            }
        }
        return vload_decls;
    }

    // Uniform fast path when all non-scalar inputs can match output dims without padding at runtime
    if (all_coords_can_runtime_direct) {
        std::string all_same_cond;
        for (size_t i = 0; i < num_inputs; ++i) {
            const std::string vec_t = toCLType(params.inputs[i].GetDType()) + "8";
            const std::string in_ptr = "input" + toCodeString(i);
            if (is_scalar[i]) {
                vload_decls += "\\\n\tconst " + vec_t + " in" + toCodeString(i) + " = (" + vec_t + ")(" + in_ptr + "[0]);";
            } else if (is_compile_time_direct[i]) {
                vload_decls += "\\\n\tconst " + vec_t + " in" + toCodeString(i) + " = vload8(global_id, " + in_ptr + ");";
            } else {
                vload_decls += "\\\n\t" + vec_t + " in" + toCodeString(i) + ";";
                if (!all_same_cond.empty()) {
                    all_same_cond += " && ";
                }
                all_same_cond += MakeSameShapeExpr(i, is_5d);
            }
        }
        vload_decls += "\\\n\tif (" + all_same_cond + ") {";
        for (size_t i = 0; i < num_inputs; ++i) {
            if (!is_scalar[i] && !is_compile_time_direct[i]) {
                vload_decls += "\\\n\t\tin" + toCodeString(i) + " = vload8(global_id, input" + toCodeString(i) + ");";
            }
        }
        vload_decls += "\\\n\t} else {";
        vload_decls += MakeDecomposeOutputCoords(is_5d, "\t\t");
        for (size_t i = 0; i < num_inputs; ++i) {
            if (!is_scalar[i] && !is_compile_time_direct[i]) {
                const std::string i_str = toCodeString(i);
                vload_decls += "\\\n\t\tconst size_t in_off_" + i_str + " = INPUT" + i_str + "_GET_INDEX_SAFE" + coord_args + ";";
                if (params.inputs[i].GetDims()[c_dim_idx].is_dynamic) {
                    const std::string vec_t = toCLType(params.inputs[i].GetDType()) + "8";
                    const std::string c_expr = MakeInputVecAxisDimExpr(i, c_dim_idx, is_5d);
                    vload_decls += "\\\n\t\tin" + i_str + " = (" + c_expr + " == 1) ? (" + vec_t + ")(input" + i_str +
                                   "[in_off_" + i_str + "]) : vload8(0, input" + i_str + " + in_off_" + i_str + ");";
                } else {
                    vload_decls += "\\\n\t\tin" + i_str + " = vload8(0, input" + i_str + " + in_off_" + i_str + ");";
                }
            }
        }
        vload_decls += "\\\n\t}";
        return vload_decls;
    }

    // General path: emit output coordinates once for broadcast, outer/inner padding, or IS_DYNAMIC_CROP
    vload_decls += MakeDecomposeOutputCoords(is_5d, "\t");
    for (size_t i = 0; i < num_inputs; ++i) {
        const auto& input = params.inputs[i];
        const std::string i_str = toCodeString(i);
        const std::string vec_t = toCLType(input.GetDType()) + "8";
        const std::string in_ptr = "input" + i_str;
        if (is_scalar[i]) {
            vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = (" + vec_t + ")(" + in_ptr + "[0]);";
        } else if (is_compile_time_direct[i]) {
            vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = vload8(global_id, " + in_ptr + ");";
        } else if (is_dynamic_crop) {
            vload_decls +=
                "\\\n\tconst size_t in_off_" + i_str + " = (size_t)(INPUT" + i_str + "_GET_INDEX" + coord_args + ") + (size_t)(uint)runtime_offset;";
            vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = vload8(0, " + in_ptr + " + in_off_" + i_str + ");";
        } else if (can_runtime_direct[i]) {
            if (input.GetDims()[c_dim_idx].is_dynamic) {
                const std::string c_expr = MakeInputVecAxisDimExpr(i, c_dim_idx, is_5d);
                vload_decls += "\\\n\t" + vec_t + " in" + i_str + ";";
                vload_decls += "\\\n\tif (" + MakeSameShapeExpr(i, is_5d) + ") {";
                vload_decls += "\\\n\t\tin" + i_str + " = vload8(global_id, " + in_ptr + ");";
                vload_decls += "\\\n\t} else {";
                vload_decls += "\\\n\t\tconst size_t in_off_" + i_str + " = INPUT" + i_str + "_GET_INDEX_SAFE" + coord_args + ";";
                vload_decls += "\\\n\t\tin" + i_str + " = (" + c_expr + " == 1) ? (" + vec_t + ")(" + in_ptr + "[in_off_" + i_str +
                               "]) : vload8(0, " + in_ptr + " + in_off_" + i_str + ");";
                vload_decls += "\\\n\t}";
            } else {
                vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = " + MakeSameShapeExpr(i, is_5d) + " ? vload8(global_id, " + in_ptr +
                               ") : vload8(0, " + in_ptr + " + (size_t)(INPUT" + i_str + "_GET_INDEX_SAFE" + coord_args + "));";
            }
        } else {
            vload_decls += "\\\n\tconst size_t in_off_" + i_str + " = INPUT" + i_str + "_GET_INDEX_SAFE" + coord_args + ";";
            if (input.GetDims()[c_dim_idx].is_dynamic) {
                const std::string c_expr = MakeInputVecAxisDimExpr(i, c_dim_idx, is_5d);
                vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = (" + c_expr + " == 1) ? (" + vec_t + ")(" + in_ptr +
                               "[in_off_" + i_str + "]) : vload8(0, " + in_ptr + " + in_off_" + i_str + ");";
            } else if (input.GetDims()[c_dim_idx].v == 1) {
                vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = (" + vec_t + ")(" + in_ptr + "[in_off_" + i_str + "]);";
            } else {
                vload_decls += "\\\n\tconst " + vec_t + " in" + i_str + " = vload8(0, " + in_ptr + " + in_off_" + i_str + ");";
            }
        }
    }
    return vload_decls;
}

std::string EltwiseKernel_vload8::GetVload8InputIndex(const eltwise_params& params, size_t input_idx) const {
    const auto& input = params.inputs[input_idx];
    const auto& output = params.outputs[0];
    if (params.is_shape_agnostic || !IsFeatureBroadcast(input, output)) {
        return EltwiseKernelBase::GetVload8InputIndex(params, input_idx);
    }

    // The output is flattened as [batch][feature][y*x]. Ignore the output
    // feature coordinate and reuse the single input feature plane.
    const size_t feature_plane_vecs = output.Y().v * output.X().v / 8;
    const size_t output_batch_stride_vecs = output.Feature().v * feature_plane_vecs;
    return "((global_id / " + toCodeString(output_batch_stride_vecs) + ") * " + toCodeString(feature_plane_vecs) + " + (global_id % " +
           toCodeString(feature_plane_vecs) + "))";
}

bool EltwiseKernel_vload8::Validate(const Params& params) const {
    if (!EltwiseKernelBase::Validate(params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& ewParams = static_cast<const eltwise_params&>(params);

    if (!ewParams.activations.empty() && !ewParams.fused_ops.empty()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    bool has_outer_dep_fused_op = false;
    for (const auto& fused_op : ewParams.fused_ops) {
        if (fused_op.output_tensors.size() != 1 || !IsSupportedVload8Datatype(fused_op.output_tensors[0].GetDType())) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (fused_op.GetType() == KernelType::ACTIVATION) {
            if (fused_op.has_outer_dep()) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        } else if (fused_op.GetType() == KernelType::ELTWISE) {
            auto p = fused_op.GetOpParams<eltwise_fuse_params>();
            if (p == nullptr || !IsSupportedFusedEltwiseMode(p->mode)) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
            if (fused_op.has_outer_dep()) {
                has_outer_dep_fused_op = true;
            }
            for (const auto& t : fused_op.tensors) {
                if (!IsSupportedVload8Datatype(t.GetDType()) || (!ewParams.has_dynamic_tensors() && HasAnyPaddingOrOffset(t))) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
        } else {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    // TODO: add support to this implementation when user requests input values updates
    if (!ewParams.updateInputIds.empty()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // TODO: add support for reading from output buffer and using its values in computation
    for (size_t op = 0; op < ewParams.operations.size(); op++) {
        for (size_t input_idx = 0; input_idx < ewParams.operations[op].inputs.size(); input_idx++) {
            const auto mode = ewParams.operations[op].inputs[input_idx].mode;
            if (mode == EltwiseInputMode::OUTPUT_BUFFER || mode == EltwiseInputMode::UNORDERED_ACCESS_INPUT_BUFFER) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        }
    }

    if (IsUnsupportedModeForVecCode(ewParams)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& output = ewParams.outputs[0];

    if (ewParams.has_dynamic_tensors()) {
        if (!ewParams.is_shape_agnostic) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }

        if (output.GetLayout() != DataLayout::bfyx && output.GetLayout() != DataLayout::bfzyx) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }

        if (!ewParams.stride.empty() || GetFeaturePadResetBlockSize(ewParams) != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }

        size_t c_dim_idx = 0;
        size_t out_c = 0;
        if (!FindDynamicVectorAxis(output, c_dim_idx, out_c)) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }

        const bool is_dynamic_crop =
            ewParams.is_shape_agnostic && ewParams.operations.size() == 1 &&
            ewParams.operations[0].mode == EltwiseMode::ASSIGN && ewParams.inputs.size() == 1;
        if (is_dynamic_crop) {
            if (has_outer_dep_fused_op || (!output.is_dynamic() && output.has_dynamic_pad()) || output.GetViewOffset() != 0) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
            const auto& out_dims = output.GetDims();
            for (size_t d_idx = 0; d_idx < c_dim_idx; ++d_idx) {
                if (!IsStaticUnitNoPad(out_dims[d_idx])) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
        } else {
            if (HasAnyPaddingOrOffset(output)) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
            for (const auto& op : ewParams.operations) {
                if (op.mode == EltwiseMode::ASSIGN) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
        }

        auto validate_dynamic_tensor = [&](const DataTensor& input, bool allow_crop_oversize, bool allow_dynamic_vec_axis) -> bool {
            if (input.GetLayout() != output.GetLayout()) {
                return false;
            }
            if ((!input.is_dynamic() && input.has_dynamic_pad()) || (input.is_dynamic() && input.GetViewOffset() != 0)) {
                return false;
            }
            if (!allow_crop_oversize && IsStaticScalar(input)) {
                return true;
            }

            const auto& in_dims = input.GetDims();
            const auto& out_dims = output.GetDims();
            if (in_dims.size() <= c_dim_idx || (!allow_crop_oversize && in_dims.size() != out_dims.size())) {
                return false;
            }
            for (size_t d_idx = 0; d_idx < c_dim_idx; ++d_idx) {
                if (!IsStaticUnitNoPad(in_dims[d_idx])) {
                    return false;
                }
            }
            if (!input.is_dynamic() && in_dims[c_dim_idx].pitch != 1) {
                return false;
            }

            const auto& in_c = in_dims[c_dim_idx];
            if (allow_crop_oversize) {
                if (!in_c.is_dynamic && in_c.v < out_c) {
                    return false;
                }
            } else {
                if (!allow_dynamic_vec_axis && in_c.is_dynamic) {
                    return false;
                }
                if (!in_c.is_dynamic && in_c.v != out_c && in_c.v != 1) {
                    return false;
                }
                for (size_t d_idx = c_dim_idx + 1; d_idx < out_dims.size(); ++d_idx) {
                    if (!in_dims[d_idx].is_dynamic && !out_dims[d_idx].is_dynamic &&
                        in_dims[d_idx].v != out_dims[d_idx].v && in_dims[d_idx].v != 1) {
                        return false;
                    }
                }
            }
            return true;
        };

        for (size_t i = 0; i < ewParams.inputs.size(); ++i) {
            if (!validate_dynamic_tensor(ewParams.inputs[i], is_dynamic_crop, !is_dynamic_crop)) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        }

        for (const auto& fused_op : ewParams.fused_ops) {
            for (const auto& t : fused_op.tensors) {
                if (!validate_dynamic_tensor(t, false, false)) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
        }

        return true;
    }

    const bool single_no_dep_activation =
        ewParams.fused_ops.size() == 1 && ewParams.fused_ops[0].GetType() == KernelType::ACTIVATION && !ewParams.fused_ops[0].has_outer_dep();
    if (!ewParams.fused_ops.empty() && !single_no_dep_activation) {
        size_t dummy_c_idx = 0;
        size_t dummy_out_c = 0;
        if (HasAnyPaddingOrOffset(output) || !FindDynamicVectorAxis(output, dummy_c_idx, dummy_out_c)) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        for (const auto& fused_op : ewParams.fused_ops) {
            for (const auto& t : fused_op.tensors) {
                if (t.GetLayout() != output.GetLayout()) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
                if (!IsStaticScalar(t) && !(t == output && !HasAnyPaddingOrOffset(t))) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
        }
    }

    if (!ewParams.stride.empty() || output.PitchesDifferFromLogicalDims() || output.GetFirstElementOffset() != 0 || output.has_dynamic_pad()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    for (size_t i = 0; i < ewParams.inputs.size(); i++) {
        const auto input_layout = ewParams.inputs[i].GetLayout();
        const auto batch_size = ewParams.inputs[i].Batch().v;
        const auto feature_size = ewParams.inputs[i].Feature().v;
        if ((input_layout == DataLayout::b_fs_yx_fsv16 && feature_size % 16 != 0) || (input_layout == DataLayout::b_fs_yx_fsv32 && feature_size % 32 != 0) ||
            (input_layout == DataLayout::b_fs_zyx_fsv16 && feature_size % 16 != 0) || (input_layout == DataLayout::b_fs_yx_fsv4 && feature_size % 8 != 0) ||
            input_layout == DataLayout::fs_b_yx_fsv32 ||
            (input_layout == DataLayout::bs_fs_yx_bsv32_fsv16 && (feature_size % 16 != 0 || batch_size % 32 != 0)) ||
            (input_layout == DataLayout::bs_fs_yx_bsv32_fsv32 && (feature_size % 32 != 0 || batch_size % 32 != 0))) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }
    if ((output.GetLayout() == DataLayout::b_fs_yx_fsv16 && output.Feature().v % 16 != 0) ||
        (output.GetLayout() == DataLayout::b_fs_yx_fsv32 && output.Feature().v % 32 != 0) ||
        (output.GetLayout() == DataLayout::b_fs_zyx_fsv16 && output.Feature().v % 16 != 0) ||
        (output.GetLayout() == DataLayout::b_fs_yx_fsv4 && output.Feature().v % 8 != 0) ||
        output.GetLayout() == DataLayout::fs_b_yx_fsv32 ||
        (output.GetLayout() == DataLayout::bs_fs_yx_bsv32_fsv16 &&
         (output.Feature().v % 16 != 0 || output.Batch().v % 32 != 0)) ||
        (output.GetLayout() == DataLayout::bs_fs_yx_bsv32_fsv32 &&
         (output.Feature().v % 32 != 0 || output.Batch().v % 32 != 0))) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const bool bSupportedCount = (output.LogicalSize() % 8) == 0;

    bool bCheckSizes = true;
    for (size_t i = 0; i < ewParams.inputs.size(); i++) {
        // Allow equal-sized inputs, scalars, or a plain bfyx input which differs
        // only by broadcasting feature=1 to the output feature count.
        const auto& input = ewParams.inputs[i];
        const bool same_as_output = input == output && input.GetFirstElementOffset() == 0;
        const bool scalar = input.PhysicalSize() == 1 && input.GetFirstElementOffset() == 0;
        const bool feature_broadcast = !ewParams.is_shape_agnostic && IsFeatureBroadcast(input, output);
        if ((!same_as_output && !scalar && !feature_broadcast) || input.PitchesDifferFromLogicalDims() || input.has_dynamic_pad()) {
            bCheckSizes = false;
        }
    }

    if (!bCheckSizes || !bSupportedCount) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    return true;
}

KernelsData EltwiseKernel_vload8::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<eltwise_params>(params);
    eltwise_params& newParams = *static_cast<eltwise_params*>(kd.params.get());

    std::pair<std::string, std::string> jit;

    auto entry_point = GetEntryPoint(kernelName, newParams.layerID, params);

    try {
        // move a fused activation from fused_ops to activations
        if (newParams.activations.empty() &&
            newParams.fused_ops.size() == 1 &&
            newParams.fused_ops[0].GetType() == KernelType::ACTIVATION &&
            !newParams.fused_ops[0].has_outer_dep()) {
            auto p = newParams.fused_ops[0].GetOpParams<activation_fuse_params>();
            base_activation_params activation_p = p->param;
            newParams.activations.push_back(activation_p);
            newParams.fused_ops.clear();
        }

        auto cldnn_jit = GetJitConstants(newParams);
        jit = CreateJit(kernelName, cldnn_jit, entry_point);
    } catch (const std::runtime_error&) {
        return KernelsData();
    }

    GetUpdateDispatchDataFunc(kd);
    DispatchData dispatchData = SetDefault(newParams);

    auto& kernel = kd.kernels[0];
    kernel.params.workGroups.global = dispatchData.gws;
    kernel.params.workGroups.local = dispatchData.lws;
    kernel.code.kernelString = GetKernelString(kernelName, jit, entry_point, params.engineInfo, EXE_MODE_DEFAULT);
    kernel.params.arguments = GetArgsDesc(static_cast<uint32_t>(newParams.inputs.size()),
                                          false,
                                          false,
                                          GetFusedPrimitiveInputsCount(newParams),
                                          1,
                                          newParams.is_shape_agnostic);
    if (newParams.is_shape_agnostic && !newParams.operations.empty() && newParams.operations[0].mode == EltwiseMode::ASSIGN) {
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        kernel_selector::ScalarDescriptor s;
        s.t = kernel_selector::ScalarDescriptor::Types::UINT32;
        s.v.u32 = 0;
        kernel.params.scalars.push_back(s);
    }

    return {kd};
}

KernelsPriority EltwiseKernel_vload8::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_8;
}
}  // namespace kernel_selector
