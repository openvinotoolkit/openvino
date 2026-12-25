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

bool IsStaticVload8DataType(Datatype dt) {
    return dt == Datatype::F16 || dt == Datatype::BF16 || dt == Datatype::F32;
}

bool IsDynamicVload8DataType(Datatype dt) {
    return dt == Datatype::F16 || dt == Datatype::BF16 || dt == Datatype::F32 ||
           dt == Datatype::INT32 || dt == Datatype::UINT32 || dt == Datatype::INT8 || dt == Datatype::UINT8;
}

bool IsIntegerDataType(Datatype dt) {
    return dt == Datatype::INT8 || dt == Datatype::UINT8 || dt == Datatype::INT16 || dt == Datatype::UINT16 ||
           dt == Datatype::INT32 || dt == Datatype::UINT32 || dt == Datatype::INT64;
}

bool IsSignedIntegerDataType(Datatype dt) {
    return dt == Datatype::INT8 || dt == Datatype::INT16 || dt == Datatype::INT32 || dt == Datatype::INT64;
}

bool IsStaticUnitUnpadded(const Tensor::Dim& d) {
    return !d.is_dynamic && d.v == 1 && !d.pad.is_dynamic && d.pad.Total() == 0;
}

bool IsStaticFeatureBroadcast(const DataTensor& input, const DataTensor& output) {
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

// Runtime axis selection: 0 = X, 1 = Y, 2 = FEATURE, 3 = BATCH.
// Must match VLOAD8_CAN_USE_{B,F,Y}_AXIS in OpenCL exactly so model caching and
// runtime shape updates always agree with the compiled kernel.
int SelectRuntimeVecAxis(const eltwise_params& params) {
    const auto& out = params.outputs[0];
    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;

    bool can_use_b = (out.X().v == 1 && out.Y().v == 1 && (!is_5d || out.Z().v == 1) &&
                      out.Feature().v == 1 && out.Batch().pitch == 1);
    if (can_use_b) {
        for (const auto& in : params.inputs) {
            if (in.Batch().v != 1 && in.Batch().pitch != 1) {
                can_use_b = false;
                break;
            }
        }
    }
    if (can_use_b) {
        for (const auto& fop : params.fused_ops) {
            for (const auto& t : fop.tensors) {
                if (t.Batch().v != 1 && t.Batch().pitch != 1) {
                    can_use_b = false;
                    break;
                }
            }
            if (!can_use_b) {
                break;
            }
        }
    }
    if (can_use_b) {
        return 3;
    }

    bool can_use_f = (out.X().v == 1 && out.Y().v == 1 && (!is_5d || out.Z().v == 1) && out.Feature().pitch == 1);
    if (can_use_f) {
        for (const auto& in : params.inputs) {
            if (in.Feature().v != 1 && in.Feature().pitch != 1) {
                can_use_f = false;
                break;
            }
        }
    }
    if (can_use_f) {
        for (const auto& fop : params.fused_ops) {
            for (const auto& t : fop.tensors) {
                if (t.Feature().v != 1 && t.Feature().pitch != 1) {
                    can_use_f = false;
                    break;
                }
            }
            if (!can_use_f) {
                break;
            }
        }
    }
    if (can_use_f) {
        return 2;
    }

    bool can_use_y = (out.X().v == 1 && out.Y().pitch == 1);
    if (can_use_y) {
        for (const auto& in : params.inputs) {
            if (in.Y().v != 1 && in.Y().pitch != 1) {
                can_use_y = false;
                break;
            }
        }
    }
    if (can_use_y) {
        for (const auto& fop : params.fused_ops) {
            for (const auto& t : fop.tensors) {
                if (t.Y().v != 1 && t.Y().pitch != 1) {
                    can_use_y = false;
                    break;
                }
            }
            if (!can_use_y) {
                break;
            }
        }
    }
    if (can_use_y) {
        return 1;
    }

    return 0;
}

struct CompileTimeVecAxisInfo {
    int axis_id = 0;  // 0 = X, 1 = Y, 2 = FEATURE, 3 = BATCH
    Tensor::DataChannelName channel = Tensor::DataChannelName::X;
    bool guaranteed = false;
    bool has_inner_tail = true;
};

CompileTimeVecAxisInfo AnalyzeCompileTimeVecAxis(const eltwise_params& params) {
    const auto& out = params.outputs[0];
    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;

    auto all_tensors_satisfy = [&](auto&& pred) -> bool {
        if (!pred(out)) {
            return false;
        }
        for (const auto& in : params.inputs) {
            if (!pred(in)) {
                return false;
            }
        }
        for (const auto& fop : params.fused_ops) {
            for (const auto& t : fop.tensors) {
                if (!pred(t)) {
                    return false;
                }
            }
        }
        return true;
    };

    const bool out_x_unit_unpadded = IsStaticUnitUnpadded(out.X());
    const bool all_y_pitch_one = out_x_unit_unpadded && all_tensors_satisfy([](const DataTensor& t) {
        return IsStaticUnitUnpadded(t.X()) || (!t.Y().is_dynamic && t.Y().v == 1);
    });
    const bool all_f_pitch_one = all_y_pitch_one && IsStaticUnitUnpadded(out.Y()) &&
                                 (!is_5d || IsStaticUnitUnpadded(out.Z())) &&
                                 all_tensors_satisfy([is_5d](const DataTensor& t) {
                                     return (IsStaticUnitUnpadded(t.X()) && IsStaticUnitUnpadded(t.Y()) &&
                                             (!is_5d || IsStaticUnitUnpadded(t.Z()))) ||
                                            (!t.Feature().is_dynamic && t.Feature().v == 1);
                                 });
    const bool all_b_pitch_one = all_f_pitch_one && IsStaticUnitUnpadded(out.Feature()) &&
                                 all_tensors_satisfy([is_5d](const DataTensor& t) {
                                     return (IsStaticUnitUnpadded(t.X()) && IsStaticUnitUnpadded(t.Y()) &&
                                             (!is_5d || IsStaticUnitUnpadded(t.Z())) && IsStaticUnitUnpadded(t.Feature())) ||
                                            (!t.Batch().is_dynamic && t.Batch().v == 1);
                                 });

    CompileTimeVecAxisInfo info;
    if (!out.X().is_dynamic && out.X().v > 1) {
        info.axis_id = 0;
        info.channel = Tensor::DataChannelName::X;
        info.guaranteed = true;
        info.has_inner_tail = (out.X().v % 8 != 0);
        return info;
    }

    if (all_b_pitch_one) {
        info.axis_id = 3;
        info.channel = Tensor::DataChannelName::BATCH;
        info.guaranteed = true;
        info.has_inner_tail = (out.Batch().is_dynamic || out.Batch().v == 0 || out.Batch().v % 8 != 0);
        return info;
    }

    if (all_f_pitch_one) {
        info.axis_id = 2;
        info.channel = Tensor::DataChannelName::FEATURE;
        info.guaranteed = (!out.Feature().is_dynamic && out.Feature().v > 1);
        info.has_inner_tail = (!info.guaranteed || out.Feature().v % 8 != 0);
        return info;
    }

    if (all_y_pitch_one) {
        info.axis_id = 1;
        info.channel = Tensor::DataChannelName::Y;
        info.guaranteed = (!out.Y().is_dynamic && out.Y().v > 1);
        info.has_inner_tail = (!info.guaranteed || out.Y().v % 8 != 0);
        return info;
    }

    info.axis_id = 0;
    info.channel = Tensor::DataChannelName::X;
    info.guaranteed = false;
    info.has_inner_tail = true;
    return info;
}

}  // namespace

ParamsKey EltwiseKernel_vload8::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::UINT32);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::UINT32);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableDifferentTypes();
    k.EnableAllInputLayout();
    k.EnableAllOutputLayout();
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableEltwiseBroadcast();
    k.EnableDynamicShapesSupport();
    return k;
}

JitConstants EltwiseKernel_vload8::GetJitConstants(const eltwise_params& params) const {
    if (params.is_shape_agnostic) {
        return GetDynamicJitConstants(params);
    }
    return GetJitConstantsCommon(params, true);
}

JitConstants EltwiseKernel_vload8::GetDynamicJitConstants(const eltwise_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);
    const auto& out = params.outputs[0];
    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;
    const bool is_dynamic_crop = (params.operations.size() == 1 && params.operations[0].mode == EltwiseMode::ASSIGN);
    const auto compile_axis = AnalyzeCompileTimeVecAxis(params);

    jit.Merge(MakeTypeJitConstants(GetAccumulatorType(params), "ACCUMULATOR"));
    jit.Merge(MakeInputDeclsJitConstants(params, true));
    jit.AddConstant(MakeJitConstant("IS_DYNAMIC_VLOAD8", 1));
    jit.AddConstant(MakeJitConstant("HAS_INNER_TAIL", compile_axis.has_inner_tail ? 1 : 0));
    if (is_dynamic_crop) {
        jit.AddConstant(MakeJitConstant("IS_DYNAMIC_CROP", 1));
    }

    // Build runtime axis conditions matching SelectRuntimeVecAxis() exactly.
    auto build_axis_cond = [&](const std::string& base_cond,
                               const std::string& dim_suffix,
                               const std::string& pitch_suffix) -> std::string {
        std::string cond = "(" + base_cond;
        for (size_t i = 0; i < params.inputs.size(); ++i) {
            const std::string p = "INPUT" + toCodeString(i);
            cond += " && (" + p + dim_suffix + " == 1 || " + p + pitch_suffix + " == 1)";
        }
        for (const auto& fop : params.fused_ops) {
            for (size_t j = 0; j < fop.tensors.size(); ++j) {
                const std::string p = "FUSED_OP_" + toCodeString(fop.op_id) + "_INPUT" + toCodeString(j);
                cond += " && (" + p + dim_suffix + " == 1 || " + p + pitch_suffix + " == 1)";
            }
        }
        cond += ")";
        return cond;
    };

    const std::string z_unit_cond = is_5d ? " && OUTPUT_SIZE_Z == 1" : "";
    jit.AddConstant(MakeJitConstant(
        "VLOAD8_CAN_USE_B_AXIS",
        build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_SIZE_Y == 1" + z_unit_cond +
                            " && OUTPUT_FEATURE_NUM == 1 && OUTPUT_BATCH_PITCH == 1",
                        "_BATCH_NUM",
                        "_BATCH_PITCH")));
    jit.AddConstant(MakeJitConstant(
        "VLOAD8_CAN_USE_F_AXIS",
        build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_SIZE_Y == 1" + z_unit_cond + " && OUTPUT_FEATURE_PITCH == 1",
                        "_FEATURE_NUM",
                        "_FEATURE_PITCH")));
    jit.AddConstant(MakeJitConstant(
        "VLOAD8_CAN_USE_Y_AXIS",
        build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_Y_PITCH == 1", "_SIZE_Y", "_Y_PITCH")));

    // Per-input offset, broadcast flag, vector load, and scalar tail load declarations.
    std::string offset_decls;
    std::string vec_load_decls;
    std::string scalar_load_decls;
    const std::string bcast_idx_macro = is_5d ? "GET_BCAST_INDEX_5D_64" : "GET_BCAST_INDEX_4D_64";
    const std::string coords_str = is_5d ? "b, f, z, y, x" : "b, f, y, x";

    for (size_t i = 0; i < params.inputs.size(); ++i) {
        const std::string idx = toCodeString(i);
        const std::string p = "INPUT" + idx;
        const std::string crop_add = (is_dynamic_crop && i == 0) ? " + (size_t)(uint)runtime_offset" : "";

        offset_decls += "\\\n\tconst size_t in_off_" + idx + " = " + bcast_idx_macro + "(" + p + ", " + coords_str + ")" + crop_add + ";";
        offset_decls += "\\\n\tconst bool in_is_bcast_" + idx + " = (((vec_axis == 3u) ? (size_t)" + p +
                        "_BATCH_NUM : (vec_axis == 2u) ? (size_t)" + p + "_FEATURE_NUM : (vec_axis == 1u) ? (size_t)" + p +
                        "_SIZE_Y : (size_t)" + p + "_SIZE_X) == (size_t)1);";

        vec_load_decls += "\\\n\tconst MAKE_VECTOR_TYPE(" + p + "_TYPE, 8) raw_in_" + idx + " = in_is_bcast_" + idx +
                          " ? (MAKE_VECTOR_TYPE(" + p + "_TYPE, 8))(input" + idx + "[in_off_" + idx + "]) : vload8(0, input" + idx +
                          " + in_off_" + idx + ");";
        vec_load_decls += "\\\n\tconst MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) in_" + idx +
                          " = TO_TYPE(MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8), DECODE_" + p + "_COMPUTE_VECTOR_TYPE(raw_in_" + idx + ", 8));";

        if (compile_axis.has_inner_tail) {
            scalar_load_decls += "\\\n\tconst " + p + "_TYPE raw_in_s_" + idx + " = input" + idx + "[in_off_" + idx +
                                 " + (in_is_bcast_" + idx + " ? (size_t)0 : (size_t)lane)];";
            scalar_load_decls += "\\\n\tconst ACCUMULATOR_TYPE in_s_" + idx + " = TO_TYPE(ACCUMULATOR_TYPE, DECODE_" + p +
                                 "_COMPUTE_TYPE(raw_in_s_" + idx + "));";
        }
    }

    jit.AddConstant(MakeJitConstant("VLOAD_OFFSET_DECLS", offset_decls));
    jit.AddConstant(MakeJitConstant("VLOAD_DECLS", vec_load_decls));
    if (compile_axis.has_inner_tail) {
        jit.AddConstant(MakeJitConstant("SCALAR_LOAD_DECLS", scalar_load_decls));
    }

    // Bind operation inputs for vector and (optionally) scalar tail paths.
    for (size_t op_num = 0; op_num < params.operations.size(); ++op_num) {
        const std::string op_num_str = toCodeString(op_num);
        const auto& ew = params.operations[op_num];
        for (size_t input_idx = 0; input_idx < ew.inputs.size(); ++input_idx) {
            const auto& input = ew.inputs[input_idx];
            const std::string vec_name = "INPUT_" + op_num_str + "_" + toCodeString(input_idx);
            const std::string scalar_name = "INPUT_SCALAR_" + op_num_str + "_" + toCodeString(input_idx);
            switch (input.mode) {
                case EltwiseInputMode::SCALAR:
                    jit.AddConstant(MakeJitConstant(vec_name, input.scalar));
                    if (compile_axis.has_inner_tail) {
                        jit.AddConstant(MakeJitConstant(scalar_name, input.scalar));
                    }
                    break;
                case EltwiseInputMode::INPUT_BUFFER:
                    jit.AddConstant(MakeJitConstant(vec_name, "in_" + toCodeString(input.index)));
                    if (compile_axis.has_inner_tail) {
                        jit.AddConstant(MakeJitConstant(scalar_name, "in_s_" + toCodeString(input.index)));
                    }
                    break;
                case EltwiseInputMode::INTERMEDIATE_RESULTS_INDEX:
                    jit.AddConstant(MakeJitConstant(vec_name, "tmp" + toCodeString(input.tmpIndex)));
                    if (compile_axis.has_inner_tail) {
                        jit.AddConstant(MakeJitConstant(scalar_name, "tmp" + toCodeString(input.tmpIndex)));
                    }
                    break;
                default:
                    break;
            }
        }
    }

    jit.Merge(GetOperationsJitConstants(params, true));
    std::string do_eltwise;
    for (size_t op_num = 0; op_num < params.operations.size(); ++op_num) {
        do_eltwise += "\\\n\tOPERATION" + toCodeString(op_num) + ";";
    }
    do_eltwise += "\\\n\tres = tmp" + toCodeString(params.operations.size() - 1) + ";";
    jit.AddConstant(MakeJitConstant("DO_ELTWISE", do_eltwise));

    if (compile_axis.has_inner_tail) {
        jit.Merge(GetOperationsJitConstants(params, false, 1, "_SCALAR"));
        std::string do_eltwise_scalar;
        for (size_t op_num = 0; op_num < params.operations.size(); ++op_num) {
            do_eltwise_scalar += "\\\n\tOPERATION_SCALAR" + toCodeString(op_num) + ";";
        }
        do_eltwise_scalar += "\\\n\tres_s = tmp" + toCodeString(params.operations.size() - 1) + ";";
        jit.AddConstant(MakeJitConstant("DO_ELTWISE_SCALAR", do_eltwise_scalar));
    }

    jit.Merge(MakeActivationJitConstants(params.activations, GetAccumulatorType(params), "_TYPED"));

    if (!params.fused_ops.empty()) {
        const Datatype input_dt = GetAccumulatorType(params);
        const std::vector<std::string> idx_order_vec =
            is_5d ? std::vector<std::string>{"b", "f", "z", "y", "x"} : std::vector<std::string>{"b", "f", "y", "x"};
        const std::vector<std::string> idx_order_scalar =
            is_5d ? std::vector<std::string>{"sc_b", "sc_f", "sc_z", "sc_y", "sc_x"}
                  : std::vector<std::string>{"sc_b", "sc_f", "sc_y", "sc_x"};

        FusedOpsConfiguration conf_vec = {"_VEC",
                                          idx_order_vec,
                                          "res",
                                          input_dt,
                                          8,
                                          FusedOpsConfiguration::LoadType::LT_UNALIGNED,
                                          FusedOpsConfiguration::BoundaryCheck::ENABLED,
                                          FusedOpsConfiguration::IndexType::TENSOR_COORD,
                                          compile_axis.channel};
        FusedOpsConfiguration conf_scalar = {"_SCALAR",
                                             idx_order_scalar,
                                             "res_s",
                                             input_dt,
                                             1,
                                             FusedOpsConfiguration::LoadType::LT_UNALIGNED,
                                             FusedOpsConfiguration::BoundaryCheck::ENABLED,
                                             FusedOpsConfiguration::IndexType::TENSOR_COORD};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf_vec, conf_scalar}));

        bool has_any_fused_tensor = false;
        for (const auto& fop : params.fused_ops) {
            if (!fop.tensors.empty()) {
                has_any_fused_tensor = true;
                break;
            }
        }

        std::string fused_vec_cond = "1";
        if (has_any_fused_tensor) {
            fused_vec_cond = "(vec_axis == " + toCodeString(compile_axis.axis_id) + "u)";
            const std::string dim_macro = (compile_axis.axis_id == 3) ? "_BATCH_NUM" :
                                          (compile_axis.axis_id == 2) ? "_FEATURE_NUM" :
                                          (compile_axis.axis_id == 1) ? "_SIZE_Y" : "_SIZE_X";
            for (const auto& fop : params.fused_ops) {
                for (size_t j = 0; j < fop.tensors.size(); ++j) {
                    const auto& t = fop.tensors[j];
                    if (DataTensor::Extract(t.GetLayout(), compile_axis.channel, t.GetDims()).v != 1) {
                        const std::string tname = "FUSED_OP_" + toCodeString(fop.op_id) + "_INPUT" + toCodeString(j);
                        fused_vec_cond += " && ((size_t)" + tname + dim_macro + " >= inner_dim)";
                        fused_vec_cond += " && ((((size_t)(" + tname + "_GET_INDEX_SAFE(" + coords_str + "))) & (size_t)7) == (size_t)0)";
                    }
                }
            }
        }
        jit.AddConstant(MakeJitConstant("CAN_USE_FUSED_VEC", 1));
        jit.AddConstant(MakeJitConstant("FUSED_VEC_RUNTIME_COND", "(" + fused_vec_cond + ")"));
    }

    return jit;
}

std::string EltwiseKernel_vload8::GetVload8InputIndex(const eltwise_params& params, size_t input_idx) const {
    const auto& input = params.inputs[input_idx];
    const auto& output = params.outputs[0];
    if (params.is_shape_agnostic || !IsStaticFeatureBroadcast(input, output)) {
        return EltwiseKernelBase::GetVload8InputIndex(params, input_idx);
    }

    // The output is flattened as [batch][feature][y*x]. Ignore the output
    // feature coordinate and reuse the single input feature plane.
    const size_t feature_plane_vecs = output.Y().v * output.X().v / 8;
    const size_t output_batch_stride_vecs = output.Feature().v * feature_plane_vecs;
    return "((global_id / " + toCodeString(output_batch_stride_vecs) + ") * " + toCodeString(feature_plane_vecs) + " + (global_id % " +
           toCodeString(feature_plane_vecs) + "))";
}

bool EltwiseKernel_vload8::ValidateDynamic(const eltwise_params& ewParams) const {
    const auto& output = ewParams.outputs[0];
    const auto out_layout = output.GetLayout();
    if (out_layout != DataLayout::bfyx && out_layout != DataLayout::bfzyx) {
        DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
    }

    if (!IsDynamicVload8DataType(output.GetDType())) {
        DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
    }

    if (!ewParams.stride.empty() || !ewParams.updateInputIds.empty() ||
        (!ewParams.activations.empty() && !ewParams.fused_ops.empty())) {
        DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
    }

    if (IsUnsupportedModeForVecCode(ewParams)) {
        DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
    }

    bool has_int_input = false;
    bool has_fp_input = false;
    for (const auto& input : ewParams.inputs) {
        if (input.GetLayout() != out_layout || !IsDynamicVload8DataType(input.GetDType())) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        if (IsIntegerDataType(input.GetDType())) {
            has_int_input = true;
        } else {
            has_fp_input = true;
        }
    }

    const auto acc_dt = GetAccumulatorType(ewParams);
    if (!ewParams.activations.empty()) {
        if (ewParams.int8_quantization ||
            (acc_dt != Datatype::F16 && acc_dt != Datatype::F32) ||
            (output.GetDType() != Datatype::F16 && output.GetDType() != Datatype::F32)) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        for (const auto& input : ewParams.inputs) {
            if (input.GetDType() == Datatype::BF16) {
                DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
            }
        }
    }

    for (const auto& op : ewParams.operations) {
        if (op.mode == EltwiseMode::ASSIGN && (ewParams.operations.size() != 1 || ewParams.inputs.size() != 1)) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        if (op.mode == EltwiseMode::DIV && op.m_pythondiv && IsSignedIntegerDataType(acc_dt)) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        if ((op.mode == EltwiseMode::MIN || op.mode == EltwiseMode::MAX || op.mode == EltwiseMode::MODULU) &&
            has_int_input && has_fp_input) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        if ((op.mode == EltwiseMode::POW || op.mode == EltwiseMode::ATAN2 ||
             op.mode == EltwiseMode::SQRT || op.mode == EltwiseMode::RSQRT) &&
            IsIntegerDataType(acc_dt)) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        for (const auto& in : op.inputs) {
            if (in.mode != EltwiseInputMode::INPUT_BUFFER &&
                in.mode != EltwiseInputMode::SCALAR &&
                in.mode != EltwiseInputMode::INTERMEDIATE_RESULTS_INDEX) {
                DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
            }
        }
    }

    if (!ewParams.fused_ops.empty()) {
        if (output.GetDType() == Datatype::BF16) {
            DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
        }
        for (const auto& fop : ewParams.fused_ops) {
            if (fop.GetType() != KernelType::ACTIVATION && fop.GetType() != KernelType::ELTWISE) {
                DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
            }
            if (fop.GetType() == KernelType::ELTWISE) {
                auto p = fop.GetOpParams<eltwise_fuse_params>();
                if (!p) {
                    DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
                }
                const bool supported_fused_ew = (p->mode == EltwiseMode::ADD || p->mode == EltwiseMode::SUB ||
                                                 p->mode == EltwiseMode::MUL || p->mode == EltwiseMode::DIV);
                if (!supported_fused_ew || (p->mode == EltwiseMode::DIV && p->m_pythondiv)) {
                    DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
                }
            }
            for (const auto& ot : fop.output_tensors) {
                if (ot.GetDType() == Datatype::BF16 || !IsDynamicVload8DataType(ot.GetDType())) {
                    DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
                }
            }
            for (const auto& t : fop.tensors) {
                if (t.GetLayout() != out_layout || t.GetDType() == Datatype::BF16 || !IsDynamicVload8DataType(t.GetDType())) {
                    DO_NOT_USE_THIS_KERNEL(ewParams.layerID);
                }
            }
        }
    }

    return true;
}

bool EltwiseKernel_vload8::Validate(const Params& params) const {
    if (!EltwiseKernelBase::Validate(params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& ewParams = static_cast<const eltwise_params&>(params);

    if (ewParams.is_shape_agnostic) {
        return ValidateDynamic(ewParams);
    }

    const auto& output = ewParams.outputs[0];
    if (!IsStaticVload8DataType(output.GetDType())) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // Preserve static path behavior: only one activation can be fused and no mixed types/offsets/pitches.
    if (ewParams.fused_ops.size() > 1 || (!ewParams.activations.empty() && !ewParams.fused_ops.empty())) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }
    if (ewParams.fused_ops.size() == 1 && ewParams.fused_ops[0].GetType() != KernelType::ACTIVATION) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }
    if (output.GetFirstElementOffset() != 0 || output.PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    for (size_t i = 0; i < ewParams.inputs.size(); i++) {
        if (ewParams.inputs[i].GetDType() != output.GetDType() || ewParams.inputs[i].GetFirstElementOffset() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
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
    if ((ewParams.outputs[0].GetLayout() == DataLayout::b_fs_yx_fsv16 && ewParams.outputs[0].Feature().v % 16 != 0) ||
        (ewParams.outputs[0].GetLayout() == DataLayout::b_fs_yx_fsv32 && ewParams.outputs[0].Feature().v % 32 != 0) ||
        (ewParams.outputs[0].GetLayout() == DataLayout::b_fs_zyx_fsv16 && ewParams.outputs[0].Feature().v % 16 != 0) ||
        (ewParams.outputs[0].GetLayout() == DataLayout::b_fs_yx_fsv4 && ewParams.outputs[0].Feature().v % 8 != 0) ||
        ewParams.outputs[0].GetLayout() == DataLayout::fs_b_yx_fsv32 ||
        (ewParams.outputs[0].GetLayout() == DataLayout::bs_fs_yx_bsv32_fsv16 &&
         (ewParams.outputs[0].Feature().v % 16 != 0 || ewParams.outputs[0].Batch().v % 32 != 0)) ||
        (ewParams.outputs[0].GetLayout() == DataLayout::bs_fs_yx_bsv32_fsv32 &&
         (ewParams.outputs[0].Feature().v % 32 != 0 || ewParams.outputs[0].Batch().v % 32 != 0))) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const bool bSupportedCount = (output.LogicalSize() % 8) == 0;

    bool bCheckSizes = true;
    for (size_t i = 0; i < ewParams.inputs.size(); i++) {
        // Allow equal-sized inputs, scalars, or a plain bfyx input which differs
        // only by broadcasting feature=1 to the output feature count.
        const bool same_as_output = ewParams.inputs[i] == output;
        const bool scalar = ewParams.inputs[i].PhysicalSize() == 1;
        const bool feature_broadcast = IsStaticFeatureBroadcast(ewParams.inputs[i], output);
        if ((!same_as_output && !scalar && !feature_broadcast) || ewParams.inputs[i].PitchesDifferFromLogicalDims()) {
            bCheckSizes = false;
        }
    }

    // TODO: add support to this implementation when user requests input values updates
    bool bCheckUpdateInput = true;
    if (!ewParams.updateInputIds.empty()) {
        bCheckUpdateInput = false;
    }

    // TODO: add support for reading from output buffer and using its values in computation
    bool bCheckUseOutput = true;
    for (size_t op = 0; op < ewParams.operations.size(); op++) {
        for (size_t input_idx = 0; input_idx < ewParams.operations[op].inputs.size(); input_idx++) {
            if (ewParams.operations[op].inputs[input_idx].mode == EltwiseInputMode::OUTPUT_BUFFER) {
                bCheckUseOutput = false;
                break;
            }
        }
    }

    if (IsUnsupportedModeForVecCode(ewParams)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (!bCheckSizes || !bSupportedCount || !bCheckUpdateInput || !bCheckUseOutput) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    return true;
}

EltwiseKernelBase::DispatchData EltwiseKernel_vload8::SetDefault(const eltwise_params& params) const {
    DispatchData dispatchData;
    const auto& out = params.outputs[0];

    if (!params.is_shape_agnostic) {
        dispatchData.gws = {std::max(out.LogicalSize() / 8, static_cast<size_t>(1)), 1, 1};
        dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
        return dispatchData;
    }

    if (out.is_dynamic() || out.LogicalSize() == 0) {
        dispatchData.gws = {1, 1, 1};
        dispatchData.lws = {1, 1, 1};
        return dispatchData;
    }

    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;
    const int vec_axis = SelectRuntimeVecAxis(params);

    size_t inner_dim = 1;
    size_t gws1 = 1;
    size_t gws2 = 1;
    if (vec_axis == 3) {
        inner_dim = out.Batch().v;
        gws1 = 1;
        gws2 = 1;
    } else if (vec_axis == 2) {
        inner_dim = out.Feature().v;
        gws1 = out.Batch().v;
        gws2 = 1;
    } else if (vec_axis == 1) {
        inner_dim = out.Y().v;
        if (is_5d) {
            gws1 = out.Z().v;
            gws2 = out.Batch().v * out.Feature().v;
        } else {
            gws1 = out.Feature().v;
            gws2 = out.Batch().v;
        }
    } else {
        inner_dim = out.X().v;
        if (is_5d) {
            gws1 = out.Y().v * out.Z().v;
            gws2 = out.Batch().v * out.Feature().v;
        } else {
            gws1 = out.Y().v;
            gws2 = out.Batch().v * out.Feature().v;
        }
    }

    const size_t inner_vecs = std::max<size_t>(CeilDiv(inner_dim, static_cast<size_t>(8)), 1);
    const size_t max_wg = std::max<size_t>(std::min<size_t>(params.engineInfo.maxWorkGroupSize, 256), 1);

    size_t lws0 = 1;
    if (inner_vecs >= 256 && max_wg >= 256) {
        if (inner_vecs % 256 == 0) {
            lws0 = 256;
        } else if (inner_vecs % 128 == 0) {
            lws0 = 128;
        } else if (inner_vecs % 64 == 0) {
            lws0 = 64;
        } else {
            lws0 = 64;
        }
    } else if (inner_vecs >= 128 && max_wg >= 128) {
        lws0 = (inner_vecs % 128 == 0) ? 128 : 64;
    } else if (inner_vecs >= 64 && max_wg >= 64) {
        lws0 = (inner_vecs % 64 == 0) ? 64 : 32;
    } else if (inner_vecs >= 32 && max_wg >= 32) {
        lws0 = 32;
    } else if (inner_vecs >= 8 && max_wg >= 16) {
        lws0 = 16;
    } else {
        lws0 = std::min(inner_vecs, max_wg);
    }
    lws0 = std::max<size_t>(std::min(lws0, max_wg), 1);

    const size_t gws0 = Align(inner_vecs, lws0);

    auto pick_divisor = [](size_t gws_dim, size_t budget) -> size_t {
        if (budget <= 1 || gws_dim <= 1) {
            return 1;
        }
        static const size_t candidates[] = {256, 128, 64, 32, 16, 8, 4, 2, 1};
        for (size_t c : candidates) {
            if (c <= budget && (gws_dim % c == 0)) {
                return c;
            }
        }
        return 1;
    };

    const size_t lws1 = pick_divisor(gws1, max_wg / lws0);
    const size_t lws2 = pick_divisor(gws2, max_wg / (lws0 * lws1));

    dispatchData.gws = {gws0, gws1, gws2};
    dispatchData.lws = {lws0, lws1, lws2};
    return dispatchData;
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
        // Static path: move a single fused activation from fused_ops to activations.
        if (!newParams.is_shape_agnostic &&
            newParams.activations.empty() &&
            newParams.fused_ops.size() == 1 &&
            newParams.fused_ops[0].GetType() == KernelType::ACTIVATION) {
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
    const DispatchData dispatchData = SetDefault(newParams);

    auto& kernel = kd.kernels[0];
    kernel.params.workGroups.global = dispatchData.gws;
    kernel.params.workGroups.local = dispatchData.lws;
    kernel.code.kernelString = GetKernelString(kernelName, jit, entry_point, params.engineInfo, EXE_MODE_DEFAULT);

    if (newParams.is_shape_agnostic) {
        kernel.params.arguments = GetArgsDesc(static_cast<uint32_t>(newParams.inputs.size()),
                                              false,
                                              false,
                                              GetFusedPrimitiveInputsCount(params),
                                              1,
                                              true);
        if (newParams.operations.size() == 1 && newParams.operations[0].mode == EltwiseMode::ASSIGN) {
            kernel.params.arguments.push_back({ArgumentDescriptor::Types::SCALAR, 0});
            kernel_selector::ScalarDescriptor s;
            s.t = kernel_selector::ScalarDescriptor::Types::UINT32;
            s.v.u32 = 0;
            kernel.params.scalars.push_back(s);
        }
    } else {
        kernel.params.arguments = GetArgsDesc(static_cast<uint32_t>(newParams.inputs.size()), false, false);
    }

    return {kd};
}

KernelsPriority EltwiseKernel_vload8::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_8;
}
}  // namespace kernel_selector
