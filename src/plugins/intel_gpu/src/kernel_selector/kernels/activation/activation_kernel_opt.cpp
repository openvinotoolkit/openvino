// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "activation_kernel_opt.h"
#include "kernel_selector_utils.h"

#include <algorithm>
#include <string>
#include <vector>

namespace kernel_selector {

namespace {

bool IsDynamicOptDataType(Datatype dt) {
    return dt == Datatype::F16 || dt == Datatype::BF16 || dt == Datatype::F32 ||
           dt == Datatype::INT32 || dt == Datatype::INT8 || dt == Datatype::UINT8;
}

size_t GetDynamicVecSize(const activation_params& params) {
    const auto in_dt = params.inputs[0].GetDType();
    const auto out_dt = params.outputs[0].GetDType();
    if (in_dt == Datatype::F32 || in_dt == Datatype::INT32 ||
        out_dt == Datatype::F32 || out_dt == Datatype::INT32) {
        return 4;
    }
    return 8;
}

bool SupportsSubgroupBlockIOForType(const EngineInfo& info, Datatype dt) {
    switch (dt) {
        case Datatype::F32:
        case Datatype::INT32:
            return info.supports_intel_subgroups;
        case Datatype::F16:
        case Datatype::BF16:
            return info.supports_intel_subgroups_short;
        case Datatype::INT8:
        case Datatype::UINT8:
            return info.supports_intel_subgroups_char;
        default:
            return false;
    }
}

// Subgroup-pinned SIMD16 256-byte LSC block read/write + coalesced SoA path.
// Enabled for standalone dynamic activations (!fused_ops) when SIMD16 and the
// type-matching cl_intel_subgroups* extensions are supported by the device.
bool UseSubgroupBlockIO(const activation_params& params) {
    if (!params.is_shape_agnostic || !params.fused_ops.empty()) {
        return false;
    }
    const auto& info = params.engineInfo;
    if (!info.supports_intel_subgroups ||
        !info.supports_intel_required_subgroup_size ||
        info.maxWorkGroupSize < 16 ||
        std::find(info.supportedSimdSizes.begin(), info.supportedSimdSizes.end(), 16) == info.supportedSimdSizes.end()) {
        return false;
    }
    return SupportsSubgroupBlockIOForType(info, params.inputs[0].GetDType()) &&
           SupportsSubgroupBlockIOForType(info, params.outputs[0].GetDType());
}

bool IsStaticUnitUnpadded(const Tensor::Dim& d) {
    return !d.is_dynamic && d.v == 1 && !d.pad.is_dynamic && d.pad.Total() == 0;
}

// Runtime axis selection: 0 = X, 1 = Y, 2 = Z (5D only), 3 = FEATURE, 4 = BATCH.
// Must match ACT_CAN_USE_{B,F,Z,Y}_AXIS in activation_opt.cl exactly so model caching
// and runtime shape updates always agree with the compiled kernel.
int SelectRuntimeVecAxis(const activation_params& params) {
    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;

    auto all_fused_satisfy = [&](auto&& pred) -> bool {
        for (const auto& fop : params.fused_ops) {
            for (const auto& t : fop.tensors) {
                if (!pred(t)) {
                    return false;
                }
            }
        }
        return true;
    };

    const bool can_use_b =
        out.X().v == 1 && out.Y().v == 1 && (!is_5d || out.Z().v == 1) &&
        out.Feature().v == 1 && out.Batch().pitch == 1 &&
        (in.Batch().v == 1 || in.Batch().pitch == 1) &&
        all_fused_satisfy([](const DataTensor& t) { return t.Batch().v == 1 || t.Batch().pitch == 1; });
    if (can_use_b) {
        return 4;
    }

    const bool can_use_f =
        out.X().v == 1 && out.Y().v == 1 && (!is_5d || out.Z().v == 1) &&
        out.Feature().pitch == 1 &&
        (in.Feature().v == 1 || in.Feature().pitch == 1) &&
        all_fused_satisfy([](const DataTensor& t) { return t.Feature().v == 1 || t.Feature().pitch == 1; });
    if (can_use_f) {
        return 3;
    }

    if (is_5d) {
        const bool can_use_z =
            out.X().v == 1 && out.Y().v == 1 && out.Z().pitch == 1 &&
            (in.Z().v == 1 || in.Z().pitch == 1) &&
            all_fused_satisfy([](const DataTensor& t) { return t.Z().v == 1 || t.Z().pitch == 1; });
        if (can_use_z) {
            return 2;
        }
    }

    const bool can_use_y =
        out.X().v == 1 && out.Y().pitch == 1 &&
        (in.Y().v == 1 || in.Y().pitch == 1) &&
        all_fused_satisfy([](const DataTensor& t) { return t.Y().v == 1 || t.Y().pitch == 1; });
    if (can_use_y) {
        return 1;
    }

    return 0;
}

struct CompileTimeVecAxisInfo {
    int axis_id = 0;  // 0 = X, 1 = Y, 2 = Z (5D only), 3 = FEATURE, 4 = BATCH
    Tensor::DataChannelName channel = Tensor::DataChannelName::X;
    bool guaranteed = false;
    bool has_inner_tail = true;
};

CompileTimeVecAxisInfo AnalyzeCompileTimeVecAxis(const activation_params& params, size_t vec_size) {
    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;

    auto all_tensors_satisfy = [&](auto&& pred) -> bool {
        if (!pred(out) || !pred(in)) {
            return false;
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
    const bool all_z_pitch_one = is_5d && all_y_pitch_one && IsStaticUnitUnpadded(out.Y()) &&
                                 all_tensors_satisfy([](const DataTensor& t) {
                                     return (IsStaticUnitUnpadded(t.X()) && IsStaticUnitUnpadded(t.Y())) ||
                                            (!t.Z().is_dynamic && t.Z().v == 1);
                                 });
    const bool all_f_pitch_one = (is_5d ? (all_z_pitch_one && IsStaticUnitUnpadded(out.Z()))
                                        : (all_y_pitch_one && IsStaticUnitUnpadded(out.Y()))) &&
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
        info.has_inner_tail = (out.X().v % vec_size != 0);
        return info;
    }

    if (all_b_pitch_one) {
        info.axis_id = 4;
        info.channel = Tensor::DataChannelName::BATCH;
        info.guaranteed = true;
        info.has_inner_tail = (out.Batch().is_dynamic || out.Batch().v == 0 || out.Batch().v % vec_size != 0);
        return info;
    }

    if (all_f_pitch_one) {
        info.axis_id = 3;
        info.channel = Tensor::DataChannelName::FEATURE;
        info.guaranteed = (!out.Feature().is_dynamic && out.Feature().v > 1);
        info.has_inner_tail = (!info.guaranteed || out.Feature().v % vec_size != 0);
        return info;
    }

    if (all_z_pitch_one) {
        info.axis_id = 2;
        info.channel = Tensor::DataChannelName::Z;
        info.guaranteed = (!out.Z().is_dynamic && out.Z().v > 1);
        info.has_inner_tail = (!info.guaranteed || out.Z().v % vec_size != 0);
        return info;
    }

    if (all_y_pitch_one) {
        info.axis_id = 1;
        info.channel = Tensor::DataChannelName::Y;
        info.guaranteed = (!out.Y().is_dynamic && out.Y().v > 1);
        info.has_inner_tail = (!info.guaranteed || out.Y().v % vec_size != 0);
        return info;
    }

    info.axis_id = 0;
    info.channel = Tensor::DataChannelName::X;
    info.guaranteed = false;
    info.has_inner_tail = true;
    return info;
}

}  // namespace

ParamsKey ActivationKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableDifferentTypes();
    k.EnableAllInputLayout();
    k.EnableAllOutputLayout();
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDynamicShapesSupport();
    return k;
}

static size_t GetTotalSize(const activation_params& params) {
    const auto input = params.inputs[0];
    size_t totalSize = input.LogicalSize();
    switch (params.inputs[0].GetLayout()) {
        case DataLayout::b_fs_yx_fsv4:
            totalSize = (totalSize / input.Feature().v) * Align(input.Feature().v, 4);
            break;
        case DataLayout::b_fs_yx_fsv16:
        case DataLayout::b_fs_zyx_fsv16:
            totalSize = (totalSize / input.Feature().v) * Align(input.Feature().v, 16);
            break;
        case DataLayout::b_fs_yx_fsv32:
        case DataLayout::b_fs_zyx_fsv32:
        case DataLayout::fs_b_yx_fsv32:
            totalSize = (totalSize / input.Feature().v) * Align(input.Feature().v, 32);
            break;
        case DataLayout::bs_fs_zyx_bsv16_fsv16:
        case DataLayout::bs_fs_yx_bsv16_fsv16:
            totalSize = (totalSize / (input.Feature().v * input.Batch().v)) * Align(input.Feature().v, 16) * Align(input.Batch().v, 16);
            break;
        default: break;
    }
    return totalSize;
}

ActivationKernelOpt::Parent::DispatchData ActivationKernelOpt::SetDefault(const activation_params& params) const {
    if (!params.is_shape_agnostic) {
        auto dispatchData = Parent::SetDefault(params);

        dispatchData.gws = { GetTotalSize(params) / NUM_COLS_WI, 1, 1 };
        dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);

        return dispatchData;
    }

    DispatchData dispatchData;
    const auto& out = params.outputs[0];
    if (out.is_dynamic() || out.LogicalSize() == 0) {
        dispatchData.gws = {1, 1, 1};
        dispatchData.lws = {1, 1, 1};
        return dispatchData;
    }

    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;
    const size_t vec_size = GetDynamicVecSize(params);
    const int vec_axis = SelectRuntimeVecAxis(params);

    size_t inner_dim = 1;
    size_t gws1 = 1;
    size_t gws2 = 1;
    if (vec_axis == 4) {
        inner_dim = out.Batch().v;
        gws1 = 1;
        gws2 = 1;
    } else if (vec_axis == 3) {
        inner_dim = out.Feature().v;
        gws1 = out.Batch().v;
        gws2 = 1;
    } else if (vec_axis == 2) {
        inner_dim = out.Z().v;
        gws1 = out.Feature().v;
        gws2 = out.Batch().v;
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

    const size_t inner_vecs = std::max<size_t>(CeilDiv(inner_dim, vec_size), 1);
    const size_t total_vecs = inner_vecs * gws1 * gws2;
    const size_t cu_count = std::max<size_t>(params.engineInfo.computeUnitsCount, 16);
    const size_t target_wgs = std::max<size_t>(cu_count / 4, 32);
    const bool use_sg_block_io = UseSubgroupBlockIO(params);

    auto pick_divisor = [](size_t gws_dim, size_t budget) -> size_t {
        if (budget <= 1 || gws_dim <= 1) {
            return 1;
        }
        static const size_t candidates[] = {128, 64, 32, 16, 8, 4, 2, 1};
        for (size_t c : candidates) {
            if (c <= budget && (gws_dim % c == 0)) {
                return c;
            }
        }
        return 1;
    };

    if (use_sg_block_io) {
        // Subgroup-pinned SIMD16 path: lws0 MUST be a multiple of 16 so all 16 lanes
        // in every subgroup share uniform outer coordinates (gid1, gid2).
        // Cap WG size at 128 (8 SIMD16 subgroups = 1 SG/EU on 8-EU Xe cores) and scale
        // down on small/decode shapes so work distributes across all Xe cores.
        const size_t cap_wg = std::min<size_t>((params.engineInfo.maxWorkGroupSize / 16) * 16, 128);
        size_t adaptive_wg = 16;
        const size_t raw_wg = total_vecs / target_wgs;
        for (size_t c : {size_t{128}, size_t{64}, size_t{32}, size_t{16}}) {
            if (c <= cap_wg && raw_wg >= c) {
                adaptive_wg = c;
                break;
            }
        }

        size_t lws0 = 16;
        if (inner_vecs >= 128 && adaptive_wg >= 128) {
            lws0 = (inner_vecs % 128 == 0) ? 128 : 64;
        } else if (inner_vecs >= 64 && adaptive_wg >= 64) {
            lws0 = (inner_vecs % 64 == 0) ? 64 : 32;
        } else if (inner_vecs >= 32 && adaptive_wg >= 32) {
            lws0 = (inner_vecs % 32 == 0) ? 32 : 16;
        } else {
            lws0 = 16;
        }
        lws0 = std::min(lws0, cap_wg);

        const size_t gws0 = Align(inner_vecs, lws0);
        const size_t lws1 = pick_divisor(gws1, adaptive_wg / lws0);
        const size_t lws2 = pick_divisor(gws2, adaptive_wg / (lws0 * lws1));

        dispatchData.gws = {gws0, gws1, gws2};
        dispatchData.lws = {lws0, lws1, lws2};
        return dispatchData;
    }

    const size_t max_wg = std::max<size_t>(std::min<size_t>(params.engineInfo.maxWorkGroupSize, 128), 1);
    size_t adaptive_wg = std::min<size_t>(16, max_wg);
    const size_t raw_wg = total_vecs / target_wgs;
    for (size_t c : {size_t{128}, size_t{64}, size_t{32}, size_t{16}}) {
        if (c <= max_wg && raw_wg >= c) {
            adaptive_wg = c;
            break;
        }
    }

    size_t lws0 = 1;
    if (inner_vecs >= 128 && adaptive_wg >= 128) {
        lws0 = (inner_vecs % 128 == 0) ? 128 : 64;
    } else if (inner_vecs >= 64 && adaptive_wg >= 64) {
        lws0 = (inner_vecs % 64 == 0) ? 64 : 32;
    } else if (inner_vecs >= 32 && adaptive_wg >= 32) {
        lws0 = 32;
    } else if (inner_vecs >= 16 && adaptive_wg >= 16) {
        lws0 = 16;
    } else {
        lws0 = std::min(inner_vecs, adaptive_wg);
    }
    lws0 = std::max<size_t>(std::min(lws0, adaptive_wg), 1);

    const size_t gws0 = Align(inner_vecs, lws0);
    const size_t lws1 = pick_divisor(gws1, adaptive_wg / lws0);
    const size_t lws2 = pick_divisor(gws2, adaptive_wg / (lws0 * lws1));

    dispatchData.gws = {gws0, gws1, gws2};
    dispatchData.lws = {lws0, lws1, lws2};
    return dispatchData;
}

KernelsPriority ActivationKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_6;
}

bool ActivationKernelOpt::ValidateDynamic(const activation_params& params) const {
    if (params.inputs.empty() || params.outputs.empty() || params.activations.empty()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // Parameterized activations (e.g., PReLU with slope buffer) are handled by ActivationKernelRef.
    if (!params.inputActivationParams.empty()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& input = params.inputs[0];
    const auto& output = params.outputs[0];
    const auto out_layout = output.GetLayout();
    if (out_layout != DataLayout::bfyx && out_layout != DataLayout::bfzyx) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (input.GetLayout() != out_layout || input.GetDims().size() != output.GetDims().size()) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto input_dt = input.GetDType();
    const auto output_dt = output.GetDType();
    if (!IsDynamicOptDataType(input_dt) || !IsDynamicOptDataType(output_dt)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (input_dt == Datatype::INT8 || input_dt == Datatype::INT32) {
        for (const auto& act : params.activations) {
            if (act.function == ActivationFunction::ABS) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        }
    }

    if (!params.fused_ops.empty()) {
        if (input_dt == Datatype::BF16 || output_dt == Datatype::BF16) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        for (const auto& fop : params.fused_ops) {
            if (fop.GetType() != KernelType::ACTIVATION && fop.GetType() != KernelType::QUANTIZE) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
            if (fop.GetType() == KernelType::ACTIVATION) {
                auto act_p = fop.GetOpParams<activation_fuse_params>();
                if (!act_p) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
                if (act_p->param.function == ActivationFunction::ABS &&
                    (input_dt == Datatype::INT8 || input_dt == Datatype::INT32)) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
            for (const auto& ot : fop.output_tensors) {
                if (ot.GetDType() == Datatype::BF16 || !IsDynamicOptDataType(ot.GetDType())) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
            for (const auto& t : fop.tensors) {
                if (t.GetLayout() != out_layout || t.GetDType() == Datatype::BF16 || !IsDynamicOptDataType(t.GetDType())) {
                    DO_NOT_USE_THIS_KERNEL(params.layerID);
                }
            }
        }
    }

    return true;
}

bool ActivationKernelOpt::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const activation_params& params = static_cast<const activation_params&>(p);

    if (params.is_shape_agnostic) {
        return ValidateDynamic(params);
    }

    // Preserve exact legacy static path selection (static path does not support padded pitches).
    if (params.inputs[0].PitchesDifferFromLogicalDims() ||
        params.outputs[0].PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto totalSize = GetTotalSize(params);
    if ((totalSize % NUM_COLS_WI) != 0 ||
        (params.inputs[0].GetFirstElementOffset() % NUM_COLS_WI) != 0 ||
        (params.outputs[0].GetFirstElementOffset() % NUM_COLS_WI) != 0) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (params.outputs[0].GetDims().size() > 5) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (params.outputs[0].GetLayout() != params.inputs[0].GetLayout()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (!params.fused_ops.empty() &&
        (params.outputs[0].GetLayout() != DataLayout::bfyx && params.outputs[0].GetLayout() != DataLayout::bfzyx)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    auto input_dt = params.inputs[0].GetDType();
    if (input_dt == Datatype::INT8 || input_dt == Datatype::INT32) {
        for (auto act : params.activations) {
            if (act.function == ActivationFunction::ABS) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
        }
    }

    return true;
}

JitConstants ActivationKernelOpt::GetDynamicJitConstants(const activation_params& params, DispatchData dispatchData) const {
    auto jit = ActivationKernelBase::GetJitConstants(params, dispatchData);
    const auto& out = params.outputs[0];
    const auto input_dt = params.inputs[0].GetDType();
    const bool is_5d = DataTensor::ChannelsCount(out.GetLayout()) == 5;
    const size_t vec_size = GetDynamicVecSize(params);
    const bool use_sg_block_io = UseSubgroupBlockIO(params);
    const size_t chunk_elems = use_sg_block_io ? (16 * vec_size) : vec_size;
    const auto compile_axis = AnalyzeCompileTimeVecAxis(params, chunk_elems);

    jit.AddConstant(MakeJitConstant("IS_DYNAMIC_OPT", 1));
    jit.AddConstant(MakeJitConstant("USE_SUBGROUP_BLOCK_IO", use_sg_block_io ? 1 : 0));
    jit.AddConstant(MakeJitConstant("VEC_SIZE", vec_size));
    jit.AddConstant(MakeJitConstant("HAS_INNER_TAIL", compile_axis.has_inner_tail ? 1 : 0));

    // Build runtime axis conditions matching SelectRuntimeVecAxis() exactly.
    auto build_axis_cond = [&](const std::string& base_cond,
                               const std::string& dim_suffix,
                               const std::string& pitch_suffix) -> std::string {
        std::string cond = "(" + base_cond;
        cond += " && (INPUT0" + dim_suffix + " == 1 || INPUT0" + pitch_suffix + " == 1)";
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
        "ACT_CAN_USE_B_AXIS",
        build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_SIZE_Y == 1" + z_unit_cond +
                            " && OUTPUT_FEATURE_NUM == 1 && OUTPUT_BATCH_PITCH == 1",
                        "_BATCH_NUM",
                        "_BATCH_PITCH")));
    jit.AddConstant(MakeJitConstant(
        "ACT_CAN_USE_F_AXIS",
        build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_SIZE_Y == 1" + z_unit_cond + " && OUTPUT_FEATURE_PITCH == 1",
                        "_FEATURE_NUM",
                        "_FEATURE_PITCH")));
    if (is_5d) {
        jit.AddConstant(MakeJitConstant(
            "ACT_CAN_USE_Z_AXIS",
            build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_SIZE_Y == 1 && OUTPUT_Z_PITCH == 1",
                            "_SIZE_Z",
                            "_Z_PITCH")));
    }
    jit.AddConstant(MakeJitConstant(
        "ACT_CAN_USE_Y_AXIS",
        build_axis_cond("OUTPUT_SIZE_X == 1 && OUTPUT_Y_PITCH == 1", "_SIZE_Y", "_Y_PITCH")));

    if (!params.fused_ops.empty()) {
        const std::vector<std::string> idx_order_vec =
            is_5d ? std::vector<std::string>{"b", "f", "z", "y", "x"} : std::vector<std::string>{"b", "f", "y", "x"};
        const std::vector<std::string> idx_order_scalar =
            is_5d ? std::vector<std::string>{"sc_b", "sc_f", "sc_z", "sc_y", "sc_x"}
                  : std::vector<std::string>{"sc_b", "sc_f", "sc_y", "sc_x"};

        FusedOpsConfiguration conf_vec = {"_VEC",
                                          idx_order_vec,
                                          "v",
                                          input_dt,
                                          vec_size,
                                          FusedOpsConfiguration::LoadType::LT_UNALIGNED,
                                          FusedOpsConfiguration::BoundaryCheck::ENABLED,
                                          FusedOpsConfiguration::IndexType::TENSOR_COORD,
                                          compile_axis.channel};
        FusedOpsConfiguration conf_scalar = {"_SCALAR",
                                             idx_order_scalar,
                                             "v_s",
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
            const std::string coords_str = is_5d ? "b, f, z, y, x" : "b, f, y, x";
            const std::string dim_macro = (compile_axis.axis_id == 4) ? "_BATCH_NUM" :
                                          (compile_axis.axis_id == 3) ? "_FEATURE_NUM" :
                                          (compile_axis.axis_id == 2) ? "_SIZE_Z" :
                                          (compile_axis.axis_id == 1) ? "_SIZE_Y" : "_SIZE_X";
            fused_vec_cond = "(vec_axis == " + toCodeString(compile_axis.axis_id) + "u)";
            for (const auto& fop : params.fused_ops) {
                for (size_t j = 0; j < fop.tensors.size(); ++j) {
                    const auto& t = fop.tensors[j];
                    if (DataTensor::Extract(t.GetLayout(), compile_axis.channel, t.GetDims()).v != 1) {
                        const std::string tname = "FUSED_OP_" + toCodeString(fop.op_id) + "_INPUT" + toCodeString(j);
                        fused_vec_cond += " && ((size_t)" + tname + dim_macro + " >= inner_dim)";
                        fused_vec_cond += " && ((((size_t)(" + tname + "_GET_INDEX_SAFE(" + coords_str + "))) & (size_t)" +
                                          toCodeString(vec_size - 1) + ") == (size_t)0)";
                    }
                }
            }
        }
        jit.AddConstant(MakeJitConstant("CAN_USE_FUSED_VEC", 1));
        jit.AddConstant(MakeJitConstant("FUSED_VEC_RUNTIME_COND", "(" + fused_vec_cond + ")"));
    }

    jit.Merge(MakeActivationJitConstants(params.activations, GetComputeDatatype(input_dt), "_KERNEL"));

    return jit;
}

JitConstants ActivationKernelOpt::GetJitConstants(const activation_params& params, DispatchData dispatchData) const {
    if (params.is_shape_agnostic) {
        return GetDynamicJitConstants(params, dispatchData);
    }

    auto jit = ActivationKernelBase::GetJitConstants(params, dispatchData);
    auto input_dt = params.inputs[0].GetDType();

    jit.AddConstant(MakeJitConstant("NUM_COLS_WI", NUM_COLS_WI));
    if (!params.fused_ops.empty()) {
        bool can_use_vector = params.inputs[0].X().v % 4 == 0;
        jit.AddConstant(MakeJitConstant("CAN_USE_VECTOR", can_use_vector));

        std::vector<std::string> idx_order;

        if (can_use_vector) {
            if (params.inputs[0].GetDims().size() <= 4) {
                idx_order = {"x / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_FEATURE_NUM)",
                             "x / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y) % OUTPUT_FEATURE_NUM",
                             "x / OUTPUT_SIZE_X % OUTPUT_SIZE_Y",
                             "x % OUTPUT_SIZE_X"};
            } else if (params.inputs[0].GetDims().size() == 5) {
                idx_order = {"x / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z* OUTPUT_FEATURE_NUM)",
                             "x / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z) % OUTPUT_FEATURE_NUM",
                             "x / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y) % OUTPUT_SIZE_Z",
                             "x / OUTPUT_SIZE_X % OUTPUT_SIZE_Y",
                             "x % OUTPUT_SIZE_X"};
            }
        } else {
            if (params.inputs[0].GetDims().size() <= 4) {
                idx_order = {"(x + i) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_FEATURE_NUM)",
                             "(x + i) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y) % OUTPUT_FEATURE_NUM",
                             "(x + i) / OUTPUT_SIZE_X % OUTPUT_SIZE_Y",
                             "(x + i) % OUTPUT_SIZE_X"};
            } else if (params.inputs[0].GetDims().size() == 5) {
                idx_order = {"(x + i) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z* OUTPUT_FEATURE_NUM)",
                             "(x + i) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z) % OUTPUT_FEATURE_NUM",
                             "(x + i) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y) % OUTPUT_SIZE_Z",
                             "(x + i) / OUTPUT_SIZE_X % OUTPUT_SIZE_Y",
                             "(x + i) % OUTPUT_SIZE_X"};
            }
        }
        FusedOpsConfiguration conf_vector = {"_VECTOR",
                                             idx_order,
                                             "v",
                                             input_dt,
                                             4,
                                             LoadType::LT_UNALIGNED,
                                             BoundaryCheck::DISABLED,
                                             IndexType::TENSOR_COORD,
                                             Tensor::DataChannelName::X};
        FusedOpsConfiguration conf_scalar = {"_SCALAR",
                                             idx_order,
                                             "v[i]",
                                             input_dt,
                                             1,
                                             LoadType::LT_UNALIGNED,
                                             BoundaryCheck::DISABLED,
                                             IndexType::TENSOR_COORD};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf_vector, conf_scalar}));
    }
    jit.Merge(MakeActivationJitConstants(params.activations, GetComputeDatatype(input_dt), "_KERNEL"));

    return jit;
}

KernelsData ActivationKernelOpt::GetKernelsData(const Params& params) const {
    return GetCommonKernelsData(params);
}
}  // namespace kernel_selector
