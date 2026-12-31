// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_kernel_gemv.h"
#include "fully_connected_kernel_bf_tiled.h"

#include <limits>

#include "common_types.h"
#include "kernel_selector_utils.h"
#include "swiglu/swiglu_kernel_base.h"

using namespace kernel_selector::fc_kernel_bf_tiled_utils;
static constexpr size_t simd = 16;

namespace kernel_selector {
ParamsKey FullyConnected_GEMV::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableInputWeightsType(WeightsType::INT4);
    k.EnableInputWeightsType(WeightsType::UINT4);
    k.EnableInputLayout(DataLayout::bf);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bf);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableBiasPerOutput();
    k.EnableNonBiasTerm();
    k.EnableTensorOffset();
    k.EnableDifferentInputWeightsTypes();
    k.EnableDynamicShapesSupport();
    k.EnableWeightsCompression();
    k.EnableBatching();
    k.EnableBiasPerFeature();
    k.EnableDifferentTypes();

    return k;
}

DeviceFeaturesKey FullyConnected_GEMV::get_required_device_features_key(const Params& params) const {
    auto k = get_common_subgroups_device_features_key(params);
    k.requires_subgroup_broadcast();
    k.requires_blocked_read_write();
    k.requires_blocked_read_write_char();
    k.requires_blocked_read_write_short();

    return k;
}

namespace {
// Weights layout the GEMV kernel runs with (the layout weights are reordered to, or the given blocked layout).
WeightsLayout get_gemv_weights_layout(const fully_connected_params& fc_params) {
    auto output_f = get_output_aligned_bf_size(fc_params, false).second;

    WeightsLayout weights_layout = WeightsLayout::os_iyx_osv16;
    if (is_swiglu_fused(fc_params)) {
        weights_layout = WeightsLayout::os_is_yx_osv32_isv2;
    } else if (fc_params.compressed && fc_params.inputs[0].GetDType() == Datatype::F16 &&
               (fc_params.weights.GetLayout() == WeightsLayout::oiyx || fc_params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) &&
               (fc_params.weights.GetDType() == WeightsType::INT4 || fc_params.weights.GetDType() == WeightsType::UINT4) &&
               is_weight_horizontal(fc_params, output_f)) {
        // Large N + small K case (horizontal weight) to use osv64_isv2
        weights_layout = WeightsLayout::os_is_yx_osv64_isv2;
    } else if (fc_params.compressed && fc_params.inputs[0].GetDType() == Datatype::F16 &&
               (fc_params.weights.GetDType() == WeightsType::INT4 || fc_params.weights.GetDType() == WeightsType::UINT4) &&
               (fc_params.weights.GetLayout() == WeightsLayout::oiyx || fc_params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) &&
               is_weight_vertical(fc_params, output_f)) {
        // Large K + Small N case (vertical weight)  to use osv16
        weights_layout = WeightsLayout::os_iyx_osv16;
    } else if (fc_params.compressed &&
               fc_params.inputs[0].GetDType() == Datatype::F16
               // ioyx => os_is_yx_osv32_isv2 is not supported yet
               && (fc_params.weights.GetLayout() == WeightsLayout::oiyx || fc_params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) &&
               (fc_params.weights.GetDType() == WeightsType::INT4 || fc_params.weights.GetDType() == WeightsType::UINT4)) {
        weights_layout = WeightsLayout::os_iyx_osv16;
    }

    if ((fc_params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) || (fc_params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) ||
        (fc_params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2)) {
        weights_layout = fc_params.weights.GetLayout();
    }

    return weights_layout;
}

// Dispatch: GWS = {OFM / ofm_per_work_item, 1, 16}, LWS = {16, 1, 16}. Shared by Validate and SetDefault.
constexpr size_t gemv_lws[3] = {16, 1, 16};

size_t get_ofm_per_work_item(WeightsLayout wl) {
    switch (wl) {
    case WeightsLayout::os_is_yx_osv32_isv2:
        return 2;
    case WeightsLayout::os_is_yx_osv64_isv2:
        return 4;
    default:
        return 1;
    }
}
}  // namespace

bool FullyConnected_GEMV::Validate(const Params& params) const {
    if (!Parent::Validate(params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& fc_params = static_cast<const fully_connected_params&>(params);
    const auto& input = fc_params.inputs[0];
    const auto& output = fc_params.outputs[0];
    const auto& weights = fc_params.weights;

    if (!fc_params.compressed) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }
    const size_t scale_group_size = weights.IFM().v / fc_params.decompression_scale.Feature().v;
    if (scale_group_size == 0 || scale_group_size % 16 != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // Data type re-check: only support f16:int4:f16
    if (input.GetDType() != Datatype::F16 || (output.GetDType() != Datatype::F16 && output.GetDType() != Datatype::F32) ||
        (weights.GetDType() != WeightsType::INT4 && weights.GetDType() != WeightsType::UINT4)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // Only support vector data as input, the data size should be aligned by 16 elements
    auto input_size = get_input_bf_size(fc_params);
    if (input_size.first > 1 || input_size.second == 0 || input_size.second % 16 != 0 || weights.IFM().v % 16 != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (is_swiglu_fused(fc_params)) {
        // fully_connected_gpu_gemv.cl rejects DECOMPRESSION_GROUP_SIZE_SRC < 32 and indexes non-scalar
        // zero points using the scale-group index, so fall back when those assumptions do not hold.
        if (scale_group_size < 32) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (fc_params.has_decompression_zp && !fc_params.scalar_zp &&
            fc_params.decompression_zero_point.Feature().v != fc_params.decompression_scale.Feature().v) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        const auto swiglu_p = fc_params.fused_ops[0].GetOpParams<swiglu_fuse_params>();
        if (!swiglu_p || swiglu_p->glu_stride == 0 || swiglu_p->glu_stride * 2 != weights.OFM().v || swiglu_p->glu_stride % 32 != 0 ||
            swiglu_p->gate_idx > 1 || !fc_params.bias.empty() ||
            swiglu_p->clamp_min != std::numeric_limits<float>::lowest() ||
            swiglu_p->clamp_max != std::numeric_limits<float>::max() ||
            swiglu_p->swish_beta != 1.0F || swiglu_p->up_add_val != 0.0F || swiglu_p->scale_factor > 0.0F) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        const auto out_bf = get_output_aligned_bf_size(fc_params, false);
        if (out_bf.second != swiglu_p->glu_stride) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (get_gemv_weights_layout(fc_params) != WeightsLayout::os_is_yx_osv32_isv2) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    // GWS[0] = OFM / ofm_per_work_item must be exact and divisible by LWS[0].
    const size_t ofm_per_work_item = get_ofm_per_work_item(get_gemv_weights_layout(fc_params));
    if (weights.OFM().v % (ofm_per_work_item * gemv_lws[0]) != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (input.GetLayout() == DataLayout::bfyx) {
        // Padding on input is not supported.
        if (input.X().pad.Total() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (input.Y().pad.Total() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    // We don't support 4d output
    if (fc_params.outputs[0].GetLayout() == DataLayout::bfyx && fc_params.outputs[0].X().v > 1) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    return true;
}

FullyConnected_GEMV::DispatchData FullyConnected_GEMV::SetDefault(const fully_connected_params& params, int /*autoTuneIndex*/, int /*kernel_number*/) const {
    auto dispatchData = Parent::SetDefault(params);

    const size_t dispatch_ofm = is_swiglu_fused(params) ? params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->glu_stride : params.weights.OFM().v;
    dispatchData.gws = {dispatch_ofm / get_ofm_per_work_item(get_gemv_weights_layout(params)), 1, gemv_lws[2]};
    dispatchData.lws = {gemv_lws[0], gemv_lws[1], gemv_lws[2]};

    return dispatchData;
}

KernelsPriority FullyConnected_GEMV::GetKernelsPriority(const Params& params) const {
    const auto& fc_params = static_cast<const fully_connected_params&>(params);

    auto priority = FORCE_PRIORITY_9;
    if (!params.is_shape_agnostic) {
        auto output_size = get_output_aligned_bf_size(fc_params, false);
        if (output_size.first == 1 && output_size.second % 16 == 0) {
            priority = FORCE_PRIORITY_2;
        }
    }
    return priority;
}

JitConstants FullyConnected_GEMV::GetJitConstants(const fully_connected_params& params,
                                                  const FullyConnectedKernelBase::DispatchData& dispatchData) const {
    JitConstants jit = Parent::GetJitConstants(params, dispatchData);

    if (is_swiglu_fused(params)) {
        auto split_length = params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->glu_stride;
        auto gate_idx = params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->gate_idx;
        jit.AddConstant(MakeJitConstant("SWIGLU_LENGTH", split_length));
        jit.AddConstant(MakeJitConstant("SWIGLU_SPLIT_TO_GLU_IDX", gate_idx));
    }

    if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 0));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 1));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 2));
    } else {
        OPENVINO_THROW("GEMV doesn't support this weights layout: ", params.weights.GetLayout());
    }

    if (params.weights.GetDType() == WeightsType::UINT4) {
        jit.AddConstant(MakeJitConstant("WEI_UINT4", 1));
    } else if (params.weights.GetDType() == WeightsType::INT4) {
        jit.AddConstant(MakeJitConstant("WEI_UINT4", 0));
    } else {
        OPENVINO_THROW("GEMV only support INT4 and UINT4, doesn't support ", static_cast<size_t>(params.weights.GetDType()));
    }

    jit.AddConstant(MakeJitConstant("SIMD", simd));
    jit.AddConstant(MakeJitConstant("WEIGHTS_K", params.weights.IFM().v));
    jit.AddConstant(MakeJitConstant("WEIGHTS_N", params.weights.OFM().v));

    auto activation_dt = GetActivationType(params);
    // Activation is computed in F32, so we need to convert it to F32
    if (activation_dt == Datatype::F16) {
        activation_dt = Datatype::F32;
    }
    jit.Merge(MakeTypeJitConstants(activation_dt, "ACTIVATION"));
    jit.Merge(MakeActivationJitConstants(params.activations, activation_dt, "_TYPED"));

    if (!params.fused_ops.empty() && !is_swiglu_fused(params)) {
        const std::string n_idx = params.weights.GetLayout() == WeightsLayout::os_iyx_osv16 ? "(cur_n + i)" : "(cur_n + 16 * i)";
        // A 3D FC output stays bfyx with N in y, a 2D one is flattened to bf with N in f (as in the bf_tiled kernel).
        // Fused operands are addressed by these indices, so N must be passed in the matching dimension.
        std::vector<std::string> idx_order = {"0", "0", n_idx, "0"};
        if (params.outputs[0].GetLayout() != DataLayout::bfyx) {
            idx_order = {"0", n_idx, "0", "0"};
        }
        FusedOpsConfiguration conf_vec = {"_VEC", idx_order, "sum_value[i]", activation_dt, 1};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf_vec}));
    }
    return jit;
}

KernelsData FullyConnected_GEMV::GetTunedKernelsDataByIndex(const Params& params, const int autoTuneIndex) const {
    const auto& fc_params = static_cast<const fully_connected_params&>(params);
    WeightsLayout weights_layout = get_gemv_weights_layout(fc_params);

    KernelsData kernels_data;
    kernels_data = GetCommonKernelsData(params,
                                        fc_params.inputs[0].GetLayout(),
                                        weights_layout,
                                        EXE_MODE_DEFAULT,
                                        autoTuneIndex,
                                        0);
    return kernels_data;
}

KernelsData FullyConnected_GEMV::GetKernelsData(const Params& params) const {
    KernelsData res = {};
    KernelsData kds = GetTunedKernelsDataByIndex(params, -1);
    if (!kds.empty()) {
        res.emplace_back(kds[0]);
    }

    return res;
}

}  // namespace kernel_selector
