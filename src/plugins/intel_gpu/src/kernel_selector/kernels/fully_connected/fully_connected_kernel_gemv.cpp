// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_kernel_gemv.h"
#include "fully_connected_kernel_bf_tiled.h"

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
    k.EnableInputWeightsType(WeightsType::INT8);
    k.EnableInputWeightsType(WeightsType::UINT8);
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
    const auto& fc_params = static_cast<const fully_connected_params&>(params);
    const auto wt = fc_params.weights.GetDType();
    if (wt == WeightsType::INT8 || wt == WeightsType::UINT8) {
        k.requires_subgroup_reduce();
    }
    k.requires_blocked_read_write();
    k.requires_blocked_read_write_char();
    k.requires_blocked_read_write_short();

    return k;
}

namespace {
// Weights layout the GEMV kernel runs with (the layout weights are reordered to, or the given blocked layout).
WeightsLayout get_gemv_weights_layout(const fully_connected_params& fc_params) {
    auto output_f = get_output_aligned_bf_size(fc_params, false).second;

    // INT8/UINT8 GEMV runs in the zero-reorder os_iyx_osv32 layout (matches bf_tiled output layout).
    if (fc_params.weights.GetDType() == WeightsType::INT8 || fc_params.weights.GetDType() == WeightsType::UINT8) {
        return WeightsLayout::os_iyx_osv32;
    }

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

// Dispatch: GWS = {OFM / ofm_per_work_item, 1, k_split}, LWS = {16, 1, k_split}. Shared by Validate and SetDefault.
constexpr size_t gemv_lws[3] = {16, 1, 16};

size_t get_gemv_k_split(const fully_connected_params& fc_params) {
    const auto wt = fc_params.weights.GetDType();
    const bool is_int8 = (wt == WeightsType::INT8 || wt == WeightsType::UINT8);
    if (!is_int8) {
        return gemv_lws[2];
    }
    const size_t n_groups = fc_params.weights.OFM().v / 32;
    const size_t k_blocks = fc_params.weights.IFM().v / 16;
    const auto in_bf = get_input_bf_size(fc_params);
    // At B=1 (~32 FMAs per 512B block), >= 256 active subgroups saturate LPDDR5 while minimizing SLM reduction;
    // at B>=2 (64..192 FMAs per 512B block), scale K-split through {8, 16, 32} until active subgroups cover
    // the device's hardware EU thread slots (e.g. 672 on 96-EU Xe-LP) so FMA and memory latency stay hidden.
    const size_t hw_threads = fc_params.engineInfo.maxThreadsPerDevice > 0 ? static_cast<size_t>(fc_params.engineInfo.maxThreadsPerDevice) : 672;
    const size_t threads_per_eu = fc_params.engineInfo.maxThreadsPerExecutionUnit > 0 ? static_cast<size_t>(fc_params.engineInfo.maxThreadsPerExecutionUnit) : 7;
    const size_t bw_sgs = std::min<size_t>(256, hw_threads);
    const size_t target_sgs = (in_bf.first <= 1) ? bw_sgs : hw_threads;
    const size_t max_lws_ks = fc_params.engineInfo.maxWorkGroupSize >= simd ? (fc_params.engineInfo.maxWorkGroupSize / simd) : 16;

    // Concurrent workgroups per wave, accounting for integer per-subslice WG packing when geometry is known
    // (e.g., 56 threads/subslice on Gen9/Gen11 packs 3 WGs at KS=16, not 3.5).
    const auto concurrent_wgs = [&](size_t k_split) -> size_t {
        if (fc_params.engineInfo.numSubSlices > 0 && fc_params.engineInfo.numEusPerSubSlice > 0) {
            const size_t threads_per_ss = static_cast<size_t>(fc_params.engineInfo.numEusPerSubSlice) * threads_per_eu;
            return static_cast<size_t>(fc_params.engineInfo.numSubSlices) * (threads_per_ss / k_split);
        }
        return hw_threads / k_split;
    };

    size_t ks = 8;
    if (k_blocks >= 16 && max_lws_ks >= 16) {
        if (n_groups * ks < target_sgs) {
            ks = 16;
        } else if (in_bf.first <= 3 && k_blocks >= 32) {
            // Wave-tail mitigation: when n_groups barely spills past 1..2 full waves at KS=8 and leaves an
            // under-filled tail wave (< target_sgs active subgroups), compare effective wave cost at KS=16
            // (including ceil(k_blocks / ks) per-thread K-iteration balance) and promote if >= 10% cheaper.
            const size_t wgs8 = concurrent_wgs(8);
            const size_t wgs16 = concurrent_wgs(16);
            if (wgs8 > 0 && wgs16 > 0 && n_groups > wgs8 && n_groups < 3 * wgs8) {
                const size_t rem8 = n_groups % wgs8;
                if (rem8 > 0 && rem8 * 8 < target_sgs) {
                    const size_t floor8 = (target_sgs + 7) / 8;
                    const size_t floor16 = (target_sgs + 15) / 16;
                    const size_t waves8 = (n_groups / wgs8) * wgs8 + std::max(rem8, floor8);
                    const size_t rem16 = n_groups % wgs16;
                    const size_t waves16 = (n_groups / wgs16) * wgs16 + (rem16 > 0 ? std::max(rem16, floor16) : 0);
                    const size_t k_iters8 = (k_blocks + 7) / 8;
                    const size_t k_iters16 = (k_blocks + 15) / 16;
                    if (waves16 * (2 * k_iters16) * 10 <= waves8 * k_iters8 * 9) {
                        ks = 16;
                    }
                }
            }
        }
    }
    if (in_bf.first > 1 && n_groups * ks < target_sgs && k_blocks >= 32 && max_lws_ks >= 32) {
        ks = 32;
    }
    return ks;
}

size_t get_ofm_per_work_item(WeightsLayout wl) {
    switch (wl) {
    case WeightsLayout::os_iyx_osv32:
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
    const auto wl = weights.GetLayout();
    const size_t wo = weights.OFM().v;

    if (!fc_params.compressed) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }
    const size_t scale_group_size = weights.IFM().v / fc_params.decompression_scale.Feature().v;
    if (scale_group_size == 0 || scale_group_size % 16 != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // Data type re-check: support f16:(int4|uint4|int8|uint8):f16|f32
    const auto wt = weights.GetDType();
    const bool is_int4 = (wt == WeightsType::INT4 || wt == WeightsType::UINT4);
    const bool is_int8 = (wt == WeightsType::INT8 || wt == WeightsType::UINT8);
    if (input.GetDType() != Datatype::F16 || (output.GetDType() != Datatype::F16 && output.GetDType() != Datatype::F32) || (!is_int4 && !is_int8)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // Support single-token (i4/u4, including shape-agnostic dynamic batch where first == 0) or small multi-token batch <= 6 (i8/u8)
    auto input_size = get_input_bf_size(fc_params);
    const size_t max_batch = is_int8 ? 6 : 1;
    if (input_size.first > max_batch || input_size.second == 0 || input_size.second % 16 != 0 || weights.IFM().v % 16 != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (is_swiglu_fused(fc_params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // GWS[0] = OFM / ofm_per_work_item must be exact and divisible by LWS[0].
    const size_t ofm_per_work_item = get_ofm_per_work_item(get_gemv_weights_layout(fc_params));
    if (weights.OFM().v % (ofm_per_work_item * gemv_lws[0]) != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (is_int8) {
        // Per-channel / per-tensor INT8 GEMV in os_iyx_osv32 layout (zero-reorder match with bf_tiled)
        // Target non-immad integrated GPUs where K-splitting hides DRAM latency.
        if (fc_params.is_shape_agnostic || fc_params.engineInfo.supports_immad || fc_params.engineInfo.deviceType == dev_type::discrete_gpu) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (fc_params.engineInfo.maxWorkGroupSize < simd * get_gemv_k_split(fc_params)) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (input_size.first < 1 || input_size.first > 6 || input_size.second != weights.IFM().v) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        // Require at least one 16-element K-block per K-split subgroup (16 * 16 = 256).
        if (weights.IFM().v < 256) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (weights.X().v != 1 || weights.Y().v != 1) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (input.GetFirstElementOffset() != 0 || output.GetFirstElementOffset() != 0 || weights.GetFirstElementOffset() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (input.PitchesDifferFromLogicalDims() || output.PitchesDifferFromLogicalDims()) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (wo % 32 != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (wl != WeightsLayout::os_iyx_osv32 && wl != WeightsLayout::oiyx) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        const auto& scale = fc_params.decompression_scale;
        const auto scale_dt = scale.GetDType();
        if ((scale_dt != Datatype::F16 && scale_dt != Datatype::F32) || scale.Feature().v != 1 || scale.GetFirstElementOffset() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (scale.LogicalSize() != 1 && (scale.LogicalSize() != wo || scale.Batch().v != wo || scale.PitchesDifferFromLogicalDims())) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (fc_params.has_decompression_zp && !fc_params.scalar_zp) {
            const auto& zp = fc_params.decompression_zero_point;
            const auto zp_dt = zp.GetDType();
            if ((zp_dt != Datatype::INT8 && zp_dt != Datatype::UINT8 && zp_dt != Datatype::F16 && zp_dt != Datatype::F32) || zp.Feature().v != 1 ||
                zp.GetFirstElementOffset() != 0) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
            if (zp.LogicalSize() != 1 && (zp.LogicalSize() != wo || zp.Batch().v != wo || zp.PitchesDifferFromLogicalDims())) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        }
        if (!fc_params.bias.empty()) {
            const auto& bias = fc_params.bias[0];
            const auto bias_dt = bias.GetDType();
            if ((bias_dt != Datatype::F16 && bias_dt != Datatype::F32) || bias.LogicalSize() != wo || bias.GetFirstElementOffset() != 0 ||
                bias.PitchesDifferFromLogicalDims()) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        }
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

    const size_t k_split = get_gemv_k_split(params);
    dispatchData.gws = {params.weights.OFM().v / get_ofm_per_work_item(get_gemv_weights_layout(params)), 1, k_split};
    dispatchData.lws = {gemv_lws[0], gemv_lws[1], k_split};

    return dispatchData;
}

KernelsPriority FullyConnected_GEMV::GetKernelsPriority(const Params& params) const {
    const auto& fc_params = static_cast<const fully_connected_params&>(params);

    auto priority = FORCE_PRIORITY_9;
    if (!params.is_shape_agnostic) {
        auto output_size = get_output_aligned_bf_size(fc_params, false);
        const auto wt = fc_params.weights.GetDType();
        const bool is_int8 = (wt == WeightsType::INT8 || wt == WeightsType::UINT8);
        if ((output_size.first == 1 && output_size.second % 16 == 0) ||
            (is_int8 && output_size.first >= 2 && output_size.first <= 6 && output_size.second % 32 == 0)) {
            priority = FORCE_PRIORITY_2;
        }
    }
    return priority;
}

JitConstants FullyConnected_GEMV::GetJitConstants(const fully_connected_params& params,
                                                  const FullyConnectedKernelBase::DispatchData& dispatchData) const {
    JitConstants jit = Parent::GetJitConstants(params, dispatchData);

    // TODO: SWIGLU support
    // if (is_swiglu_fused(params)) {
    //     auto split_length = params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->split_length;
    //     auto gate_idx = params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->gate_idx;
    //     jit.AddConstant(MakeJitConstant("SWIGLU_LENGTH", split_length));
    //     jit.AddConstant(MakeJitConstant("SWIGLU_SPLIT_TO_GLU_IDX", gate_idx));
    // }

    if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 0));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 1));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 2));
    } else if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv32) {
        jit.AddConstant(MakeJitConstant("FILTER_LAYOUT_OS_IS_YX_TYPE", 3));
    } else {
        OPENVINO_THROW("GEMV doesn't support this weights layout: ", params.weights.GetLayout());
    }

    if (params.weights.GetDType() == WeightsType::UINT4) {
        jit.AddConstant(MakeJitConstant("WEI_UINT4", 1));
        jit.AddConstant(MakeJitConstant("WEI_INT8_MODE", 0));
    } else if (params.weights.GetDType() == WeightsType::INT4) {
        jit.AddConstant(MakeJitConstant("WEI_UINT4", 0));
        jit.AddConstant(MakeJitConstant("WEI_INT8_MODE", 0));
    } else if (params.weights.GetDType() == WeightsType::UINT8) {
        jit.AddConstant(MakeJitConstant("WEI_UINT4", 0));
        jit.AddConstant(MakeJitConstant("WEI_INT8_MODE", 1));
        jit.AddConstant(MakeJitConstant("WEI_UINT8", 1));
    } else if (params.weights.GetDType() == WeightsType::INT8) {
        jit.AddConstant(MakeJitConstant("WEI_UINT4", 0));
        jit.AddConstant(MakeJitConstant("WEI_INT8_MODE", 1));
        jit.AddConstant(MakeJitConstant("WEI_UINT8", 0));
    } else {
        OPENVINO_THROW("GEMV only supports INT4/UINT4/INT8/UINT8, doesn't support ", static_cast<size_t>(params.weights.GetDType()));
    }

    const auto gemv_input_size = get_input_bf_size(params);
    const size_t gemv_batch_m = (gemv_input_size.first >= 1 && gemv_input_size.first <= 6) ? gemv_input_size.first : 1;
    jit.AddConstant(MakeJitConstant("SIMD", simd));
    jit.AddConstant(MakeJitConstant("GEMV_BATCH_M", gemv_batch_m));
    jit.AddConstant(MakeJitConstant("GEMV_K_SPLIT", get_gemv_k_split(params)));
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
        std::vector<std::string> idx_order;
        if (params.outputs[0].GetLayout() != DataLayout::bfyx) {
            idx_order = {(gemv_batch_m > 1) ? "m" : "0", n_idx, "0", "0"};
        } else if (gemv_batch_m > 1) {
            idx_order = {"(m / OUTPUT_FEATURE_NUM)", "(m % OUTPUT_FEATURE_NUM)", n_idx, "0"};
        } else {
            idx_order = {"0", "0", n_idx, "0"};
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
