// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_kernel_bf_tiled.h"

#include <algorithm>
#include <functional>
#include <vector>

#include "common_types.h"
#include "fully_connected_kernel_bf_tiled_dyn_b.h"
#include "kernel_selector_utils.h"
#include "swiglu/swiglu_kernel_base.h"

static constexpr size_t lws_batches = 8;
static constexpr size_t simd = 16;
static constexpr size_t input_load_size = 4;
static constexpr size_t min_quantize_grp_size = (simd * 2);  // SIMD * (min value of tile_ifm)
static constexpr size_t default_max_tile_b = 8;
static constexpr size_t limited_max_tile_b = 4;
static constexpr size_t horizontal_dq_max_tile_b = 5;
static constexpr size_t min_output_f_for_horizontal_dq_tile_b5 = 16384;
// Smaller groups accumulate more partials into the running sum and need FP32 promotion.
static constexpr size_t min_scale_group_for_half_accumulation = 64;
static constexpr size_t min_scale_group_for_tile_b_limit = 128;
static constexpr size_t min_slm_size = 256;
static std::vector<size_t> available_quantize_grp_size = {128, 64, 32};

// Per-direction bitmasks of batch sizes where dyn_b is beneficial (based on MTL profiling).
// IFM << OFM (e.g. 3584→18944): exclude {20, 24}
static constexpr uint64_t dyn_b_batches_ifm_lt_ofm =
    (1ULL << 2) | (1ULL << 3) | (1ULL << 4) | (1ULL << 5) | (1ULL << 6) | (1ULL << 7) | (1ULL << 8) | (1ULL << 9) | (1ULL << 10) | (1ULL << 11) | (1ULL << 12) |
    (1ULL << 13) | (1ULL << 14) | (1ULL << 15) | (1ULL << 16) | (1ULL << 17) | (1ULL << 18) | (1ULL << 19) | (1ULL << 21) | (1ULL << 22) | (1ULL << 23) |
    (1ULL << 25) | (1ULL << 26) | (1ULL << 27) | (1ULL << 28) | (1ULL << 29) | (1ULL << 30) | (1ULL << 31) | (1ULL << 32);
// IFM >> OFM (e.g. 18944→3584): exclude {3, 6, 7, 8, 24, 25, 30, 31, 32}
static constexpr uint64_t dyn_b_batches_ifm_gt_ofm = (1ULL << 2) | (1ULL << 4) | (1ULL << 5) | (1ULL << 9) | (1ULL << 10) | (1ULL << 11) | (1ULL << 12) |
                                                     (1ULL << 13) | (1ULL << 14) | (1ULL << 15) | (1ULL << 16) | (1ULL << 17) | (1ULL << 18) | (1ULL << 19) |
                                                     (1ULL << 20) | (1ULL << 21) | (1ULL << 22) | (1ULL << 23) | (1ULL << 26) | (1ULL << 27) | (1ULL << 28) |
                                                     (1ULL << 29);

static inline bool should_use_dyn_b_kernel(size_t batch, size_t ifm, size_t ofm, bool swiglu) {
    if (swiglu || batch < 2 || batch > 32) {
        return false;
    }
    if (std::min(ifm, ofm) < simd) {
        return false;
    }
    uint64_t mask = (ifm < ofm) ? dyn_b_batches_ifm_lt_ofm : dyn_b_batches_ifm_gt_ofm;
    return ((mask >> batch) & 1ULL) != 0U;
}

namespace kernel_selector {

namespace fc_kernel_bf_tiled_utils {
std::pair<size_t, size_t> get_input_bf_size(const fully_connected_params& params) {
    const auto& input = params.inputs[0];
    size_t input_f = input.Feature().v;
    size_t input_batch = input.Batch().v;

    // 3D input
    if (params.outputs[0].GetLayout() == DataLayout::bfyx) {
        input_f = input.Y().v;
        input_batch = input.Batch().v * input.Feature().v;
    }

    // In Some model, input_f could be dynamic in input0. It refers to IFM value of weight.
    if (input.is_dynamic() && input_f == 0 && params.weights.IFM().v != 0) {
        input_f = params.weights.IFM().v;
    }

    return {input_batch, input_f};
}

std::pair<size_t, size_t> get_output_aligned_bf_size(const fully_connected_params& params, bool needs_align, uint32_t align_b, int32_t align_f) {
    size_t output_f = (needs_align) ? CeilDiv(params.outputs[0].Feature().v, align_f) : params.outputs[0].Feature().v;
    size_t output_b = params.outputs[0].Batch().v;
    // 3D output
    if (params.outputs[0].GetLayout() == DataLayout::bfyx) {
        output_f = (needs_align) ? CeilDiv(params.outputs[0].Y().v, align_f) : params.outputs[0].Y().v;
        output_b = params.outputs[0].Batch().v * params.outputs[0].Feature().v;
    }

    output_b = (needs_align) ? CeilDiv(output_b, align_b) : output_b;

    return {output_b, output_f};
}

size_t get_scale_group_size(const fully_connected_params& params) {
    return params.weights.IFM().v / params.decompression_scale.Feature().v;
}

bool is_8bit_asym_wei(const fully_connected_params& params) {
    auto weight_type = params.weights.GetDType();
    // UINT8 weight type is supported by FC dyn-quantize(with SLM).
    return weight_type == WeightsType::UINT8 && params.has_decompression_zp;
}

bool is_weight_dyn_quantizable(const fully_connected_params& params) {
    auto weight_type = params.weights.GetDType();
    if (weight_type == WeightsType::INT4 || weight_type == WeightsType::UINT4) {
        return true;
    }
    // No validated case of sym 8bit weight
    return is_8bit_asym_wei(params);
}

bool is_per_token_dynamic_quantize(const fully_connected_params& params) {
    auto dynamic_quantization_group_size = params.dynamic_quantization_group_size;
    return dynamic_quantization_group_size == UINT64_MAX;
}

// DYNAMIC_QUANTIZE
size_t get_dynamic_quantize_group_size(const fully_connected_params& params) {
    auto dynamic_quantization_group_size = params.dynamic_quantization_group_size;

    size_t scale_group_size = get_scale_group_size(params);
    size_t zp_group_num = params.decompression_zero_point.Feature().v;
    size_t zp_group_size = 0;
    if (params.has_decompression_zp) {
        zp_group_size = params.weights.IFM().v / params.decompression_zero_point.Feature().v;
    }

    // Per-token dyn-quan
    if (dynamic_quantization_group_size >= min_quantize_grp_size && is_per_token_dynamic_quantize(params)) {
        // Validate size to fit dyn-quan group to the size of weight-scale and weight-zp
        if ((scale_group_size % min_quantize_grp_size) == 0 && scale_group_size > min_quantize_grp_size) {
            dynamic_quantization_group_size = scale_group_size;

            // For int8 ASYM model, activation_sum should fit to weight zp
            if (is_8bit_asym_wei(params) && params.has_decompression_zp && dynamic_quantization_group_size > zp_group_size &&
                (zp_group_size % input_load_size) == 0) {
                dynamic_quantization_group_size = zp_group_size;
            }

            GPU_DEBUG_TAGGED(LOG, "dynquan") << params.layerID << " per-token requested. Actual group_size " << dynamic_quantization_group_size
                                             << " from scale_group_size " << scale_group_size << ", zp_group_size " << zp_group_size << ", zp_group_num "
                                             << zp_group_num << ", ifm_size " << get_input_bf_size(params).second << std::endl;
            return dynamic_quantization_group_size;
        }
    }

    // Grouped-size dyn-quan : use aligned sizes which are in 'available_quantize_grp_size'
    for (auto group_size : available_quantize_grp_size) {
        if (dynamic_quantization_group_size >= group_size && (scale_group_size % group_size) == 0) {
            dynamic_quantization_group_size = group_size;

            if (dynamic_quantization_group_size > scale_group_size) {
                GPU_DEBUG_TAGGED(TRACE, "dynquan") << params.layerID << " scale_group_size " << scale_group_size << " is smaller than group_size "
                                                          << dynamic_quantization_group_size << ". Reduce group_size to scale_group_size." << std::endl;
                dynamic_quantization_group_size = scale_group_size;
            }

            return dynamic_quantization_group_size;
        }
    }

    return 0;
}

bool should_promote_fc_accumulator(const fully_connected_params& params) {
    if (params.inputs[0].GetDType() != Datatype::F16) {
        return false;
    }

    return !params.compressed || get_scale_group_size(params) < min_scale_group_for_half_accumulation;
}

bool should_dynamic_quantize(const fully_connected_params& params) {
    size_t dynamic_quantization_group_size = get_dynamic_quantize_group_size(params);

    const auto& input0 = params.inputs[0];
    const auto& dims = input0.GetDims();
    const bool has_pad = std::any_of(dims.begin(), dims.end(), [](const auto& d) {
        return d.pad.is_dynamic || d.pad.Total() != 0;
    });
    if (input0.GetFirstElementOffset() != 0 || input0.PitchesDifferFromLogicalDims() || has_pad) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << params.layerID << " turned off: input has non-zero offset or padding" << std::endl;
        return false;
    }

    if (dynamic_quantization_group_size < min_quantize_grp_size) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << params.layerID << " turned off: group_size " << dynamic_quantization_group_size
                                                  << " is smaller than minimum supported size " << min_quantize_grp_size << std::endl;
        return false;
    }

    const size_t scale_group_size = get_scale_group_size(params);
    if ((scale_group_size % min_quantize_grp_size) != 0) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << params.layerID << " turned off: scale_group_size " << scale_group_size << " is not a multiple of "
                                                  << min_quantize_grp_size << std::endl;
        return false;
    }

    auto threads = get_input_bf_size(params);
    auto input_b = threads.first;
    auto input_f = threads.second;

    if ((scale_group_size % simd == 0) && (input_f % dynamic_quantization_group_size == 0) && (params.is_shape_agnostic || input_b > min_slm_size) &&
        params.inputs[0].GetDType() == Datatype::F16 && is_weight_dyn_quantizable(params)) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << params.layerID << " applied: scale_group_size " << scale_group_size << ", group_size "
                                                  << dynamic_quantization_group_size << ", Type(I:" << kernel_selector::toString(params.inputs[0].GetDType())
                                                  << ", O:" << kernel_selector::toString(params.outputs[0].GetDType())
                                                  << ", W:" << kernel_selector::toString(params.weights.GetDType())
                                                  << "), Format(W:" << kernel_selector::toString(params.weights.GetLayout())
                                                  << ") B: " << params.inputs[0].Batch().v << ", F: " << params.inputs[0].Feature().v
                                                  << ", Y: " << params.inputs[0].Y().v << ", X: " << params.inputs[0].X().v << ", input_b: " << input_b
                                                  << ", input_f: " << input_f << std ::endl;
        return true;
    }

    GPU_DEBUG_TAGGED(TRACE, "dynquan") << params.layerID << " turned off: requires scale_group_size % " << simd << " == 0 (" << scale_group_size
                                              << "), input_f % group_size == 0 (" << input_f << " / " << dynamic_quantization_group_size
                                              << "), shape-agnostic or input_b > " << min_slm_size << " (input_b " << input_b << "), f16 input ("
                                              << kernel_selector::toString(params.inputs[0].GetDType()) << ") and quantizable weight ("
                                              << kernel_selector::toString(params.weights.GetDType()) << ")" << std::endl;
    return false;
}

size_t get_max_tile_b(const fully_connected_params& params) {
    const auto weight_type = params.weights.GetDType();
    const bool compressed_int4 = params.compressed && (weight_type == WeightsType::INT4 || weight_type == WeightsType::UINT4);
    const bool dq_eligible_weights = is_weight_dyn_quantizable(params);
    if (params.engineInfo.supports_immad || !should_promote_fc_accumulator(params) || (!compressed_int4 && !dq_eligible_weights) ||
        get_scale_group_size(params) % simd != 0) {
        return default_max_tile_b;
    }

    if (!should_dynamic_quantize(params)) {
        return compressed_int4 ? limited_max_tile_b : default_max_tile_b;
    }

    const auto output_f = get_output_aligned_bf_size(params, false).second;
    if (!is_weight_horizontal(params, output_f)) {
        return default_max_tile_b;
    }

    const auto scale_group_size = get_scale_group_size(params);
    if (compressed_int4 && scale_group_size < min_scale_group_for_tile_b_limit) {
        return output_f >= min_output_f_for_horizontal_dq_tile_b5 ? horizontal_dq_max_tile_b : limited_max_tile_b;
    }

    if (scale_group_size < min_scale_group_for_tile_b_limit) {
        return default_max_tile_b;
    }

    return output_f > min_output_f_for_horizontal_dq_tile_b5 ? horizontal_dq_max_tile_b : limited_max_tile_b;
}

bool is_weight_vertical(const fully_connected_params& params, size_t output_f) {
    size_t min_num_threads = params.engineInfo.computeUnitsCount * simd;
    GPU_DEBUG_TRACE_DETAIL << "out_ofm (== weight N dim) size " << output_f << " is small compared to the available threads. "
                           << "(computeUnitsCount : " << params.engineInfo.computeUnitsCount << " min_num_threads : " << min_num_threads << ")" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "Use ofm_tile size 1 if the batch size is 1." << std::endl;
    return (params.weights.IFM().v >= params.weights.OFM().v * 3 && output_f / 2 /*most frequently used tile_ofm*/ <= min_num_threads);
}

bool is_weight_horizontal(const fully_connected_params& params, size_t output_f) {
    size_t min_num_threads = params.engineInfo.computeUnitsCount * simd;
    GPU_DEBUG_TRACE_DETAIL << "out_ofm (== weight N dim) size " << output_f << " is large compared to the available threads. "
                           << "(computeUnitsCount : " << params.engineInfo.computeUnitsCount << " min_num_threads : " << min_num_threads << ")" << std::endl;
    return (params.weights.OFM().v > params.weights.IFM().v * 3 && output_f / 4 /* tile_ofm=4 */ > min_num_threads * 1.5);
}

bool is_weight_small_kn(const fully_connected_params& params, size_t output_f) {
    size_t min_num_threads = params.engineInfo.computeUnitsCount * simd;
    return output_f / 2 /*most frequently used tile_ofm*/ <= min_num_threads;
}

bool is_swiglu_fused(const fully_connected_params& params) {
    bool swiglu_fused = false;
    if (!params.fused_ops.empty()) {
        for (auto p : params.fused_ops) {
            if (p.GetType() == kernel_selector::KernelType::SWIGLU) {
                swiglu_fused = true;
            }
        }
    }
    if (swiglu_fused) {
        OPENVINO_ASSERT(params.fused_ops.size() == 1);
    }
    return swiglu_fused;
}
bool is_suitable_outer_ofm(const fully_connected_params& params, size_t output_f) {
    if (is_swiglu_fused(params)) {
        return true;
    }
    size_t min_num_threads = params.engineInfo.computeUnitsCount * simd;
    return (params.weights.OFM().v > params.weights.IFM().v * 6 && output_f / 8 /* tile_ofm=4 and outer_ofm=2 */ > min_num_threads * 1.5);
}
}  // namespace fc_kernel_bf_tiled_utils
using namespace fc_kernel_bf_tiled_utils;

FullyConnected_bf_tiled::FullyConnected_bf_tiled() : FullyConnectedKernelBase("fully_connected_gpu_bf_tiled") {
    for (unsigned tile_b = 1; tile_b <= 32; ++tile_b) {
        for (unsigned tile_ofm = 1; tile_ofm <= 4; tile_ofm *= 2) {
            for (unsigned tile_ifm = 1; tile_ifm <= 2; tile_ifm *= 2) {
                for (unsigned tile_k = 1; tile_k <= 8; tile_k *= 2) {
                    for (unsigned outer_ofm = 1; outer_ofm <= 2; ++outer_ofm) {
                        for (unsigned dispatch_bsv = 1; dispatch_bsv <= 16; ++dispatch_bsv) {
                            for (unsigned dispatch_fsv = 1; dispatch_fsv <= 16; ++dispatch_fsv) {
                                for (auto exec : Parent::autoTuneOptions) {
                                    // Block reads support at most vector size of 8.
                                    if (tile_k * tile_ofm > 8) {
                                        continue;
                                    }
                                    // For bsv == 1 dispatch order reduces to b_fsv, so anything
                                    // other than fsv == 1 is redundant.
                                    if (dispatch_bsv == 1 && dispatch_fsv != 1) {
                                        continue;
                                    }

                                    auto_tune_params.emplace_back(tile_b, tile_ofm, tile_ifm, tile_k, outer_ofm, dispatch_bsv, dispatch_fsv, exec);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

ParamsKey FullyConnected_bf_tiled::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableInputWeightsType(WeightsType::UINT4);
    k.EnableInputWeightsType(WeightsType::INT4);
    k.EnableInputWeightsType(WeightsType::UINT8);
    k.EnableInputWeightsType(WeightsType::INT8);
    k.EnableInputWeightsType(WeightsType::F16);
    k.EnableInputWeightsType(WeightsType::F32);
    k.EnableInputLayout(DataLayout::bf);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bf);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableBatching();
    k.EnableBiasPerFeature();
    k.EnableNonBiasTerm();
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableDifferentTypes();
    k.EnableDifferentInputWeightsTypes();
    k.EnableDynamicShapesSupport();
    k.EnableWeightsCompression();
    return k;
}

DeviceFeaturesKey FullyConnected_bf_tiled::get_required_device_features_key(const Params& params) const {
    auto k = get_common_subgroups_device_features_key(params);
    k.requires_subgroup_shuffle();

    return k;
}

bool FullyConnected_bf_tiled::Validate(const Params& params) const {
    if (!Parent::Validate(params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& fc_params = static_cast<const fully_connected_params&>(params);

    const auto& input = fc_params.inputs[0];
    const auto& output = fc_params.outputs[0];
    const auto& weights = fc_params.weights;

    // Block reads must be aligned to 4 bytes, for fp16 we can correct for offset misalignment,
    // but we need to ensure that batch pitch preserves alignment.
    if (input.GetDType() == Datatype::F16) {
        if (input.Batch().pitch % 2 != 0 && (input.Batch().v > 1 || fc_params.is_shape_agnostic)) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        // for 3d case we have to check feature alignment as well
        if (output.GetLayout() == DataLayout::bfyx && input.Feature().pitch % 2 != 0 && (input.Feature().v > 1 || fc_params.is_shape_agnostic)) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    // Dynamic kernel doesn't support dynamic weights yet
    if (fc_params.is_shape_agnostic && input.is_dynamic()) {
        if (get_input_bf_size(fc_params).second == 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    if (input.GetLayout() == DataLayout::bfyx) {
        // Padding on input is not supported.
        // TODO: Enable by mirroring the padding in weights.
        if (input.X().pad.Total() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (input.Y().pad.Total() != 0) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    // We don't support 4d output
    if (fc_params.outputs[0].GetLayout() == DataLayout::bfyx) {
        if (input.X().v > 1) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    auto wt = weights.GetDType();
    if ((wt == WeightsType::UINT4 || wt == WeightsType::INT4) && (weights.IFM().v % 2 != 0)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (fc_params.compressed && (wt == WeightsType::UINT4 || wt == WeightsType::INT4)) {
        // Per-weight factors use element-wise lookups; other groups must align with a packed byte.
        const auto is_unaligned_group = [](size_t group_size) {
            return group_size > 1 && group_size % 2 != 0;
        };
        if ((fc_params.decompression_scale.Feature().v > 1 && is_unaligned_group(get_scale_group_size(fc_params))) ||
            (fc_params.has_decompression_zp && !fc_params.scalar_zp && fc_params.decompression_zero_point.Feature().v > 1 &&
             is_unaligned_group(weights.IFM().v / fc_params.decompression_zero_point.Feature().v))) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    return true;
}

namespace {

struct TuneParamsSelector {
    using tune_params = FullyConnected_bf_tiled::tune_params;
    using functional_case = std::function<tune_params(const fully_connected_params&)>;

    TuneParamsSelector(const fully_connected_params& params) : params(params), selected(false) {}

    TuneParamsSelector& Case(const tune_params& tparams) {
        if (!selected && VerifyTuneParams(params, tparams)) {
            result = tparams;
            selected = true;
        }
        return *this;
    }

    TuneParamsSelector& Case(functional_case fun) {
        return Case(fun(params));
    }

    tune_params Default(const tune_params& tparams) {
        if (!selected) {
            selected = true;
            result = tparams;
        }
        return result;
    }

    static bool VerifyTuneParams(const fully_connected_params& params, const tune_params& tparams);

    const fully_connected_params& params;
    bool selected;
    tune_params result;
};

bool TuneParamsSelector::VerifyTuneParams(const fully_connected_params& params, const tune_params& tparams) {
    // Check divisibility by dispatch tile sizes.
    auto bf_size = get_output_aligned_bf_size(params, false);
    size_t output_b = bf_size.first;
    size_t output_f = bf_size.second;

    auto batch_size = params.is_shape_agnostic ? Align(output_b, tparams.tile_b) : output_b;
    if (batch_size % (tparams.tile_b * tparams.dispatch_bsv) != 0) {
        if (params.is_shape_agnostic || tparams.kernel_type == FullyConnected_bf_tiled::KernelType::SLM) {
            return false;
        }

        // Allow padded batch tiles / padded dispatch_bsv for static non-SLM kernels when
        // batch_size >= tile_b and dispatch_bsv <= batch_tiles (avoiding redundant empty tiles).
        // Padded workgroups (out_b >= BATCH_SIZE) exit immediately at kernel entry.
        const size_t batch_tiles = CeilDiv(batch_size, static_cast<size_t>(tparams.tile_b));
        if (batch_size < tparams.tile_b || tparams.dispatch_bsv > batch_tiles) {
            return false;
        }
    }

    if (CeilDiv(output_f, tparams.tile_ofm * simd) % tparams.dispatch_fsv != 0) {
        return false;
    }

    // Same result can be achieved with smaller tile_ofm.
    if (output_f <= (tparams.tile_ofm / 2) * simd) {
        return false;
    }
    // No weights layout for such huge tile ofm.
    if (tparams.tile_ofm * simd > 64) {
        return false;
    }

    bool is_dyn_quantable_type = is_weight_dyn_quantizable(params);
    if (tparams.kernel_type == FullyConnected_bf_tiled::KernelType::SLM) {
        const auto required_batch_alignment = 64;
        if (!params.is_shape_agnostic && (!IsAligned(output_b, required_batch_alignment) || output_b < min_slm_size)) {
            return false;
        }

        const auto required_tile_b = 8;
        if ((tparams.tile_b != required_tile_b) && !is_dyn_quantable_type) {
            return false;
        }

        const auto required_tile_ofm = 2;
        if (tparams.tile_ofm != required_tile_ofm) {
            return false;
        }

        if (!is_dyn_quantable_type) {
            return false;
        }

        if (params.engineInfo.deviceType != dev_type::integrated_gpu) {
            return false;
        }

        const auto required_slm_size = tparams.tile_ofm * simd * tparams.tile_ifm * simd * 2;  // 2 bytes per value (FP16 data type)
        if (params.engineInfo.maxLocalMemSize < required_slm_size) {
            return false;
        }

        // Enforce an SLM-aware 128-GRF register budget so promoted FP32 running accumulators
        // (acc + acc_tmp + input tile + unpacked weights + SLM/decompression temporaries) do not spill.
        const auto in_dt = params.inputs[0].GetDType();
        const bool dyn_quantize = should_dynamic_quantize(params);
        const unsigned in_elem_bytes = dyn_quantize ? BytesPerElement(Datatype::INT8) : BytesPerElement(in_dt);
        const unsigned acc_tmp_elem_bytes = dyn_quantize ? BytesPerElement(Datatype::INT32) : BytesPerElement(in_dt);
        const unsigned wei_elem_bytes = dyn_quantize ? BytesPerElement(Datatype::INT8) : BytesPerElement(in_dt);
        const unsigned slm_register_bytes =
            tparams.tile_b * tparams.tile_ofm * simd * BytesPerElement(Datatype::F32) + tparams.tile_b * tparams.tile_ofm * simd * acc_tmp_elem_bytes +
            tparams.tile_b * tparams.tile_ifm * simd * in_elem_bytes + tparams.tile_ofm * tparams.tile_k * simd * wei_elem_bytes;
        // Reserve 24 GRFs of headroom for INT4/SLM unpacking, scales/zero-points, and per-row offsets.
        constexpr unsigned max_slm_register_bytes = (128 - 24) * 32;
        return slm_register_bytes <= max_slm_register_bytes;
    }
    if (params.compressed && is_dyn_quantable_type) {
        if (tparams.tile_ofm != 2 && tparams.tile_ofm != 4) {
            return false;
        }
        return tparams.tile_ofm != 4 || tparams.outer_ofm != 2 || is_suitable_outer_ofm(params, output_f);
    }

    // Reject tile sizes that are guaranteed to spill out of registers.
    // Both FP (FC_ACC_TYPE = float) and quantized (INT32) paths use 4-byte accumulators
    // plus tile-local ACCUMULATOR_VEC_TYPE partial sums (acc_tmp).
    unsigned acc_register_bytes = tparams.tile_b * tparams.tile_ofm * simd * BytesPerElement(Datatype::F32);
    auto in_dt = params.inputs[0].GetDType();
    auto wei_dt = params.weights.GetDType();
    bool quantized_inputs = in_dt == Datatype::UINT8 || in_dt == Datatype::INT8;
    bool quantized_weights = wei_dt == WeightsType::UINT8 || wei_dt == WeightsType::INT8;
    Datatype acc_tmp_dt = in_dt;
    if (params.quantization != QuantizationType::NONE || (quantized_inputs && quantized_weights)) {
        acc_tmp_dt = Datatype::INT32;
    } else if ((quantized_inputs || quantized_weights) && !params.compressed) {
        acc_tmp_dt = Datatype::F32;
    }
    unsigned acc_tmp_register_bytes = tparams.tile_b * tparams.tile_ofm * simd * BytesPerElement(acc_tmp_dt);
    unsigned in_register_bytes = tparams.tile_b * tparams.tile_ifm * simd * BytesPerElement(in_dt);
    unsigned wei_register_bytes = tparams.tile_ofm * tparams.tile_k * simd * BytesPerElement(wei_dt);
    unsigned total_register_bytes = acc_register_bytes + acc_tmp_register_bytes + in_register_bytes + wei_register_bytes;
    unsigned max_register_bytes = 128 * 32;

    return total_register_bytes <= max_register_bytes;
}

}  // namespace

FullyConnected_bf_tiled::tune_params FullyConnected_bf_tiled::GetAutoTuneParams(const fully_connected_params& params,
                                                                                KernelType preferred_kernel_type,
                                                                                int idx) const {
    if (idx >= 0 && idx < static_cast<int>(auto_tune_params.size()) && TuneParamsSelector::VerifyTuneParams(params, auto_tune_params[idx])) {
        return auto_tune_params[idx];
    }

    auto bf_size = get_output_aligned_bf_size(params, false);
    size_t batch = bf_size.first;
    size_t output_f = bf_size.second;

    Datatype dtype = params.inputs[0].GetDType();

    auto selector = TuneParamsSelector(params);

    unsigned max_tile_ofm = 1;
    while (max_tile_ofm * 2 * simd <= output_f && max_tile_ofm < 4) {
        max_tile_ofm *= 2;
    }

    bool swiglu_fused = is_swiglu_fused(params);

    if (params.weights.GetDType() == WeightsType::UINT4 || params.weights.GetDType() == WeightsType::INT4 ||
        (is_weight_dyn_quantizable(params) && should_dynamic_quantize(params))) {
        const auto default_tile_b = static_cast<unsigned int>(get_max_tile_b(params));
        // Only 4bit weight type is fully optimized to use SLM. In default kernel, SLM is not applied to 8bit weight.
        if (!params.is_shape_agnostic && batch == 1) {
            // Tuning for Meteor Lake
            if (is_weight_vertical(params, output_f)) {
                if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) {
                    return selector.Default(tune_params(1, 1, 4, 2, 1, 1, 1, EXE_MODE_DEFAULT));
                }
                if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
                    return selector.Default(tune_params(1, 1, 4, 4, 1, 1, 1, EXE_MODE_DEFAULT));
                }
            } else if (is_weight_small_kn(params, output_f)) {
                if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) {
                    if (swiglu_fused) {
                        return selector.Default(tune_params(1, 1, 4, 2, 2, 1, 1, EXE_MODE_DEFAULT));
                    }
                    return selector.Default(tune_params(1, 1, 4, 2, 1, 1, 1, EXE_MODE_DEFAULT));
                }
                return selector.Default(tune_params(1, 2, 4, 2, 1, 1, 1, EXE_MODE_DEFAULT));

            } else {
                if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
                    return selector.Default(tune_params(1, 1, 4, 4, 1, 1, 1, EXE_MODE_DEFAULT));
                }
                if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) {
                    // Here : b1 static
                    if (swiglu_fused) {
                        return selector.Default(tune_params(1, 4, 4, 2, 2, 1, 1, EXE_MODE_DEFAULT));
                    }
                    selector.Case(tune_params(1, 4, 4, 2, 2, 1, 1, EXE_MODE_DEFAULT)).Case(tune_params(1, 4, 4, 2, 1, 1, 1, EXE_MODE_DEFAULT));

                } else {
                    if (swiglu_fused) {
                        return selector.Default(tune_params(1, 2, 4, 2, 2, 1, 1, EXE_MODE_DEFAULT));
                    }
                    return selector.Default(tune_params(1, 2, 4, 2, 1, 1, 1, EXE_MODE_DEFAULT));
                }
            }
        } else {
            // Try to use SLM kernels if possible
            unsigned int forced_outer_ofm = swiglu_fused ? 2 : 1;
            if (preferred_kernel_type != KernelType::DEFAULT) {
                if (params.is_shape_agnostic && !should_dynamic_quantize(params)) {
                    selector.Case(tune_params(16, 2, 2, 4, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT, KernelType::SLM))
                        .Case(tune_params(16, 2, 1, 4, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT, KernelType::SLM));
                }
                selector.Case(tune_params(8, 2, 2, 4, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT, KernelType::SLM))
                    .Case(tune_params(8, 2, 1, 4, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT, KernelType::SLM));
            }

            if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
                return selector.Default(tune_params(default_tile_b, 1, 1, 4, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT));
            }
            if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) {
                return selector.Default(tune_params(default_tile_b, 4, 1, 2, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT));
            }
            return selector.Default(tune_params(default_tile_b, 2, 1, 4, forced_outer_ofm, 1, 1, EXE_MODE_DEFAULT));
        }
    } else if (params.compressed && params.engineInfo.supports_immad) {
        return selector.Default(tune_params(1, 1, 1, 4, 1, 1, 1, EXE_MODE_DEFAULT));
    } else if (params.is_shape_agnostic) {
        // Use special tuning params for Gen12HP dGPUs, since these parameters demonstrate higher performance
        // due to better HW utilization (reduced TILE_OFM parameter) and better assembler kernel's code
        // generation (extended TILE_K parameter) for both FP16 and FP32 data types
        if (dtype == Datatype::F16) {
            // tune_params(tile_b, tile_ofm, tile_ifm, tile_k, outer_ofm, dispatch_bsv, dispatch_fsv, exec_options)
            if (params.engineInfo.supports_immad) {
                selector.Case(tune_params(8, 1, 1, 4, 1, 1, 1, EXE_MODE_AGE_BASED));
            } else {
                const auto tile_b = static_cast<unsigned int>(get_max_tile_b(params));
                selector.Case(tune_params(tile_b, std::min(max_tile_ofm, 2U), 1, 2, 1, 1, 1, EXE_MODE_AGE_BASED));
            }
        } else if (dtype == Datatype::F32) {
            // tune_params(tile_b, tile_ofm, tile_ifm, tile_k, outer_ofm, dispatch_bsv, dispatch_fsv, exec_options)
            if (params.engineInfo.supports_immad) {
                selector.Case(tune_params(8, 1, 1, 4, 1, 1, 1, EXE_MODE_AGE_BASED));
            } else {
                selector.Case(tune_params(8, std::min(max_tile_ofm, 2U), 1, 1, 1, 1, 1, EXE_MODE_AGE_BASED));
            }
        }
    } else {
        if (dtype == Datatype::F16 || dtype == Datatype::F32) {
            // tune_params(tile_b, tile_ofm, tile_ifm, tile_k, outer_ofm, dispatch_bsv, dispatch_fsv, exec_options)
            // Keep tile_b <= 8 with 4-byte FP32 running accumulators (FC_ACC_TYPE) + tile-local acc_tmp
            // so all non-XMX GPUs (including 128-GRF Xe-LP) stay well within register occupancy headroom.
            // Prefer an exact dispatch_bsv >= 8 dividing CeilDiv(batch, 8) to avoid padded workgroups;
            // otherwise pad dispatch_bsv to min(batch_tiles, 16) so large unaligned batches preserve
            // L2/L3 weight reuse across consecutive workgroups (padded workgroups exit immediately).
            const unsigned int tile_b = 8;
            // For small batches (< 64) not divisible by 8 that have an exact divisor in [4, 7]
            // (e.g. M = 30 -> tile_b = 6, dispatch_bsv = 5), all batch tiles already fit in a single
            // mega-block (<= 15) with zero leftover overhead, so let the exact-divisor fallback handle them.
            const bool has_exact_small_tile = (batch < 64) && (batch % tile_b != 0) && (batch % 7 == 0 || batch % 6 == 0 || batch % 5 == 0 || batch % 4 == 0);
            // Also prefer exact tile_b = 7 when batch % 8 != 0 and batch / 7 already has an exact
            // dispatch_bsv >= 8 (e.g. M = 196 = 7 * 28 -> tile_b = 7, dispatch_bsv = 14, tile_k = 2,
            // zero padding and BATCH_LEFTOVER = 0).
            auto has_exact_tile7 = [&]() -> bool {
                if (batch % tile_b == 0 || batch % 7 != 0) {
                    return false;
                }
                const size_t t7_batches = batch / 7;
                for (unsigned int bsv = 16; bsv >= 8; --bsv) {
                    if (t7_batches % bsv == 0) {
                        return true;
                    }
                }
                return false;
            };
            if (batch >= tile_b && !has_exact_small_tile && !has_exact_tile7()) {
                selector.Case([&](const fully_connected_params&) -> tune_params {
                    const unsigned int tile_ofm = std::min(max_tile_ofm, 2U);
                    const unsigned int tile_k = (dtype == Datatype::F16) ? 2 : 1;
                    const size_t batch_tiles = CeilDiv(batch, static_cast<size_t>(tile_b));
                    unsigned int dispatch_bsv = static_cast<unsigned int>(std::min<size_t>(batch_tiles, 16));
                    if (batch_tiles > 16) {
                        unsigned int exact_bsv = 16;
                        while (exact_bsv >= 8 && batch_tiles % exact_bsv != 0) {
                            exact_bsv--;
                        }
                        dispatch_bsv = (exact_bsv >= 8) ? exact_bsv : 16;
                    }
                    const size_t ofm_tiles = CeilDiv(output_f, static_cast<size_t>(tile_ofm) * simd);
                    const bool allow_fsv2 = (dtype == Datatype::F16) ? (dispatch_bsv > 1) : (dispatch_bsv == 16);
                    const unsigned int dispatch_fsv = (allow_fsv2 && ofm_tiles % 2 == 0) ? 2 : 1;
                    return tune_params(tile_b, tile_ofm, 1, tile_k, 1, dispatch_bsv, dispatch_fsv, EXE_MODE_AGE_BASED);
                });
            }
        }

        if (params.compressed && batch == 1) {
            selector.Case(tune_params(1, std::min(max_tile_ofm, 2U), 4, 2, 1, 1, 1, EXE_MODE_AGE_BASED));
        }

        selector.Case([&](const fully_connected_params&) -> tune_params {
            tune_params result(8, std::min(max_tile_ofm, 2U), 1, 2, 1, 1, 1, EXE_MODE_DEFAULT);

            while (batch % result.tile_b != 0) {
                result.tile_b--;
            }

            result.dispatch_bsv = 16;
            while (batch % (result.tile_b * result.dispatch_bsv) != 0) {
                result.dispatch_bsv--;
            }

            if (result.tile_b >= 8) {
                result.exec_options = EXE_MODE_AGE_BASED;
            }

            return result;
        });
    }

    return selector.Default(tune_params(1, 1, 1, 1, 1, 1, 1, EXE_MODE_DEFAULT));
}

FullyConnected_bf_tiled::DispatchData FullyConnected_bf_tiled::SetDefault(const fully_connected_params& params, int autoTuneIndex, int kernel_number) const {
    auto dispatchData = Parent::SetDefault(params);

    // Use KernelType::ANY by default, in case of shape-agnostic kernel, choose kernel type based
    // on `kernel_number` (this implementation allows to have 2 shape-agnostic kernels at the same time
    // for small batches and large batches and change them during inference on the fly)
    auto kernel_type = KernelType::ANY;
    if (params.is_shape_agnostic) {
        kernel_type = kernel_number == 0 ? KernelType::DEFAULT : KernelType::SLM;
    }

    auto tparams = GetAutoTuneParams(params, kernel_type, autoTuneIndex);
    std::pair<size_t, size_t> threads;
    if (is_swiglu_fused(params)) {
        threads = get_output_aligned_bf_size(params, true, tparams.tile_b, tparams.tile_ofm * simd);
    } else {
        threads = get_output_aligned_bf_size(params, true, tparams.tile_b, tparams.tile_ofm * tparams.outer_ofm * simd);
    }

    auto batch_threads = threads.first;
    auto feature_threads = threads.second;

    const size_t aligned_batch = Align(batch_threads, lws_batches);  // Each WG calculates 8x8 batches (TILE_B x LWS[2] size)
    // Dynamic shape-agnostic kernels always use dispatch_bsv == 1 (enforced in VerifyTuneParams),
    // so only static non-SLM dispatch aligns batch_threads to dispatch_bsv (padded WGs early-exit).
    const size_t aligned_batch_threads = params.is_shape_agnostic ? batch_threads : Align(batch_threads, tparams.dispatch_bsv);
    const bool can_use_slm = tparams.kernel_type == KernelType::SLM;

    dispatchData.gws[0] = can_use_slm ? feature_threads * simd : feature_threads * aligned_batch_threads * simd;
    dispatchData.gws[1] = 1;
    dispatchData.gws[2] = can_use_slm ? aligned_batch : 1;

    dispatchData.lws[0] = simd;
    dispatchData.lws[1] = 1;
    dispatchData.lws[2] = can_use_slm ? lws_batches : 1;

    dispatchData.tile_m = tparams.tile_b;
    dispatchData.tile_n = tparams.tile_ofm;
    dispatchData.tile_mk = tparams.tile_ifm;
    dispatchData.tile_nk = tparams.tile_k;
    dispatchData.outer_n = tparams.outer_ofm;
    dispatchData.tile_ms = tparams.dispatch_bsv;
    dispatchData.tile_ns = tparams.dispatch_fsv;
    dispatchData.use_slm = can_use_slm;

    return dispatchData;
}

KernelsPriority FullyConnected_bf_tiled::GetKernelsPriority(const Params& params) const {
    const auto& fc_params = static_cast<const fully_connected_params&>(params);

    size_t output_b = get_output_aligned_bf_size(fc_params, false).first;

    float estimated_time = FORCE_PRIORITY_5;
    if (output_b > 1 && fc_params.inputs[0].GetDType() == Datatype::F32) {
        estimated_time = FORCE_PRIORITY_3;
    } else if (output_b > 1 && fc_params.inputs[0].GetDType() == Datatype::F16) {
        estimated_time = FORCE_PRIORITY_4;
    }

    return estimated_time;
}

JitConstants FullyConnected_bf_tiled::GetJitConstants(const fully_connected_params& params, const DispatchData& dispatchData) const {
    JitConstants jit = Parent::GetJitConstants(params, dispatchData);
    size_t tile_k_ofm = dispatchData.tile_nk * dispatchData.tile_n;
    size_t tile_k_ofm_packed = tile_k_ofm;
    size_t quantize_grp_size = get_dynamic_quantize_group_size(params);

    if (is_swiglu_fused(params)) {
        auto split_length = params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->glu_stride;
        auto split_to_glu_idx = params.fused_ops[0].GetOpParams<swiglu_fuse_params>()->gate_idx;
        jit.AddConstant(MakeJitConstant("SWIGLU_LENGTH", split_length));
        jit.AddConstant(MakeJitConstant("SWIGLU_SPLIT_TO_GLU_IDX", split_to_glu_idx));
    }

    bool add_decompress_scale_post_op = false;
    WeightsType weights_dt = params.weights.GetDType();
    if (weights_dt == WeightsType::UINT4 || weights_dt == WeightsType::INT4) {
        tile_k_ofm_packed /= 2;
        jit.Merge(make_sub_byte_packed_type_jit_constant("INT4_PACKED_TYPE", weights_dt, tile_k_ofm));
        const size_t scale_group_size = get_scale_group_size(params);
        // Do not use SCALE_POST_OP for SLM kernel, since it demonstrates worse performance
        if (scale_group_size % simd == 0 && !dispatchData.use_slm) {
            add_decompress_scale_post_op = true;
        }
    }
    if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) {
        jit.AddConstant(MakeJitConstant("W_IDX", "fi * TILE_K + kii"));
    } else if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
        jit.AddConstant(MakeJitConstant("W_IDX", "fi * TILE_K + kii"));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) {
        jit.AddConstant(MakeJitConstant("W_IDX", "fi * TILE_K + kii"));
    } else {
        jit.AddConstant(MakeJitConstant("W_IDX", "kii * TILE_OFM + fi"));
    }

    if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16 && dispatchData.tile_n == 2) {
        jit.AddConstant(MakeJitConstant("TILE_OFM_PER_OSV_SIZE", 0.5F));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2 && dispatchData.tile_n == 1) {
        jit.AddConstant(MakeJitConstant("TILE_OFM_PER_OSV_SIZE", 2));
    } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2 && dispatchData.tile_n == 2) {
        jit.AddConstant(MakeJitConstant("TILE_OFM_PER_OSV_SIZE", 2));
    } else {
        jit.AddConstant(MakeJitConstant("TILE_OFM_PER_OSV_SIZE", 1));
    }

    jit.AddConstant(MakeJitConstant("W_DYN_QUAN_IDX", "fi * TILE_K + kii"));

    if (dispatchData.use_slm) {
        OPENVINO_ASSERT(dispatchData.tile_n == 2, "[GPU] Unsupported TILE_OFM size for SLM kernel configuration");
        OPENVINO_ASSERT(is_weight_dyn_quantizable(params), "[GPU] Unsupported FC weights type for SLM kernel configuration");

        auto lws_batches = dispatchData.lws[2];
        auto total_weights_elements = simd * dispatchData.tile_n * simd * dispatchData.tile_mk;  // SIMD * TILE_OFM * SIMD * TILE_IFM
        auto weights_elements_per_sg = total_weights_elements / lws_batches;
        auto weights_elements_per_wi = weights_elements_per_sg / simd;
        auto weights_elements_per_wi_8bit = weights_elements_per_wi / 2;  // number of pairs of int4 weights per WI

        auto block_read_size = 0;
        auto preferred_block_sizes = {8, 4, 2};

        for (auto block_size : preferred_block_sizes) {
            if (weights_elements_per_wi_8bit % block_size == 0) {
                block_read_size = block_size;
                break;
            }
        }

        OPENVINO_ASSERT(block_read_size != 0, "[GPU] Can't configure proper block size");

        auto weights_load_iters = weights_elements_per_wi_8bit / block_read_size;
        auto weights_elements_per_load = block_read_size * 2;

        jit.AddConstant(MakeJitConstant("USE_SLM", 1));
        jit.AddConstant(MakeJitConstant("LWS_BATCHES", lws_batches));
        jit.AddConstant(MakeJitConstant("FILTER_LOAD_ITERS", weights_load_iters));

        if (weights_dt == WeightsType::INT4 || weights_dt == WeightsType::UINT4) {
            if (params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) {
                jit.AddConstant(MakeJitConstant("FILTER_ACTUAL_LOAD_BLOCK_SIZE", block_read_size / 2));
                jit.Merge(make_sub_byte_packed_type_jit_constant("INT4_PACKED_TYPE_PRELOAD", params.weights.GetDType(), weights_elements_per_load / 2));
            } else if (params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) {
                jit.AddConstant(MakeJitConstant("FILTER_ACTUAL_LOAD_BLOCK_SIZE", block_read_size / 2));
                jit.Merge(make_sub_byte_packed_type_jit_constant("INT4_PACKED_TYPE_PRELOAD", params.weights.GetDType(), weights_elements_per_load / 2));
            } else {
                jit.AddConstant(MakeJitConstant("FILTER_ACTUAL_LOAD_BLOCK_SIZE", block_read_size));
                jit.Merge(make_sub_byte_packed_type_jit_constant("INT4_PACKED_TYPE_PRELOAD", params.weights.GetDType(), weights_elements_per_load));
            }
        } else {
            jit.AddConstant(MakeJitConstant("FILTER_ACTUAL_LOAD_BLOCK_SIZE", block_read_size));
        }

        jit.AddConstant(MakeJitConstant("FILTER_LOAD_BLOCK_SIZE", block_read_size));
        jit.AddConstant(MakeJitConstant("FILTER_ELEMENTS_PER_LOAD", weights_elements_per_load));
    } else {
        jit.AddConstant(MakeJitConstant("USE_SLM", 0));
    }

    // Validated perf gain, Dynamic quantize force enable SCALE_POST_OP for char type multiplication
    if (should_dynamic_quantize(params)) {
        jit.AddConstant(MakeJitConstant("DYNAMIC_QUANTIZE", 1));
        jit.AddConstant(MakeJitConstant("DQ_DECOMPRESSION_SCALE_POST_OP", 1));
        jit.AddConstant(MakeJitConstant("QUANTIZE_GROUP_SIZE", quantize_grp_size));

        jit.AddConstant(
            MakeJitConstant("PER_TOKEN_SIZE_DYN_QUANTIZE", is_per_token_dynamic_quantize(params) && quantize_grp_size == get_input_bf_size(params).second));
    } else {
        if (add_decompress_scale_post_op) {
            jit.AddConstant(MakeJitConstant("DECOMPRESSION_SCALE_POST_OP", 1));
        }
        jit.AddConstant(MakeJitConstant("DYNAMIC_QUANTIZE", 0));
        jit.AddConstant(MakeJitConstant("QUANTIZE_GROUP_SIZE", min_quantize_grp_size));
    }

    jit.AddConstant(MakeJitConstant("INPUT_LOAD_SIZE", input_load_size));
    jit.AddConstant(MakeJitConstant("DQ_TYPE", "char"));
    jit.AddConstant(MakeJitConstant("IFM_SIZE", get_input_bf_size(params).second));
    jit.AddConstant(MakeJitConstant("SIMD", simd));

    jit.AddConstant(MakeJitConstant("TILE_B", dispatchData.tile_m));
    jit.AddConstant(MakeJitConstant("HALF_TILE_B", dispatchData.tile_m / 2));
    jit.AddConstant(MakeJitConstant("TILE_OFM", dispatchData.tile_n));
    jit.AddConstant(MakeJitConstant("TILE_IFM", dispatchData.tile_mk));
    jit.AddConstant(MakeJitConstant("TILE_K", dispatchData.tile_nk));
    jit.AddConstant(MakeJitConstant("TILE_K_OFM", tile_k_ofm));
    jit.AddConstant(MakeJitConstant("TILE_K_OFM_PACKED", tile_k_ofm_packed));
    jit.AddConstant(MakeJitConstant("OUTER_OFM", dispatchData.outer_n));
    jit.AddConstant(MakeJitConstant("DISPATCH_BSV", dispatchData.tile_ms));
    jit.AddConstant(MakeJitConstant("DISPATCH_FSV", dispatchData.tile_ns));
    jit.AddConstant(MakeJitConstant("TILE_IFM_ELEMENTS_SIZE", (dispatchData.tile_mk * simd)));

    if (quantize_grp_size / (dispatchData.tile_mk * simd) > 1 && quantize_grp_size % (dispatchData.tile_mk * simd) == 0) {
        jit.AddConstant(MakeJitConstant("NUM_LOOP_IN_DYN_QUAN_GROUP", quantize_grp_size / (dispatchData.tile_mk * simd)));
    } else {
        jit.AddConstant(MakeJitConstant("NUM_LOOP_IN_DYN_QUAN_GROUP", 1));
    }

    auto max_tile_b_size = dispatchData.tile_m;
    if (params.compressed && params.is_shape_agnostic && is_weight_dyn_quantizable(params)) {
        max_tile_b_size = std::max(max_tile_b_size, (uint32_t)8);
    }

    jit.Merge(MakeConstantLoopUnrollJitConstants(max_tile_b_size));

    bool realign_fp16_offset = params.inputs[0].GetDType() == Datatype::F16 && params.inputs[0].GetFirstElementOffset() % 2 != 0;
    jit.AddConstant(MakeJitConstant("REALIGN_FP16_OFFSET", realign_fp16_offset));

    auto activation_dt = GetActivationType(params);
    auto accumulator_dt = GetAccumulatorType(params);
    jit.AddConstant(MakeJitConstant("PROMOTE_FC_ACCUMULATOR", should_promote_fc_accumulator(params) ? 1 : 0));
    jit.Merge(MakeTypeJitConstants(activation_dt, "ACTIVATION"));
    jit.Merge(MakeActivationJitConstants(params.activations, activation_dt, "_TYPED"));
    jit.Merge(MakeTypeJitConstants(accumulator_dt, "ACCUMULATOR"));

    // for 3d output we are treating spatial as features
    if (params.outputs[0].GetLayout() == DataLayout::bfyx) {
        auto tile_in_b_pitch = (params.inputs[0].Feature().pitch == 0) ? get_input_bf_size(params).second : params.inputs[0].Feature().pitch;
        bool input_has_feature_pad = params.is_shape_agnostic || params.inputs[0].has_dynamic_pad() || params.inputs[0].PitchesDifferFromLogicalDims() ||
                                     params.inputs[0].Feature().pad.Total() != 0;
        bool output_has_feature_pad = params.is_shape_agnostic || params.outputs[0].has_dynamic_pad() || params.outputs[0].PitchesDifferFromLogicalDims() ||
                                      params.outputs[0].Feature().pad.Total() != 0;
        jit.AddConstant(MakeJitConstant("TILE_OUT_F_NUM", params.outputs[0].Y().v));
        jit.AddConstant(MakeJitConstant("TILE_OUT_F_PITCH", params.outputs[0].Y().pitch));
        jit.AddConstant(MakeJitConstant("TILE_IN_B_PITCH", tile_in_b_pitch));
        jit.AddConstant(MakeJitConstant("TILE_OUT_B_PITCH", params.outputs[0].Feature().pitch));
        jit.AddConstant(MakeJitConstant("OUTPUT_3D", true));
        jit.AddConstant(MakeJitConstant("INPUT0_HAS_FEATURE_PAD", input_has_feature_pad));
        jit.AddConstant(MakeJitConstant("OUTPUT_HAS_FEATURE_PAD", output_has_feature_pad));
        jit.AddConstant(MakeJitConstant("BATCH_SIZE", "(OUTPUT_BATCH_NUM * OUTPUT_FEATURE_NUM)"));
    } else {
        auto tile_in_b_pitch = (params.inputs[0].Batch().pitch == 0) ? get_input_bf_size(params).second : params.inputs[0].Batch().pitch;
        jit.AddConstant(MakeJitConstant("TILE_OUT_F_NUM", params.outputs[0].Feature().v));
        jit.AddConstant(MakeJitConstant("TILE_OUT_F_PITCH", params.outputs[0].Feature().pitch));
        jit.AddConstant(MakeJitConstant("TILE_IN_B_PITCH", tile_in_b_pitch));
        jit.AddConstant(MakeJitConstant("TILE_OUT_B_PITCH", params.outputs[0].Batch().pitch));
        jit.AddConstant(MakeJitConstant("INPUT0_HAS_FEATURE_PAD", false));
        jit.AddConstant(MakeJitConstant("OUTPUT_HAS_FEATURE_PAD", false));
        jit.AddConstant(MakeJitConstant("BATCH_SIZE", "(OUTPUT_BATCH_NUM)"));
    }
    auto batch_size = get_input_bf_size(params).first;
    // Padded dispatch workgroups (out_b >= BATCH_SIZE) exit at kernel entry when !USE_SLM,
    // so per-row tile leftover guards are only needed when batch_size % tile_m != 0 (or for SLM).
    const bool has_dispatch_batch_leftover = (batch_size % (dispatchData.tile_m * dispatchData.tile_ms) != 0);
    const bool has_tile_batch_leftover = (batch_size % dispatchData.tile_m != 0) || (dispatchData.use_slm && has_dispatch_batch_leftover);
    jit.AddConstant(MakeJitConstant("DISPATCH_BATCH_LEFTOVER", has_dispatch_batch_leftover ? 1 : 0));
    jit.AddConstant(MakeJitConstant("BATCH_LEFTOVER", has_tile_batch_leftover ? 1 : 0));

    if (!params.fused_ops.empty() && !is_swiglu_fused(params)) {
        std::vector<std::string> idx_order_scalar = {"(out_b + bi)", "(out_f + sglid)", "0", "0"};
        std::vector<std::string> idx_order_vec = {"(out_b + bi)", "(out_f + sglid + fi * SIMD)", "0", "0"};
        if (params.outputs[0].GetLayout() == DataLayout::bfyx) {
            idx_order_scalar = {"(out_b + bi) / OUTPUT_FEATURE_NUM", "(out_b + bi) % OUTPUT_FEATURE_NUM", "(out_f + sglid)", "0"};
            idx_order_vec = {"(out_b + bi) / OUTPUT_FEATURE_NUM", "(out_b + bi) % OUTPUT_FEATURE_NUM", "(out_f + sglid + fi * SIMD)", "0"};
        }

        // Simplify fused ops configuration to prevent mixed layout exception in jitter
        // for common cases with bfyx -> bf layouts and eltwise fusing (such scenarios currently don't work for vectors)
        FusedOpsConfiguration conf_scalar = {"_SCALAR", idx_order_scalar, "activated[bi]", activation_dt, 1};
        FusedOpsConfiguration conf_vec = {"_VEC", idx_order_vec, "activated[bi][fi]", activation_dt, 1};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf_scalar, conf_vec}));
    }

    return jit;
}

// Sets up the runtime dispatch lambda that selects between default/SLM/dyn_b kernels
// based on actual batch size at inference time.
void FullyConnected_bf_tiled::SetDispatchDataFunc(KernelData& kd, const DispatchIndices& idx) const {
    kd.update_dispatch_data_func = [this, idx](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const fully_connected_params&>(params);
        size_t output_batch = get_output_aligned_bf_size(prim_params, false).first;

        // Choose shape agnostic kernel based on batch size:
        // - default version for batches <= 240
        // - SLM version for batches >= 256
        // - dyn_b version for small batches (2-32)
        const auto default_alignment = 16;
        // We can use SLM version if `output_batch + default_alignment > min_slm_size(256)`
        // because memory and batch are aligned (whether 16 or 64 elements)
        bool use_slm = (idx.slm >= 0) && (output_batch + default_alignment > min_slm_size);
        const size_t max_tile_b = get_max_tile_b(prim_params);
        // A four-row dyn_b cap splits M=5..8 into multiple weight-reduction groups and regresses MTL performance.
        const bool capped_small_batch = max_tile_b == limited_max_tile_b && output_batch >= 5 && output_batch <= 8;
        bool use_dyn_b = !use_slm && !capped_small_batch && (idx.dyn_b >= 0) && (idx.quantize < 0) &&
                         should_use_dyn_b_kernel(output_batch, prim_params.weights.IFM().v, prim_params.weights.OFM().v, is_swiglu_fused(prim_params));

        int execute = idx.default_fc;
        const char* kernel_version = "Default";
        if (use_slm) {
            execute = idx.slm;
            kernel_version = "SLM";
        } else if (use_dyn_b) {
            execute = idx.dyn_b;
            kernel_version = "DynB";
        }

        // Skip all FC kernels except the executing one
        int32_t total_kernels = static_cast<int32_t>(kd.kernels.size());
        for (int32_t i = idx.default_fc; i < total_kernels; i++) {
            kd.kernels[i].skip_execution = (i != execute);
        }

        GPU_DEBUG_TRACE_DETAIL << "FC bf tiled: " << kernel_version << " shape-agnostic kernel version "
                               << "will be used for batch size = " << output_batch << "\n";

        // Configure workgroups for the selected kernel
        if (use_dyn_b) {
            size_t effective_batch = std::max(output_batch, (size_t)1);
            size_t tile_b = FullyConnected_bf_tiled_dyn_b::SelectTileB(effective_batch, max_tile_b);
            FullyConnected_bf_tiled_dyn_b dyn_b_impl;
            auto dyn_b_tparams = FullyConnected_bf_tiled_dyn_b::GetTuneParams(prim_params);
            auto threads = get_output_aligned_bf_size(prim_params, true, static_cast<uint32_t>(tile_b), static_cast<int32_t>(dyn_b_tparams.tile_ofm * simd));
            kd.kernels[execute].params.workGroups.global = {threads.second * threads.first * simd, 1, 1};
            kd.kernels[execute].params.workGroups.local = {simd, 1, 1};
        } else {
            auto dispatchData = SetDefault(prim_params, -1, use_slm ? static_cast<int>(KernelType::SLM) : static_cast<int>(KernelType::DEFAULT));
            kd.kernels[execute].params.workGroups.global = dispatchData.gws;
            kd.kernels[execute].params.workGroups.local = dispatchData.lws;
        }

        kd.kernels[execute].skip_execution = KernelData::SkipKernelExecution(prim_params);

        const auto& input = prim_params.inputs[0];
        if (prim_params.outputs[0].GetLayout() == DataLayout::bfyx) {
            OPENVINO_ASSERT(input.X().pad.Total() == 0 && input.Y().pad.Total() == 0, "[GPU] Invalid padding in spatial axes observed in FC bf tiled.");
        } else {
            OPENVINO_ASSERT(input.Feature().pad.Total(true) == 0, "[GPU] Invalid padding in f axis observed in FC bf tiled.");
        }

        // Pre-quantizing kernel was generated. Update the kernel and intermediate buffers or disable it.
        if (idx.quantize >= 0) {
            if (use_slm) {
                size_t quantize_grp_size = get_dynamic_quantize_group_size(prim_params);
                kd.kernels[idx.quantize].skip_execution = false;
                auto slm_dispatch = SetDefault(prim_params, -1, static_cast<int>(KernelType::SLM));
                size_t input_f = get_input_bf_size(prim_params).second;
                size_t input_size = input_f * slm_dispatch.tile_m * slm_dispatch.gws[2];
                OPENVINO_ASSERT(quantize_grp_size != 0, "Error: quantize_grp_size is zero.");
                // half type of de_quan_scale and activation sum for each quantized group
                size_t quan_var_size = (input_size / quantize_grp_size) * 2 * 2;

                if (kd.internalBuffers[0].byte_count < input_size || kd.internalBuffers[1].byte_count < quan_var_size) {
                    kd.internalBuffers.clear();
                    // quantized input is char type
                    kd.internalBuffers.push_back(input_size);
                    // float type of de_quan_scale and activation sum for each quantized group
                    kd.internalBuffers.push_back(quan_var_size);
                }

                kd.kernels[0].params.workGroups.global = {(std::max((input_size / quantize_grp_size), (size_t)1)), 1, 1};
                kd.kernels[0].params.workGroups.local = {1, 1, 1};
            } else {
                kd.kernels[idx.quantize].skip_execution = true;
            }
        }
    };
}

// Reconstruct DispatchIndices for deserialization path (load()).
// At build time, GetMultiKernelsData returns indices explicitly.
// Layout:
//   dyn-quantize path: quantize(0) | default(1) | [optional:slm] | [optional:dyn_b]
//   non-dyn-quantize:  default(0) | [optional:slm] | [optional:dyn_b]
// dyn_b is the last kernel when it has no INTERNAL_BUFFER args but the default_fc kernel does
// (only possible in dyn-quantize path where default_fc uses quantized internal buffers).
// In non-dyn-quantize path, no kernel has INTERNAL_BUFFER, so extra kernels are SLM only.
void FullyConnected_bf_tiled::GetUpdateDispatchDataFunc(KernelData& kd) const {
    if (kd.kernels.size() == 1) {
        Parent::GetUpdateDispatchDataFunc(kd);
        return;
    }

    DispatchIndices idx;
    idx.quantize = kd.internalBuffers.empty() ? -1 : 0;
    idx.default_fc = idx.quantize + 1;

    int32_t total = static_cast<int32_t>(kd.kernels.size());
    if (total > idx.default_fc + 1) {
        // Check if default_fc kernel uses INTERNAL_BUFFER (dyn-quantize path)
        bool default_has_internal_buffer = false;
        for (const auto& arg : kd.kernels[idx.default_fc].params.arguments) {
            if (arg.t == ArgumentDescriptor::Types::INTERNAL_BUFFER) {
                default_has_internal_buffer = true;
                break;
            }
        }

        if (default_has_internal_buffer) {
            // dyn-quantize path: last kernel without INTERNAL_BUFFER is dyn_b
            int32_t last = total - 1;
            bool last_has_internal_buffer = false;
            for (const auto& arg : kd.kernels[last].params.arguments) {
                if (arg.t == ArgumentDescriptor::Types::INTERNAL_BUFFER) {
                    last_has_internal_buffer = true;
                    break;
                }
            }
            if (!last_has_internal_buffer) {
                idx.dyn_b = last;
                if (last > idx.default_fc + 1) {
                    idx.slm = idx.default_fc + 1;
                }
            } else {
                idx.slm = idx.default_fc + 1;
            }
        } else {
            // non-dyn-quantize path: extra kernels are SLM only (dyn_b never has INTERNAL_BUFFER
            // and neither do other kernels, so we cannot distinguish — but dyn_b is always last
            // and is only added when SLM is also present in this path)
            idx.slm = idx.default_fc + 1;
            if (total > idx.default_fc + 2) {
                idx.dyn_b = total - 1;
            }
        }
    }

    SetDispatchDataFunc(kd, idx);
}

KernelsData FullyConnected_bf_tiled::GetTunedKernelsDataByIndex(const Params& params, const int autoTuneIndex) const {
    const auto& fc_params = static_cast<const fully_connected_params&>(params);

    if (autoTuneIndex >= 0 && autoTuneIndex < static_cast<int>(auto_tune_params.size()) &&
        !TuneParamsSelector::VerifyTuneParams(fc_params, auto_tune_params[autoTuneIndex])) {
        return {};
    }

    tune_params tparams = GetAutoTuneParams(fc_params, KernelType::ANY, autoTuneIndex);
    auto output_f = get_output_aligned_bf_size(fc_params, false).second;

    WeightsLayout weights_layout = WeightsLayout::os_iyx_osv16;
    if (is_swiglu_fused(fc_params)) {
        weights_layout = WeightsLayout::os_is_yx_osv32_isv2;
    } else if (fc_params.compressed && fc_params.inputs[0].GetDType() == Datatype::F16 &&
               (fc_params.weights.GetLayout() == WeightsLayout::oiyx || fc_params.weights.GetLayout() == WeightsLayout::os_is_yx_osv64_isv2) &&
               (fc_params.weights.GetDType() == WeightsType::INT4 || fc_params.weights.GetDType() == WeightsType::UINT4) &&
               is_weight_horizontal(fc_params, output_f)) {
        // Large N + small K case (horizontal weight) to use [osv64_isv2] + TILE_OFM 4 for batch 1
        weights_layout = WeightsLayout::os_is_yx_osv64_isv2;
    } else if (fc_params.compressed && fc_params.inputs[0].GetDType() == Datatype::F16 &&
               (fc_params.weights.GetDType() == WeightsType::INT4 || fc_params.weights.GetDType() == WeightsType::UINT4) &&
               (fc_params.weights.GetLayout() == WeightsLayout::oiyx || fc_params.weights.GetLayout() == WeightsLayout::os_iyx_osv16) &&
               is_weight_vertical(fc_params, output_f)) {
        // Large K + Small N case (vertical weight)  to use [osv16 + TILE_K 4] + TILE_OFM 1 for batch 1
        weights_layout = WeightsLayout::os_iyx_osv16;
    } else if (fc_params.compressed &&
               fc_params.inputs[0].GetDType() == Datatype::F16
               // ioyx => os_is_yx_osv32_isv2 is not supported yet
               && (fc_params.weights.GetLayout() == WeightsLayout::oiyx || fc_params.weights.GetLayout() == WeightsLayout::os_is_yx_osv32_isv2) &&
               (fc_params.weights.GetDType() == WeightsType::INT4 || fc_params.weights.GetDType() == WeightsType::UINT4)) {
        weights_layout = WeightsLayout::os_is_yx_osv32_isv2;
    } else if (tparams.tile_ofm * simd == 32) {
        weights_layout = WeightsLayout::os_iyx_osv32;
    } else if (tparams.tile_ofm * simd == 64) {
        weights_layout = WeightsLayout::os_iyx_osv64;
    }

    KernelsData kernels_data;
    if (should_dynamic_quantize(fc_params)) {
        // Use seperate kernels for dynamic quantizing : quantizing_kernel + fc_kernel
        // 1st kernel : Dynamic quantizing by dynamic_quantize_grp_size
        // 2nd kernel : fully connected kernel with KernelType::DEFAULT. Quantized inputs and scale values could be used.
        // 3rd kernel : (optional) fully connected shape_agnostic kernel with KernelType::SLM. Quantized inputs and scale values would be used.
        // 4th kernel : (optional) FC with dyn_b dispatch (original F16 input, no dynamic quantization)
        auto [multi_kd, multi_idx] = GetMultiKernelsData(params, fc_params.inputs[0].GetLayout(), weights_layout, tparams.exec_options, autoTuneIndex);
        kernels_data = std::move(multi_kd);
        OPENVINO_ASSERT(!kernels_data.empty() && !kernels_data[0].kernels.empty(), "[GPU] Error to create multi kernel for dynamic quantizing.");

        if (params.is_shape_agnostic) {
            SetDispatchDataFunc(kernels_data[0], multi_idx);
        }
    } else {
        kernels_data = GetCommonKernelsData(params, fc_params.inputs[0].GetLayout(), weights_layout, tparams.exec_options, autoTuneIndex, 0);

        if (params.is_shape_agnostic) {
            DispatchIndices idx;
            idx.default_fc = 0;

            // Try to add SLM kernel for large batches
            auto slm_tparams = GetAutoTuneParams(fc_params, KernelType::SLM, autoTuneIndex);
            if (slm_tparams.kernel_type == KernelType::SLM) {
                auto slm_kernel = GetCommonKernelsData(params, fc_params.inputs[0].GetLayout(), weights_layout, slm_tparams.exec_options, autoTuneIndex, 1);
                if (!slm_kernel.empty() && !slm_kernel[0].kernels.empty()) {
                    kernels_data[0].kernels.push_back(slm_kernel[0].kernels.back());
                    idx.slm = static_cast<int32_t>(kernels_data[0].kernels.size()) - 1;
                }
            }

            // Try to add dyn_b kernel for batch-optimal runtime dispatch.
            // Only add when SLM is present — deserialization relies on default_fc having
            // INTERNAL_BUFFER args (dyn-quantize path) to distinguish dyn_b from SLM.
            // In non-dyn-quantize path, no kernel has INTERNAL_BUFFER, so dyn_b is only
            // identifiable when it follows an SLM kernel (3-kernel layout: default|slm|dyn_b).
            if (idx.slm >= 0) {
                FullyConnected_bf_tiled_dyn_b dyn_b_impl;
                auto dyn_b_kd = dyn_b_impl.GetKernelsData(params);
                if (!dyn_b_kd.empty() && !dyn_b_kd[0].kernels.empty()) {
                    kernels_data[0].kernels.push_back(dyn_b_kd[0].kernels.back());
                    idx.dyn_b = static_cast<int32_t>(kernels_data[0].kernels.size()) - 1;
                }
            }

            // Update default update_dispatch_data_func function
            if (idx.slm >= 0 || idx.dyn_b >= 0) {
                SetDispatchDataFunc(kernels_data[0], idx);
            }
        }
    }

    return kernels_data;
}

KernelsData FullyConnected_bf_tiled::GetKernelsDataForAutoTune(const Params& params) const {
    KernelsData res = {};
    for (size_t idx = 0; idx < auto_tune_params.size(); ++idx) {
        KernelsData kds = GetTunedKernelsDataByIndex(params, static_cast<int>(idx));

        if (!kds.empty()) {
            res.emplace_back(kds[0]);
        }
    }

    return res;
}

KernelsData FullyConnected_bf_tiled::GetKernelsData(const Params& params) const {
    KernelsData res = {};
    const auto& fc_params = static_cast<const fully_connected_params&>(params);
    auto tparams = GetAutoTuneParams(fc_params);

    KernelsData kds = GetTunedKernelsDataByIndex(params, -1);
    if (!kds.empty()) {
        res.emplace_back(kds[0]);
    }

    return res;
}

std::pair<KernelsData, FullyConnected_bf_tiled::DispatchIndices> FullyConnected_bf_tiled::GetMultiKernelsData(const Params& params,
                                                                                                              DataLayout dl,
                                                                                                              WeightsLayout wl,
                                                                                                              const std::string exeMode,
                                                                                                              int autoTuneIndex) const {
    if (!Validate(params)) {
        return {KernelsData(), {}};
    }

    DispatchIndices idx;
    const auto& fc_params = static_cast<const fully_connected_params&>(params);

    size_t quantize_grp_size = get_dynamic_quantize_group_size(fc_params);
    OPENVINO_ASSERT(quantize_grp_size != 0, "Error: quantize_grp_size is zero.");

    bool bProperInput = fc_params.inputs[0].GetLayout() == dl;
    if (!bProperInput && !fc_params.inputs[0].PitchesDifferFromLogicalDims()) {
        bProperInput = (dl == DataLayout::fb && fc_params.inputs[0].GetLayout() == DataLayout::fyxb) ||
                       (dl == DataLayout::bf && fc_params.inputs[0].GetLayout() == DataLayout::bfyx);
    }

    KernelData kd = KernelData::Default<fully_connected_params>(params, 2);
    fully_connected_params& new_params = *static_cast<fully_connected_params*>(kd.params.get());

    if (!bProperInput) {
        new_params.inputs[0] = new_params.inputs[0].TransformIgnorePadding(dl);
        kd.reorderInput = true;
    }

    bool succeed = UpdateWeightsParams(new_params, wl, kd.weightsReorderParams, GetSupportedKey());
    if (!succeed) {
        return {{}, {}};
    }

    int inputs_count = 1;
    if (new_params.compressed) {
        inputs_count++;
        if (new_params.has_decompression_zp && !new_params.scalar_zp) {
            inputs_count++;
        }
    }

    // Generate dispatch data for KernelType::DEFAULT
    int kernel_number = 0;
    const DispatchData dispatchData = SetDefault(new_params, autoTuneIndex, kernel_number);

    // Dynamic-quantize kernel
    idx.quantize = kernel_number;
    {
        auto& quan_kernel = kd.kernels[0];
        DispatchData dyn_quan_dispatch = dispatchData;
        auto input_size = std::max(fc_params.inputs[0].PhysicalSize(), get_input_bf_size(fc_params).second);
        if (!params.is_shape_agnostic) {
            input_size = std::max(input_size, Align(get_input_bf_size(fc_params).first, lws_batches) * get_input_bf_size(fc_params).second);
        }

        dyn_quan_dispatch.gws = {(input_size / quantize_grp_size), 1, 1};
        dyn_quan_dispatch.lws = {1, 1, 1};

        quan_kernel.params.workGroups.global = dyn_quan_dispatch.gws;
        quan_kernel.params.workGroups.local = dyn_quan_dispatch.lws;
        quan_kernel.skip_execution = false;

        auto quan_entry_point = GetEntryPoint(kernelName, fc_params.layerID, params, kernel_number);
        auto quan_cldnn_jit = GetJitConstants(new_params, dyn_quan_dispatch);
        quan_cldnn_jit.AddConstant(MakeJitConstant("FC_KERNEL_DYNAMIC_QUANTIZE", 1));
        auto quan_jit = CreateJit(kernelName, quan_cldnn_jit, quan_entry_point);

        FillCLKernelData(quan_kernel,
                         dyn_quan_dispatch,
                         params.engineInfo,
                         kernelName,
                         quan_jit,
                         quan_entry_point,
                         exeMode,  // No exec mode
                         false,
                         false,
                         1,  // Only INPUT_0 is used for quantizing
                         0,  // No fused ops
                         0,  // No output
                         fc_params.is_shape_agnostic);

        quan_kernel.params.arguments.clear();  // Clear original output argument
        quan_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INPUT, 0});
        quan_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        quan_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        // char type quantized input
        kd.internalBuffers.push_back(input_size);
        // half type of de_quan_scale and activation sum for each quantized group
        kd.internalBuffers.push_back((input_size / quantize_grp_size) * 2 * 2);
        kernel_number++;
    }
    kd.internalBufferDataType = Datatype::F16;

    // FC kernel for dynamic quantized input with KernelType::DEFAULT
    idx.default_fc = kernel_number;
    {
        auto entry_point = GetEntryPoint(kernelName, fc_params.layerID, params, kernel_number);
        auto cldnn_jit = GetJitConstants(new_params, dispatchData);
        auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

        auto& fc_kernel = kd.kernels[1];
        fc_kernel.params.workGroups.global = dispatchData.gws;
        fc_kernel.params.workGroups.local = dispatchData.lws;
        fc_kernel.skip_execution = false;

        FillCLKernelData(fc_kernel,
                         dispatchData,
                         params.engineInfo,
                         kernelName,
                         jit,
                         entry_point,
                         exeMode,
                         true,
                         !fc_params.bias.empty(),
                         inputs_count,
                         GetFusedPrimitiveInputsCount(params),
                         1,
                         fc_params.is_shape_agnostic);

        fc_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        fc_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        kernel_number++;
    }

    const DispatchData slm_Data = SetDefault(new_params, autoTuneIndex, kernel_number);
    auto slm_params = GetAutoTuneParams(fc_params, KernelType::SLM, autoTuneIndex);
    auto can_select_slm_kernel = slm_params.kernel_type == KernelType::SLM;
    // FC kernel for dynamic quantized input with KernelType::SLM
    if (params.is_shape_agnostic && can_select_slm_kernel) {
        idx.slm = kernel_number;
        kd.kernels.resize(kernel_number + 1);

        auto entry_point = GetEntryPoint(kernelName, fc_params.layerID, params, kernel_number);
        auto cldnn_jit = GetJitConstants(new_params, slm_Data);
        auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

        auto& sa_kernel = kd.kernels[2];
        sa_kernel.params.workGroups.global = slm_Data.gws;
        sa_kernel.params.workGroups.local = slm_Data.lws;
        sa_kernel.skip_execution = false;

        FillCLKernelData(sa_kernel,
                         slm_Data,
                         params.engineInfo,
                         kernelName,
                         jit,
                         entry_point,
                         slm_params.exec_options,
                         true,
                         !fc_params.bias.empty(),
                         inputs_count,
                         GetFusedPrimitiveInputsCount(params),
                         1,
                         fc_params.is_shape_agnostic);

        sa_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        sa_kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        kernel_number++;
    }

    // FC kernel with dyn_b dispatch (no dynamic quantization, reads original F16 input)
    if (params.is_shape_agnostic && FullyConnected_bf_tiled_dyn_b::IsBeneficial(fc_params)) {
        idx.dyn_b = kernel_number;
        FullyConnected_bf_tiled_dyn_b dyn_b_impl;
        auto dyn_b_dispatch = dyn_b_impl.SetDefault(new_params);
        auto dyn_b_jit_constants = dyn_b_impl.GetJitConstants(new_params, dyn_b_dispatch);

        kd.kernels.resize(kernel_number + 1);

        auto dyn_b_entry_point = GetEntryPoint("fully_connected_gpu_bf_tiled_dyn_b", fc_params.layerID, params, kernel_number);
        auto dyn_b_jit = CreateJit("fully_connected_gpu_bf_tiled_dyn_b", dyn_b_jit_constants, dyn_b_entry_point);

        auto& dyn_b_kernel = kd.kernels[kernel_number];
        dyn_b_kernel.params.workGroups.global = dyn_b_dispatch.gws;
        dyn_b_kernel.params.workGroups.local = dyn_b_dispatch.lws;
        dyn_b_kernel.skip_execution = false;

        FillCLKernelData(dyn_b_kernel,
                         dyn_b_dispatch,
                         params.engineInfo,
                         "fully_connected_gpu_bf_tiled_dyn_b",
                         dyn_b_jit,
                         dyn_b_entry_point,
                         EXE_MODE_DEFAULT,
                         true,
                         !fc_params.bias.empty(),
                         inputs_count,
                         GetFusedPrimitiveInputsCount(params),
                         1,
                         fc_params.is_shape_agnostic);
        // dyn_b reads original F16 input (no INTERNAL_BUFFER args)
    }

    kd.autoTuneIndex = autoTuneIndex;
    return {{kd}, idx};
}
}  // namespace kernel_selector
