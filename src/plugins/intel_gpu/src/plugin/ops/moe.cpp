// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "openvino/op/moe.hpp"

#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/moe_gather.hpp>
#include <intel_gpu/primitives/moe_scatter_reduction.hpp>
#include <intel_gpu/primitives/swiglu.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <limits>

#include "ov_ops/moe_compressed.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/primitives/moe_gemm.hpp"
#include "intel_gpu/primitives/moe_mask_gen.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "moe_offload_constant.hpp"

namespace ov::intel_gpu {
using namespace cldnn;

// Resolves OTD (offload-to-disk) parameters for a GEMM3_SWIGLU MOECompressed op.
// OFFLOAD_RATIO specifies the percentage of experts offloaded to disk (0-100).
// For ratios 1-100, GPU-resident LRU slots = max(1, num_expert * (100 - ratio) / 100); ratio=0 means all resident (no OTD).
// Only the routed weights are streamed, and only if the graph consumes them exactly as stored in the weights file;
// otherwise the layer stays fully resident. Scales and zero points are always resident.
// Returns true when OTD is enabled (lru_expert_num > 0).
static bool prepare_moe_otd_params(ProgramBuilder& p,
                                   const std::shared_ptr<ov::op::internal::MOECompressed>& op,
                                   std::vector<size_t>& weight_bin_offsets,
                                   std::filesystem::path& weights_path,
                                   size_t& lru_expert_num) {
    using input_idx = cldnn::moe_3gemm_fused_compressed::input_index;
    std::string resident_reason;
    lru_expert_num = get_moe_offload_slot_count(*op, p.get_config().get_offload_ratio(), &resident_reason);
    if (lru_expert_num == 0) {
        GPU_DEBUG_IF(p.get_config().get_offload_ratio() > 0) {
            GPU_DEBUG_INFO << "MOE OTD disabled for " << op->get_friendly_name() << ": " << resident_reason << std::endl;
        }
        return false;
    }

    OPENVINO_ASSERT(p.get_config().get_num_streams() == 1,
                    "[GPU] OFFLOAD_RATIO=",
                    p.get_config().get_offload_ratio(),
                    " supports a single stream only, but the model is compiled with ",
                    p.get_config().get_num_streams(),
                    " streams. Set NUM_STREAMS=1 and do not use the THROUGHPUT performance hint.");

    weights_path = std::filesystem::path(p.get_config().get_weights_path());
    OPENVINO_ASSERT(!weights_path.empty(),
                    "ov::weights_path property is not set. OTD requires a valid path to the model .bin file. "
                    "Please set ov::weights_path when compiling the model.");
    // Without mmap the file offsets are in the IR attributes of the constants
    for (const auto index : {input_idx::weight_0, input_idx::weight_1, input_idx::weight_2}) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(static_cast<size_t>(index)));
        weight_bin_offsets.push_back(get_weights_file_offset(*constant, weights_path));
    }
    return true;
}

static bool can_fuse_gemm2_to_3gemm(const ProgramBuilder& p,
                                    const std::shared_ptr<ov::op::internal::MOECompressed>& op,
                                    const std::vector<cldnn::input_info>& input_infos) {
#ifndef OV_GPU_WITH_ONEDNN_MICROKERNELS
    (void)p;
    (void)op;
    (void)input_infos;
    return false;
#else
    const auto& config = op->get_config();
    if (config.expert_type != ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP ||
        config.activation_type != ov::op::internal::MOE::Activation_type::SWIGLU) {
        return false;
    }
    const size_t expected_inputs = config.has_zp ? 11u : 9u;
    if (input_infos.size() != expected_inputs || !p.get_config().get_use_onednn() || p.get_config().get_offload_ratio() != 0 ||
        config.num_shared_expert != 0) {
        return false;
    }
    const auto& dev_info = p.get_engine().get_device_info();
    if (!dev_info.supports_immad || dev_info.arch == cldnn::gpu_arch::unknown || config.num_expert == 0 || config.num_expert > 256 ||
        config.num_expert > dev_info.max_work_group_size || config.top_k == 0 || config.top_k > config.num_expert ||
        (config.gate_idx != 0 && config.gate_idx != 1)) {
        return false;
    }
    if (op->get_input_element_type(0) != ov::element::f16 || op->get_output_element_type(0) != ov::element::f16 ||
        op->get_input_element_type(1) != ov::element::f16 || op->get_input_element_type(2) != ov::element::i32) {
        return false;
    }
    if (config.inter_size < 2 || (config.inter_size % 2) != 0 || config.hidden_size == 0) {
        return false;
    }

    const size_t single_inter = config.inter_size / 2;
    const size_t hidden = config.hidden_size;
    const size_t num_expert = config.num_expert;
    const size_t gu_gs = config.group_size == std::numeric_limits<size_t>::max() ? hidden : config.group_size;
    const size_t dn_gs = config.group_size == std::numeric_limits<size_t>::max() ? single_inter : config.group_size;
    if (gu_gs == 0 || dn_gs == 0 || (hidden % gu_gs) != 0 || (single_inter % dn_gs) != 0) {
        return false;
    }

    auto is_supported_wei = [](ov::element::Type dt) {
        return dt == ov::element::u4 || dt == ov::element::i4 || dt == ov::element::u8 || dt == ov::element::i8;
    };

    const size_t bias_up_idx = config.has_zp ? 6u : 5u;
    const size_t down_w_idx = config.has_zp ? 7u : 6u;
    const size_t down_s_idx = config.has_zp ? 8u : 7u;
    const size_t bias_dn_idx = config.has_zp ? 10u : 8u;

    const auto gu_w_dt = op->get_input_element_type(3);
    const auto dn_w_dt = op->get_input_element_type(down_w_idx);
    if (!is_supported_wei(gu_w_dt) || !is_supported_wei(dn_w_dt)) {
        return false;
    }
    if (op->get_input_element_type(4) != ov::element::f16 || op->get_input_element_type(down_s_idx) != ov::element::f16 ||
        op->get_input_element_type(bias_up_idx) != ov::element::f16 || op->get_input_element_type(bias_dn_idx) != ov::element::f16) {
        return false;
    }

    for (size_t idx : {size_t{3}, size_t{4}, bias_up_idx, down_w_idx, down_s_idx, bias_dn_idx}) {
        if (!op->get_input_partial_shape(idx).is_static()) {
            return false;
        }
    }
    const auto gu_w_shape = op->get_input_partial_shape(3).to_shape();
    const auto dn_w_shape = op->get_input_partial_shape(down_w_idx).to_shape();
    const auto gu_s_shape = op->get_input_partial_shape(4).to_shape();
    const auto dn_s_shape = op->get_input_partial_shape(down_s_idx).to_shape();
    const auto bias_up_shape = op->get_input_partial_shape(bias_up_idx).to_shape();
    const auto bias_dn_shape = op->get_input_partial_shape(bias_dn_idx).to_shape();
    if (gu_w_shape.size() < 3 || gu_w_shape[0] != num_expert || ov::shape_size(gu_w_shape) != num_expert * config.inter_size * hidden) {
        return false;
    }
    if (dn_w_shape.size() < 3 || dn_w_shape[0] != num_expert || ov::shape_size(dn_w_shape) != num_expert * hidden * single_inter) {
        return false;
    }
    const size_t expected_gu_groups = (config.group_size == std::numeric_limits<size_t>::max()) ? 1u : (hidden / gu_gs);
    const size_t expected_dn_groups = (config.group_size == std::numeric_limits<size_t>::max()) ? 1u : (single_inter / dn_gs);
    const size_t gu_s_groups = gu_s_shape.size() >= 3 ? gu_s_shape[2] : 1u;
    const size_t dn_s_groups = dn_s_shape.size() >= 3 ? dn_s_shape[2] : 1u;
    if (gu_s_shape.size() < 2 || gu_s_shape[0] != num_expert || gu_s_groups != expected_gu_groups ||
        ov::shape_size(gu_s_shape) != num_expert * config.inter_size * expected_gu_groups) {
        return false;
    }
    if (dn_s_shape.size() < 2 || dn_s_shape[0] != num_expert || dn_s_groups != expected_dn_groups ||
        ov::shape_size(dn_s_shape) != num_expert * hidden * expected_dn_groups) {
        return false;
    }
    if (bias_up_shape.size() < 2 || bias_up_shape[0] != num_expert || ov::shape_size(bias_up_shape) != num_expert * config.inter_size) {
        return false;
    }
    if (bias_dn_shape.size() < 2 || bias_dn_shape[0] != num_expert || ov::shape_size(bias_dn_shape) != num_expert * hidden) {
        return false;
    }

    bool gu_has_zp = false;
    bool dn_has_zp = false;
    if (config.has_zp) {
        auto check_zp = [&](size_t zp_idx, ov::element::Type wei_dt, const ov::Shape& s_shape, bool& proj_has_zp) {
            const auto& zp_ps = op->get_input_partial_shape(zp_idx);
            if (!zp_ps.is_static()) {
                return false;
            }
            const auto zp_shape = zp_ps.to_shape();
            const auto zp_dt = op->get_input_element_type(zp_idx);
            if (zp_dt == ov::element::dynamic || ov::shape_size(zp_shape) == 0) {
                proj_has_zp = false;
                return zp_dt == ov::element::dynamic && ov::shape_size(zp_shape) == 0;
            }
            proj_has_zp = true;
            const bool valid_type = zp_dt == ov::element::u4 || zp_dt == ov::element::i4 || zp_dt == ov::element::u8 || zp_dt == ov::element::i8;
            const bool width_ok = zp_dt.bitwidth() == wei_dt.bitwidth() || (wei_dt.bitwidth() == 4 && zp_dt.bitwidth() == 8);
            if (!valid_type || !width_ok) {
                return false;
            }
            if (ov::shape_size(zp_shape) == 1) {
                return zp_dt == ov::element::u8 || zp_dt == ov::element::i8;
            }
            return zp_shape == s_shape;
        };
        if (!check_zp(5u, gu_w_dt, gu_s_shape, gu_has_zp) || !check_zp(9u, dn_w_dt, dn_s_shape, dn_has_zp)) {
            return false;
        }
    }

    const size_t sg = dev_info.arch >= cldnn::gpu_arch::xe2 ? 32u : 16u;
    if ((hidden % sg) != 0) {
        return false;
    }

    const bool fast_gu = dev_info.arch >= cldnn::gpu_arch::xe3p && dev_info.max_work_group_size >= 128u &&
                         (gu_w_dt == ov::element::u4 || gu_w_dt == ov::element::i4) && hidden >= 64u && (hidden % 64u) == 0u &&
                         single_inter >= 8u && (single_inter % 8u) == 0u && gu_gs >= 32u && (gu_gs % 32u) == 0u &&
                         (8u * (hidden / gu_gs)) <= (gu_has_zp ? 2048u : 4096u);
    const bool fast_dn = dev_info.arch >= cldnn::gpu_arch::xe3p && dev_info.max_work_group_size >= 128u &&
                         (dn_w_dt == ov::element::u4 || dn_w_dt == ov::element::i4) && single_inter >= 64u && (single_inter % 64u) == 0u &&
                         hidden >= 8u && (hidden % 8u) == 0u && dn_gs >= 32u && (dn_gs % 32u) == 0u &&
                         (8u * (single_inter / dn_gs)) <= 4096u;

    auto iter_for_k = [&](size_t k, size_t gs) -> size_t {
        if (gs >= 2u * sg) {
            return std::min(gs, size_t{128});
        }
        return (k % (4u * sg) == 0u) ? (4u * sg) : (2u * sg);
    };
    const size_t min_gs = std::min(gu_gs, dn_gs);
    const size_t shared_iter = (min_gs >= 2u * sg)
                                   ? std::min(min_gs, size_t{128})
                                   : ((hidden % (4u * sg) == 0u && single_inter % (4u * sg) == 0u) ? (4u * sg) : (2u * sg));
    auto check_fallback_proj = [&](size_t k, size_t n_out, size_t gs, size_t fake_gs) {
        const size_t epl = fake_gs / sg;
        if ((fake_gs % sg) != 0u || (epl != 2u && epl != 4u && epl != 8u)) {
            return false;
        }
        const bool fits = gs < fake_gs ? (gs == sg) : ((gs % fake_gs) == 0u);
        return fits && (k % fake_gs) == 0u && (n_out % 32u) == 0u;
    };

    if (!fast_gu && !check_fallback_proj(hidden, single_inter, gu_gs, (!fast_gu && !fast_dn) ? shared_iter : iter_for_k(hidden, gu_gs))) {
        return false;
    }
    if (!fast_dn && !check_fallback_proj(single_inter, hidden, dn_gs, (!fast_gu && !fast_dn) ? shared_iter : iter_for_k(single_inter, dn_gs))) {
        return false;
    }
    return true;
#endif
}

static void CreateMOECompressedOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::MOECompressed>& op) {
    auto inputs = p.GetInputInfo(op);
    const auto& config = op->get_config();
    std::vector<cldnn::input_info> input_infos;
    for (const auto& input : inputs) {
        input_infos.push_back(cldnn::input_info(input));
    }
    if (config.expert_type == ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU) {
        const size_t base_inputs = 12;
        const size_t shared_inputs = config.num_shared_expert > 0 ? 10 : 0;
        const size_t expected_inputs = base_inputs + shared_inputs;
        validate_inputs_count(op, {expected_inputs});

        // Resolve OTD (offload-to-disk) parameters; no-op when OFFLOAD_RATIO == 0.
        std::vector<size_t> weight_bin_offsets;
        std::filesystem::path weights_path;
        size_t lru_expert_num = 0;
        prepare_moe_otd_params(p, op, weight_bin_offsets, weights_path, lru_expert_num);

        const std::string layerName = layer_type_name_ID(op);
        const cldnn::moe_3gemm_fused_compressed moe(layerName, input_infos, config, weight_bin_offsets, weights_path, lru_expert_num);
        p.add_primitive(*op, moe);
    } else if (can_fuse_gemm2_to_3gemm(p, op, input_infos)) {
        const auto& bias_up_info = config.has_zp ? input_infos[6] : input_infos[5];
        const auto& down_w_info = config.has_zp ? input_infos[7] : input_infos[6];
        const auto& down_s_info = config.has_zp ? input_infos[8] : input_infos[7];
        const auto& bias_dn_info = config.has_zp ? input_infos[10] : input_infos[8];
        const auto& zp0_info = config.has_zp ? input_infos[5] : bias_up_info;
        const auto& zp2_info = config.has_zp ? input_infos[9] : bias_dn_info;

        std::vector<cldnn::input_info> fused_inputs = {
            input_infos[0],  // 0: HIDDEN_STATES
            input_infos[1],  // 1: TOPK_WEIGHTS
            input_infos[2],  // 2: TOPK_INDICES
            input_infos[3],  // 3: WEIGHT_0 (interleaved gate_up_weight [E, 2*I, G_gu, gs])
            input_infos[4],  // 4: SCALE_0  (gate_up_scale [E, 2*I, G_gu, 1])
            zp0_info,        // 5: ZP_0     (gate_up_zp or bias_up placeholder)
            bias_up_info,    // 6: WEIGHT_1 -> GEMM2_BIAS_UP [E, 1, 2*I]
            bias_dn_info,    // 7: SCALE_1  -> GEMM2_BIAS_DOWN [E, 1, H]
            bias_dn_info,    // 8: ZP_1     (unused placeholder)
            down_w_info,     // 9: WEIGHT_2 (down_weight [E, H, G_d, gs])
            down_s_info,     // 10: SCALE_2 (down_scale [E, H, G_d, 1])
            zp2_info,        // 11: ZP_2    (down_zp or bias_dn placeholder)
        };
        auto fused_config = config;
        fused_config.inter_size = config.inter_size / 2;
        if (fused_config.out_type == ov::element::dynamic) {
            fused_config.out_type = op->get_output_element_type(0);
        }
        const std::string layerName = layer_type_name_ID(op);
        const cldnn::moe_3gemm_fused_compressed moe(layerName, fused_inputs, fused_config, {}, {}, 0, /*is_gemm2_bias_swiglu_clamp=*/true);
        p.add_primitive(*op, moe);
    } else {
        // Create GEMM2_BIAS_SWIGLU_CLAMP specific primitives
        // input0 : input {#tokens, hidden_size}
        // input1 : topk_weight {#tokens, num_experts_per_token}
        // input2 : topk_idx {#tokens, num_experts_per_token}
        // input3 : compressed_weights_input_up {#experts, ofm, num_groups, group_size}
        // input4 : scale_input_up {#experts, ofm, num_groups, 1}
        // input5 : bias_up {#experts, 1, ofm}
        // input6 : compressed_weights_input_down {#experts, ofm, num_groups, group_size}
        // input7 : scale_input_down {#experts, ofm, num_groups, 1}
        // input8 : bias_down {#experts, 1, ofm}
        // moe_mask_gen
        // moe_gather
        // moe_gemm_up + bias
        // swiglu_with_clamp
        // moe_gemm_down + bias
        // moe_scatter_reduce
        std::string prim_name_base = layer_type_name_ID(op);
        auto moe_mask_gen_name = prim_name_base + "_moe_mask_gen";
        auto moe_mask_gen_reshape_name = prim_name_base + "_moe_mask_gen_reshape";
        auto moe_gather_name = prim_name_base + "_moe_gather";
        auto moe_bias_up_name = prim_name_base + "_moe_bias_up";
        auto moe_gemm_up_name = prim_name_base + "_moe_gemm_up";
        auto moe_swiglu_name = prim_name_base + "_moe_swiglu";
        auto moe_gemm_down_name = prim_name_base + "_moe_gemm_down";
        auto moe_bias_down_name = prim_name_base + "_moe_bias_down";
        auto moe_scatter_reduce_name = prim_name_base + "_moe_scatter_reduce";
        auto moe_mask_gen_prim = cldnn::moe_mask_gen(moe_mask_gen_name,
                                                     input_infos[2],  // topk indices
                                                     static_cast<int32_t>(config.num_expert),
                                                     static_cast<int32_t>(config.top_k),
                                                     true);
        p.add_primitive(*op, moe_mask_gen_prim);
        auto moe_mask_gen_reshape_prim =
            cldnn::moe_mask_gen_reshape(moe_mask_gen_reshape_name,
                                        input_info(moe_mask_gen_prim, moe_mask_gen::MoEMaskGenOutputIdx::TOKENS_PER_EXPERT),
                                        input_info(moe_mask_gen_prim, moe_mask_gen::MoEMaskGenOutputIdx::EXPERTS_INFO_START_IDX),
                                        input_info(moe_mask_gen_prim, moe_mask_gen::MoEMaskGenOutputIdx::EXPERTS_ID),
                                        input_info(moe_mask_gen_prim, moe_mask_gen::MoEMaskGenOutputIdx::TOKENS_LENS_PER_EXPERT),
                                        input_info(moe_mask_gen_prim, moe_mask_gen::MoEMaskGenOutputIdx::NUM_ACTUALLY_USED_EXPERTS));
        p.add_primitive(*op, moe_mask_gen_reshape_prim);
        auto moe_gather_prim = cldnn::moe_gather(moe_gather_name,
                                                 input_infos[0],  // input
                                                 input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_PER_EXPERT),
                                                 config);
        p.add_primitive(*op, moe_gather_prim);
        std::vector<cldnn::input_info> moe_gemm_up_inputs = {
            input_info(moe_gather_name),  // topk_weight
            input_infos[3],               // compressed_weights_input_up
            input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_ID),
            input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_INFO_START_IDX),
            input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_LENS_PER_EXPERT)};
        size_t down_idx = 0;
        if (config.has_zp) {
            moe_gemm_up_inputs.push_back(input_infos[6]);  // bias_up
            moe_gemm_up_inputs.push_back(input_infos[4]);  // scale_input_up
            moe_gemm_up_inputs.push_back(input_infos[5]);  // zp_input_up
            down_idx = 7;
        } else {
            moe_gemm_up_inputs.push_back(input_infos[5]);  // bias_up
            moe_gemm_up_inputs.push_back(input_infos[4]);  // scale_input_up
            down_idx = 6;
        }
        auto moe_gemm_up = cldnn::moe_gemm(moe_gemm_up_name, moe_gemm_up_inputs, config);
        moe_gemm_up.has_bias = true;
        p.add_primitive(*op, moe_gemm_up);

        // GPT-OSS swiglu: stride-2 interleave (gate=swish, up=clamp+add).
        auto moe_swiglu_prim = cldnn::swiglu(moe_swiglu_name,
                                             input_info(moe_gemm_up_name),
                                             2,  // axis
                                             2,  // glu_stride
                                             ov::op::internal::GLU::GluType::Swish,
                                             config.gate_idx,
                                             -config.expert_alpha,  // clamp_min
                                             config.expert_alpha,   // clamp_max
                                             config.expert_beta,    // swish beta
                                             1.0F,                  // up_add_val
                                             cldnn::tensor(),
                                             config.scale_factor.value_or(-1.0F));  // activations scaling
        p.add_primitive(*op, moe_swiglu_prim);
        std::vector<cldnn::input_info> moe_gemm_down_inputs = {
            input_info(moe_swiglu_name),
            input_infos[down_idx],  // compressed_weights_input_down
            input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_ID),
            input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_INFO_START_IDX),
            input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_LENS_PER_EXPERT),
        };

        if (config.has_zp) {
            moe_gemm_down_inputs.push_back(input_infos[down_idx + 3]);  // bias_up
            moe_gemm_down_inputs.push_back(input_infos[down_idx + 1]);  // scale_input_up
            moe_gemm_down_inputs.push_back(input_infos[down_idx + 2]);  // zp_input_up
        } else {
            moe_gemm_down_inputs.push_back(input_infos[down_idx + 2]);  // bias_up
            moe_gemm_down_inputs.push_back(input_infos[down_idx + 1]);  // scale_input_up
        }

        auto moe_gemm_down = cldnn::moe_gemm(moe_gemm_down_name, moe_gemm_down_inputs, config);
        moe_gemm_down.has_bias = true;
        p.add_primitive(*op, moe_gemm_down);
        auto moe_scatter_reduce_prim =
            cldnn::moe_scatter_reduction(moe_scatter_reduce_name,
                                         input_info(moe_gemm_down_name),
                                         input_infos[2],
                                         input_infos[1],
                                         input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_PER_EXPERT),
                                         input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_INFO_START_IDX),
                                         input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_LENS_PER_EXPERT),
                                         input_info(moe_mask_gen_reshape_name, moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_ID),
                                         config,
                                         true);
        p.add_primitive(*op, moe_scatter_reduce_prim);
    }
}

REGISTER_FACTORY_IMPL(internal, MOECompressed);

}  // namespace ov::intel_gpu
