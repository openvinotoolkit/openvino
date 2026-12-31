// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformation_pipeline.h"

#include "defs.hpp"

// Operations
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <vector>

#include "itt.h"
#include "low_precision/common/precisions_restriction.hpp"
#include "low_precision/common/quantization_granularity_restriction.hpp"
#include "low_precision/layer_transformation.hpp"
#include "low_precision/qdq_stripping.hpp"
#include "low_precision/quantization_details.hpp"
#include "nodes/fullyconnected.h"
#include "nodes/gather.h"
#include "nodes/rms_norm.h"
#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/descriptor/tensor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_input.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/itt.hpp"
#include "openvino/op/abs.hpp"
#if defined(OPENVINO_ARCH_ARM64)
#    include "openvino/op/add.hpp"
#    include "openvino/op/equal.hpp"
#    include "openvino/op/floor.hpp"
#    include "openvino/op/greater.hpp"
#    include "openvino/op/greater_eq.hpp"
#    include "openvino/op/less.hpp"
#    include "openvino/op/less_eq.hpp"
#    include "openvino/op/maximum.hpp"
#    include "openvino/op/minimum.hpp"
#    include "openvino/op/multiply.hpp"
#    include "openvino/op/negative.hpp"
#    include "openvino/op/not_equal.hpp"
#    include "openvino/op/squared_difference.hpp"
#    include "openvino/op/subtract.hpp"
#endif
#include "openvino/op/avg_pool.hpp"
#if !defined(OPENVINO_ARCH_ARM64)
#    include "openvino/op/bitwise_not.hpp"
#    include "openvino/op/util/binary_elementwise_bitwise.hpp"
#endif
#include "openvino/op/broadcast.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gated_residual.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#if !defined(OPENVINO_ARCH_RISCV64)
#    include "openvino/op/softmax.hpp"
#endif
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "ov_ops/gather_matmul.hpp"

// Common transformations
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/node_registry.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/pass/validate.hpp"
#include "selective_build.h"
#include "transformations/common_optimizations/activations_scaling.hpp"
#include "transformations/common_optimizations/add_fake_quantize_fusion.hpp"
#include "transformations/common_optimizations/augru_cell_fusion.hpp"
#include "transformations/common_optimizations/common_optimizations.hpp"
#include "transformations/common_optimizations/convert_quantize_dequantize.hpp"
#include "transformations/common_optimizations/fq_mul_fusion.hpp"
#include "transformations/common_optimizations/fuse_gated_delta_net.hpp"
#include "transformations/common_optimizations/fuse_qsa_indexer.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/lora_subgraph_fusion.hpp"
#include "transformations/common_optimizations/lstm_cell_fusion.hpp"
#include "transformations/common_optimizations/mark_precision_sensitive_shapeof_subgraphs.hpp"
#include "transformations/common_optimizations/mark_rope_input_to_keep_in_mixed_precision.hpp"
#include "transformations/common_optimizations/matmul_const_transposes_extraction.hpp"
#include "transformations/common_optimizations/move_eltwise_up_data_movement.hpp"
#include "transformations/common_optimizations/mul_fake_quantize_fusion.hpp"
#include "transformations/common_optimizations/ngram_hash_function_fusion.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/common_optimizations/reshape_prelu.hpp"
#include "transformations/common_optimizations/rms_fusion.hpp"
#include "transformations/common_optimizations/sdpa_fusion.hpp"
#include "transformations/common_optimizations/transpose_sinking.hpp"
#include "transformations/common_optimizations/weights_dequantize_to_fake_quantize.hpp"
#include "transformations/common_optimizations/wrap_interpolate_into_transposes.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/cpu_opset/common/pass/decompose_rms_norm.hpp"
#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"
#include "transformations/fp16_compression/convert_compression_only_to_legacy.hpp"
#include "transformations/fp16_compression/disable_bf16_comp_ltx_rope.hpp"
#include "transformations/fp16_compression/mark_decompression_convert_constant_folding.hpp"
#include "transformations/fp16_compression/mark_floatpoint_range.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "transformations/fp16_compression/mark_sum_div_count.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/op_conversions/convert_avgpool_downgrade.hpp"
#include "transformations/op_conversions/convert_batch_to_space.hpp"
#include "transformations/op_conversions/convert_broadcast3.hpp"
#include "transformations/op_conversions/convert_broadcast_to_tiles.hpp"
#include "transformations/op_conversions/convert_depth_to_space.hpp"
#include "transformations/op_conversions/convert_gather_downgrade.hpp"
#include "transformations/op_conversions/convert_gather_to_compressed.hpp"
#include "transformations/op_conversions/convert_gather_upgrade.hpp"
#include "transformations/op_conversions/convert_gelu.hpp"
#include "transformations/op_conversions/convert_interpolate1_to_interpolate4.hpp"
#include "transformations/op_conversions/convert_linear_attention_to_gated_delta_net.hpp"
#include "transformations/op_conversions/convert_maxpool_downgrade.hpp"
#include "transformations/op_conversions/convert_mod.hpp"
#include "transformations/op_conversions/convert_previous_nms_to_nms_9.hpp"
#include "transformations/op_conversions/convert_reduce_to_pooling.hpp"
#include "transformations/op_conversions/convert_roi_align_v3_to_v9.hpp"
#include "transformations/op_conversions/convert_roi_align_v9_to_v3.hpp"
#include "transformations/op_conversions/convert_scatter_nd_update15_downgrade.hpp"
#include "transformations/op_conversions/convert_sequences_to_tensor_iterator.hpp"
#include "transformations/op_conversions/convert_shapeof3.hpp"
#include "transformations/op_conversions/convert_slice_to_strided_slice.hpp"
#include "transformations/op_conversions/convert_slicescatter.hpp"
#include "transformations/op_conversions/convert_space_to_batch.hpp"
#include "transformations/op_conversions/convert_space_to_depth.hpp"
#include "transformations/op_conversions/convert_ti_to_sequences.hpp"
#include "transformations/op_conversions/convert_topk11_downgrade.hpp"
#include "transformations/op_conversions/convert_weight_compressed_conv1x1_to_matmul.hpp"
#include "transformations/op_conversions/detection_output_downgrade.hpp"
#include "transformations/op_conversions/detection_output_upgrade.hpp"
#include "transformations/op_conversions/eye_decomposition.hpp"
#include "transformations/op_conversions/fake_convert_decomposition.hpp"
#include "transformations/op_conversions/fq_decomposition.hpp"
#include "transformations/op_conversions/gelu7_downgrade.hpp"
#include "transformations/op_conversions/gru_cell_decomposition.hpp"
#include "transformations/op_conversions/hswish_decomposition.hpp"
#include "transformations/op_conversions/lstm_cell_decomposition.hpp"
#include "transformations/op_conversions/mvn6_decomposition.hpp"
#include "transformations/op_conversions/normalize_l2_decomposition.hpp"
#include "transformations/op_conversions/rnn_cell_decomposition.hpp"
#include "transformations/op_conversions/simplify_ctc_greedy_decoder_seq_len.hpp"
#include "transformations/op_conversions/softmax_decomposition.hpp"
#include "transformations/op_conversions/softsign_decomposition.hpp"
#include "transformations/op_conversions/unique_decomposition.hpp"
#include "transformations/opset_conversions/convert_opset2_to_opset1.hpp"
#include "transformations/paged_attention/convert_pagedattn_inputs.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/rt_info/original_precision_attribute.hpp"
#include "transformations/smart_reshape/matmul_sr.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"
#include "transformations/utils/utils.hpp"
#include "utils/general_utils.h"
#include "utils/ngraph_transformation.hpp"

// LPT transformations
#include "low_precision/add.hpp"
#include "low_precision/convert_subtract_constant.hpp"
#include "low_precision/low_precision.hpp"
#include "low_precision/multiply_to_group_convolution.hpp"
#include "low_precision/network_helper.hpp"
#include "low_precision/rt_info/bias_attribute.hpp"
#include "transformations/low_precision/mark_dequantization_subgraph.hpp"

// CPU specific transformations
#include "transformations/cpu_opset/common/pass/clamp_bf16_scalar_constants.hpp"
#include "transformations/cpu_opset/common/pass/disable_bf16_comp_cumsum_sin_gen.hpp"
#include "transformations/cpu_opset/common/pass/disable_bf16_comp_sin_cos_embedding.hpp"
#include "transformations/cpu_opset/common/pass/insert_convert_after_extension.hpp"
#include "transformations/cpu_opset/common/pass/ngram_fusion.hpp"
#include "transformations/cpu_opset/common/pass/permute_slice_n_interpolation.hpp"
#include "transformations/cpu_opset/common/pass/stateful_sdpa_fusion.hpp"
#include "transformations/cpu_opset/common/pass/swap_convert_transpose.hpp"
#include "transformations/cpu_opset/convert_to_cpu_specific_opset.hpp"
#include "utils/precision_support.h"

// Snippets
#include "snippets/pass/collapse_subgraph.hpp"
#include "snippets/pass/explicit_transpose_matmul_inputs.hpp"
#include "snippets/pass/extract_reshapes_from_mha.hpp"
#include "snippets/pass/fc_tokenization.hpp"
#include "snippets/pass/gated_mlp_tokenization.hpp"
#include "snippets/pass/mha_tokenization.hpp"
#include "snippets/pass/mlp_seq_tokenization.hpp"
#include "snippets/pass/tokenization.hpp"
#include "snippets/pass/tokenization_config.hpp"
#include "snippets/utils/tokenization_utils.hpp"

// Misc
#include "nodes/fake_quantize.h"
#include "nodes/mathematics.h"
#include "nodes/mvn.h"
#include "nodes/normalize.h"
#include "nodes/paged_attn.h"
#include "nodes/rnn.h"

#if defined(OPENVINO_ARCH_ARM64)
#    include "cpu/aarch64/cpu_isa_traits.hpp"
#    include "transformations/snippets/aarch64/pass/snippets_mark_skipped.hpp"
#endif

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <functional>
#    include <numeric>

#    include "low_precision/convolution_backprop_data.hpp"
#    include "low_precision/fold_convert.hpp"
#    include "low_precision/fuse_convert.hpp"
#    include "low_precision/group_convolution.hpp"
#    include "low_precision/weightable_layer_transformation.hpp"
#    include "nodes/gated_residual.h"
#    include "nodes/llm_mlp.h"
#    include "nodes/qkv_proj.h"
#    include "onednn/dnnl.h"
#    include "openvino/op/mish.hpp"
#    include "openvino/op/multiply.hpp"
#    include "openvino/op/subtract.hpp"
#    include "snippets/lowered/pass/mha_parallel_wa_optimizer.hpp"
#    include "snippets/pass/common_optimizations.hpp"
#    include "transformations/common_optimizations/gated_residual_fusion.hpp"
#    include "transformations/common_optimizations/strided_slice_reshape_concat_fusion.hpp"
#    include "transformations/cpu_opset/common/op/sdpa.hpp"
#    include "transformations/cpu_opset/common/pass/causal_mask_preprocess_fusion.hpp"
#    include "transformations/cpu_opset/common/pass/convert_fq_rnn_to_quantized_rnn.hpp"
#    include "transformations/cpu_opset/x64/pass/convert_to_interaction.hpp"
#    include "transformations/cpu_opset/x64/pass/mlp_fusion.hpp"
#    include "transformations/cpu_opset/x64/pass/qkv_proj_fusion.hpp"
#    include "transformations/cpu_opset/x64/pass/sparse_attention_kv_cache_fusion.hpp"
#    include "transformations/op_conversions/group_normalization_decomposition.hpp"
#    include "transformations/op_conversions/hsigmoid_decomposition.hpp"
#    include "transformations/op_conversions/reduce_l1_decomposition.hpp"
#    include "transformations/op_conversions/reduce_l2_decomposition.hpp"
#    include "transformations/snippets/x64/op/brgemm_utils.hpp"
#    include "transformations/snippets/x64/pass/fuse_brgemm_cpu_postops.hpp"
#    include "transformations/snippets/x64/pass/snippets_mark_skipped.hpp"
#endif

#if defined(OPENVINO_ARCH_X86)
#    include "transformations/cpu_opset/common/pass/decompose_integer_divide.hpp"
#endif

#if defined(OPENVINO_ARCH_X86_64)
#    include "low_precision/convolution.hpp"
#    include "low_precision/recurrent_cell.hpp"
#    include "openvino/op/group_normalization.hpp"
#    include "openvino/op/squeeze.hpp"
#    include "openvino/op/unsqueeze.hpp"
#    include "snippets/op/subgraph.hpp"
#    include "transformations/op_conversions/convert_divide.hpp"
#    include "transformations/op_conversions/convert_subtract.hpp"
#endif

#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
#    include "low_precision/avg_pool.hpp"
#    include "low_precision/convolution.hpp"
#    include "low_precision/convolution_backprop_data.hpp"
#    include "low_precision/fake_quantize.hpp"
#    include "low_precision/fuse_multiply_to_fake_quantize.hpp"
#    include "low_precision/fuse_subtract_to_fake_quantize.hpp"
#    include "low_precision/group_convolution.hpp"
#    include "low_precision/interpolate.hpp"
#    include "low_precision/mat_mul.hpp"
#    include "low_precision/mvn.hpp"
#    include "low_precision/normalize_l2.hpp"
#    include "low_precision/recurrent_cell.hpp"
#    include "low_precision/reduce_max.hpp"
#    include "low_precision/reduce_mean.hpp"
#    include "low_precision/reduce_min.hpp"
#    include "low_precision/reduce_sum.hpp"
#    include "openvino/opsets/opset1_decl.hpp"
#    include "transformations/cpu_opset/arm/pass/align_unsupported_lp_conv_fq_precision.hpp"
#    include "transformations/cpu_opset/arm/pass/convert_conv_bias.hpp"
#    include "transformations/cpu_opset/arm/pass/convert_fc_bias.hpp"
#    include "transformations/cpu_opset/arm/pass/convert_group_conv.hpp"
#    include "transformations/cpu_opset/arm/pass/convert_group_conv1d.hpp"
#    include "transformations/cpu_opset/arm/pass/convert_reduce_multi_axis.hpp"
#    include "transformations/cpu_opset/arm/pass/convert_reduce_no_keep_dims.hpp"
#    include "transformations/cpu_opset/arm/pass/decompose_reduce_l2_f16.hpp"
#    include "transformations/cpu_opset/arm/pass/deconv_1d_decomposition.hpp"
#    include "transformations/cpu_opset/arm/pass/fallback_unsupported_lp_conv.hpp"
#    include "transformations/cpu_opset/arm/pass/grid_sample_decomposition.hpp"
#    include "transformations/cpu_opset/common/op/sdpa.hpp"
#    include "transformations/cpu_opset/common/pass/decompose_integer_divide.hpp"
#    include "transformations/utils.hpp"
#else
#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "openvino/op/gru_sequence.hpp"
#    include "openvino/op/lstm_sequence.hpp"
#endif

#if defined(OPENVINO_ARCH_ARM64)
#    include "nodes/executors/aarch64/reduce_f16.hpp"
#    include "transformations/op_conversions/hard_sigmoid_decomposition.hpp"
#    include "transformations/op_conversions/hsigmoid_decomposition.hpp"
#    include "transformations/op_conversions/reduce_l1_decomposition.hpp"
#    include "transformations/op_conversions/reduce_l2_decomposition.hpp"
#endif

#if defined(OPENVINO_ARCH_ARM)
#    include "transformations/cpu_opset/arm/pass/mish_decomposition.hpp"
#endif

#if defined(OPENVINO_ARCH_RISCV64)
#    include "nodes/kernels/riscv64/cpu_isa_traits.hpp"
#    include "transformations/snippets/riscv64/op/brgemm_utils.hpp"
#endif

#if defined(SNIPPETS_LIBXSMM_TPP)
#    include "transformations/tpp/common/pass/brgemm_to_brgemm_tpp.hpp"
#endif

namespace ov::intel_cpu {

namespace {
bool is_gather_scale_convert(const std::shared_ptr<ov::Node>& conv_node) {
    for (const auto& user : conv_node->get_users()) {
        if (ov::is_type<ov::op::internal::GatherCompressed>(user)) {
            return true;
        }
        auto cur = user;
        if (ov::is_type<ov::op::v1::Reshape>(cur) && cur->get_users().size() == 1) {
            cur = cur->get_users().front();
        }
        if (ov::is_type<ov::op::v1::Multiply>(cur)) {
            for (const auto& mul_user : cur->get_users()) {
                if (ov::is_type_any_of<ov::op::v1::Gather, ov::op::v7::Gather, ov::op::v8::Gather>(mul_user)) {
                    return true;
                }
                if (ov::is_type<ov::op::v1::Reshape>(mul_user)) {
                    for (const auto& r_user : mul_user->get_users()) {
                        if (ov::is_type_any_of<ov::op::v1::Gather, ov::op::v7::Gather, ov::op::v8::Gather>(r_user)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

ov::pass::pattern::op::Predicate is_non_scalar_const() {
    return ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto& ps = out.get_partial_shape();
            return ps.is_static() && ov::shape_size(ps.to_shape()) > 1;
        },
        "is_non_scalar_const");
}

ov::pass::pattern::op::Predicate has_keep_const_precision(bool expected = true) {
    return ov::pass::pattern::op::Predicate(
        [expected](const ov::Output<ov::Node>& out) {
            return ov::is_keep_const_precision(out.get_node_shared_ptr()) == expected;
        },
        expected ? "has_keep_const_precision" : "no_keep_const_precision");
}

ov::pass::pattern::op::Predicate is_gather_scale_convert_predicate() {
    return ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            return is_gather_scale_convert(out.get_node_shared_ptr());
        },
        "is_gather_scale_convert");
}

// Keeping an f16/bf16 scale Constant unexpanded through ConvertPrecision's f16/bf16 -> f32 conversion is only safe
// while every consumer serves GatherCompressed's scale input (directly or through a widening f32 Convert). When the
// same Constant also feeds a decompression Multiply (e.g. tied embedding and lm_head weights), ConvertPrecision
// converts that Multiply's other operands to f32 and leaves the Constant low-precision, producing an invalid graph.
ov::pass::pattern::op::Predicate is_gather_scale_const_only() {
    return ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto is_gather_scale_input = [](const ov::Input<ov::Node>& in) {
                return ov::is_type<ov::op::internal::GatherCompressed>(in.get_node()) && in.get_index() == 3;
            };
            const auto target_inputs = out.get_target_inputs();
            if (target_inputs.empty()) {
                return false;
            }
            const auto is_supported_target_input = [&is_gather_scale_input](const ov::Input<ov::Node>& target_input) {
                if (is_gather_scale_input(target_input)) {
                    return true;
                }
                const auto* scale_conv = ov::as_type<ov::op::v0::Convert>(target_input.get_node());
                if (!scale_conv || scale_conv->get_output_element_type(0) != ov::element::f32) {
                    return false;
                }
                const auto conv_inputs = scale_conv->output(0).get_target_inputs();
                return !conv_inputs.empty() && std::ranges::all_of(conv_inputs, is_gather_scale_input);
            };
            return std::ranges::all_of(target_inputs, is_supported_target_input);
        },
        "is_gather_scale_const_only");
}
}  // namespace

// Preserves f16/bf16 Constants marked with keep_const_precision on Gather decompression scales through
// ConstantFolding after ConvertPrecision inserts Convert(f16/bf16 -> f32), preventing large mmap'd scales
// from expanding into f32 anonymous RAM.
class DisableKeepConstScaleConvertFolding : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_cpu::DisableKeepConstScaleConvertFolding");
    DisableKeepConstScaleConvertFolding() {
        MATCHER_SCOPE(DisableKeepConstScaleConvertFolding);
        using namespace ov::pass::pattern;
        auto c = wrap_type<ov::op::v0::Constant>(type_matches_any({ov::element::f16, ov::element::bf16}) &&
                                                 is_non_scalar_const() && has_keep_const_precision());
        auto conv =
            wrap_type<ov::op::v0::Convert>({c}, type_matches(ov::element::f32) && is_gather_scale_convert_predicate());
        ov::matcher_pass_callback callback = [](Matcher& m) {
            ov::pass::disable_constant_folding(m.get_match_root());
            return false;
        };
        register_matcher(std::make_shared<Matcher>(conv, matcher_name), callback);
    }
};

// Moves Convert(f16/bf16 -> f32) on GatherCompressed's scale input to its output so large mmap'd f16/bf16 scales
// stay unexpanded; CPU Gather::canFuse() subsequently fuses the trailing Convert back into GatherCompressed.
class PeelGatherCompressedScaleConvert : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_cpu::PeelGatherCompressedScaleConvert");
    PeelGatherCompressedScaleConvert() {
        MATCHER_SCOPE(PeelGatherCompressedScaleConvert);
        using ov::pass::operator|;
        using namespace ov::pass::pattern;
        auto scale_c = wrap_type<ov::op::v0::Constant>(type_matches_any({ov::element::f16, ov::element::bf16}) &&
                                                       is_non_scalar_const() && is_gather_scale_const_only());
        auto scale_conv = wrap_type<ov::op::v0::Convert>({scale_c}, type_matches(ov::element::f32));
        auto gather_m =
            wrap_type<ov::op::internal::GatherCompressed>({any_input(), any_input(), any_input(), scale_conv});
        auto gather_zp_m = wrap_type<ov::op::internal::GatherCompressed>(
            {any_input(), any_input(), any_input(), scale_conv, any_input()});
        auto root = gather_m | gather_zp_m;
        ov::matcher_pass_callback callback = [scale_c](Matcher& m) {
            auto gather = ov::as_type_ptr<ov::op::internal::GatherCompressed>(m.get_match_root());
            OPENVINO_ASSERT(gather,
                            "PeelGatherCompressedScaleConvert: matched root is expected to be GatherCompressed");
            auto scale_const = m.get_pattern_value_map().at(scale_c).get_node_shared_ptr();
            OPENVINO_ASSERT(scale_const, "PeelGatherCompressedScaleConvert: matched scale constant must not be null");
            ov::enable_keep_const_precision(scale_const);
            auto new_args = gather->input_values();
            new_args[3] = scale_const;
            auto new_gather = gather->clone_with_new_inputs(new_args);
            new_gather->set_friendly_name(gather->get_friendly_name() + "_gather");
            auto out_conv = std::make_shared<ov::op::v0::Convert>(new_gather, ov::element::f32);
            out_conv->set_friendly_name(gather->get_friendly_name());
            ov::copy_runtime_info(gather, {new_gather, out_conv});
            ov::replace_node(gather, out_conv);
            return true;
        };
        register_matcher(std::make_shared<Matcher>(root, matcher_name), callback);
    }
};

// Marks f16/bf16 scale Constants that directly feed only GatherCompressed scale inputs so ConvertPrecision keeps
// them unexpanded, matching the Convert-wrapped form handled by PeelGatherCompressedScaleConvert.
class MarkGatherCompressedScaleConstPrecision : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_cpu::MarkGatherCompressedScaleConstPrecision");
    MarkGatherCompressedScaleConstPrecision() {
        MATCHER_SCOPE(MarkGatherCompressedScaleConstPrecision);
        using ov::pass::operator|;
        using namespace ov::pass::pattern;
        auto scale_c = wrap_type<ov::op::v0::Constant>(type_matches_any({ov::element::f16, ov::element::bf16}) &&
                                                       is_non_scalar_const() && has_keep_const_precision(false) &&
                                                       is_gather_scale_const_only());
        auto gather_m = wrap_type<ov::op::internal::GatherCompressed>({any_input(), any_input(), any_input(), scale_c});
        auto gather_zp_m = wrap_type<ov::op::internal::GatherCompressed>(
            {any_input(), any_input(), any_input(), scale_c, any_input()});
        ov::matcher_pass_callback callback = [scale_c](Matcher& m) {
            const auto scale_const = m.get_pattern_value_map().at(scale_c).get_node_shared_ptr();
            OPENVINO_ASSERT(scale_const,
                            "MarkGatherCompressedScaleConstPrecision: matched scale constant must not be null");
            ov::enable_keep_const_precision(scale_const);
            return false;
        };
        register_matcher(std::make_shared<Matcher>(gather_m | gather_zp_m, matcher_name), callback);
    }
};

using const_node_ptr = const std::shared_ptr<const ov::Node>;

bool Transformations::is_decompression_multiply(const_node_ptr& node) {
    auto is_1x1_conv = [](const ov::Node* node) {
        const auto* conv = ov::as_type<const ov::op::v1::Convolution>(node);
        if (!conv) {
            return false;
        }
        const auto& weights_pshape = conv->get_input_partial_shape(1);
        return weights_pshape.is_static() && weights_pshape.rank().get_length() == 4 &&
               weights_pshape[2].get_length() == 1 && weights_pshape[3].get_length() == 1;
    };

    auto all_has_type = [&](const std::set<ov::Input<ov::Node>>& consumers, const ov::DiscreteTypeInfo& type) {
        return std::all_of(consumers.begin(), consumers.end(), [&type, &is_1x1_conv](const ov::Input<ov::Node>& input) {
            auto* consumer_node = input.get_node();
            if (consumer_node->get_type_info() != type) {
                return false;
            }
            if (type == ov::op::v1::Convolution::get_type_info_static()) {
                return is_1x1_conv(consumer_node);
            }
            return true;
        });
    };

    auto benefit_from_decompression = [&all_has_type](const std::set<ov::Input<ov::Node>>& consumers) {
        return all_has_type(consumers, ov::op::v0::MatMul::get_type_info_static()) ||
               all_has_type(consumers, ov::op::v1::Convolution::get_type_info_static()) ||
               all_has_type(consumers, ov::op::v17::GroupedMatMul::get_type_info_static()) ||
               all_has_type(consumers, ov::op::internal::GatherMatmul::get_type_info_static()) ||
               all_has_type(consumers, ov::op::internal::GatedResidual::get_type_info_static());
    };

    const auto consumers = node->get_output_target_inputs(0);
    if (benefit_from_decompression(consumers)) {
        return true;
    }

    auto are_converts_from_decompression =
        [&all_has_type, &benefit_from_decompression](const std::set<ov::Input<ov::Node>>& consumers) {
            if (!all_has_type(consumers, ov::op::v0::Convert::get_type_info_static())) {
                return false;
            }
            return std::all_of(consumers.begin(),
                               consumers.end(),
                               [&benefit_from_decompression](const ov::Input<ov::Node>& consumer) {
                                   const auto child_consumers = consumer.get_node()->get_output_target_inputs(0);
                                   return benefit_from_decompression(child_consumers);
                               });
        };

    if (all_has_type(consumers, ov::op::v1::Reshape::get_type_info_static())) {
        for (const auto& consumer : consumers) {
            const auto child_consumers = consumer.get_node()->get_output_target_inputs(0);
            if (benefit_from_decompression(child_consumers) || are_converts_from_decompression(child_consumers)) {
                return true;
            }
        }
    }
    return are_converts_from_decompression(consumers);
}

bool Transformations::fuse_type_to_fq(const std::shared_ptr<ov::Node>& node, const precisions_map& precisions) {
    auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(node);
    if (!fq) {
        return false;
    }
    const auto& from = node->get_output_element_type(0);
    auto it = precisions.find(from);
    if (it == precisions.end()) {
        return false;
    }
    const auto& to = it->second;

    for (size_t i = 0; i < node->get_input_size(); ++i) {
        auto convert_before = std::make_shared<op::v0::Convert>(node->input_value(i), from);
        node->input(i).replace_source_output(convert_before);
    }

    auto consumers = node->output(0).get_target_inputs();
    for (const auto& input : consumers) {
        auto* const consumer = input.get_node();
        if (ov::is_type_any_of<ov::op::v0::Result, ov::op::v0::Convert>(consumer)) {
            continue;
        }
        auto convert_after = std::make_shared<op::v0::Convert>(node, to);
        input.replace_source_output(convert_after);
    }

    return true;
}

bool Transformations::fuse_type_to_pa(const std::shared_ptr<ov::Node>& node,
                                      [[maybe_unused]] const precisions_map& precisions) {
    auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node);
    if (!pa) {
        return false;
    }
    // PagedAttentionExtension's 2nd output type should be kept f32.
    // The reason is that the pagedattention node in CPU plugin hardcodes 2nd output type as f32.
    // So, set f32 to the 2nd output type, which can avoid extra data type conversion during transformation.
    pa->set_out_type(1, ov::element::f32);
    return true;
}

bool Transformations::fuse_type_to_convert(const std::shared_ptr<ov::Node>& node, const precisions_map& precisions) {
    auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node);
    if (!convert) {
        return false;
    }
    const auto& from = node->get_output_element_type(0);
    auto it = precisions.find(from);
    if (it == precisions.end()) {
        return false;
    }
    const auto& to = it->second;

    if (convert->get_convert_element_type() == ov::element::boolean && to.is_integral_number()) {
        // For Convert node, converting precision from numerical data types to boolean will lead to mathematical
        // error, because here the output precision boolean is replaced by u8:
        //  - floating point value 0.01 is converted to be 1 for boolean, but 0 for u8 - need to insert Ceil.
        //  - either float or int values should be clipped with the interval [0; 1] to mimic bool cast behavior, i.e.
        //  0 - is false, 1 - is true
        //  - to perform clamping correctly an Abs op should be inserted before Clamp
        // Thus an Abs, Ceil and Clamp nodes should be added before the Convert node for this scenario.
        ov::pass::NodeRegistry reg;
        const auto& in_prec = convert->get_input_element_type(0);
        // Keep the producer port: input may be a non-default output (e.g. TopK indices).
        ov::Output<ov::Node> parent_node = convert->input_value(0);
        auto item = precisions.find(in_prec);
        if (item != precisions.end()) {
            // Add convert node for unsupported precision, such as FP64 or INT64
            parent_node = reg.make<ov::op::v0::Convert>(parent_node, item->second);
        }
        if (in_prec.is_signed()) {
            parent_node = reg.make<ov::op::v0::Abs>(parent_node);
        }
        if (in_prec.is_real()) {
            parent_node = reg.make<ov::op::v0::Ceiling>(parent_node);
        }
        parent_node = reg.make<ov::op::v0::Clamp>(parent_node, 0, 1);
        const auto new_convert = reg.make<ov::op::v0::Convert>(parent_node, to);
        new_convert->set_friendly_name(convert->get_friendly_name());
        ov::copy_runtime_info(convert, reg.get());
        ov::replace_node(convert, new_convert);
        return true;
    }
    convert->set_convert_element_type(to);
    return true;
}

void Transformations::UpToLpt() {
    using namespace ov::pass::low_precision;
    static const std::set<levels>& supported_fq_levels = {levels::int4,
                                                          levels::int4_narrow_range,
                                                          levels::int8,
                                                          levels::int8_narrow_range};

    const bool useLpt = config.lpTransformsMode == Config::LPTransformsMode::On &&
                        LowPrecision::isFunctionQuantized(model, supported_fq_levels) &&
                        CPU_DEBUG_CAP_IS_TRANSFORMATION_ENABLED(config.debugCaps, Lpt);

    const auto defaultPrecisions = useLpt ? precision_set::get_int8_support() : std::vector<ov::element::Type>{};

    PreLpt(defaultPrecisions);

    if (useLpt) {
        Lpt(defaultPrecisions);
    }
}

void Transformations::CpuSpecificOpSet() {
    CPU_DEBUG_CAP_TRANSFORMATION_SCOPE(this, Specific);

    ConvertToCPUSpecificOpset(model, config);
}

void Transformations::PreLpt(const std::vector<ov::element::Type>& defaultPrecisions) {
#if defined(OPENVINO_ARCH_X86_64)
    if (!hasAvx2Support()) {
        const auto unfoldSubgraphs = [](const auto& self, const std::shared_ptr<ov::Model>& graph) -> void {
            for (const auto& node : graph->get_ordered_ops()) {
                const auto subgraph = ov::as_type_ptr<ov::snippets::op::Subgraph>(node);
                if (!subgraph) {
                    continue;
                }
                const auto body = subgraph->body_ptr()->clone();
                self(self, body);
                const auto& parameters = body->get_parameters();
                const auto& results = body->get_results();
                OPENVINO_ASSERT(parameters.size() == subgraph->get_input_size());
                OPENVINO_ASSERT(results.size() == subgraph->get_output_size());
                for (size_t port = 0; port < parameters.size(); ++port) {
                    parameters[port]->output(0).replace(subgraph->input_value(port));
                }
                ov::OutputVector outputs;
                for (const auto& result : results) {
                    outputs.push_back(result->input_value(0));
                }
                ov::replace_node(subgraph, outputs);
            }
        };
        unfoldSubgraphs(unfoldSubgraphs, model);
    }
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
        for (const auto& op : model->get_ops()) {
            const auto groupNorm = ov::as_type_ptr<ov::op::v12::GroupNormalization>(op);
            if (!groupNorm || groupNorm->get_input_partial_shape(0).rank() != 2) {
                continue;
            }
            const auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
            const auto expanded = std::make_shared<ov::op::v0::Unsqueeze>(groupNorm->input_value(0), axes);
            const auto normalized =
                groupNorm->clone_with_new_inputs({expanded, groupNorm->input_value(1), groupNorm->input_value(2)});
            const auto result = std::make_shared<ov::op::v0::Squeeze>(normalized, axes);
            result->set_friendly_name(groupNorm->get_friendly_name());
            ov::copy_runtime_info(groupNorm, {expanded, normalized, result});
            ov::replace_node(groupNorm, result);
        }
    }
#endif
    CPU_DEBUG_CAP_TRANSFORMATION_SCOPE(this, PreLpt);

    // Decompression handling related transformations must be run separately from common preLPT pipeline
    // since there is used the same transformations as in LPT related transformations, but with the specific settings.
    // This must be done in order to keep compressed MatMul weights with decompression operations as is
    ov::pass::Manager decompression_handling_manager("CPU:DecompressionHandling");
    decompression_handling_manager.set_per_pass_validation(false);
    CPU_REGISTER_PASS_COMMON(decompression_handling_manager, ov::pass::InitNodeInfo);
    const bool useLpt = !defaultPrecisions.empty();
    CPU_REGISTER_PASS_COMMON(decompression_handling_manager,
                             ov::pass::CompressedGatherTransformation,
                             ov::intel_cpu::node::Gather::getSupportedCompressedWeightsTypes());
    CPU_REGISTER_PASS_COMMON(decompression_handling_manager, ov::pass::MarkShapeOfSubgraphs);
    // We need to fuse Transpose to MatMul to have a simpler callback for the next transformation
    CPU_REGISTER_PASS_X64(decompression_handling_manager, ov::pass::TransposeMatMul);
    CPU_REGISTER_PASS_ARM(decompression_handling_manager, ov::pass::TransposeMatMul);
    const auto& decompression_precisions = ov::intel_cpu::node::FullyConnected::getSupportedCompressedWeightsTypes();
    CPU_REGISTER_PASS_COMMON(decompression_handling_manager,
                             ov::pass::MarkDequantization,
                             decompression_precisions,
                             false,
                             true);
    CPU_SET_CALLBACK_COMMON(
        decompression_handling_manager,
        [&](const_node_ptr& node) -> bool {
            return !is_decompression_multiply(node);
        },
        ov::pass::MarkDequantization);

    CPU_SET_CALLBACK_COMMON(
        decompression_handling_manager,
        [&](const_node_ptr& node) -> bool {
            if (ov::is_type<ov::op::internal::GatherCompressed>(node)) {
                // It is necessary to avoid precision conversion for constant node(compressed weights)
                ov::enable_keep_const_precision(node->get_input_node_shared_ptr(0));

                // Prioritize LPT pipeline to handle dequantization part for quantized models as it more optimal in
                // general case
                if (ov::intel_cpu::any_of(node->get_input_node_shared_ptr(0)->get_element_type(),
                                          ov::element::u8,
                                          ov::element::i8) &&
                    useLpt) {
                    return true;
                }
            }
            return false;
        },
        ov::pass::ConvertGatherToGatherCompressed);
    CPU_REGISTER_PASS_COMMON(decompression_handling_manager, PeelGatherCompressedScaleConvert);
    CPU_REGISTER_PASS_COMMON(decompression_handling_manager, MarkGatherCompressedScaleConstPrecision);
    decompression_handling_manager.run_passes(model);

    {
        using namespace ov::pass::low_precision;
        const auto enableQDQStripping = LowPrecision::isFunctionQuantized(model, std::set<levels>{levels::int16});
        if (enableQDQStripping) {
            ov::pass::Manager qdq_stripping_manager("Plugin:CPU:QDQ_Stripping");
            using namespace ov::element;
            const bool need_weights_adjustment = config.inferencePrecision == ov::element::f16;
            qdq_stripping_manager.register_pass<QDQStripping>(TypeVector{i16, u16},
                                                              std::set<size_t>{levels::int16},
                                                              need_weights_adjustment);
            qdq_stripping_manager.run_passes(model);
        }
    }

    ov::pass::Manager manager("Plugin:CPU");
#if defined(OPENVINO_ARCH_X86_64)
    if (!hasAvx2Support()) {
        CPU_DISABLE_PASS_X64(manager, ov::pass::ConvertSubtract);
        CPU_DISABLE_PASS_X64(manager, ov::pass::ConvertDivide);
    }
#endif
    manager.set_per_pass_validation(false);
    if (useLpt) {
        CPU_REGISTER_PASS_COMMON(manager, ov::pass::MarkDequantization, defaultPrecisions);
    }

    auto get_convert_precisions = [&]() {
        precisions_map map = {{ov::element::i64, ov::element::i32},
                              {ov::element::u64, ov::element::i32},
                              {ov::element::i16, ov::element::i32},
                              {ov::element::u16, ov::element::i32},
                              {ov::element::u32, ov::element::i32},
                              {ov::element::f64, ov::element::f32},
                              {ov::element::boolean, ov::element::u8},
                              {ov::element::u4, ov::element::u8},
                              {ov::element::i4, ov::element::i8}};

        // @todo should we always convert to f32 regardless of hardware support, as it is done for f16?
        if (!hasHardwareSupport(ov::element::bf16)) {
            map.insert({ov::element::bf16, ov::element::f32});
        }
        // TODO: Remove 'hasHardwareSupport' when all nodes are able to handle f16 properly.
        if (none_of(config.inferencePrecision, element::f16, element::dynamic) || !hasHardwareSupport(element::f16)) {
            map.insert({ov::element::f16, ov::element::f32});
        }
        return map;
    };

    type_to_fuse_map type_to_fuse = {{ov::op::v0::Convert::get_type_info_static(), fuse_type_to_convert}};
    // Math must retain the model's original precision attribute when ConvertPrecision changes its output type.
    auto preserve_math_original_precision = [](const std::shared_ptr<ov::Node>& node,
                                               const precisions_map& precisions) -> bool {
        const auto it = precisions.find(node->get_output_element_type(0));
        if (it == precisions.end()) {
            return false;
        }
        ov::set_original_precision_attribute(node, it->first);
        return true;
    };
    for (const auto& type_info : node::Math::getSupportedTypeInfos()) {
        type_to_fuse.emplace(type_info, preserve_math_original_precision);
    }

    // It cannot be static data, because it may be difference for different inferencePrecision
    const auto precisions = get_convert_precisions();
    if (config.inferencePrecision == ov::element::f16) {
        precisions_map fp_convert_precision_map = {{ov::element::f32, ov::element::f16}};
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
        type_to_fuse_map fuse_map = {};
#else
        type_to_fuse_map fuse_map = {{ov::op::PagedAttentionExtension::get_type_info_static(), fuse_type_to_pa}};
#endif
        const bool keep_precision_sensitive_in_fp32 = true;
        // ConvertPrecision doesn't mark precision sensitive subgraphs by itself. No passes that change the graph are
        // allowed between the marking and ConvertPrecision, as the marks are not copied to the new nodes.
        CPU_REGISTER_PASS_COMMON(manager, ov::pass::MarkSugraphsToKeepInMixedPrecision);
        CPU_REGISTER_PASS_COMMON(manager, ov::pass::MarkSumDivCount);
        CPU_REGISTER_PASS_COMMON(manager, ov::pass::AlignMixedFP32FP16Types);
        CPU_REGISTER_PASS_COMMON(manager,
                                 ov::pass::ConvertPrecision,
                                 fp_convert_precision_map,
                                 fuse_map,
                                 keep_precision_sensitive_in_fp32,
                                 false);
    }
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::KeepConstAndDecompression);
    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            const auto consumers = node->get_output_target_inputs(0);
            return std::all_of(consumers.begin(), consumers.end(), [](const ov::Input<ov::Node>& consumer) {
                // @todo cover RNN type of ops as well
                return !is_type_any_of<ov::op::v0::MatMul,
                                       ov::op::v1::Convolution,
                                       ov::op::v1::GroupConvolution,
                                       ov::op::v1::ConvolutionBackpropData,
                                       ov::op::v1::GroupConvolutionBackpropData,
                                       ov::op::v17::GroupedMatMul>(consumer.get_node());
            });
        },
        ov::pass::KeepConstAndDecompression);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::AUGRUCellFusion);
    CPU_REGISTER_PASS_COMMON(manager, SDPASubgraphFusion);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::FuseQSAIndexer, false);
    CPU_REGISTER_PASS_X64(manager, SparseAttentionKVCacheFusion);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::GatedDeltaNetFusion);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertLinearAttentionToGatedDeltaNet);
    // The f16 -> f32 ConvertPrecision is registered later, so the node type is still f16 here even when f16 will be
    // executed in f32. Keep the decomposition only when f16 is kept for native execution, or when
    // Graph::EnforceInferencePrecision later narrows the node to bf16: the GatedDeltaNet JIT rounds the state per token
    // in both cases, while the decomposition keeps f32 accumulation.
    const auto keep_linear_attention = [f16_kept = precisions.count(ov::element::f16) == 0,
                                        bf16_enforced = config.inferencePrecision ==
                                                        ov::element::bf16](const_node_ptr& node) -> bool {
        const auto type = node->get_output_element_type(0);
        return (f16_kept && type == ov::element::f16) ||
               (bf16_enforced && any_of(type, ov::element::f32, ov::element::f16));
    };
    CPU_SET_CALLBACK_COMMON(manager, keep_linear_attention, ov::pass::ConvertLinearAttentionToGatedDeltaNet);
    // Before CommonOptimizations, which folds the 1/C scalings of the READ pattern into the weights. The WRITE pattern
    // stays eltwise (its Add is moved next to the Multiply), so the CPU Eltwise fusion can take it.
    CPU_REGISTER_PASS_X64(manager, ov::pass::GatedResidualFusion, false /* fuse_write */);
    CPU_SET_CALLBACK_X64(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string errorMsg;
            return !node::GatedResidual::isSupportedOperation(node, errorMsg);
        },
        ov::pass::GatedResidualReadFusion);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::CommonOptimizations);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::KeepConstPrecision, decompression_precisions, false, true);
    CPU_SET_CALLBACK_COMMON(
        manager,
        [&](const_node_ptr& node) -> bool {
            return !is_decompression_multiply(node);
        },
        ov::pass::KeepConstPrecision);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::WrapInterpolateIntoTransposes);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::TransposeSinking);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertSequenceToTensorIterator);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertOpSet2ToOpSet1);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertShapeOf3);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::LSTMCellDecomposition);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::GRUCellDecomposition);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::RNNCellDecomposition);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertNMS1ToNMS9);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertNMS3ToNMS9);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertNMS4ToNMS9);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertNMS5ToNMS9);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::TransposeMatMul);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConstantFolding);
    CPU_REGISTER_PASS_ARM64(manager, ov::pass::HardSigmoidDecomposition);

    // Fuses int64 n-gram hashes (all orders) into one NGramHashFunction that keeps the int64 math inside its kernel,
    // before ConvertPrecision would otherwise downcast the products/xors to i32.
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::NGramHashFunctionFusion);

    if (useLpt) {
        CPU_LPT_SCOPE(LowPrecisionTransformations_Part2);
        CPU_REGISTER_PASS_COMMON(manager, ov::pass::low_precision::ConvertSubtractConstant, defaultPrecisions);
    }
    // Common ConvertPrecision pass handles only a limited set of opevino operations to match the list of precisions
    // supported by the plugin. However, if the extension operation produces an output precision that is not natively
    // supported, this may lead to inconsistency during element type propagation. This transformation is called before
    // the ConvertPrecision pass to align the actual precisions with the list of supported ones.
    constexpr bool convert_input_output_precision = false;
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::InsertConvertAfterExtension, convert_input_output_precision);
    // Do not insert pass::Validate between pass::InsertConvertAfterExtension and pass::ConvertPrecision.
    // This may result in the loss of the original Element type of the Output .
    // element type convert is disabled.
    CPU_REGISTER_PASS_COMMON(manager,
                             ov::pass::ConvertPrecision,
                             precisions,
                             type_to_fuse,
                             false,
                             convert_input_output_precision);

    CPU_REGISTER_PASS_COMMON(manager, ov::pass::EliminateConvert);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::EliminateIdentityConvert);
    CPU_REGISTER_PASS_COMMON(manager, DisableKeepConstScaleConvertFolding);
    CPU_REGISTER_PASS_COMMON(manager, PeelGatherCompressedScaleConvert);
    CPU_REGISTER_PASS_COMMON(manager, MarkGatherCompressedScaleConstPrecision);
    ov::pass::ConvertPagedAttnInputs::KVCacheConfig cacheConfig;
    cacheConfig.keyCachePrecision = config.keyCachePrecision;
    cacheConfig.valueCachePrecision = config.valueCachePrecision;
    cacheConfig.inferencePrecision = config.inferencePrecision;
    cacheConfig.keyCacheGroupSize = config.keyCacheGroupSize;
    cacheConfig.valueCacheGroupSize = config.valueCacheGroupSize;
    cacheConfig.keyCacheBlockSize = 32;
    cacheConfig.valueCacheBlockSize = 32;

    cacheConfig.keyCacheQuantBychannel =
        node::PagedAttention::isQuantByChannel(config.keyCacheQuantMode, config.keyCachePrecision, true);
    cacheConfig.valueCacheQuantBychannel =
        node::PagedAttention::isQuantByChannel(config.valueCacheQuantMode, config.valueCachePrecision, false);
    cacheConfig.keyCacheDimOrder = {0, 1, 2, 3};
    cacheConfig.valueCacheDimOrder = {0, 1, 2, 3};
    auto update_paged_attention_shape_func = [](const ov::element::Type& precision,
                                                const bool bychannel,
                                                const size_t group_num,
                                                int64_t& head_size,
                                                int64_t& block_size) {
        if (precision == ov::element::i8) {
            if (bychannel) {
                block_size += sizeof(float);
            } else {
                head_size += sizeof(float) * group_num;
            }
        } else if (precision == ov::element::u8) {
            if (bychannel) {
                block_size += 2 * sizeof(float);
            } else {
                head_size += sizeof(float) * 2 * group_num;
            }
        } else if (precision == ov::element::u4) {
            if (bychannel) {
                block_size += 2 * sizeof(float) * 2;
            } else {
                head_size += sizeof(float) * 2 * group_num * 2;
            }
        }
    };
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertPagedAttnInputs, cacheConfig, update_paged_attention_shape_func);
    CPU_REGISTER_PASS_COMMON(manager, SwapConvertTranspose);
    if (hasAvx2Support()) {
        CPU_REGISTER_PASS_X64(manager, ConvertToInteraction);
        CPU_REGISTER_PASS_X64(manager, ConvertInteractionInt8);
    }
    CPU_REGISTER_PASS_X64(manager, ov::pass::StridedSliceReshapeConcatFusion);
    CPU_REGISTER_PASS_ARM(manager, ConvertReduceNoKeepDims);
    // After both ConvertPrecision (final element types) and ReduceMerge (consecutive ReduceL2 merged into one), before
    // ConvertReduceMultiAxis splits the f32 ReduceSum of the decomposition for ACL.
    CPU_REGISTER_PASS_ARM64(manager, DecomposeReduceL2F16);
    CPU_REGISTER_PASS_ARM(manager, ConvertReduceMultiAxis);
    CPU_REGISTER_PASS_ARM32(manager, MishDecomposition);
    CPU_REGISTER_PASS_ARM(manager, ConvertConv1D);
    CPU_REGISTER_PASS_ARM(manager, ConvertGroupConv1D);
    CPU_REGISTER_PASS_ARM(manager, ConvertGroupConvolution);
    // Register GridSample decomposition that handles all interpolation modes
    CPU_REGISTER_PASS_ARM(manager, GridSampleDecomposition);
    CPU_REGISTER_PASS_ARM(manager, Deconv1DDecomposition);
    // The plugin computes Divide in floating point precision.
    // To preserve correct math for integer division we need to insert explicit Floor operation.
    CPU_REGISTER_PASS_ARM(manager, DecomposeIntegerDivide);
    CPU_REGISTER_PASS_X86(manager, DecomposeIntegerDivide);

    CPU_REGISTER_PASS_COMMON(manager, PermuteSliceAndInterpolation);

    // SpaceToDepth/ DepthToSpace node implementation supports only equal input/output tensors with rank <= 5
    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            return node->input_value(0).get_shape().size() <= 5LU &&
                   node->input_value(0).get_shape().size() == node->get_output_shape(0).size();
        },
        ov::pass::ConvertSpaceToDepth,
        ov::pass::ConvertDepthToSpace);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            const auto& rank = node->input(0).get_partial_shape().rank().get_length();
            return any_of(rank, 4U, 5U);
        },
        ov::pass::ConvertBatchToSpace,
        ov::pass::ConvertSpaceToBatch);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            const auto maxpool = ov::as_type_ptr<const ov::op::v14::MaxPool>(node);
            return !maxpool || maxpool->get_rounding_type() == ov::op::RoundingType::CEIL_TORCH;
        },
        ov::pass::ConvertMaxPool14ToMaxPool8);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            const auto avgpool = ov::as_type_ptr<const ov::op::v14::AvgPool>(node);
            return !avgpool || avgpool->get_rounding_type() == ov::op::RoundingType::CEIL_TORCH;
        },
        ov::pass::ConvertAvgPool14ToAvgPool1);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string msg;
            return node::RNN::isSupportedOperation(node, msg);
        },
        ov::pass::ConvertRNNSequenceToTensorIterator,
        ov::pass::ConvertGRUSequenceToTensorIterator,
        ov::pass::ConvertLSTMSequenceToTensorIterator);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string msg;
            return !node::RNN::isSupportedOperation(node, msg);
        },
        ov::pass::ConvertLoopToLSTMSequence,
        ov::pass::FuseReverseLSTMSequence,
        ov::pass::FuseLSTMSequencesToBidirectionalLSTMSequence);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string msg;
            return node::RNN::isSupportedOperation(node, msg);
        },
        ov::pass::RNNCellDecomposition,
        ov::pass::GRUCellDecomposition,
        ov::pass::LSTMCellDecomposition);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string msg;
            return !node::RNN::isSupportedOperation(node, msg);
        },
        ov::pass::LSTMCellFusion);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string errorMessage;
            return node::MVN::isSupportedOperation(node, errorMessage);
        },
        ov::pass::MVN6Decomposition);

    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            std::string errorMsg;
            return node::NormalizeL2::isSupportedOperation(node, errorMsg);
        },
        ov::pass::NormalizeL2Decomposition);

    if (!useLpt) {
        CPU_SET_CALLBACK_X64(
            manager,
            [this](const_node_ptr& node) -> bool {
                // This is a callback from snippets. If GroupNorm node is appropriate for snippets execution with higher
                // perf, then it will not be decomposed to mvn+reshape+eltwises, support it with snippets instead.
                // Callback is used here, why not call GroupNormalizationDecomposition after snippets transformation
                // pipeline is because
                // 1. If GN is not tokenized conditionally in snippets transformation pipeline,
                // GroupNormalizationDecomposition will produce
                //    "reshpae + mvn + reshape + mul + add". these simple ops will not tokenized into subgraph, lead to
                //    suboptimal perf.
                // 2. GroupNormalizationDecomposition produce MVN, and MVN have a conditional pass MVN6Decomposition. If
                // call MVN6Decomposition again after
                //    snippets pipeline as well, where MVN is decomposed to simple ops, these simple ops will not
                //    tokenized into subgraph again.
                // CVS-134277 to fully enable GN as snippets to disable this GroupNormalizationDecomposition entirly.
                if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2) || node->is_dynamic() ||
                    none_of(config.inferencePrecision, element::f32, element::dynamic) ||
                    config.snippetsMode == Config::SnippetsMode::Disable)
                    return false;
                if (config.snippetsMode != Config::SnippetsMode::IgnoreCallback) {
                    const auto group_norm = ov::as_type_ptr<const ov::op::v12::GroupNormalization>(node);
                    if (!group_norm || !implication((config.inferencePrecision == element::dynamic),
                                                    group_norm->get_element_type() == element::f32))
                        return false;
                    const auto num_groups = static_cast<size_t>(group_norm->get_num_groups());
                    const auto shape = group_norm->get_input_partial_shape(0).to_shape();
                    size_t snippets_work_amount = shape[0] * num_groups;
                    size_t concurrency = parallel_get_max_threads();
                    if (concurrency > snippets_work_amount)
                        return false;
                    size_t spatial_dim = 1;
                    for (size_t i = 2; i < shape.size(); ++i) {
                        spatial_dim = spatial_dim * shape[i];
                    }
                    size_t snippets_tensor_size = spatial_dim * shape[1] / num_groups * node->get_element_type().size();
                    size_t cache_size_l1 = dnnl::utils::get_cache_size(1, true);
                    if (snippets_tensor_size > cache_size_l1) {
                        return false;
                    }
                }

                return true;
            },
            ov::pass::GroupNormalizationDecomposition);
    }

    CPU_ENABLE_PASS_COMMON(manager, ov::pass::SoftmaxDecomposition);
    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            return node->input_value(0).get_partial_shape().rank().get_length() <= 5;
        },
        ov::pass::SoftmaxDecomposition);

    // List of enabled/disabled transformations

    // Allow FP16 Converts to be folded and FP16 constants to be upgraded to FP32 data type
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::DisableDecompressionConvertConstantFolding);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertCompressedOnlyToLegacy);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::EyeDecomposition);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertGELU);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::Gelu7Downgrade);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertMod);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::WeightsDequantizeToFakeQuantize);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::SimplifyCTCGreedyDecoderSeqLen);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertGather7ToGather1);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertGather8ToGather7);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertBroadcastToTiles);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertReduceMeanToPooling);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertReduceMaxToPooling);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertReduceSumToPooling);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::SliceToStridedSlice);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertDetectionOutput8ToDetectionOutput1);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertROIAlign9To3);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::SoftSignDecomposition);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::UniqueDecomposition);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertTopK11ToTopK3);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::HSwishDecomposition);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::MatMulConstTransposesExtraction);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertScatterNDUpdate15ToScatterNDUpdate3);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::ConvertSliceScatter);
    CPU_DISABLE_PASS_COMMON(manager, ov::pass::SDPAFusion);
    CPU_DISABLE_PASS_X64(manager, ov::pass::HSigmoidDecomposition);
    CPU_DISABLE_PASS_ARM64(manager, ov::pass::HSigmoidDecomposition);

    CPU_DISABLE_PASS_X64(manager, ov::pass::ReduceL1Decomposition);
    CPU_DISABLE_PASS_X64(manager, ov::pass::ReduceL2Decomposition);
#if defined(OPENVINO_ARCH_ARM64)
    // ACL has no L2 reduction, so ReduceL2 is decomposed. When f16 stays f16 (the second ConvertPrecision maps no f16
    // to f32), the f16 ReduceL2 is left to DecomposeReduceL2F16, after ConvertPrecision and ReduceMerge: in f16 the
    // squares and their sum overflow although the square root does not.
    const bool f16Kept = precisions.find(ov::element::f16) == precisions.end();
    CPU_SET_CALLBACK_COMMON(
        manager,
        [f16Kept](const_node_ptr& node) -> bool {
            return f16Kept && node->get_input_element_type(0) == ov::element::f16;
        },
        ov::pass::ReduceL2Decomposition);
    // The f16 Reduce executor adds |x| in f32: an f16 ReduceL1 it takes in every layout stays whole instead of an Abs
    // node and a ReduceSum. f16Kept: this runs before the second ConvertPrecision, which turns f16 into f32 otherwise.
    CPU_SET_CALLBACK_COMMON(
        manager,
        [f16Kept](const_node_ptr& node) -> bool {
            return f16Kept && isReduceF16SupportedOperation(node);
        },
        ov::pass::ReduceL1Decomposition);
    // The f16 Reduce executor accumulates in f32 and rounds once to f16: a reduction it takes in every layout stays
    // whole instead of being decomposed (ReduceL2) or split into single-axis reductions that each round to f16 (Sum,
    // Prod).
    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const_node_ptr& node) -> bool {
            return isReduceF16SupportedOperation(node);
        },
        DecomposeReduceL2F16,
        ConvertReduceSum,
        ConvertReduceProd);
#endif

    CPU_ENABLE_PASS_COMMON(manager, ov::pass::NormalizeL2Decomposition);
    CPU_ENABLE_PASS_COMMON(manager, ov::pass::ConvertInterpolate1ToInterpolate4);
    CPU_ENABLE_PASS_COMMON(manager, ov::pass::ConvertGather1ToGather7);
    CPU_ENABLE_PASS_COMMON(manager, ov::pass::ConvertDetectionOutput1ToDetectionOutput8);
    CPU_ENABLE_PASS_COMMON(manager, ov::pass::ConvertROIAlign3To9);

    if (useLpt) {
        CPU_LPT_SCOPE(LowPrecisionTransformations_Part3);
        CPU_SET_CALLBACK_COMMON(
            manager,
            [](const_node_ptr& node) -> bool {
                std::string errMsg;
                return !node::FakeQuantize::isSupportedOperation(node, errMsg);
            },
            ov::pass::AddFakeQuantizeFusion,
            ov::pass::MulFakeQuantizeFusion,
            ov::pass::FakeQuantizeMulFusion);

        CPU_SET_CALLBACK_COMMON(
            manager,
            [&defaultPrecisions](const_node_ptr& node) -> bool {
                return ov::pass::low_precision::NetworkHelper::areQuantizeAndDequantizeSupportedForMultiply(
                    node,
                    defaultPrecisions);
            },
            ov::pass::ConvertQuantizeDequantize);
    }

    /* In some cases, during the transformation pipeline, some MatMul nodes can be transformed into other nodes. For
       example, they can become part of AUGRUCell node (see AUGRUCellFusion pass). In such cases, some constant paths
       will be unfolded, which can lead to crashes in the plugin. To avoid this, we re-mark decompression converts again
       and finally do CF for those constant paths that are not inputs to MatMul node */
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::EnableDecompressionConvertConstantFolding);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::KeepConstAndDecompression);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConstantFolding);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::LoraSubgraphFusion);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::Validate);

    manager.run_passes(model);
}

void Transformations::runLptPasses(const std::vector<ov::element::Type>& defaultPrecisions) {
    using namespace ov::pass::low_precision;
    ov::pass::Manager lptManager("CPU:LPT");

#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    auto quantizationRestrictions = std::vector<QuantizationGranularityRestriction>(
        {QuantizationGranularityRestriction::create<ov::opset1::Convolution>({0})});
    auto supportedPrecisions = std::vector<PrecisionsRestriction>({
        // Separate groups keep precision propagation independent: u8 activations must not force
        // symmetric weight FakeQuantize to resolve to u8 instead of i8.
        PrecisionsRestriction::create<ov::opset1::Convolution>(
            {{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::u8, ov::element::i8}}}),
        PrecisionsRestriction::create<ov::op::v0::MatMul>(
            {{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::i8}}}),
    });
#else
    // Only enable conv/group conv signed input on AMX and avx2_vnni_2 platform.
    std::vector<ov::element::Type> input0LowPrecisionList;
    if (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx) ||
        dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2_vnni_2)) {
        input0LowPrecisionList = {ov::element::u8, ov::element::i8};
    } else {
        input0LowPrecisionList = {ov::element::u8};
    }

    auto quantizationRestrictions = std::vector<QuantizationGranularityRestriction>(
        {QuantizationGranularityRestriction::create<ov::op::v1::Convolution>({0}),
         QuantizationGranularityRestriction::create<ov::op::v1::ConvolutionBackpropData>({0})});
    auto supportedPrecisions = std::vector<PrecisionsRestriction>({
        PrecisionsRestriction::create<ov::op::v1::Convolution>({
            {{0}, input0LowPrecisionList},
            {{1}, {ov::element::i8}},
        }),
        PrecisionsRestriction::create<ov::op::v1::ConvolutionBackpropData>(
            {{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::i8}}}),
        PrecisionsRestriction::create<ov::op::v1::GroupConvolution>([input0LowPrecisionList](
                                                                        const std::shared_ptr<ov::Node>& node) {
            const auto& input_partial_shape = node->get_input_partial_shape(0);
            const auto& rank = input_partial_shape.rank();
            if (rank.is_static() && (rank.get_length() == 5)) {
                return PrecisionsRestriction::PrecisionsByPorts{{{0}, {ov::element::u8, ov::element::i8}},
                                                                {{1}, {ov::element::i8}}};
            }

            return PrecisionsRestriction::PrecisionsByPorts{{{0}, input0LowPrecisionList}, {{1}, {ov::element::i8}}};
        }),
        PrecisionsRestriction::create<ov::op::v0::MatMul>(
            {{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::i8}}}),
        PrecisionsRestriction::create<ov::op::v5::LSTMSequence>({{{0, 1}, {ov::element::u8}}}),
        PrecisionsRestriction::create<ov::op::v5::GRUSequence>({{{0, 1}, {ov::element::u8}}}),
    });
#endif
    auto lowPrecPass = CPU_REGISTER_PASS_COMMON(lptManager,
                                                LowPrecision,
                                                supportedPrecisions,
                                                quantizationRestrictions,
                                                LayerTransformation::Params(true, ov::element::f32, defaultPrecisions));
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    lowPrecPass->add_markup<AlignUnsupportedLPConvFQPrecision>();
#endif
    // Gathers that GatherTransformation can't handle (e.g. a per-row scale with non-constant indices) are converted to
    // GatherCompressed here, otherwise the final ConstantFolding of LPT would decompress the u8/i8 weights.
    lowPrecPass->add_main<ov::pass::ConvertGatherToGatherCompressed>(
        std::vector<ov::element::Type>{ov::element::u8, ov::element::i8});
    lowPrecPass->add_main<PeelGatherCompressedScaleConvert>();
    lowPrecPass->add_main<MarkGatherCompressedScaleConstPrecision>();
    CPU_REGISTER_PASS_ARM(lptManager, ConvertConvolutionBias);
    CPU_REGISTER_PASS_ARM(lptManager, ConvertFullyConnectedBias);
    CPU_REGISTER_PASS_ARM(lptManager,
                          FallbackUnsupportedLPConv,
                          hasHardwareSupport(element::f16) ? element::f16 : element::f32);
    CPU_SET_CALLBACK_ARM(
        lptManager,
        [](const_node_ptr& node) -> bool {
            return match_conv_stride_oc_ic_limit(node, {1, 1}, ov::Shape{3, 3}, 512) ||
                   !match_acl_int8_conv_add_multiply_chain(node);
        },
        ConvolutionTransformation);
    CPU_SET_CALLBACK_COMMON(
        lptManager,
        [](const_node_ptr& node) -> bool {
            return ov::marked_as_bias(node);
        },
        AddTransformation);
    CPU_SET_CALLBACK_ARM(
        lptManager,
        [&defaultPrecisions](const_node_ptr& node) -> bool {
            return is_acl_int8_avg_pool_lpt_skipped(node, defaultPrecisions);
        },
        AvgPoolTransformation);
    CPU_SET_CALLBACK_ARM(
        lptManager,
        [](const_node_ptr& node) -> bool {
            return match_conv_mul_add_fq<ov::op::v1::Subtract>(node);
        },
        FuseSubtractToFakeQuantizeTransformation);
    CPU_SET_CALLBACK_ARM(
        lptManager,
        [](const_node_ptr& node) -> bool {
            return match_conv_mul_add_fq<ov::op::v1::Multiply>(node);
        },
        FuseMultiplyToFakeQuantizeTransformation);
    CPU_DISABLE_PASS_COMMON(lptManager, MultiplyToGroupConvolutionTransformation);

    CPU_DISABLE_PASS_ARM(lptManager, ConvolutionBackpropDataTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, InterpolateTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, GroupConvolutionTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, MVNTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, NormalizeL2Transformation);
    CPU_DISABLE_PASS_ARM(lptManager, RecurrentCellTransformation);
#if defined(OPENVINO_ARCH_X86_64)
    if (!hasAvx2Support()) {
        CPU_DISABLE_PASS_X64(lptManager, ConvolutionTransformation);
        CPU_DISABLE_PASS_X64(lptManager, GroupConvolutionTransformation);
        CPU_DISABLE_PASS_X64(lptManager, RecurrentCellTransformation);
    }
#endif
    CPU_DISABLE_PASS_ARM(lptManager, ReduceMaxTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, ReduceMeanTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, ReduceMinTransformation);
    CPU_DISABLE_PASS_ARM(lptManager, ReduceSumTransformation);

    // Enable MatMulTransformation against FC nodes only
    // int8 MatMul is disabled because acl_lowp_matmul_t supports 2D case only
    // most models have 3D/4D cases, so fallback to jit_gemm_i8 gives worse perf than gemm_acl_f16
    // oneDNN ticket #2696
    CPU_SET_CALLBACK_ARM(
        lptManager,
        [&](const_node_ptr& node) -> bool {
            return !NetworkHelper::isConstantPath(node->get_input_node_shared_ptr(1)) ||
                   !any_of(node->input_value(1).get_partial_shape().rank().get_length(), 2, 3);
        },
        MatMulTransformation);

    // Disable FakeQuantizeTransformation to preserve Convolution dequantization scale as a separate op
    CPU_SET_CALLBACK_ARM(
        lptManager,
        [&](const_node_ptr& node) -> bool {
            auto eltwise = node->get_input_node_shared_ptr(0);
            if ((ov::is_type<ov::op::v1::Multiply>(eltwise) || ov::is_type<ov::op::v1::Add>(eltwise)) &&
                FakeQuantizeTransformation::checkElementwise(eltwise)) {
                // avoid convolution dequantization fusion to FQ node to keep
                // Conv->DQ_scale->Bias->Requantization pattern
                // Mul-Add pattern will be swapped later to Add-Mul by ConvertConvolutionBias
                // to get subgraph Conv-Add-Mul supported by the ACL
                return match_fq_mul_conv_bias_same_types(node, FQMulAddPattern::ConvMulAdd);
            }
            return false;
        },
        FakeQuantizeTransformation);

    CPU_SET_CALLBACK_X64(
        lptManager,
        [&defaultPrecisions](const_node_ptr& node) -> bool {
            return LayerTransformation::isAsymmetricQuantization(node, defaultPrecisions) ||
                   WeightableLayerTransformation::isAsymmetricOnWeights(node, defaultPrecisions);
        },
        ConvolutionBackpropDataTransformation);

    CPU_SET_CALLBACK_X64(
        lptManager,
        [&](const_node_ptr& node) -> bool {
            const auto& consumers = node->get_output_target_inputs(0);
            if (consumers.size() == 1) {
                const auto consumer = consumers.begin()->get_node()->shared_from_this();
                return ov::is_type<ov::op::v1::Multiply>(consumer) && is_decompression_multiply(consumer);
            }
            return false;
        },
        FoldConvertTransformation);

    CPU_SET_CALLBACK_X64(
        lptManager,
        [&](const_node_ptr& node) -> bool {
            if (ov::is_type<ov::op::v1::Multiply>(node)) {
                return ov::is_type<ov::op::v1::Multiply>(node) && is_decompression_multiply(node);
            }
            if (ov::is_type<ov::op::v1::Subtract>(node)) {
                const auto& consumers = node->get_output_target_inputs(0);
                if (consumers.size() == 1) {
                    const auto consumer = consumers.begin()->get_node()->shared_from_this();
                    return ov::is_type<ov::op::v1::Multiply>(consumer) && is_decompression_multiply(consumer);
                }
            }
            return false;
        },
        FuseConvertTransformation);

    CPU_REGISTER_PASS_COMMON(lptManager, ov::pass::Validate);
    lptManager.run_passes(model);
}

void Transformations::Lpt(const std::vector<ov::element::Type>& defaultPrecisions) {
    CPU_DEBUG_CAP_TRANSFORMATION_SCOPE(this, Lpt);

    CPU_LPT_SCOPE(LowPrecisionTransformations_Part4);
    OV_ITT_SCOPE(FIRST_INFERENCE, itt::domains::ov_intel_cpu_LT, "LowPrecisionTransformations");

    runLptPasses(defaultPrecisions);
}

void Transformations::PostLpt() {
    CPU_DEBUG_CAP_TRANSFORMATION_SCOPE(this, PostLpt);

    ov::pass::Manager postLPTPassManager("CPU:PostLPT");
    postLPTPassManager.set_per_pass_validation(false);
    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::ConvertWeightCompressedConv1x1ToMatmul);
    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::ConvertBroadcast3);
    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::ReshapePRelu);
    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::MoveEltwiseUpThroughDataMov);
    CPU_DISABLE_PASS_COMMON(postLPTPassManager, ov::pass::MoveEltwiseUpThroughDataMovPerChannel);
    CPU_SET_CALLBACK_COMMON(
        postLPTPassManager,
        [](const std::shared_ptr<const ov::Node>& node) -> bool {
            if (!ov::is_type<const ov::op::v0::FakeQuantize>(node) &&
                node->get_output_element_type(0).size() > node->get_input_element_type(0).size())
                return true;
            if (node->get_input_size() >= 2) {
                return node->get_input_element_type(1) == ov::element::i8 ||
                       node->get_input_element_type(1) == ov::element::u8 ||
                       (ov::is_type<const ov::op::v0::FakeQuantize>(node) &&
                        !ov::is_type<const ov::op::v1::Transpose>(node->get_input_node_shared_ptr(0)));
            }
            return false;
        },
        ov::pass::MoveEltwiseUpThroughDataMovScalar);

    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::ConstantFolding);

    CPU_REGISTER_PASS_X64(postLPTPassManager, FuseFQtoInteraction);

    // Execute before snippets. Otherwise FQ will be converted to Subgraph
    CPU_REGISTER_PASS_X64(postLPTPassManager, ConvertFqRnnToQuantizedRnn);

    CPU_REGISTER_PASS_X64(postLPTPassManager, ov::pass::RoPEFusion, true);
    CPU_REGISTER_PASS_ARM64(postLPTPassManager, ov::pass::RoPEFusion, true);
    CPU_DISABLE_PASS_COMMON(postLPTPassManager, ov::pass::RoPEFusionCohere);
    CPU_REGISTER_PASS_X64(postLPTPassManager, CausalMaskPreprocessFusion);

    // gamma-less fusion keeps the variance in f32 for bf16, which has no ConvertPrecision markup; under
    // f16 the decomposed norm is already kept precise by ConvertPrecision, so fusing it there regresses it.
    const bool enable_without_gamma = config.inferencePrecision != ov::element::f16;
    CPU_REGISTER_PASS_COMMON(postLPTPassManager,
                             ov::pass::RMSFusion,
                             false /* force_tail_convert */,
                             enable_without_gamma);
    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::FuseQSAIndexerQuery);
    // before DecomposeRMSNorm: scale_up multiplies are dropped only in front of fused RMS
    if (config.inferencePrecision == ov::element::f16 && config.activationsScaleFactor > 0.F) {
        CPU_REGISTER_PASS_COMMON(postLPTPassManager,
                                 ov::pass::ActivationsScaling,
                                 config.activationsScaleFactor,
                                 config.inferencePrecision);
    }
    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::intel_cpu::DecomposeRMSNorm);
    CPU_SET_CALLBACK_COMMON(
        postLPTPassManager,
        [](const std::shared_ptr<const ov::Node>& node) -> bool {
            std::string errorMsg;
            return node::RMSNorm::isSupportedOperation(node, errorMsg);
        },
        ov::intel_cpu::DecomposeRMSNorm);

#if defined(OPENVINO_ARCH_X86_64)
    // MLP & QKV fusion optimizations is focused on throughput, only enabled on AMX-bf16 & LLM serving use cases.
    auto can_use_amx_bf16_int8 = dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx) &&
                                 (config.inferencePrecision == element::bf16);
    auto can_use_amx_fp16 = dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx_fp16) &&
                            (config.inferencePrecision == element::f16);

    if (can_use_amx_bf16_int8 || can_use_amx_fp16) {
        const auto fcDynamicQuantizationGroupSize = config.fcDynamicQuantizationGroupSize;
        CPU_REGISTER_PASS_X64(postLPTPassManager, MLPFusion);
        CPU_SET_CALLBACK_X64(
            postLPTPassManager,
            [fcDynamicQuantizationGroupSize](const_node_ptr& node) -> bool {
                std::string errorMsg;
                return node::LLMMLP::isSupportedOperation(node, errorMsg, fcDynamicQuantizationGroupSize);
            },
            MLPFusionPass);

        size_t concurrency = config.streamExecutorConfig.get_threads_per_stream();
        if (concurrency == 0) {
            concurrency = parallel_get_max_threads();
        }

        CPU_REGISTER_PASS_X64(postLPTPassManager, QKVProjFusion);
        CPU_SET_CALLBACK_X64(
            postLPTPassManager,
            [=](const_node_ptr& node) -> bool {
                std::string errorMsg;
                return node::QKVProjection::isSupportedOperation(node,
                                                                 errorMsg,
                                                                 concurrency,
                                                                 fcDynamicQuantizationGroupSize);
            },
            QKVProjFusionPass1);

        CPU_SET_CALLBACK_X64(
            postLPTPassManager,
            [=](const_node_ptr& node) -> bool {
                std::string errorMsg;
                return node::QKVProjection::isSupportedOperation(node,
                                                                 errorMsg,
                                                                 concurrency,
                                                                 fcDynamicQuantizationGroupSize);
            },
            QKVProjFusionPass2);
    }
#endif  // OPENVINO_ARCH_X86_64

    // markup Rope Input when BF16/F16 inference.
    if (any_of(config.inferencePrecision, ov::element::bf16, ov::element::f16)) {
        CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::MarkRopeInputsToKeepInMixedPrecision);
        CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::MarkFloatingPointRange);
    }
    // Only bf16 needs the rope markup: under f16 the angle chain is already kept precise by
    // ConvertPrecision, and marking it there regresses accuracy.
    if (config.inferencePrecision == ov::element::bf16) {
        CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::DisableBF16CompForLtxVideoRopePattern);
        CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::intel_cpu::DisableBF16CompCumSumSinGen);
        CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::intel_cpu::DisableBF16CompSinCosEmbedding);
        // Must be before Snippets tokenization and ConvertToPowerStatic (CpuSpecificOpSet)
        CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::intel_cpu::ClampBF16ScalarConstants);
    }

    // Should be before Snippets pipeline because Ngram pattern contains eltwise nodes that can be tokenized by
    // Snippets.
    auto symbolic_pipeline = CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::SymbolicOptimizations, false);
    symbolic_pipeline->get_manager()->register_pass<NgramFusion>();

    CPU_REGISTER_PASS_COMMON(postLPTPassManager, ov::pass::Validate);
    postLPTPassManager.run_passes(model);
}

void Transformations::MainSnippets() {
    using namespace snippets::pass;

    auto is_supported_isa = []() {
#if defined(OPENVINO_ARCH_X86_64)
        return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2);
#elif defined(OPENVINO_ARCH_ARM64)
        return dnnl::impl::cpu::aarch64::mayiuse(dnnl::impl::cpu::aarch64::asimd);
#elif defined(OPENVINO_ARCH_RISCV64)
        return ov::intel_cpu::riscv64::mayiuse(ov::intel_cpu::riscv64::gv);
#endif
        return false;
    };

    if (config.snippetsMode == Config::SnippetsMode::Disable || !is_supported_isa()) {
        return;
    }

    // TODO [123659] Implement common logic to split optimization and limitation conditions
    const auto ignoreCallback = config.snippetsMode == Config::SnippetsMode::IgnoreCallback;

#if defined(OPENVINO_ARCH_ARM64)
    // ARM has 32 gprs, but the following registers should be excluded from available registers:
    // - abi_param1: used for runtime parameters
    // - X18: platform register
    // - 2 (SP, X29) stack related registers
    // - 3 (X_TMP_0, X_TMP_1, X_DEFAULT_ADDR) registers for temporary use
    size_t available_gprs_count = 25;
#elif defined(OPENVINO_ARCH_X86_64)
    // X64 has 16 gprs, but the following registers should be excluded from available registers:
    // - abi_param1: used for runtime parameters
    // - RSP: stack related register
    size_t available_gprs_count = 14;
#elif defined(OPENVINO_ARCH_RISCV64)
    // RISC-V has 32 gprs. Similar to ARM, conservatively use 23 available registers.
    size_t available_gprs_count = 23;
#else
    size_t available_gprs_count = 0;
#endif
    TokenizationConfig tokenization_config(available_gprs_count);

    size_t concurrency = config.streamExecutorConfig.get_threads_per_stream();
    if (concurrency == 0) {
        concurrency = parallel_get_max_threads();
    }
    CommonOptimizations::Config common_optimizations_config(concurrency);
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_RISCV64)
    common_optimizations_config.set_transpose_support_callback(
        ov::snippets::utils::make_transpose_support_callback(true));
#else
    common_optimizations_config.set_transpose_support_callback([](const std::shared_ptr<const ov::Node>&) -> bool {
        return false;
    });
#endif

    // [111813]: At the moment Snippets supports Transpose on output of MHA pattern only if it is an one node between
    // MatMul and Result. However there may be Convert [f32->bf16] before Result since:
    //  - bf16 Brgemm has f32 output;
    //  - CPU Node Subgraph requires bf16 on output when inference precision is bf16.
    // To avoid situations when Transpose is not alone node between MatMul and Result,
    // Plugin disables Transpose tokenization on output
    bool mha_token_enable_transpose_on_output = any_of(config.inferencePrecision, element::f32, element::dynamic);
    // Runtime caching should be enabled in case of dynamic Subgraphs in CPU Plugin: to reduce overheads of
    // ShapeInference and CodeGeneration If runtime cache capacity is zero, it means that rtCache won't be used and we
    // shouldn't tokenize dynamic Subgraphs - it will lead to performance degradations
    bool is_dynamic_mha_token_enabled = config.snippetsCacheCapacity != 0;
    // [122706] Some 3D MHA Patterns have perf regressions when Transpose op is tokenized
    std::set<size_t> mha_supported_transpose_ranks = {4};
    TokenizeMHASnippets::Config mha_config(tokenization_config,
                                           mha_token_enable_transpose_on_output,
                                           is_dynamic_mha_token_enabled,
                                           mha_supported_transpose_ranks);
#if defined(OPENVINO_ARCH_X86_64)
    auto supported_as_postop = [this](const std::shared_ptr<const ov::op::v0::MatMul>& matmul,
                                      const std::shared_ptr<const ov::Node>& node) {
        if (!pass::FuseBrgemmCPUPostops::can_be_fused_as_postop(node)) {
            return false;
        }
        auto input_precision = matmul->get_input_element_type(0);
        // In case of half float precision enforcement,
        // we need to pass the precision that will be forced during lowering
        if (input_precision == ov::element::f32 &&
            any_of(config.inferencePrecision, ov::element::bf16, ov::element::f16)) {
            input_precision = config.inferencePrecision;
        }
        return pass::FuseBrgemmCPUPostops::brgemm_can_fuse_postop(input_precision);
    };
    TokenizeMLPSeqSnippets::Config mlp_seq_config(tokenization_config, supported_as_postop);
#else
    TokenizeMLPSeqSnippets::Config mlp_seq_config(tokenization_config);
#endif
    ov::pass::Manager snippetsManager("CPU:Snippets");
    snippetsManager.set_per_pass_validation(false);
    // if callback needed for better perf, enable SnippetsMarkSkipped, and disable TokenizeFCSnippets.
    if (!ignoreCallback) {
        CPU_REGISTER_PASS_ARM64(snippetsManager, SnippetsMarkSkipped);
        CPU_REGISTER_PASS_X64(snippetsManager, SnippetsMarkSkipped, config.inferencePrecision == ov::element::bf16);
        CPU_DISABLE_PASS_COMMON(snippetsManager, TokenizeFCSnippets);
        CPU_DISABLE_PASS_COMMON(snippetsManager, TokenizeGatedMLPSnippets);
    }
    CPU_REGISTER_PASS_COMMON(snippetsManager,
                             SnippetsTokenization,
                             tokenization_config,
                             common_optimizations_config,
                             mha_config,
                             mlp_seq_config);

#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
    // Currently, Snippets don't provide efficient execution for single token inference in LLM case.
    // To avoid performance degradations, we disable MHA tokenization into Subgraphs in LLMs'.
    // We consider the presence of `ScaledDotProductAttentionWithKVCache` ops
    // in the model as a sign that this model is LLM.
    const auto is_LLM = ov::op::util::is_large_language_model(*model) ||
                        ov::op::util::has_op_with_type<intel_cpu::ScaledDotProductAttentionWithKVCache>(model);
#endif  // OPENVINO_ARCH_X86_64 || OPENVINO_ARCH_ARM64

#if defined(OPENVINO_ARCH_X86_64)
    // CPU Plugin Subgraph supports f32, bf16, quantized and fp16 BRGEMM
    const auto is_infer_prc_supported_by_brgemm =
        (any_of(config.inferencePrecision, ov::element::f32, ov::element::dynamic) &&
         ov::intel_cpu::brgemm_utils::is_fp32_supported()) ||
        (any_of(config.inferencePrecision, ov::element::bf16, ov::element::f32, ov::element::dynamic) &&
         ov::intel_cpu::brgemm_utils::is_bf16_supported()) ||
        (any_of(config.inferencePrecision, ov::element::f16, ov::element::f32, ov::element::dynamic) &&
         ov::intel_cpu::brgemm_utils::is_fp16_supported());
    const bool isMHASupported = !is_LLM && is_infer_prc_supported_by_brgemm;
#elif defined(OPENVINO_ARCH_ARM64)
    const auto is_infer_prc_supported_by_brgemm =
        any_of(config.inferencePrecision, ov::element::f32, ov::element::f16, ov::element::dynamic);
    const bool isMHASupported = !is_LLM && is_infer_prc_supported_by_brgemm;
#elif defined(OPENVINO_ARCH_RISCV64)
    const auto is_infer_prc_supported_by_brgemm =
        (any_of(config.inferencePrecision, ov::element::f32, ov::element::dynamic) &&
         ov::intel_cpu::riscv64::brgemm_utils::is_fp32_supported()) ||
        (any_of(config.inferencePrecision, ov::element::bf16, ov::element::f32, ov::element::dynamic) &&
         ov::intel_cpu::riscv64::brgemm_utils::is_bf16_supported()) ||
        (any_of(config.inferencePrecision, ov::element::f16, ov::element::f32, ov::element::dynamic) &&
         ov::intel_cpu::riscv64::brgemm_utils::is_fp16_supported());
    const bool isMHASupported = is_infer_prc_supported_by_brgemm;
#else
    const bool isMHASupported = false;
#endif

    if (!isMHASupported) {
        CPU_DISABLE_PASS_COMMON(snippetsManager, TokenizeMHASnippets);
        CPU_DISABLE_PASS_COMMON(snippetsManager, ExtractReshapesFromMHA);
    }

#if !defined(SNIPPETS_LIBXSMM_TPP) && defined(OPENVINO_ARCH_X86_64)
    const bool isMlpSeqSupported = is_infer_prc_supported_by_brgemm;
#elif defined(OPENVINO_ARCH_ARM64)
    // Note: Currently, MLPSeqSnippets is enabled only in tests
    // TODO: Enable TokenizeMLPSeqSnippets on ARM for all scenarios
    const bool isMlpSeqSupported = is_infer_prc_supported_by_brgemm && ignoreCallback;
#else
    const bool isMlpSeqSupported = false;
#endif

    if (!isMlpSeqSupported) {
        CPU_DISABLE_PASS_COMMON(snippetsManager, TokenizeMLPSeqSnippets);
    }

#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_RISCV64)
    auto is_supported_matmul = [this](const std::shared_ptr<const ov::Node>& n) {
        const auto matmul = ov::as_type_ptr<const ov::op::v0::MatMul>(n);
        if (!matmul) {
            return false;
        }
#    if defined(OPENVINO_ARCH_RISCV64)
        if (n->is_dynamic()) {
            return false;
        }
#    endif
        const auto in_type0 = matmul->get_input_element_type(0);
        const auto in_type1 = matmul->get_input_element_type(1);
        const auto is_fp32 = (in_type0 == ov::element::f32 && in_type1 == ov::element::f32 &&
                              any_of(config.inferencePrecision, element::f32, element::dynamic));
        const auto is_fp16 =
            (any_of(ov::element::f16, in_type0, in_type1)) ||
            (in_type0 == element::f32 && in_type1 == ov::element::f32 && config.inferencePrecision == ov::element::f16);
        const auto is_bf16 = (all_of(ov::element::bf16, in_type0, in_type1)) ||
                             ((in_type0 == element::f32 && in_type1 == ov::element::f32 &&
                               config.inferencePrecision == ov::element::bf16));
        if (matmul->get_transpose_a()) {
            return false;
        }
#    if defined(OPENVINO_ARCH_X86_64)
        const auto is_int8 = (any_of(in_type0, element::i8, element::u8)) && (in_type1 == element::i8);
        return (is_fp32 && ov::intel_cpu::brgemm_utils::is_fp32_supported()) ||
               (is_bf16 && ov::intel_cpu::brgemm_utils::is_bf16_supported()) ||
               (is_fp16 && ov::intel_cpu::brgemm_utils::is_fp16_supported()) ||
               (is_int8 && ov::intel_cpu::brgemm_utils::is_i8_supported());
#    else
        return (is_fp32 && ov::intel_cpu::riscv64::brgemm_utils::is_fp32_supported()) ||
               (is_bf16 && ov::intel_cpu::riscv64::brgemm_utils::is_bf16_supported()) ||
               (is_fp16 && ov::intel_cpu::riscv64::brgemm_utils::is_fp16_supported());
#    endif
    };
#endif
#if defined(OPENVINO_ARCH_X86_64)
    auto is_unsupported_parallel_work_amount = [&](const std::shared_ptr<const ov::Node>& n,
                                                   const ov::PartialShape& shape) {
        // Dynamic shapes are handled at runtime by MHAParallelWAOptimizer
        if (shape.is_dynamic()) {
            return false;
        }
        auto parallel_work_amount = ov::Dimension(1);
        if (shape.size() > 2) {
            parallel_work_amount =
                std::accumulate(shape.rbegin() + 2, shape.rend(), parallel_work_amount, std::multiplies<>());
        }
        // Ticket 160154: enable tokenization for MHA with insufficient parallel work amount
        const auto is_unsupported_parallel_work_amount =
            static_cast<size_t>(parallel_work_amount.get_length()) < common_optimizations_config.get_concurrency() &&
            !snippets::lowered::pass::MHAParallelWAOptimizer::can_be_optimized(
                n,
                common_optimizations_config.get_concurrency());
        return is_unsupported_parallel_work_amount;
    };
#endif  // OPENVINO_ARCH_X86_64

    auto is_supported_op = [ignoreCallback]([[maybe_unused]] const std::shared_ptr<const ov::Node>& n) -> bool {
        // CPU Plugin supports Swish in Subgraph via conversion to SwishCPU that requires scalar beta.
        // CPU Plugin does not support Mish for x64
        auto is_unsupported = [](const std::shared_ptr<const ov::Node>& n) {
#if !defined(OPENVINO_ARCH_ARM64)
            if (ov::is_type_any_of<const ov::op::util::BinaryElementwiseBitwise, const ov::op::v13::BitwiseNot>(n)) {
                return true;
            }
#endif
            if (ov::is_type<const ov::op::v4::Swish>(n) && n->get_input_size() > 1) {
                return !ov::is_type<const ov::op::v0::Constant>(n->get_input_node_shared_ptr(1)) ||
                       ov::shape_size(n->get_input_shape(1)) != 1;
            }
#if defined(OPENVINO_ARCH_X86_64)
            return ov::is_type<const ov::op::v4::Mish>(n);
#else
            return false;
#endif
        };
        // todo: general tokenization flow is not currently supported for these operations.
        // they can be tokenized only as a part of complex patterns
        auto is_unsupported_by_common_tokenization = [](const std::shared_ptr<const ov::Node>& n) {
#if defined(OPENVINO_ARCH_RISCV64)
            constexpr bool is_unsupported_softmax = false;
#else
            const auto is_unsupported_softmax =
                ov::is_type_any_of<const ov::op::v1::Softmax, const ov::op::v8::Softmax>(n);
#endif

            return is_unsupported_softmax || (ov::is_type_any_of<const ov::op::v0::MatMul,
                                                                 const ov::op::v1::Transpose,
                                                                 const ov::op::v1::Broadcast,
                                                                 const ov::op::v3::Broadcast,
                                                                 const ov::op::v1::ReduceMax,
                                                                 const ov::op::v1::ReduceSum>(n));
        };
        return !is_unsupported(n) && (ignoreCallback || !is_unsupported_by_common_tokenization(n));
    };

    auto has_native_i32_support = []([[maybe_unused]] const std::shared_ptr<const ov::Node>& n) -> bool {
#if defined(OPENVINO_ARCH_ARM64)
        return ov::is_type_any_of<const op::v0::Abs,
                                  const op::v1::Add,
                                  const op::v1::Subtract,
                                  const op::v1::Multiply,
                                  const op::v1::Minimum,
                                  const op::v1::Maximum,
                                  const op::v0::Negative,
                                  const op::v0::SquaredDifference,
                                  const op::v0::Floor,
                                  const op::v1::Equal,
                                  const op::v1::NotEqual,
                                  const op::v1::Greater,
                                  const op::v1::GreaterEqual,
                                  const op::v1::Less,
                                  const op::v1::LessEqual>(n);
#else
        return false;
#endif
    };

    auto has_supported_tensors = [ignoreCallback,
                                  has_native_i32_support](const std::shared_ptr<const ov::Node>& n) -> bool {
        // Check for supported precision
        auto is_supported_tensor = [&n, ignoreCallback, has_native_i32_support](descriptor::Tensor& t,
                                                                                bool is_input) -> bool {
            // TODO [105804] Enable general i32 support once all required emitters are exact.
            // On ARM64, has_native_i32_support admits only operations with exact i32 emitters.
            static const auto supported_element_types = [] {
#if defined(OPENVINO_ARCH_ARM64)
                return std::set<ov::element::Type>{ov::element::f32,
                                                   ov::element::f16,
                                                   ov::element::i8,
                                                   ov::element::u8};
#elif defined(OPENVINO_ARCH_RISCV64)
                auto types =
                    std::set<ov::element::Type>{ov::element::f32, ov::element::bf16, ov::element::i8, ov::element::u8};
                if (ov::intel_cpu::riscv64::mayiuse(ov::intel_cpu::riscv64::cpu_isa_t::gv_zvfh)) {
                    types.insert(ov::element::f16);
                }
                return types;
#else
                return std::set<ov::element::Type>{
                    ov::element::f32,
                    ov::element::bf16,
                    ov::element::f16,
                    ov::element::i8,
                    ov::element::u8,
                };
#endif
            }();

            if (!ignoreCallback) {
                // Check for supported ranks
                // todo: clarify whether we can evaluate snippets on inputs with larger ranks
                if (t.get_partial_shape().rank().get_length() > 6) {
                    return false;
                }
            }

            if (t.get_element_type() == ov::element::i32 && has_native_i32_support(n)) {
                return true;
            }
            return supported_element_types.count(t.get_element_type()) != 0 ||
                   (is_input && t.get_element_type() == ov::element::i32 &&
                    (ov::is_type_any_of<const op::v1::Transpose,
                                        const op::v1::Broadcast,
                                        const op::v1::ReduceMax,
                                        const op::v1::ReduceSum>(n)));
        };

        const auto& inputs = n->inputs();
        const auto& outputs = n->outputs();
        return std::all_of(inputs.begin(),
                           inputs.end(),
                           [&](const Input<const ov::Node>& in) {
                               return is_supported_tensor(in.get_tensor(), true);
                           }) &&
               std::all_of(outputs.begin(), outputs.end(), [&](const Output<const ov::Node>& out) {
                   return is_supported_tensor(out.get_tensor(), false);
               });
    };

    if (!ignoreCallback) {
        CPU_SET_CALLBACK_X64(
            snippetsManager,
            [&](const std::shared_ptr<const ov::Node>& n) -> bool {
                // Tranformation callback is called on MatMul0
                if (!is_supported_matmul(n))
                    return true;
                // Search for MatMul1
                auto child = n->get_output_target_inputs(0).begin()->get_node()->shared_from_this();
                while (!ov::is_type<const ov::op::v0::MatMul>(child)) {
                    child = child->get_output_target_inputs(0).begin()->get_node()->shared_from_this();
                }
                if (!is_supported_matmul(child))
                    return true;

                const auto& pshape = child->get_input_partial_shape(0);
                return is_unsupported_parallel_work_amount(n, pshape);
            },
            TokenizeMHASnippets);
        CPU_SET_CALLBACK_X64(
            snippetsManager,
            [&](const std::shared_ptr<const ov::Node>& n) -> bool {
                if (!is_supported_matmul(n))
                    return true;
                if (is_unsupported_parallel_work_amount(n, n->get_output_partial_shape(0)))
                    return true;

                // We've only tested MLP sequence tokenization on small model shapes
                // So we limit tokenization to sequences with small shapes to avoid unexpected behavior
                // TODO: release these conditions after testing on larger models
                const auto& input_shape = n->get_input_partial_shape(0);
                if (input_shape.rank().is_dynamic() || input_shape.size() != 2)
                    return true;
                if (input_shape.is_dynamic() || input_shape[0].get_length() > 8 || input_shape[1].get_length() > 256)
                    return true;
                const auto& output_shape = n->get_output_partial_shape(0);
                if (output_shape.rank().get_length() != 2)
                    return true;
                return output_shape[1].is_dynamic() || output_shape[1].get_length() > 256;
            },
            TokenizeMLPSeqSnippets);
        CPU_SET_CALLBACK_X64(
            snippetsManager,
            [&](const std::shared_ptr<const ov::Node>& n) -> bool {
                return !is_supported_matmul(n) ||
                       is_unsupported_parallel_work_amount(n, n->get_output_partial_shape(0));
            },
            ExtractReshapesFromMHA);
        CPU_SET_CALLBACK_RISCV64(
            snippetsManager,
            [&](const std::shared_ptr<const ov::Node>& n) -> bool {
                if (!is_supported_matmul(n)) {
                    return true;
                }
                auto child = n->get_output_target_inputs(0).begin()->get_node()->shared_from_this();
                while (!ov::is_type<const ov::op::v0::MatMul>(child)) {
                    child = child->get_output_target_inputs(0).begin()->get_node()->shared_from_this();
                }
                return !is_supported_matmul(child);
            },
            TokenizeMHASnippets);
        CPU_SET_CALLBACK_RISCV64(
            snippetsManager,
            [&](const std::shared_ptr<const ov::Node>& n) -> bool {
                return !is_supported_matmul(n);
            },
            ExtractReshapesFromMHA);
    }

    CPU_SET_CALLBACK_COMMON(
        snippetsManager,
        [&](const std::shared_ptr<const ov::Node>& n) -> bool {
            if ((!ignoreCallback && n->is_dynamic()) || !is_supported_op(n))
                return true;

            const auto& inputs = n->inputs();
            // todo: clarify whether we can evaluate snippets on const paths
            const bool has_only_const_inputs =
                std::all_of(inputs.begin(), inputs.end(), [](const ov::Input<const ov::Node>& in) {
                    return ov::is_type<ov::op::v0::Constant>(in.get_source_output().get_node_shared_ptr());
                });
            if (has_only_const_inputs)
                return true;
            return !has_supported_tensors(n);
        },
        TokenizeSnippets);

    auto mm_supports_transpose_b = [this]([[maybe_unused]] const std::shared_ptr<const ov::Node>& n) -> bool {
        [[maybe_unused]] const auto& inferencePrecision = config.inferencePrecision;
        // Note: BrgemmTPP doesn't support transposed KN natively
        // so we should extract transposes for the corresponding matmul nodes
#if defined(SNIPPETS_LIBXSMM_TPP)
        // TPP doesn't support dynamic shapes -> there will be BrgemmCPU node
        if (!n->is_dynamic()) {
            std::vector<std::vector<size_t>> layouts(3);
            const auto matmul = ov::as_type_ptr<const ov::op::v0::MatMul>(n);
            OPENVINO_ASSERT(matmul, "ExplicitTransposeMatMulInputs callback must be called for matmul node");
            if (matmul->get_transpose_b()) {
                std::vector<size_t> transposed_layout(n->get_input_partial_shape(1).size());
                std::iota(transposed_layout.begin(), transposed_layout.end(), 0);
                std::swap(*transposed_layout.rbegin(), *(transposed_layout.rbegin() + 1));
                layouts[1] = std::move(transposed_layout);
            }
            ov::element::TypeVector precisions;
            auto push_precision = [&](const ov::element::Type& precision) {
                if (inferencePrecision == ov::element::bf16 && precision == ov::element::f32) {
                    precisions.push_back(ov::element::bf16);
                } else {
                    precisions.push_back(precision);
                }
            };
            push_precision(n->get_input_element_type(0));
            push_precision(n->get_input_element_type(1));
            push_precision(n->get_output_element_type(0));
            return !ov::intel_cpu::tpp::pass::BrgemmToBrgemmTPP::is_supported_brgemm_configuration(layouts, precisions);
        }
#endif
#if defined(OPENVINO_ARCH_ARM64)
        return true;
#elif defined(OPENVINO_ARCH_X86_64)
        return true;
#elif defined(OPENVINO_ARCH_RISCV64)
        return false;
#else
        OPENVINO_THROW("ExplicitTransposeMatMulInputs callback is not supported on this architecture");
        return false;
#endif
    };

    CPU_SET_CALLBACK_COMMON(
        snippetsManager,
        [&mm_supports_transpose_b](const std::shared_ptr<const ov::Node>& n) -> bool {
            return mm_supports_transpose_b(n);
        },
        ExplicitTransposeMatMulInputs);

    snippetsManager.run_passes(model);
}

void Transformations::PostSnippets() {
    ov::pass::Manager postSnippetsManager("CPU:PostSnippets");
    postSnippetsManager.set_per_pass_validation(false);
    CPU_REGISTER_PASS_COMMON(postSnippetsManager, ov::pass::FakeQuantizeDecomposition);
    CPU_SET_CALLBACK_X64(
        postSnippetsManager,
        [](const_node_ptr& node) -> bool {
            std::string errMsg;
            return node::FakeQuantize::isSupportedOperation(node, errMsg);
        },
        ov::pass::FakeQuantizeDecomposition);
    // FQ node is not decomposed on ARM only if it is fused into nodes that support quantized output
    // Otherwise FQ node is decomposed because there is no native support of FQ on ARM
    CPU_SET_CALLBACK_ARM(
        postSnippetsManager,
        [](const_node_ptr& node) -> bool {
            return match_acl_int8_pooling_fq_chain(node) || match_acl_int8_conv_fq_chain(node) ||
                   match_acl_int8_matmul_fq_chain(node);
        },
        ov::pass::FakeQuantizeDecomposition);
    CPU_REGISTER_PASS_COMMON(postSnippetsManager, ov::pass::FakeConvertDecomposition);
    CPU_REGISTER_PASS_COMMON(postSnippetsManager, ov::pass::ConstantFolding);
    postSnippetsManager.run_passes(model);
}

void Transformations::Snippets() {
#if defined(ANDROID) || defined(__ANDROID__)
    // On Android builds, disable CPU Snippets transformations entirely
    return;
#endif
    const bool useSnippets = config.snippetsMode != Config::SnippetsMode::Disable &&
                             CPU_DEBUG_CAP_IS_TRANSFORMATION_ENABLED(config.debugCaps, Snippets);
    if (!useSnippets) {
        return;
    }

    CPU_DEBUG_CAP_TRANSFORMATION_SCOPE(this, Snippets);
    MainSnippets();
    PostSnippets();
}

}  // namespace ov::intel_cpu
