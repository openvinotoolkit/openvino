// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/transformations_pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
#include <type_traits>

#include "common_utils/device_queries.hpp"
#include "graph/impls/ocl_v2/moe/moe_3gemm_expert_check.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/indirect_sdpa.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/op/read_value.hpp"
#include "low_precision/add.hpp"
#include "low_precision/concat.hpp"
#include "low_precision/convolution_backprop_data.hpp"
#include "low_precision/fold_convert.hpp"
#include "low_precision/fuse_convert.hpp"
#include "low_precision/qdq_stripping.hpp"
#include "low_precision/low_precision.hpp"
#include "low_precision/multiply_to_group_convolution.hpp"
#include "low_precision/mvn.hpp"
#include "low_precision/network_helper.hpp"
#include "low_precision/recurrent_cell.hpp"
#include "low_precision/reshape.hpp"
#include "low_precision/prelu.hpp"
#include "low_precision/transpose.hpp"
#include "low_precision/variadic_split.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/batch_to_space.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/depth_to_space.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/gru_cell.hpp"
#include "openvino/op/gru_sequence.hpp"
#include "openvino/op/histc.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/lstm_cell.hpp"
#include "openvino/op/lstm_sequence.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/rnn_cell.hpp"
#include "openvino/op/rnn_sequence.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "scaled_dot_product_attention_shape_inference.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/space_to_batch.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_sparse_attention.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/sdpa_util.hpp"
#include "openvino/op/util/sub_graph_base.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/pass/backward_graph_rewrite.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_vlsdpa.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "plugin/transformations/bcast_and_pad_zp_buffers.hpp"
#include "plugin/transformations/binary_conv_to_conv.hpp"
#include "plugin/transformations/clamp_fp16_output.hpp"
#include "plugin/transformations/convert_convolution.hpp"
#include "plugin/transformations/convert_fc_to_compressed.hpp"
#include "plugin/transformations/convert_gated_residual_scale_layout.hpp"
#include "transformations/op_conversions/convert_grouped_matmul_to_compressed.hpp"
#include "transformations/op_conversions/convert_linear_attention_to_gated_delta_net.hpp"
#include "plugin/transformations/convert_matmul_to_fc.hpp"
#include "plugin/transformations/convert_power_half_to_sqrt.hpp"
#include "plugin/transformations/fuse_moe_expert_sort.hpp"
#include "plugin/transformations/fuse_moe_scatter_reduce.hpp"
#include "plugin/transformations/fuse_moe_shared_expert.hpp"
#include "plugin/transformations/batch_replicated_branches.hpp"
#include "plugin/transformations/fuse_rope_input_deinterleave.hpp"
#include "transformations/common_optimizations/moe_op_fusion.hpp"
#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"
#include "plugin/transformations/convert_paged_qsa_indexer_inputs.hpp"
#include "plugin/transformations/convert_paged_sparse_attn_inputs.hpp"
#include "plugin/transformations/convert_sparse_attention.hpp"
#include "plugin/transformations/convert_stridedslices_to_variadicsplit.hpp"
#include "plugin/transformations/decompose_one_hot_non_const_values.hpp"
#include "plugin/transformations/decompose_reduce_scalar_output.hpp"
#include "plugin/transformations/dynamic_quantize_fully_connected.hpp"
#include "plugin/transformations/dynamic_same_padding_fusion.hpp"
#include "plugin/transformations/fc_convert_fusion.hpp"
#include "plugin/transformations/fc_horizontal_fusion.hpp"
#include "plugin/transformations/fold_activation_transpose.hpp"
#include "plugin/transformations/fuse_avg_down.hpp"
#include "plugin/transformations/fuse_atan2_decomposed.hpp"
#include "plugin/transformations/fuse_grouped_depth_to_space.hpp"
#include "plugin/transformations/fuse_hadamard_fc.hpp"
#include "plugin/transformations/fuse_moe_router.hpp"
#include "plugin/transformations/fuse_moe_router_scale.hpp"
#include "plugin/transformations/fuse_paged_gdn_gates.hpp"
#include "plugin/transformations/fuse_rms_rope.hpp"
#include "plugin/transformations/gated_residual_fusion.hpp"
#include "plugin/transformations/group_query_attention_decomposition.hpp"
#include "plugin/transformations/increase_position_ids_precision.hpp"
#include "plugin/transformations/indirect_kv_cache.hpp"
#include "plugin/transformations/keep_gqa_kv_scale_precision.hpp"
#include "plugin/transformations/keep_moe_3gemm_const_precision.hpp"
#include "plugin/transformations/keep_xattention_threshold_precision.hpp"
#include "plugin/transformations/preserve_single_selective_ssm_output.hpp"
#include "plugin/transformations/kv_cache_compression.hpp"
#include "plugin/transformations/kv_cache_fusion.hpp"
#include "plugin/transformations/lora_horizontal_fusion.hpp"
#include "plugin/transformations/lora_subgraph_horizontal_fusion.hpp"
#include "plugin/transformations/mark_uniform_scatter_indices.hpp"
#include "plugin/transformations/stateless_kv_fusion.hpp"
#include "plugin/transformations/swoosh_fusion.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/primitives/gated_residual_caps.hpp"
#include "transformations/common_optimizations/move_fc_reshape_to_weights.hpp"
#include "plugin/transformations/optimize_subsequent_reshapes.hpp"
#include "plugin/transformations/print_model_statistics.hpp"
#include "plugin/transformations/qkv_split_matmul.hpp"
#include "plugin/transformations/reduce_fc_dimensions.hpp"
#include "plugin/transformations/remove_fq_before_dw_conv.hpp"
#include "plugin/transformations/sink_reshape.hpp"
#include "plugin/transformations/transpose_fusion.hpp"
#include "plugin/transformations/sdpa_transpose_fusion.hpp"
#include "plugin/transformations/unsqueeze_broadcast_reshape_matmul_fusion.hpp"
#include "plugin/transformations/expand_broadcast_reshape_sdpa_fusion.hpp"
#include "plugin/transformations/sdpa_boolean_mask_to_additive.hpp"
#include "plugin/transformations/disable_fp16_comp_direct_multiply_sin_cos.hpp"
#include "plugin/transformations/disable_fp16_comp_gated_residual.hpp"
#include "plugin/transformations/scale_down_gated_mlp_input.hpp"
#include "plugin/transformations/disable_fp16_comp_gaussian_topk.hpp"
#include "plugin/transformations/disable_fp16_comp_l2_norm_rms.hpp"
#include "plugin/transformations/disable_fp16_comp_rms.hpp"
#include "plugin/transformations/swiglu_fusion_with_clamp.hpp"
#include "plugin/transformations/disable_fp16_comp_cumsum_sin_gen.hpp"
#include "plugin/transformations/disable_fp16_comp_sin_gen.hpp"
#include "plugin/transformations/increase_rms_input_precision.hpp"
#include "plugin/transformations/force_fp32_selective.hpp"
#include "plugin/transformations/l2_norm_to_rms.hpp"
#include "transformations/common_optimizations/activations_scaling.hpp"
#include "transformations/common_optimizations/broadcast_elementwise_fusion.hpp"
#include "transformations/common_optimizations/broadcast_transition.hpp"
#include "transformations/common_optimizations/common_optimizations.hpp"
#include "transformations/common_optimizations/convert_quantize_dequantize.hpp"
#include "transformations/common_optimizations/fuse_qsa_indexer.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/fuse_gated_delta_net.hpp"
#include "transformations/common_optimizations/glu_fusion.hpp"
#include "transformations/common_optimizations/group_normalization_fusion.hpp"
#include "transformations/common_optimizations/lora_subgraph_fusion.hpp"
#include "transformations/common_optimizations/lstm_cell_fusion.hpp"
#include "transformations/common_optimizations/move_eltwise_up_data_movement.hpp"
#include "transformations/common_optimizations/multi_scale_deformable_attn_grid_sample_fusion.hpp"
#include "transformations/common_optimizations/mvn_fusion.hpp"
#include "transformations/common_optimizations/convert_tiled_moe_block_to_gather_matmuls.hpp"
#include "transformations/op_conversions/convert_grouped_matmul_to_gather_matmul.hpp"
#include "transformations/op_conversions/convert_grouped_matmul_to_matmul.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/common_optimizations/rms_fusion.hpp"
#include "transformations/fold_rms_transposes.hpp"
#include "transformations/common_optimizations/sdpa_scale_fusion.hpp"
#include "transformations/common_optimizations/shared_ops_optimization.hpp"
#include "transformations/common_optimizations/softmax_fusion.hpp"
#include "transformations/common_optimizations/transpose_to_reshape.hpp"
#include "transformations/common_optimizations/transpose_sinking.hpp"
#include "transformations/common_optimizations/weights_dequantize_to_fake_quantize.hpp"
#include "transformations/common_optimizations/wrap_interpolate_into_transposes.hpp"
#include "transformations/common_optimizations/constants_reduce.hpp"
#include "transformations/control_flow/unroll_tensor_iterator.hpp"
#include "transformations/convert_pooling_to_reduce.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/convert_shapeof.hpp"
#include "transformations/decompose_reduce_for_false_keepdims.hpp"
#include "transformations/einsum_decomposition.hpp"
#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"
#include "transformations/fp16_compression/convert_compression_only_to_legacy.hpp"
#include "transformations/fp16_compression/mark_decompression_convert_constant_folding.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "transformations/fp16_compression/mark_sum_div_count.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/normalize_l2_decomposition.hpp"
#include "transformations/low_precision/mark_dequantization_subgraph.hpp"
#ifdef OV_GPU_MLIR_BACKEND_LINKED
#    include "transformations/mlir/interface/convert.hpp"
#endif  // OV_GPU_MLIR_BACKEND_LINKED
#include "transformations/op_conversions/bidirectional_sequences_decomposition.hpp"
#include "transformations/op_conversions/convert_batch_to_space.hpp"
#include "transformations/op_conversions/convert_broadcast3.hpp"
#include "transformations/op_conversions/convert_depth_to_space.hpp"
#include "transformations/op_conversions/convert_gather_0d.hpp"
#include "transformations/op_conversions/convert_gather_downgrade.hpp"
#include "transformations/op_conversions/convert_gather_to_compressed.hpp"
#include "transformations/op_conversions/convert_gelu.hpp"
#include "transformations/op_conversions/convert_gp9_to_gp_ie_internal.hpp"
#include "transformations/op_conversions/convert_interpolate1_to_interpolate4.hpp"
#include "transformations/op_conversions/convert_matrix_nms_to_matrix_nms_ie.hpp"
#include "transformations/op_conversions/convert_mod.hpp"
#include "transformations/op_conversions/convert_multiclass_nms_to_multiclass_nms_ie.hpp"
#include "transformations/op_conversions/convert_nms9_to_nms_ie_internal.hpp"
#include "transformations/op_conversions/convert_nms_rotated_to_nms_ie_internal.hpp"
#include "transformations/op_conversions/convert_pad12_downgrade.hpp"
#include "transformations/op_conversions/convert_previous_nms_to_nms_9.hpp"
#include "transformations/op_conversions/convert_prior_box_v8_to_v0.hpp"
#include "transformations/op_conversions/convert_reduce_to_pooling.hpp"
#include "transformations/op_conversions/convert_reduce_to_reshape.hpp"
#include "transformations/op_conversions/convert_sequences_to_tensor_iterator.hpp"
#include "transformations/op_conversions/convert_shapeof3.hpp"
#include "transformations/op_conversions/convert_shuffle_channels3.hpp"
#include "transformations/op_conversions/convert_softmax_downgrade.hpp"
#include "transformations/op_conversions/convert_space_to_batch.hpp"
#include "transformations/op_conversions/convert_space_to_depth.hpp"
#include "transformations/op_conversions/convert_ti_to_sequences.hpp"
#include "transformations/op_conversions/convert_topk11_downgrade.hpp"
#include "transformations/op_conversions/convert_weight_compressed_conv1x1_to_matmul.hpp"
#include "transformations/op_conversions/eye_decomposition.hpp"
#include "transformations/op_conversions/gelu7_downgrade.hpp"
#include "transformations/op_conversions/group_normalization_decomposition.hpp"
#include "transformations/op_conversions/gru_cell_decomposition.hpp"
#include "transformations/op_conversions/hsigmoid_decomposition.hpp"
#include "transformations/op_conversions/hswish_decomposition.hpp"
#include "transformations/op_conversions/log_softmax_decomposition.hpp"
#include "transformations/op_conversions/lstm_cell_decomposition.hpp"
#include "transformations/op_conversions/mvn6_decomposition.hpp"
#include "transformations/op_conversions/reduce_l1_decomposition.hpp"
#include "transformations/op_conversions/reduce_l2_decomposition.hpp"
#include "transformations/op_conversions/rnn_cell_decomposition.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "transformations/op_conversions/simplify_ctc_greedy_decoder_seq_len.hpp"
#include "transformations/op_conversions/softmax_decomposition.hpp"
#include "transformations/op_conversions/softplus_decomposition.hpp"
#include "transformations/opset_conversions/convert_opset2_to_opset1.hpp"
#include "transformations/opset_conversions/convert_opset3_to_opset2.hpp"
#include "transformations/paged_attention/convert_pagedattn_inputs.hpp"
#include "transformations/resolve_names_collisions.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/smart_reshape/matmul_sr.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"
#include "transformations/utils/utils.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/reverse_sequence.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "ov_ops/grouped_matmul_compressed.hpp"
#include "openvino/op/roll.hpp"
#include "openvino/op/shuffle_channels.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/util/log.hpp"

#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
namespace {
template <typename T>
bool disable_reduce_decomposition(const std::shared_ptr<const ov::Node> node) {
    if (auto op = std::dynamic_pointer_cast<const T>(node)) {
        if (op->input(0).get_partial_shape().is_static()) {
            bool fp16_batch_not_1 = op->get_element_type() == ov::element::f16 && op->input(0).get_partial_shape()[0] != 1;
            return !fp16_batch_not_1;
        }
    }
    return false;
}

template <typename T>
typename std::enable_if<std::is_integral<T>::value, T>::type align_to(T size, size_t align) {
    return static_cast<T>((size % align == 0) ? size : size - size % align + align);
}

bool is_decompression_multiply(const std::shared_ptr<const ov::Node> node, bool supports_immad) {
    std::vector<ov::DiscreteTypeInfo> target_consumers = {ov::opset1::MatMul::get_type_info_static(),
                                                          ov::op::internal::MOE::get_type_info_static(),
                                                          ov::op::v8::Gather::get_type_info_static(),
                                                          ov::op::v17::GroupedMatMul::get_type_info_static(),
                                                          ov::op::internal::GatherMatmul::get_type_info_static(),
                                                          ov::op::v1::Convolution::get_type_info_static(),
                                                          ov::opset1::Convolution::get_type_info_static(),
                                                          ov::op::v1::ConvolutionBackpropData::get_type_info_static(),
                                                          ov::opset1::ConvolutionBackpropData::get_type_info_static(),
                                                          ov::opset1::GroupConvolution::get_type_info_static()};

    std::vector<ov::DiscreteTypeInfo> convolutions = { ov::op::v1::Convolution::get_type_info_static(),
                                                       ov::opset1::Convolution::get_type_info_static(),
                                                       ov::op::v1::ConvolutionBackpropData::get_type_info_static(),
                                                       ov::opset1::ConvolutionBackpropData::get_type_info_static(),
                                                       ov::opset1::GroupConvolution::get_type_info_static() };

    auto all_has_types = [](const std::set<ov::Input<ov::Node>>& consumers, const std::vector<ov::DiscreteTypeInfo>& types) {
        return std::all_of(consumers.begin(), consumers.end(), [&types](const ov::Input<ov::Node>& input) {
            return cldnn::one_of(input.get_node()->get_type_info(), types);
        });
    };

    const auto consumers = node->get_output_target_inputs(0);

    for (const auto& consumer : consumers) {
        const auto& type_info = consumer.get_node()->get_type_info();
        if (cldnn::one_of(type_info, target_consumers)) {
            return true;
        }
    }

    auto are_multiply_from_decompression = [&](const ov::Input<ov::Node> consumer) {
        if (!cldnn::one_of(consumer.get_node()->get_type_info(), {ov::op::v1::Multiply::get_type_info_static()})) {
            return false;
        }
        const auto child_consumers = consumer.get_node()->get_output_target_inputs(0);

        return std::any_of(child_consumers.begin(), child_consumers.end(), [&target_consumers](const auto& child_consumer) {
            const auto& type_info = child_consumer.get_node()->get_type_info();
            return cldnn::one_of(type_info, target_consumers);
        });
    };

    auto are_converts_from_decompression = [&](const std::set<ov::Input<ov::Node>>& consumers) {
        if (!all_has_types(consumers, {ov::opset1::Convert::get_type_info_static()})) {
            return false;
        }
        for (const auto& consumer : consumers) {
            const auto child_consumers = consumer.get_node()->get_output_target_inputs(0);
            for (const auto& child_consumer : child_consumers) {
                const auto& type_info = child_consumer.get_node()->get_type_info();
                if (cldnn::one_of(type_info, target_consumers)) {
                    return true;
                }
                if (are_multiply_from_decompression(child_consumer)) {
                    continue;
                }
                return false;
            }
        }
        return true;
    };

    auto has_u2_weight_input = [](const std::shared_ptr<const ov::Node>& dequantization_multiply) {
        auto weights = dequantization_multiply->input_value(0).get_node_shared_ptr();
        if (auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(weights)) {
            weights = subtract->input_value(0).get_node_shared_ptr();
        }
        const auto weights_convert = ov::as_type_ptr<ov::op::v0::Convert>(weights);
        return weights_convert && weights_convert->get_input_element_type(0) == ov::element::u2;
    };

    if (all_has_types(consumers, {ov::opset1::Reshape::get_type_info_static()}) || all_has_types(consumers, {ov::op::v1::Transpose::get_type_info_static()})) {
        for (const auto& consumer : consumers) {
            auto get_child_consumers = [&]() {
                auto child_consumers = consumer.get_node()->get_output_target_inputs(0);

                // Reshape + Transpose or Transpose + Reshape chain
                const bool is_u2_transpose_then_reshape_chain = ov::is_type<ov::op::v1::Transpose>(consumer.get_node()) && has_u2_weight_input(node) &&
                                                                all_has_types(child_consumers, {ov::op::v1::Reshape::get_type_info_static()});
                const bool general_reshape_transpose_chain = all_has_types(child_consumers, {ov::op::v1::Transpose::get_type_info_static()});
                if (general_reshape_transpose_chain || is_u2_transpose_then_reshape_chain) {
                    std::set<ov::Input<ov::Node>> next_child_consumers;
                    for (const auto& child_consumer : child_consumers) {
                        const auto grand_child_consumers = child_consumer.get_node()->get_output_target_inputs(0);
                        next_child_consumers.insert(grand_child_consumers.begin(), grand_child_consumers.end());
                    }
                    return next_child_consumers;
                }
                return child_consumers;
            };

            auto child_consumers = get_child_consumers();

            for (const auto& child_consumer : child_consumers) {
                const auto& type_info = child_consumer.get_node()->get_type_info();
                if (cldnn::one_of(type_info, target_consumers)) {
                    return true;
                }
                if (are_converts_from_decompression(child_consumers)) {
                    return true;
                }
            }
        }
    }
    return are_converts_from_decompression(consumers);
}

bool has_shared_kv_cache_vars(const std::shared_ptr<ov::Model>& model) {
    auto is_sdpa = [](const ov::Node* op) {
        return ov::is_type<ov::op::v13::ScaledDotProductAttention>(op) ||
               ov::is_type<ov::intel_gpu::op::SDPA>(op) ||
               ov::is_type<ov::intel_gpu::op::IndirectSDPA>(op);
    };

    const auto& ops = model->get_ops();
    bool has_sdpa = false;
    for (const auto& op : ops) {
        if (is_sdpa(op.get())) {
            has_sdpa = true;
            break;
        }
    }

    if (!has_sdpa) {
        return false;
    }

    for (const auto& op : ops) {
        if (!std::dynamic_pointer_cast<ov::op::util::ReadValueBase>(op) && !ov::as_type_ptr<ov::intel_gpu::op::ReadValue>(op)) {
            continue;
        }

        size_t sdpa_count = 0;
        std::deque<ov::Node*> queue;
        std::unordered_set<ov::Node*> visited;
        for (const auto& target : op->output(0).get_target_inputs()) {
            auto* consumer = target.get_node();
            if (visited.insert(consumer).second) {
                queue.push_back(consumer);
            }
        }
        while (!queue.empty()) {
            auto* n = queue.front();
            queue.pop_front();
            if (is_sdpa(n)) {
                sdpa_count++;
                continue;
            }
            for (size_t o = 0; o < n->get_output_size(); ++o) {
                if (!n->get_output_element_type(o).is_real()) {
                    continue;
                }
                for (const auto& target : n->output(o).get_target_inputs()) {
                    auto* consumer = target.get_node();
                    if (visited.insert(consumer).second) {
                        queue.push_back(consumer);
                    }
                }
            }
        }
        if (sdpa_count > 1) {
            return true;
        }
    }
    return false;
}

}  // namespace

static bool should_decompose_sdpa_for_memory_size(size_t max_size,
                                                    std::shared_ptr<const ov::op::v13::ScaledDotProductAttention> sdpa) {
    const auto& q = sdpa->get_input_partial_shape(0);
    const auto& k = sdpa->get_input_partial_shape(1);
    const auto& v = sdpa->get_input_partial_shape(2);
    const auto& sdpa_out = sdpa->get_output_partial_shape(0);
    const auto dt_size = sdpa->get_element_type().size();

    // Expected sdpa_opt usage : 3D SDPA
    if (q.size() == 3 && k.size() == 3 && v.size() == 3 && sdpa_out.size() == 3) {
        if (q.is_dynamic() || k.is_dynamic() || sdpa_out.is_dynamic()) {
            return false;
        }

        // Calculate mem size of gemm for Q*K
        // Gemm layer decomposed from sdpa could exceed max size of memory allocation.
        size_t sdpa_intermediate_buffer_size = q.get_shape().at(0) * q.get_shape().at(1) * k.get_shape().at(1) * dt_size;
        return sdpa_intermediate_buffer_size <= max_size * 0.5;
    }

    return false;
}

// A static rank-3 SDPA that stays fused on sdpa_ocl instead of the decomposed Gemm + Softmax + Gemm: the DPAS kernel on, an
// sdpa_ocl_plain_3d_ok() device, f16, non-causal, no mask or one f16 mask of rank >= 2 that leaves the output shape as Q / K / V
// give it, at most a positive constant scalar scale, one equal static head size that sdpa_ocl_plain_3d_head_ok() accepts.
// Anything else keeps should_decompose_sdpa_for_memory_size()
// (docs/sdpa_ocl.md, "Rank-3 plain SDPA").
static bool is_fused_sdpa_ocl_3d_faster(const cldnn::device_info& info,
                                        bool dpas_kernel_enabled,
                                        const std::shared_ptr<const ov::op::v13::ScaledDotProductAttention>& sdpa) {
    if (!dpas_kernel_enabled || !cldnn::paged_attention::sdpa_ocl_plain_3d_ok(info) || sdpa->get_causal()) {
        return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (sdpa->get_input_element_type(i) != ov::element::f16) {
            return false;
        }
    }
    const auto inputs = sdpa->get_input_size();
    if (inputs > 5) {
        return false;
    }
    if (inputs >= 4 && (sdpa->get_input_element_type(3) != ov::element::f16 || sdpa->get_input_partial_shape(3).rank().is_dynamic() ||
                        sdpa->get_input_partial_shape(3).size() < 2)) {
        return false;
    }
    // A scale is a constant scalar (a jit constant of the kernel); a runtime scale input is another kernel path. sdpa_ocl
    // needs it positive (SDPAOpt::dpas_sdpa_op_supported()), so any other one keeps the decomposition.
    if (inputs == 5) {
        const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(sdpa->get_input_node_shared_ptr(4));
        if (!scale || ov::shape_size(scale->get_shape()) != 1 || !(scale->cast_vector<float>()[0] > 0.0F)) {
            return false;
        }
    }
    const auto& q = sdpa->get_input_partial_shape(0);
    const auto& k = sdpa->get_input_partial_shape(1);
    const auto& v = sdpa->get_input_partial_shape(2);
    if (q.size() != 3 || k.size() != 3 || v.size() != 3 || q[2].is_dynamic() || k[2].is_dynamic() || v[2].is_dynamic()) {
        return false;
    }
    // The GPU shape inference (ov::intel_gpu::op::shape_infer()) leaves the mask out and the kernel takes its queries from Q, so a
    // mask that broadcasts the output past Q / K / V (more queries or a larger batch) keeps the decomposition.
    if (inputs >= 4 && ov::op::v13::shape_infer(sdpa.get(), std::vector<ov::PartialShape>{q, k, v})[0] != sdpa->get_output_partial_shape(0)) {
        return false;
    }
    // Only the verified heads: an unaligned head or one outside the DPAS tilings may be refused by sdpa_ocl, and the op
    // would then run sdpa_opt instead of the decomposition.
    const auto head_size = q[2].get_length();
    return head_size == k[2].get_length() && head_size == v[2].get_length() && cldnn::paged_attention::sdpa_ocl_plain_3d_head_ok(head_size);
}

namespace ov::intel_gpu {

class NormalizeMoEOutputReshape : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("NormalizeMoEOutputReshape");

    NormalizeMoEOutputReshape() {
        using namespace ov::pass::pattern;

        auto product = wrap_type<ov::op::v1::Multiply>();
        auto reduction = wrap_type<ov::op::v1::ReduceSum>({product, any_input()});
        auto reshape = wrap_type<ov::op::v1::Reshape>({reduction, any_input()});

        ov::matcher_pass_callback callback = [this](ov::pass::pattern::Matcher& m) {
            const auto root = ov::as_type_ptr<ov::op::v1::Reshape>(m.get_match_root());
            if (transformation_callback(root) || !root->get_special_zero()) {
                return false;
            }
            const auto reduce = root->input_value(0).get_node_shared_ptr();
            const auto multiply = reduce->input_value(0).get_node_shared_ptr();
            ov::Output<ov::Node> gemm;
            ov::Output<ov::Node> routing;
            for (const auto& input : multiply->input_values()) {
                const auto node = input.get_node_shared_ptr();
                if (ov::is_type<ov::op::internal::GatherMatmul>(node) || ov::is_type<ov::op::internal::GatherMatmulCompressed>(node)) {
                    gemm = input;
                } else {
                    routing = input;
                }
            }
            const auto& shape = root->get_input_partial_shape(0);
            const auto* routing_node = routing.get_node();
            if (gemm.get_node() == nullptr || routing_node == nullptr || shape.rank() != 2) {
                return false;
            }
            const auto target = ov::util::get_constant_from_source(root->input_value(1));
            const auto& target_shape = root->get_input_partial_shape(1);
            if (target_shape.rank() != 1 || !target_shape[0].is_static() || target_shape[0].get_length() != 2) {
                return false;
            }
            if (target) {
                const auto values = target->cast_vector<int64_t>();
                if (std::find(values.begin(), values.end(), 0) == values.end()) {
                    return false;
                }
                if (shape[1].is_static() && shape[1].get_length() > 0 &&
                    ((values[0] == 0 && (values[1] == 0 || values[1] == shape[1].get_length() || values[1] == -1)) ||
                     (values[0] == -1 && values[1] == 0))) {
                    const auto new_target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, shape[1].get_length()});
                    ov::copy_runtime_info(target, new_target);
                    root->input(1).replace_source_output(new_target);
                    root->set_special_zero(false);
                    root->validate_and_infer_types();
                    return true;
                }
            }

            const auto reduction_op = ov::as_type_ptr<ov::op::v1::ReduceSum>(reduce);
            const auto multiply_op = ov::as_type_ptr<ov::op::v1::Multiply>(multiply);
            OPENVINO_ASSERT(reduction_op && multiply_op);
            const auto axes = ov::util::get_constant_from_source(reduction_op->input_value(1));
            const auto routing_rank = routing_node->get_output_partial_shape(routing.get_index()).rank();
            if (reduction_op->get_keep_dims() || !axes ||
                (axes->cast_vector<int64_t>() != std::vector<int64_t>{0} && axes->cast_vector<int64_t>() != std::vector<int64_t>{-3}) ||
                multiply_op->get_autob().m_type != ov::op::AutoBroadcastType::NUMPY || routing_rank.is_dynamic() || routing_rank.get_length() > 3) {
                return false;
            }

            // Derive the original reduced shape without retaining the unfused expert computation.
            const auto type = ov::element::i64;
            ov::NodeVector new_nodes;
            ov::Output<ov::Node> target_values = root->input_value(1);
            if (target_values.get_element_type() != type) {
                target_values = std::make_shared<ov::op::v0::Convert>(target_values, type);
                new_nodes.push_back(target_values.get_node_shared_ptr());
            }
            const auto axis = ov::op::v0::Constant::create(type, ov::Shape{}, {0});
            const auto indices_shape = std::make_shared<ov::op::v3::ShapeOf>(gemm.get_node()->input_value(2), type);
            const auto token_dim = std::make_shared<ov::op::v8::Gather>(indices_shape, ov::op::v0::Constant::create(type, ov::Shape{1}, {0}), axis);
            const auto weights_shape = std::make_shared<ov::op::v3::ShapeOf>(gemm.get_node()->input_value(1), type);
            const auto hidden_dim = std::make_shared<ov::op::v8::Gather>(weights_shape, ov::op::v0::Constant::create(type, ov::Shape{1}, {1}), axis);
            const auto gemm_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{token_dim, hidden_dim}, 0);
            const auto routing_shape = std::make_shared<ov::op::v3::ShapeOf>(routing, type);
            const auto padded_routing_shape = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{ov::op::v0::Constant::create(type, ov::Shape{static_cast<size_t>(3 - routing_rank.get_length())}, {1}), routing_shape},
                0);
            const auto routing_tail =
                std::make_shared<ov::op::v8::Gather>(padded_routing_shape, ov::op::v0::Constant::create(type, ov::Shape{2}, {1, 2}), axis);
            const auto one = ov::op::v0::Constant::create(type, ov::Shape{}, {1});
            const auto original_shape = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Equal>(gemm_shape, one), routing_tail, gemm_shape);
            const auto zero = ov::op::v0::Constant::create(type, ov::Shape{}, {0});
            const auto is_zero = std::make_shared<ov::op::v1::Equal>(target_values, zero);
            // With an axis copy, special_zero infers -1 from the remaining original dimension, also for empty tensors.
            const auto other_is_zero = std::make_shared<ov::op::v8::Gather>(is_zero, ov::op::v0::Constant::create(type, ov::Shape{2}, {1, 0}), axis);
            const auto minus_one = ov::op::v0::Constant::create(type, ov::Shape{}, {-1});
            const auto is_minus_one = std::make_shared<ov::op::v1::Equal>(target_values, minus_one);
            const auto copied_minus_one = std::make_shared<ov::op::v1::LogicalAnd>(is_minus_one, other_is_zero);
            const auto use_original = std::make_shared<ov::op::v1::LogicalOr>(is_zero, copied_minus_one);
            const auto new_target = std::make_shared<ov::op::v1::Select>(use_original, original_shape, target_values);
            new_nodes.insert(new_nodes.end(),
                             {axis,
                              indices_shape,
                              token_dim,
                              weights_shape,
                              hidden_dim,
                              gemm_shape,
                              routing_shape,
                              padded_routing_shape,
                              routing_tail,
                              one,
                              original_shape,
                              zero,
                              is_zero,
                              other_is_zero,
                              minus_one,
                              is_minus_one,
                              copied_minus_one,
                              use_original,
                              new_target});
            ov::copy_runtime_info(root, new_nodes);
            root->input(1).replace_source_output(new_target);
            root->set_special_zero(false);
            root->validate_and_infer_types();
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(reshape, "NormalizeMoEOutputReshape"), callback);
    }
};

namespace {

bool skip_constant_precision_preservation(const std::shared_ptr<const ov::Node>& node,
                                          const std::unordered_set<const ov::Node*>& sincos_constants) {
    const auto targets = node->get_output_target_inputs(0);
    const ov::Node* next_node = node.get();
    if (!targets.empty()) {
        next_node = targets.begin()->get_node();
    }
    if (ov::is_type<ov::op::v0::Convert>(next_node)) {
        const auto convert_targets = next_node->get_output_target_inputs(0);
        if (!convert_targets.empty()) {
            next_node = convert_targets.begin()->get_node();
        }
    }
    if (ov::is_type_any_of<ov::op::v0::MatMul,
                           ov::op::internal::MOE,
                           ov::op::internal::GatherMatmulCompressed,
                           ov::op::internal::GroupedMatMulCompressed>(next_node)) {
        return false;
    }
    return sincos_constants.count(node.get()) == 0;
}

// Detect whether the model contains a linear-attention (Mamba2 / Gated DeltaNet)
// block. Such hybrid-attention models have an SSM gated output whose activation
// has a wide dynamic range and is unstable under per-token INT8 dyn-quant; we
// force the dyn-quant group size to 128 for the whole model when detected.
bool is_hybrid_linear_attention_model(const ov::Model& model) {
    const auto& ops = model.get_ordered_ops();
    return std::any_of(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<ov::op::internal::GatedDeltaNet>(op) || ov::is_type<ov::op::internal::PagedGatedDeltaNet>(op);
    });
}

// LPT's Split/VariadicSplitTransformation moves the dequantization from above the split to
// below it, once per split output. That only pays off if the moved dequantization can be
// absorbed by one of the consumers (a layer with quantized weights or a FakeQuantize). If it cannot, the plugin
// is left with one standalone per-channel eltwise per split output and, on top of that, the
// single original dequantization can no longer be fused into the producer.
// Typical case: the QKV VariadicSplit of a transformer block, whose outputs feed
// bias Add -> Reshape -> SDPA and whose producer is the quantized QKV MatMul.
bool has_dequantization_absorbing_consumer(const std::shared_ptr<const ov::Node>& split, const ov::element::TypeVector& default_precisions) {
    // LPT moves the dequantization through an Add or Multiply only if it is per tensor or per channel, where the
    // channel axis of a split output is 1: the per-output-channel dequantization of a MatMul, along the last axis,
    // stays in front of them, e.g. of the bias Adds behind a QKV split (CVS-193540).
    const auto dequantization = ov::pass::low_precision::NetworkHelper::getDequantization(split, default_precisions);
    const ov::pass::low_precision::FakeQuantizeDequantization below_split(std::const_pointer_cast<ov::Node>(split)->output(0),
                                                                          dequantization.convert,
                                                                          dequantization.subtract,
                                                                          dequantization.subtractConvert,
                                                                          dequantization.subtractConstant,
                                                                          dequantization.multiply,
                                                                          dequantization.multiplyConstant);
    const bool moves_through_eltwise = (dequantization.subtract == nullptr || below_split.checkElementwise(dequantization.subtract)) &&
                                       (dequantization.multiply == nullptr || below_split.checkElementwise(dequantization.multiply));

    constexpr size_t max_visited = 32;
    std::deque<std::shared_ptr<ov::Node>> queue;
    for (const auto& user : split->get_users()) {
        queue.push_back(user);
    }

    for (size_t visited = 0; !queue.empty() && visited < max_visited; ++visited) {
        const auto node = queue.front();
        queue.pop_front();

        if (is_type_any_of<ov::op::v0::MatMul,
                           ov::op::v1::Convolution,
                           ov::op::v1::GroupConvolution,
                           ov::op::v1::ConvolutionBackpropData,
                           ov::op::v1::GroupConvolutionBackpropData,
                           ov::op::v0::FakeQuantize>(node)) {
            return true;
        }

        // An Add or Multiply which LPT moves the dequantization through into the FakeQuantize behind it.
        if (moves_through_eltwise && is_type_any_of<ov::op::v1::Add, ov::op::v1::Multiply>(node)) {
            const auto users = node->get_users();
            if (std::any_of(users.begin(), users.end(), [](const std::shared_ptr<ov::Node>& user) {
                    return ov::is_type<ov::op::v0::FakeQuantize>(user);
                })) {
                return true;
            }
        }

        // Data movement ops LPT propagates the dequantization further through, so a quantized
        // layer behind them is still reachable.
        if (is_type_any_of<ov::op::v0::Concat,
                           ov::op::v1::Reshape,
                           ov::op::v1::Transpose,
                           ov::op::v0::Squeeze,
                           ov::op::v0::Unsqueeze>(node)) {
            for (const auto& user : node->get_users()) {
                queue.push_back(user);
            }
        }
    }
    return false;
}

// 2Dx3D GroupedMatMul runs on oneDNN grouped_gemm, which supports only f16 activations, so it is decomposed into MatMuls for
// other activation types. With dynamic inference precision the activation type is kept as is, so it is checked per node.
// 3Dx3D GroupedMatMul is lowered to a batched FullyConnected and stays as is. Without immad or oneDNN, every GroupedMatMul
// is decomposed.
void register_grouped_matmul_decomposition(ov::pass::Manager& manager,
                                           const cldnn::device_info& device_info,
                                           const ExecutionConfig& config,
                                           ov::element::Type infer_precision) {
    if (config.get_enable_mlir()) {
        return;
    }
    if (!device_info.supports_immad || !config.get_use_onednn()) {
        manager.register_pass<ov::pass::ConvertGroupedMatMulToMatMul>();
        return;
    }
    if (infer_precision == ov::element::f16) {
        return;
    }
    auto needs_decomposition = [infer_precision](const std::shared_ptr<const ov::Node>& node) {
        return node->get_input_partial_shape(0).rank() == 2 && (infer_precision != ov::element::dynamic || node->get_input_element_type(0) != ov::element::f16);
    };
    auto pass_config = manager.get_pass_config();
    // ConvertGroupedMatMulToGroupedMatMulCompressed is registered before: keep the GroupedMatMul to be decomposed uncompressed.
    pass_config->set_callback<ov::pass::ConvertGroupedMatMulToGroupedMatMulCompressed>(needs_decomposition);
    pass_config->set_callback<ov::pass::ConvertGroupedMatMul2Dx3DToMatMul>([needs_decomposition](const std::shared_ptr<const ov::Node>& node) {
        return !needs_decomposition(node);
    });
    manager.register_pass<ov::pass::ConvertGroupedMatMul2Dx3DToMatMul>();
}

// Marks the precision sensitive subgraphs when f32 is converted to f16, right before ConvertPrecision.
void register_mixed_precision_marking(ov::pass::Manager& manager, const precisions_map& fp_convert_precision_map) {
    const auto f32_to_f16 = fp_convert_precision_map.find(ov::element::f32);
    if (f32_to_f16 != fp_convert_precision_map.end() && f32_to_f16->second == ov::element::f16) {
        manager.register_pass<ov::pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<ov::pass::MarkSumDivCount>();
        manager.register_pass<ov::pass::AlignMixedFP32FP16Types>();
    }
}

// True when data carries the scale-up of a layer that ScaleDownSingleLayer scales. The activations scaling LPT run visits
// the ops in topological order, so it has moved that scale-up through every op above the Add, or left it in front of the
// op. The search follows the inputs that carry an op's scale (not the slope of a PRelu, for example). It stops at an op
// that LPT left a dequantization in front of (a Concat with an input without one, a linear or align_corners
// Interpolate), and at any op that no enabled LPT transformation matches, which keeps the scale-up in front of it
// (Sigmoid, Softmax) or consumes it (normalizations).
bool depends_on_scaled_layer(const ov::Output<ov::Node>& data, ov::element::Type infer_precision) {
    // As ScaleDownSingleLayer selects them: ActivationsScaling skips a layer whose data input is not in the inference
    // precision (INT8, kept in f32), and of the MOE experts it scales only GEMM2_BIAS_SWIGLU_CLAMP.
    const auto is_scaled_layer = [infer_precision](const ov::Node* node) {
        if (const auto* moe = ov::as_type<const ov::op::internal::MOECompressed>(node)) {
            if (moe->get_config().expert_type != ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP) {
                return false;
            }
        } else if (!ov::is_type_any_of<ov::op::v0::MatMul, ov::op::v1::Convolution, ov::op::v1::GroupConvolution, ov::op::v1::ConvolutionBackpropData>(node)) {
            return false;
        }
        return node->get_input_element_type(0) == infer_precision;
    };
    // Dequantization ops and the ops of the LowPrecision transformations that ActivationsScaling keeps enabled, as they
    // match them, except FakeQuantize and NormalizeL2, which absorb the scale. Integer data carries no scale-up.
    const auto moves_scale_up = [](const ov::Node* node) {
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            return node->get_input_element_type(0).is_real() && node->get_output_element_type(0).is_real();
        }
        return ov::is_type_any_of<ov::op::v1::Add,
                                  ov::op::v1::Subtract,
                                  ov::op::v1::Multiply,
                                  ov::op::v0::Concat,
                                  ov::op::v1::Reshape,
                                  ov::op::v0::Squeeze,
                                  ov::op::v0::Unsqueeze,
                                  ov::op::v1::Transpose,
                                  ov::op::v1::Gather,
                                  ov::op::v7::Gather,
                                  ov::op::v8::Gather,
                                  ov::op::v1::Split,
                                  ov::op::v1::VariadicSplit,
                                  ov::op::v1::StridedSlice,
                                  ov::op::v8::Slice,
                                  ov::op::v1::Broadcast,
                                  ov::op::v3::Broadcast,
                                  ov::op::util::PadBase,
                                  ov::op::v0::DepthToSpace,
                                  ov::op::v1::BatchToSpace,
                                  ov::op::v1::SpaceToBatch,
                                  ov::op::v0::ShuffleChannels,
                                  ov::op::v0::Interpolate,
                                  ov::op::v4::Interpolate,
                                  ov::op::v1::AvgPool,
                                  ov::op::v1::MaxPool,
                                  ov::op::v1::ReduceMax,
                                  ov::op::v1::ReduceMin,
                                  ov::op::v1::ReduceMean,
                                  ov::op::v1::ReduceSum,
                                  ov::op::v0::Relu,
                                  ov::op::v0::Clamp,
                                  ov::op::v0::PRelu>(node);
    };
    // Inputs that carry the scale of the output: all inputs of Add, Concat and the dequantization ops, else the data input
    // (not the shape, index, axes, pads or slope input).
    const auto scale_inputs = [](const ov::Node* node) -> size_t {
        return ov::is_type_any_of<ov::op::v1::Add, ov::op::v1::Subtract, ov::op::v1::Multiply, ov::op::v0::Concat>(node) ? node->get_input_size() : 1;
    };
    // True when LPT left a dequantization in front of the op, so its output carries no scale-up. Not for Add and the
    // dequantization ops, which the search passes as parts of dequantizations: a moved Add rescales one input by a
    // constant Multiply in front of it.
    const auto kept_dequantization = [&scale_inputs](const ov::Node* node) {
        if (ov::is_type_any_of<ov::op::v0::Convert, ov::op::v1::Add, ov::op::v1::Subtract, ov::op::v1::Multiply>(node)) {
            return false;
        }
        for (size_t i = 0; i < scale_inputs(node); ++i) {
            const auto input = node->get_input_node_shared_ptr(i);
            if (ov::is_type<ov::op::v1::Multiply>(input) && ov::pass::low_precision::NetworkHelper::getDQConstBranchIndex(input).has_value()) {
                return true;
            }
        }
        return false;
    };
    std::unordered_set<const ov::Node*> visited{data.get_node()};
    std::vector<const ov::Node*> nodes{data.get_node()};
    while (!nodes.empty()) {
        const auto* node = nodes.back();
        nodes.pop_back();
        if (is_scaled_layer(node)) {
            return true;
        }
        if (!moves_scale_up(node) || kept_dequantization(node)) {
            continue;
        }
        for (size_t i = 0; i < scale_inputs(node); ++i) {
            const auto* input = node->get_input_node_ptr(i);
            if (visited.insert(input).second) {
                nodes.push_back(input);
            }
        }
    }
    return false;
}

// AddTransformation callback of the activations scaling LPT run; true keeps the Add as it is.
// Moving S * (y - SH) below the Add folds Z = S * SH / S_x into the other input x, and f16 rounds x at |Z|. Only
// scale-ups may move: not an integer mask with a zero point (T5: (Convert(mask) - 1) * 65504 erases the position bias),
// nor unscaled float data with max|Z| > 64 (float masks).
bool keep_add_out_of_activations_scaling(const std::shared_ptr<const ov::Node>& add, ov::element::Type infer_precision) {
    using namespace ov::pass::low_precision;
    const auto dq0 = NetworkHelper::getDequantization(add, {infer_precision}, 0);
    const auto dq1 = NetworkHelper::getDequantization(add, {infer_precision}, 1);
    if (dq0.empty() && dq1.empty()) {
        return false;
    }

    // The input whose scale moves, picked as EltwiseBaseTransformation::getNotEmpty() does with updatePrecisions = false.
    const bool in0_const = ov::is_type<ov::op::v0::Constant>(dq0.data.get_node());
    const bool has_const = in0_const || ov::is_type<ov::op::v0::Constant>(dq1.data.get_node());
    const bool low0 = !dq0.empty() && dq0.isLowPrecision();
    const bool low1 = !dq1.empty() && dq1.isLowPrecision();
    size_t moved_port = 1;
    if (has_const) {
        moved_port = in0_const ? 1 : 0;
    } else if (low0 != low1) {
        moved_port = low0 ? 0 : 1;
    } else if (!dq0.empty() && dq1.empty()) {
        moved_port = 0;
    }
    const auto& moved = (moved_port == 0) ? dq0 : dq1;
    const auto& other = (moved_port == 0) ? dq1 : dq0;

    const auto convert = moved.convert != nullptr ? moved.convert : ov::as_type_ptr<ov::op::v0::Convert>(moved.data.get_node_shared_ptr());
    // Integer data carries no activations scaling scale-up: it moves only as a pure rescale of another activation, never
    // with a zero point or past a constant (T5 mask), also in front of a normalization.
    if (convert != nullptr && !convert->get_input_element_type(0).is_real()) {
        return has_const || moved.subtract != nullptr;
    }
    if (moved.subtract == nullptr || depends_on_scaled_layer(moved.data, infer_precision)) {
        return false;
    }

    // Z folded element-wise as AddTransformation folds it (per-channel constants broadcast)
    using ov::op::util::make_try_fold;
    const auto [zero_point, scale] = NetworkHelper::createEmptyValues(moved, ov::element::f32);
    const auto other_scale = std::get<1>(NetworkHelper::createEmptyValues(other, ov::element::f32));
    // AddTransformation folds Z with NUMPY broadcasting too, so it cannot move an Add whose constants do not broadcast
    // that way (a PDPD Add): keep it as it is.
    auto folded_shape = zero_point->get_output_partial_shape(0);
    if (!ov::PartialShape::broadcast_merge_into(folded_shape, scale->get_output_partial_shape(0), ov::op::AutoBroadcastType::NUMPY) ||
        !ov::PartialShape::broadcast_merge_into(folded_shape, other_scale->get_output_partial_shape(0), ov::op::AutoBroadcastType::NUMPY)) {
        return true;
    }
    const auto folded_zero_point =
        ov::as_type_ptr<ov::op::v0::Constant>(make_try_fold<ov::op::v1::Divide>(make_try_fold<ov::op::v1::Multiply>(zero_point, scale), other_scale));
    OPENVINO_ASSERT(folded_zero_point != nullptr, "The zero point folded into ", add->get_friendly_name(), " is not a constant");
    constexpr float kMaxFoldedZeroPoint = 64.0F;  // heuristic: the 0.02 test tolerance first fails at 100
    const auto values = folded_zero_point->cast_vector<float>();
    return std::any_of(values.begin(), values.end(), [](float z) {
        return std::abs(z) > kMaxFoldedZeroPoint;
    });
}
}  // namespace

bool TransformationsPipeline::fuse_type_to_convert(const std::shared_ptr<ov::Node>& node, const precisions_map& precisions) {
    auto convert = ov::as_type_ptr<ov::opset10::Convert>(node);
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
            parent_node = reg.make<ov::opset10::Convert>(parent_node, item->second);
        }
        if (in_prec.is_signed()) {
            parent_node = reg.make<ov::opset10::Abs>(parent_node);
        }
        if (in_prec.is_real()) {
            parent_node = reg.make<ov::opset10::Ceiling>(parent_node);
        }
        parent_node = reg.make<ov::opset10::Clamp>(parent_node, 0, 1);
        const auto new_convert = reg.make<ov::opset10::Convert>(parent_node, to);
        new_convert->set_friendly_name(convert->get_friendly_name());
        ov::copy_runtime_info(convert, reg.get());
        ov::replace_node(convert, new_convert);
        return true;
    }
    convert->set_convert_element_type(to);
    return true;
}

void TransformationsPipeline::apply_low_precision_transformations(const std::shared_ptr<ov::Model>& func,
                                                                  ov::element::Type infer_precision,
                                                                  const ov::element::TypeVector& default_precisions) const {
    using const_node_ptr = const std::shared_ptr<const ov::Node>;

    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "TransformationsPipeline::apply::lpt");
    using namespace ov::pass::low_precision;

    auto supportedPrecisions = std::vector<PrecisionsRestriction>(
        {PrecisionsRestriction::create<ov::op::v1::Convolution>({
             {{0}, {ov::element::u8, ov::element::i8}},
             {{1}, {ov::element::i8}},
         }),
         PrecisionsRestriction::create<ov::op::v1::ConvolutionBackpropData>({{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::i8}}}),
         PrecisionsRestriction::create<ov::op::v1::GroupConvolution>({{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::i8}}}),
         PrecisionsRestriction::create<ov::op::v5::LSTMSequence>(PrecisionsRestriction::PrecisionsByPorts{}),
         PrecisionsRestriction::create<ov::op::v5::GRUSequence>(PrecisionsRestriction::PrecisionsByPorts{})});

    auto perTensorQuantization = std::vector<QuantizationGranularityRestriction>({
        QuantizationGranularityRestriction::create<ov::op::v1::Convolution>({0}),
        QuantizationGranularityRestriction::create<ov::op::v1::ConvolutionBackpropData>({0}),
    });

    ov::pass::Manager lptManager("GPU:LPT");

    auto lptPassConfig = lptManager.get_pass_config();
    // Ticket 168016: quantized LSTMSequence / GPUSequence are not supported yet. Avoid extra transformation
    lptPassConfig->disable<ov::pass::low_precision::RecurrentCellTransformation>();
    // Ticket 168015: Low precision PRelu is not supported on GPU
    lptPassConfig->disable<ov::pass::low_precision::PReluTransformation>();
    lptPassConfig->set_callback<SplitTransformation, VariadicSplitTransformation>([default_precisions](const_node_ptr& node) -> bool {
        return !has_dequantization_absorbing_consumer(node, default_precisions);
    });
    auto isFp32LptAddWithFp16Scale = [default_precisions](const_node_ptr& node) -> bool {
        const auto dequantization = NetworkHelper::getDequantization(node, default_precisions);
        if (dequantization.subtract != nullptr || dequantization.multiply == nullptr || dequantization.data.get_element_type() != element::f32) {
            return false;
        }

        const auto relaxed_add = std::dynamic_pointer_cast<ov::op::TypeRelaxedBase>(dequantization.data.get_node_shared_ptr());
        const auto relaxed_multiply = std::dynamic_pointer_cast<ov::op::TypeRelaxedBase>(dequantization.multiply);
        return ov::is_type<ov::opset1::Add>(dequantization.data.get_node_shared_ptr()) && relaxed_add != nullptr &&
               relaxed_add->get_overridden_output_type() == element::f32 && relaxed_multiply != nullptr &&
               relaxed_multiply->get_origin_input_type(0) == element::f32 && relaxed_multiply->get_origin_input_type(1) == element::f32 &&
               relaxed_multiply->get_overridden_output_type() == element::f16;
    };
    // Keep this scale before normalization paths; moving it exposes the FP32 inner Add to GPU.
    lptPassConfig->set_callback<MVNTransformation>([infer_precision, isFp32LptAddWithFp16Scale](const_node_ptr& node) -> bool {
        return infer_precision == element::f16 && node->get_input_element_type(0) == element::f16 && isFp32LptAddWithFp16Scale(node);
    });
    lptPassConfig->set_callback<ReshapeTransformation>([infer_precision, isFp32LptAddWithFp16Scale](const_node_ptr& node) -> bool {
        if (infer_precision != element::f16 || node->get_input_element_type(0) != element::f16 || !isFp32LptAddWithFp16Scale(node)) {
            return false;
        }

        const auto consumers = node->get_output_target_inputs(0);
        if (consumers.size() != 1) {
            return false;
        }

        const auto consumer = consumers.begin()->get_node()->shared_from_this();
        return ov::is_type<ov::op::v0::MVN>(consumer) || ov::is_type<ov::op::v6::MVN>(consumer);
    });
    lptPassConfig->set_callback<ConvolutionBackpropDataTransformation>([func, default_precisions](const_node_ptr& node) -> bool {
        auto fillStaticChannel = [func](const ov::PartialShape& shape, size_t& channel) -> bool {
            const auto rank = shape.rank();
            if (rank.is_dynamic()) {
                return false;
            }
            if (rank.get_length() < 2L) {
                return false;
            }
            const auto& dimension = shape[1];
            if (dimension.is_dynamic()) {
                return false;
            }
            channel = dimension.get_length();
            return true;
        };

        size_t inputChannels = 0;
        if (!fillStaticChannel(node->get_input_partial_shape(0), inputChannels)) {
            return true;
        }

        size_t outputChannels = 0;
        if (!fillStaticChannel(node->get_output_partial_shape(0), outputChannels)) {
            return true;
        }

        if ((inputChannels % 4 != 0) || (outputChannels % 16 != 0)) {
            return true;
        }

        return LayerTransformation::isAsymmetricQuantization(node, default_precisions) ||
               WeightableLayerTransformation::isAsymmetricOnWeights(node, default_precisions);
    });

    lptPassConfig->set_callback<TransposeTransformation>([&](const_node_ptr& node) -> bool {
        const auto& users = node->get_users();
        return std::any_of(users.begin(), users.end(), [](auto& user) {
            return ov::is_type<ov::op::v13::ScaledDotProductAttention>(user);
        });
    });

    lptPassConfig->set_callback<MarkupPrecisions>([](const_node_ptr& node) -> bool {
        return ov::is_type<ov::opset1::Multiply>(node) && !MultiplyToGroupConvolutionTransformation::canBeTransformedToGroupConvolution(node);
    });

    lptPassConfig->set_callback<FoldConvertTransformation>([&](const_node_ptr& node) -> bool {
        const auto& consumers = node->get_output_target_inputs(0);
        if (consumers.size() == 1) {
            const auto consumer = consumers.begin()->get_node()->shared_from_this();
            return ov::is_type<ov::opset1::Multiply>(consumer) && is_decompression_multiply(consumer, device_info.supports_immad);
        }
        return false;
    });
    lptPassConfig->set_callback<FuseConvertTransformation>([&](const_node_ptr& node) -> bool {
        if (ov::is_type<ov::opset1::Multiply>(node)) {
            return ov::is_type<ov::opset1::Multiply>(node) && is_decompression_multiply(node, device_info.supports_immad);
        }
        if (ov::is_type<ov::opset1::Subtract>(node)) {
            const auto& consumers = node->get_output_target_inputs(0);
            if (consumers.size() == 1) {
                const auto consumer = consumers.begin()->get_node()->shared_from_this();
                return ov::is_type<ov::opset1::Multiply>(consumer) && is_decompression_multiply(consumer, device_info.supports_immad);
            }
        }
        return false;
    });

    lptPassConfig->set_callback<MultiplyToGroupConvolutionTransformation>([&](const_node_ptr& node) -> bool {
        // disable MultiplyToGroupConvolution if Multiply with Constant can be fused

        const auto dequantization = NetworkHelper::getDequantization(node, default_precisions, 0, true);
        std::shared_ptr<ov::Node> parent = dequantization.empty() ? nullptr : dequantization.data.get_node()->shared_from_this();
        if (parent == nullptr) {
            const auto constantNode = NetworkHelper::getConstantInput(node);
            const auto constant = constantNode == nullptr ? nullptr : ov::as_type_ptr<ov::op::v0::Constant>(constantNode);
            if (constant != nullptr) {
                auto parent = node->get_input_node_shared_ptr(0);
                if (parent == constant) {
                    parent = node->get_input_node_shared_ptr(1);
                }
            }
        }

        if (parent != nullptr) {
            const auto parentHasOneConsumer = parent->get_output_target_inputs(0).size() == 1UL;
            if (parentHasOneConsumer) {
                return true;
            }
        }

        // disable MultiplyToGroupConvolution for Multiply with scalar

        return MultiplyToGroupConvolutionTransformation::isDynamicOrScalar(node);
    });

    bool reshapeIgnorePerTensorQuantizationCheck = false;
    if (device_info.supports_immad) {  // Disable reshape transform until onednn i8 fc is optimized
        reshapeIgnorePerTensorQuantizationCheck = true;
    }
    auto params = LayerTransformation::Params(true, element::f32, default_precisions, reshapeIgnorePerTensorQuantizationCheck);
    lptManager.register_pass<LowPrecision>(supportedPrecisions, perTensorQuantization, params);
    lptManager.run_passes(func);
}

void TransformationsPipeline::apply_activation_scaling_transformations(const std::shared_ptr<ov::Model>& func,
                                                                       ov::element::Type infer_precision) const {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "TransformationsPipeline::apply::activations_scaling");
    ov::pass::Manager manager("GPU:ActivationsScaling");
    manager.set_per_pass_validation(false);
    auto pass_config = manager.get_pass_config();

    // Other ops support eltwise fusions
    const std::vector<DiscreteTypeInfo> allowed_data_movement_ops = {
        ov::op::v1::Reshape::get_type_info_static(),
        ov::op::v0::Squeeze::get_type_info_static(),
        ov::op::v0::Unsqueeze::get_type_info_static(),
        ov::op::v0::ShuffleChannels::get_type_info_static(),
        ov::op::v7::Roll::get_type_info_static(),
        ov::op::v0::ReverseSequence::get_type_info_static(),
        ov::op::v1::Broadcast::get_type_info_static(),
        ov::op::v3::Broadcast::get_type_info_static(),
    };
    manager.register_pass<ov::pass::MoveEltwiseUpThroughDataMovScalar>(allowed_data_movement_ops);

    manager.register_pass<ov::pass::RoPEFusion>(true);
    manager.register_pass<ov::pass::FuseQSAIndexer>(true);
    manager.register_pass<ov::pass::FuseQSAIndexerQuery>();
    manager.register_pass<ov::intel_gpu::FuseRoPEInputDeinterleave>();
    pass_config->disable<ov::pass::RoPEFusionGPTJ>();
    pass_config->disable<ov::pass::RoPEFusionIOSlicing>();
    pass_config->disable<ov::pass::RoPEShareCosSin>();

    manager.register_pass<ov::intel_gpu::IncreasePositionIdsPrecision>();
    manager.register_pass<ov::intel_gpu::FuseAtan2Decomposed>();
    manager.register_pass<ov::intel_gpu::SwooshFusion>();
    manager.register_pass<ov::intel_gpu::SwiGluFusionWithClamp>();

    // GatedResidual kernel (scalar included) needs the OpenCL subgroup extensions, else a fused node has no implementation.
    // The fusion also hides the Add / MatMul ops that the activation scaling has to rescale, so it is skipped then.
    const bool fp16_activation_scaling = config.get_activations_scale_factor() > 0.F && infer_precision == ov::element::f16;
    if (cldnn::gated_residual_caps::is_device_supported(device_info) && !fp16_activation_scaling) {
        manager.register_pass<ov::intel_gpu::GatedResidualFusion>(cldnn::gated_residual_caps::uses_dpas_kernels(device_info, config));
        // The fusion keeps the scales / zero points in the operation layout [N, G]; the kernels read [G, N].
        manager.register_pass<ov::intel_gpu::ConvertGatedResidualScaleLayout>();
        manager.register_pass<ov::intel_gpu::GatedResidualWriteReadFusion>();
    }

    // This Validate is needed for proper data type propagation after applying IncreasePositionIdsPrecision pass
    manager.register_pass<ov::pass::Validate>();

    // After IncreasePositionIdsPrecision: its patterns match only the 3-input RoPE.
    if (config.get_enable_rms_rope_fusion()) {
        manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    }

    float activations_scale_factor = config.get_activations_scale_factor();

    if (activations_scale_factor > 0.F && infer_precision == ov::element::f16) {
        // ActivationsScaling copies this PassConfig into its LPT run.
        pass_config->set_callback<ov::pass::low_precision::AddTransformation>([infer_precision](const std::shared_ptr<const ov::Node>& add) {
            return keep_add_out_of_activations_scaling(add, infer_precision);
        });

        manager.register_pass<ov::pass::ActivationsScaling>(activations_scale_factor, infer_precision);
    }

    manager.run_passes(func);
}

// NOLINTNEXTLINE(readability-function-size): a long, linear list of pass registrations is acceptable here
void TransformationsPipeline::apply(std::shared_ptr<ov::Model> func) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "TransformationsPipeline::apply");
    using const_node_ptr = const std::shared_ptr<const ov::Node>;

    const auto& defaultPrecisions = ov::pass::low_precision::precision_set::get_int8_support();
    const ov::element::TypeVector supported_woq_types =
        {ov::element::u8, ov::element::i8, ov::element::u4, ov::element::i4, ov::element::u3, ov::element::u2};
    bool enableInt8;
    bool unroll_loop = config.get_enable_loop_unrolling();
    auto is_model_quantized = ov::pass::low_precision::LowPrecision::isFunctionQuantized(func);

    // call conversion of float types with keep_precision_sensitive_in_fp32 = true
    auto fp_precision_supported = [&](ov::element::Type e) -> bool {
        switch (e) {
            case ov::element::f16: return device_info.supports_fp16;
            case ov::element::f32: return true; // assume that all GPUs support f32 data type
            case ov::element::f64: return device_info.supports_fp64;
            case ov::element::bf16:
                return device_info.supports_bf16;
            default: return false;
        }
        return false;
    };
    const auto fallback_precision = ov::element::f32;
    auto infer_precision = config.get_inference_precision();
    if (infer_precision != ov::element::dynamic && !fp_precision_supported(infer_precision)) {
        infer_precision = fallback_precision;
    }
    // check_cm_jit_support() JIT-builds a probe CM kernel, so query it only when the model has u2 tensors (CM u2 FC candidates).
    const auto has_u2_tensor = [&func]() {
        for (const auto& op : func->get_ops()) {
            for (const auto& output : op->outputs()) {
                if (output.get_element_type() == ov::element::u2) {
                    return true;
                }
            }
        }
        return false;
    };
    const bool cm_jit_supported = (device_info.arch == cldnn::gpu_arch::xe2 || device_info.arch == cldnn::gpu_arch::xe3) &&
                                  has_u2_tensor() && check_cm_jit_support(m_context->get_engine(), config);
    {
        using namespace ov::pass::low_precision;
        const auto enableQDQStripping = LowPrecision::isFunctionQuantized(func, std::set<levels>{levels::int16});
        if (enableQDQStripping) {
            ov::pass::Manager qdq_stripping_manager("Plugin:GPU:QDQ_Stripping");
            using namespace ov::element;
            const bool need_weights_adjustment = infer_precision == ov::element::f16;
            qdq_stripping_manager.register_pass<QDQStripping>(TypeVector{i16, u16},
                                                              std::set<size_t>{levels::int16},
                                                              need_weights_adjustment);
            qdq_stripping_manager.run_passes(func);
            is_model_quantized = LowPrecision::isFunctionQuantized(func);
        }
    }
    enableInt8 = config.get_enable_lp_transformations() && is_model_quantized;

    {
        ov::pass::Manager manager("Plugin:GPU");
        auto pass_config = manager.get_pass_config();
        manager.set_per_pass_validation(false);

        // Transformation of SDPA to VLSDPA for QWen2.x-VL,
        // Note: this should be applied before TransposeFusion.
        manager.register_pass<ov::pass::SDPAToVLSDPA>();
        // Disable SDPAToVLSDPA if XMX architectures is unavaiable or IGC incompatible.
        pass_config->set_callback<ov::pass::SDPAToVLSDPA>(
                [&](const_node_ptr &) -> bool {
                    auto& engine = m_context->get_engine();
                    const auto& info = engine.get_device_info();
                    if (!info.supports_immad) { // CM optimized for systolic-array architectures
                        return true;
                    }

                    if (!config.get_use_cm()) {
                        OPENVINO_WARN("SDPAToVLSDPA optimization is disabled because CM is not enabled. "
                                    "To enable, set environment variable OV_GPU_USE_CM=ON.");
                        return true;
                    }

                    if (!check_cm_jit_support(engine, config)) {
                        OPENVINO_WARN("SDPAToVLSDPA optimization for QWenVL model unavailable: IGC version incompatible with CM kernel. "
                                    "Update IGC and ensure clangFEWrapper for CM is available (check CM_FE_DIR or LD_LIBRARY_PATH on Linux).");
                        return true;
                    }

                    // CM vlsdpa kernel only supports f16
                    return infer_precision != ov::element::f16;
                });

        // Temporary solution, global rt info cleanup is needed
        for (auto& node : func->get_ops()) {
            ov::enable_constant_folding(node);
            ov::disable_keep_const_precision(node);
            // Histc counts above 2048 are not exact in f16 and overflow above 65504.
            if (ov::is_type<ov::op::v17::Histc>(node)) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }

        manager.register_pass<ov::pass::TransposeMatMul>();
        manager.register_pass<ov::intel_gpu::QKVSplitMatMul>();

        // Without immad or oneDNN, GroupedMatMul has no native implementation and is decomposed into MatMuls.
        // 2Dx3D ones with splittable compressed weights are decomposed here, before MarkDequantization, so that each expert
        // keeps compressed weights; the rest are decomposed later by register_grouped_matmul_decomposition(), as before.
        if ((!device_info.supports_immad || !config.get_use_onednn()) && !config.get_enable_mlir()) {
            manager.register_pass<ov::pass::ConvertGroupedMatMul2Dx3DToMatMul>(/*only_compressed_split=*/true);
        }

        manager.register_pass<ov::pass::MarkDequantization>(
            std::vector<ov::element::Type>{ov::element::i8, ov::element::u8, ov::element::i4, ov::element::u4, ov::element::u3, ov::element::u2},
            !device_info.supports_immad);
        if (config.get_use_onednn() && m_context->get_engine().get_device_info().arch >= cldnn::gpu_arch::xe3p) {
            manager.register_pass<ov::pass::MarkDequantization>(
                std::vector<ov::element::Type>{ov::element::f8e4m3, ov::element::f8e5m2, ov::element::f4e2m1, ov::element::f8e8m0},
                true,
                false);
        }

        // MOE: TiledMoeBlock -> GatherMatmuls(compressed) -> MoeOp(compressed) -> MoeOpWithRouting(compressed).
        // Gated on supports_immad (systolic-only) and oneDNN (required for expert GEMM dispatch).
        // Note: even though we are already inside `if (supports_immad)`, oneDNN can still be explicitly disabled by the user.
        // Also gated on inference precision: GatherMatmul and fused MoE kernels support only f16 activations.
        const bool f16_activations_possible = infer_precision == ov::element::f16 || infer_precision == ov::element::dynamic;
        if (device_info.supports_immad && config.get_use_onednn() && f16_activations_possible) {
            // The weight types the fused MoE primitive takes
            const auto& supported_compressed_weights_types = ocl::get_moe_compressed_weight_types();

            // oneDNN grouped matmul accepts a per-tensor zero point only for u3 weights. Keep the original decompression
            // for other scalar zero points. The 3Dx3D form uses batched FullyConnected, which supports them.
            // oneDNN has no u3 zero points, so the pass converts them to u8.
            auto supports_grouped_compression = [](const std::shared_ptr<ov::op::internal::GroupedMatMulCompressed>& op, size_t, size_t, size_t) {
                constexpr size_t zp_idx = 4;
                return !op->has_offsets() || op->get_input_size() <= zp_idx || ov::shape_size(op->get_input_shape(zp_idx)) > 1 ||
                       op->get_input_element_type(1) == ov::element::u3;
            };
            manager.register_pass<ov::pass::ConvertGroupedMatMulToGroupedMatMulCompressed>(supported_compressed_weights_types,
                                                                                           supports_grouped_compression,
                                                                                           ov::element::TypeVector{ov::element::u3});

            // With f16 inference precision, f32 and bf16 activations are also supported: the MoE passes run before ConvertPrecision,
            // which converts them to f16. With dynamic inference precision, the model activation types are kept as is.
            std::vector<ov::element::Type> supported_activation_types{ov::element::f16};
            if (infer_precision == ov::element::f16) {
                supported_activation_types.insert(supported_activation_types.end(), {ov::element::f32, ov::element::bf16});
            }
            manager.register_pass<ov::pass::ConvertTiledMoeBlockToGatherMatmuls>(supported_compressed_weights_types,
                                                                                 supported_activation_types);
            // oneDNN grouped matmul accepts a per-tensor zero point only for u3 weights.
            // Keep other scalar zero points on the decompressed GatherMatmul path.
            // oneDNN has no u3 zero points, so the pass converts them to u8.
            auto supports_gather_compression = [](const std::shared_ptr<ov::op::internal::GatherMatmulCompressed>& op, size_t, size_t, size_t) {
                const auto zp = op->input_value(5);
                return zp.get_element_type() == ov::element::dynamic || ov::shape_size(zp.get_shape()) != 1 || op->get_input_element_type(1) == ov::element::u3;
            };
            manager.register_pass<ov::pass::ConvertGatherMatmulToGatherMatmulCompressed>(supported_activation_types,
                                                                                         supported_compressed_weights_types,
                                                                                         supports_gather_compression,
                                                                                         ov::element::TypeVector{ov::element::u3});
            manager.register_pass<ov::intel_gpu::FuseMoERouter>(supported_activation_types);

            if (!config.get_moe_disable_fusion()) {
                // MOE3GemmCompressed kernel dispatches expert GEMMs through
                // oneDNN, which requires an in-order OCL queue.  If oneDNN is
                // disabled (e.g. via OV_GPU_USE_ONEDNN=0 on an IMMAD GPU), the
                // queue stays out-of-order and the oneDNN stream creation may assert.
                manager.register_pass<ov::intel_gpu::NormalizeMoEOutputReshape>();
                manager.register_pass<ov::pass::MoeOpFusion>();
                manager.register_pass<ov::intel_gpu::FuseMoERouterScale>();
                manager.register_pass<ov::intel_gpu::FuseMOESharedExpert>();
            }
            // MoE fusions that compare dynamic dimensions by symbol go into this manager: it propagates the symbols once
            // and removes the skip-invalidation tags after the last of them
            const auto moe_symbolic = manager.register_pass<ov::pass::SymbolicOptimizations>(false, manager.get_pass_config());
            moe_symbolic->get_manager()->register_pass<ov::intel_gpu::FuseMoEExpertSort>(device_info.max_work_group_size);
            manager.register_pass<ov::intel_gpu::FuseMoEScatterReduce>();
        }
#ifdef OV_GPU_MLIR_BACKEND_LINKED
        else if (config.get_enable_mlir() && f16_activations_possible) {
            // Without oneDNN, GroupedMatMulCompressed is executed by MLIR.
            manager.register_pass<ov::pass::ConvertGroupedMatMulToGroupedMatMulCompressed>(
                ov::intel_gpu::mlir::get_grouped_matmul_compressed_supported_weights_types());
            pass_config->set_callback<ov::pass::ConvertGroupedMatMulToGroupedMatMulCompressed>([](const std::shared_ptr<const ov::Node>& node) {
                // MLIR impl only supports 2Dx3D GroupedMatMul
                return node->get_input_partial_shape(0).rank() != 2;
            });
        }
#endif  // OV_GPU_MLIR_BACKEND_LINKED

        register_grouped_matmul_decomposition(manager, device_info, config, infer_precision);

        manager.register_pass<ov::pass::GatedDeltaNetFusion>();
        manager.register_pass<ov::pass::InitNodeInfo>();
        manager.register_pass<EinsumDecomposition>();

        precisions_map fp_convert_precision_map = {
                {ov::element::f64, ov::element::f32}
        };

        std::vector<ov::element::Type> fp_element_types = {
                ov::element::f32,
                ov::element::f16,
                ov::element::bf16
        };

        // Add conversion from FP data types to infer precision if it's specified
        if (infer_precision != ov::element::dynamic) {
            for (auto& et : fp_element_types) {
                if (et != infer_precision) {
                    fp_convert_precision_map.insert({et, infer_precision});
                }
            }
        }

        // Add conversion from unsupported FP data types to f32 if we don't have a conversion to something valid already in the list
        for (auto& et : fp_element_types) {
            if (!fp_precision_supported(et)) {
                bool has_valid_conversion = (fp_convert_precision_map.count(et) != 0U) && fp_precision_supported(fp_convert_precision_map[et]);
                if (!has_valid_conversion) {
                    fp_convert_precision_map.insert(std::make_pair(et, fallback_precision));
                }
            }
        }

        type_to_fuse_map empty_fuse_map = {};

        // Normalize Power(x, 0.5) to Sqrt(x) so MVNFusion and RMSFusion match decomposed norms exported with Power(0.5).
        manager.register_pass<ov::intel_gpu::ConvertPowerHalfToSqrt>();

        // fuse softmax, MVN patterns, so that they will not be marked as precision sensitive in ConvertPrecision
        manager.register_pass<ov::pass::SoftmaxFusion>();
        manager.register_pass<ov::pass::MVNFusion>();
        // GroupNormalizationFusion can potentially benefit from MVNFusion
        manager.register_pass<ov::pass::GroupNormalizationFusion>();
        // decompose MVNs that sre not supported in GPU, so that they will be marked as precision sensitive in ConvertPrecision
        manager.register_pass<ov::pass::MVN6Decomposition>();
        // Run these broadcast optimizations earlier to ensure that those are executed before NopElimination/ConstantFolding
        manager.register_pass<ov::pass::BroadcastElementwiseFusion>();
        manager.register_pass<ov::pass::BroadcastTransition>();

        auto sincos_constants = std::make_shared<CollectSinCosConstantsForPrecisionPreservation::ConstantSet>();
        manager.register_pass<CollectSinCosConstantsForPrecisionPreservation>(sincos_constants);
        manager.register_pass<ov::pass::KeepConstantsPrecisionAndAddConverts>();
        pass_config->set_callback<ov::pass::KeepConstantsPrecisionAndAddConverts>(
            [sincos_constants](const_node_ptr& node) -> bool {
                return ov::intel_gpu::skip_constant_precision_preservation(node, *sincos_constants);
            });

        // Disable subtract folding only for the dGPUs to meet the requirements of oneDNN:
        // it expects to have the same data type for weights and zero points (apply it only for u8 data type, since other compression
        // types are not supported by oneDNN)
        manager.register_pass<ov::pass::KeepConstPrecision>(supported_woq_types, !device_info.supports_immad);
        pass_config->set_callback<ov::pass::MarkDequantization,
                ov::pass::KeepConstPrecision>([&](const std::shared_ptr<const ov::Node> node) {
            return !is_decompression_multiply(node, device_info.supports_immad);
        });

        pass_config->set_callback<ov::pass::RMSFusionMatcher>([=, this](const_node_ptr& root) -> bool {
            // GPU RMS supports only up to 5D (bfyx / bfzyx) layouts; reject dynamic-rank, scalar, or >5D output shapes.
            const auto& out_shape = root->get_output_partial_shape(0);
            if (out_shape.rank().is_dynamic() || out_shape.size() == 0 || out_shape.size() > 5) {
                return true;
            }
            const auto& in0_shape = root->get_input_partial_shape(0);
            if (!in0_shape.is_static()) {
                return false;
            }
            const auto& gamma_shape = in0_shape.to_shape();
            constexpr uint64_t vec_size = 8;
            if (gamma_shape.empty()) {
                const auto& last_dim = out_shape[out_shape.size() - 1];
                if (!last_dim.is_static()) {
                    return false;
                }
                return static_cast<uint64_t>(last_dim.get_length()) / vec_size > device_info.max_work_group_size;
            }
            return static_cast<uint64_t>(gamma_shape.back()) / vec_size > device_info.max_work_group_size;
        });
        // Last-axis GPU RMS kernels use the same gamma for every normalization row.
        manager.register_pass<ov::pass::RMSFusion>(false, true, true, /*restrict_last_axis_gamma=*/true);
        manager.register_pass<ov::intel_gpu::FoldRMSTransposes>();
        manager.register_pass<DisableFP16CompForGemma3RMSPattern>();
        const bool fp16_activation_scaling_enabled =
            config.get_activations_scale_factor() > 0.F && infer_precision == ov::element::f16;
        // Gated residuals need FP32 protection only when FP16 activation scaling is enabled.
        if (fp16_activation_scaling_enabled) {
            manager.register_pass<DisableFP16CompForQwenImageGatedResidualPattern>();
        }
        manager.register_pass<DisableFP16ComForGPTOSSROPEPattern>();
        manager.register_pass<DisableFP16CompForGaussianTopK>();
        manager.register_pass<DisableFP16CompForDirectMultiplySinCos>();
        manager.register_pass<DisableFP16CompCumSumSinGen>();
        // HiFiGAN matches a strict suffix of the CumSumSinGen chain — skip
        // when the same Sin was already marked above.
        pass_config->set_callback<DisableFP16ComSinGenPatternForHiFiGAN>(
            [](const_node_ptr& node) -> bool { return ov::is_conversion_disabled(node, ov::element::f16); });
        manager.register_pass<DisableFP16ComSinGenPatternForHiFiGAN>();
        // Fuses L2 norms and keeps the last-axis RMS in FP32 as MarkDivWithEps keeps the decomposed norm, except q/k
        // norms, which run in f16. After FoldRMSTransposes (rebuilds an RMS without the mark) and the Gemma3 marker
        // (would also mark an RMSFusion RMS feeding the residual of a fused L2 norm).
        manager.register_pass<ov::intel_gpu::L2NormToRMS>(device_info.max_work_group_size);
        manager.register_pass<ov::intel_gpu::DisableFP16CompForL2NormRMS>();
        const bool keep_precision_sensitive_in_fp32_1 = true;
        const bool convert_input_output_precision = false;
        const bool store_original_precision_as_rt_attribute = true;
        const auto add_precision_sensitive_convert = true;

        manager.register_pass<ov::pass::KeepDequantizationPrecision>(
            ov::element::TypeVector{ov::element::i32, ov::element::u32, ov::element::u16}, add_precision_sensitive_convert);
        // Keep xattention threshold in fp32 to avoid boundary issues caused by fp16 quantization.
        manager.register_pass<ov::intel_gpu::KeepXAttentionThresholdPrecision>();
        // Keep GroupQueryAttention quantized-KV scales fp32 through the ConvertPrecision below
        // (the intact op requires fp32 scales; it is decomposed later in CommonOptimizations).
        manager.register_pass<ov::intel_gpu::KeepGQAKVScalePrecision>();
        manager.register_pass<ov::intel_gpu::EliminateEmptySelectiveSSM>();

        // ConvertPrecision doesn't mark precision sensitive subgraphs by itself. No passes that change the graph are
        // allowed between the marking and ConvertPrecision, as the marks are not copied to the new nodes.
        register_mixed_precision_marking(manager, fp_convert_precision_map);

        manager.register_pass<ov::pass::ConvertPrecision>(fp_convert_precision_map,
                                                          empty_fuse_map,
                                                          keep_precision_sensitive_in_fp32_1,
                                                          convert_input_output_precision,
                                                          store_original_precision_as_rt_attribute);

        // After ConvertPrecision, so the mapper sees the final inference type (its f16 scale guard) and not the
        // f32 model type; before CommonOptimizations, which decomposes the LinearAttention left unmapped.
        manager.register_pass<ov::pass::ConvertLinearAttentionToGatedDeltaNet>();

        // The one_hot primitive takes on/off as compile time values,
        // so OneHot ops fed by a runtime scalar are turned into a boolean mask + Select.
        // This runs right before "CommonOptimizations",
        // whose ConstantFolding folds the mask away when indices and depth are constants.
        manager.register_pass<ov::intel_gpu::DecomposeOneHotNonConstValues>();

        // Fuse dynamic padding before CommonOptimizations decomposes its shape arithmetic.
        manager.register_pass<ov::intel_gpu::DynamicSamePaddingFusion>();
        manager.register_pass<ov::intel_gpu::FuseGroupedDepthToSpace>();
        // CommonOptimizations decomposes an SDPA with a boolean mask: the kernels take an additive mask.
        // Give them one so the node stays fused.
        if (config.get_enable_sdpa_optimization()) {
            manager.register_pass<ov::intel_gpu::SDPABooleanMaskToAdditive>();
        }
        manager.register_pass<ov::pass::CommonOptimizations>();
        pass_config->disable<ov::pass::GroupQueryAttentionDecomposition>();
        // After CommonOptimizations: ShapeOf consumers of static branches are folded and do not block batching
        manager.register_pass<ov::intel_gpu::BatchReplicatedBranches>();
        manager.register_pass<ov::intel_gpu::GroupQueryAttentionDecomposition>(device_info.supports_immad);

        // In the case of "zp/scale -> reshape -> transpose -> MOE",
        // "zp/scale -> reshape -> transpose" is constant-folded in the above "CommonOptimizations".
        // After constant-folding, the precision of new constant should not be converted.
        manager.register_pass<ov::intel_gpu::KeepMOE3GemmConstPrecision>();
        // In the case of "input -> reshape -> convert -> multiply",
        // the "input -> reshape" subgraph is constant-folded in the above "CommonOptimizations"
        // To handle this case, "KeepConstPrecision" is executed again.
        manager.register_pass<ov::pass::KeepConstPrecision>(supported_woq_types, !device_info.supports_immad);

        {
            // Disable XAttention if GPU Xe2/Xe3 architectures is unavaiable or IGC incompatiable.
            auto check_xattn_gpu_compatibility  = [&]() -> bool {
                        auto& engine = m_context->get_engine();
                        const auto& info = engine.get_device_info();
                         if (!info.supports_immad) {  // CM optimized for systolic-array architectures
                            return false;
                        }

#ifdef GPU_DEBUG_CONFIG
                        if (!config.get_use_cm()) {
                            OPENVINO_WARN("XAttention optimization is disabled because CM is not enabled. "
                                        "To enable, set environment variable OV_GPU_USE_CM=ON.");
                            return false;
                        }
#endif

                        if (!check_cm_jit_support(engine, config)) {
                            OPENVINO_WARN("XAttention optimization unavailable: IGC version incompatible with CM kernel. "
                                        "Update IGC and ensure clangFEWrapper for CM is available (check CM_FE_DIR or LD_LIBRARY_PATH on Linux).");
                            return false;
                        }

                        return true;
                    };


            // Check if XAttention is enabled by the user via GENAI.
            // This is determined by inspecting the model parameters for XAttention configurations,
            // which are introduced during the SDPAToPagedAttention pass.
            bool use_xattention = false;
            const auto& parameters = func->get_parameters();
            for (const auto& param : parameters) {
                if (param->get_friendly_name() == "xattention_block_size") {
                    use_xattention = true;
                    break;
                }
            }

            if (use_xattention) {
                // Throw exception if xattn is not supported by either GPU archieture or compiler.
                if (!check_xattn_gpu_compatibility()) {
                    OPENVINO_THROW("[GPU] XAttention is not supported by your current GPU architecture or IGC version. "
                                   "Please either disable XAttention by following the GenAI guide, or switch to a GPU with Xe2/Xe3 "
                                   "architecture and ensure the latest IGC is installed.");
                }
            }

            // KVCache layout with default attention (token-major K on every device and for every kind of page,
            // paged_attention.hpp) -
            // k: [num_blocks, num_kv_heads, block_size(16), head_size]
            // v: [num_blocks, num_kv_heads, block_size(16), head_size]
            // KVCache layout with XAttention -
            // k: [num_blocks, num_kv_heads, block_size(256), head_size]
            // v: [num_blocks, num_kv_heads, block_size(256), head_size]
            const auto key_cache_quant_mode = config.get_key_cache_quant_mode();

            ov::pass::ConvertPagedAttnInputs::KVCacheConfig kv_cache_config;
            auto kv_cache_precision = config.get_kv_cache_precision();
            // Plain PA already falls back to compressed KV cache for BY_TOKEN on GPU.
            // XAttention builds its dedicated KV layout in this pass, so normalize the
            // precision here before ConvertPagedAttnInputs materializes that layout.
            if (use_xattention && key_cache_quant_mode == ov::internal::CacheQuantMode::BY_TOKEN) {
                kv_cache_precision = ov::element::i8;
            }
            kv_cache_config.keyCachePrecision = kv_cache_precision;
            kv_cache_config.valueCachePrecision = kv_cache_precision;
            kv_cache_config.inferencePrecision = infer_precision;
            if (use_xattention) {
                kv_cache_config.keyCacheBlockSize = cldnn::paged_attention::block_size_xattn;
                kv_cache_config.keyCacheDimOrder = {0, 1, 2, 3};  //  default dim order of [num_blocks, num_kv_heads, block_size, head_size]
            } else {
                kv_cache_config.keyCacheBlockSize = cldnn::paged_attention::block_size;
                kv_cache_config.keyCacheDimOrder = {0, 1, 2, 3};
            }
            kv_cache_config.keyCacheQuantBychannel = (key_cache_quant_mode == ov::internal::CacheQuantMode::BY_CHANNEL);
            kv_cache_config.keyCacheGroupSize = (key_cache_quant_mode == ov::internal::CacheQuantMode::BY_CHANNEL) ? 16 : 0;
            if (use_xattention) {
                kv_cache_config.valueCacheBlockSize = cldnn::paged_attention::block_size_xattn;
                kv_cache_config.valueCacheDimOrder = {0, 1, 2, 3};
            } else {
                kv_cache_config.valueCacheBlockSize = cldnn::paged_attention::block_size;
                kv_cache_config.valueCacheDimOrder = {0, 1, 2, 3};
            }
            kv_cache_config.valueCacheQuantBychannel = false;
            kv_cache_config.valueCacheGroupSize = 0;

            manager.register_pass<ov::pass::ConvertPagedAttnInputs>(kv_cache_config,
                [&infer_precision](const ov::element::Type& precision,
                const bool bychannel,
                const size_t group_num,
                int64_t& head_size,
                int64_t& block_size) {
                    OPENVINO_ASSERT(precision != ov::element::dynamic, "[GPU] kv_cache precision should be specified.");
                    if (bychannel) {
                        // TODO: need to handle group size != block size case
                        if (precision == ov::element::i8 || precision == ov::element::u8) {
                            constexpr int64_t kv_sub_block_size = 16;
                            OPENVINO_ASSERT(block_size % kv_sub_block_size == 0,
                                            "[GPU] Invalid key cache block size for BY_CHANNEL quantization: ",
                                            block_size);
                            block_size += (block_size / kv_sub_block_size) * infer_precision.size() * 2;
                        } else if (precision == ov::element::i4 || precision == ov::element::u4) {
                            // INT4 BY_CHANNEL: a channel's 16 u4 tokens take 8 bytes, plus its scale/zp (4 bytes in f16):
                            // the page is [16 tokens][head_size / 2] bytes, then the per-channel pairs (paged_attention.hpp)
                            block_size = block_size / 2 + infer_precision.size() * 2;
                        }
                    } else {
                        if (precision == ov::element::i8 || precision == ov::element::u8) {
                            head_size += infer_precision.size() * 2 * group_num;
                        } else if (precision == ov::element::i4 || precision == ov::element::u4) {
                            head_size = align_to(head_size / 2, 16);
                            // INT4 per-token quantization: always need scale + zp per token row
                            head_size += infer_precision.size() * 2;  // fp16 scale + fp16 zp = 4 bytes
                        }
                    }
                },
                [&] (ov::element::Type& precision) {
                    // Use u8/i8 for cache even if the inference precision is i4/u4,
                    // to avoid issue that u4-type cache is called by ov::RemoteTensor in genai.
                    if (precision == ov::element::i4 || precision == ov::element::u4) {
                        precision = (config.get_kv_cache_precision() == ov::element::i4) ? ov::element::i8 : ov::element::u8;
                    }
                });
        }
        // PagedSparseAttention caches use the sparse attention page layout (see sparse_kv_quant.hpp), not the
        // PagedAttention one: the ConvertPagedAttnInputs instance above skips them and ConvertPagedSparseAttnInputs, the
        // same pass with the sparse layout, lays them out. The op is then lowered by CreatePagedSparseAttentionOp.
        pass_config->set_callback<ov::pass::ConvertPagedAttnInputs>([](const std::shared_ptr<const ov::Node>& node) {
            return ov::is_type<ov::op::internal::PagedSparseAttention>(node);
        });
        pass_config->set_callback<ov::intel_gpu::ConvertPagedSparseAttnInputs>(ov::intel_gpu::ConvertPagedSparseAttnInputs::skip);
        ov::intel_gpu::ConvertPagedSparseAttnInputs::CacheConfig sparse_cache_config;
        sparse_cache_config.precision = config.get_kv_cache_precision();
        sparse_cache_config.key_by_channel = config.get_key_cache_quant_mode() == ov::internal::CacheQuantMode::BY_CHANNEL;
        sparse_cache_config.page_size = cldnn::paged_attention::block_size;
        sparse_cache_config.precision = ov::intel_gpu::ConvertPagedSparseAttnInputs::select_precision(*func, sparse_cache_config);
        manager.register_pass<ov::intel_gpu::ConvertPagedSparseAttnInputs>(sparse_cache_config);
        // The PagedQSAIndexer caches of the same layers, in pages of the same size.
        manager.register_pass<ov::intel_gpu::ConvertPagedQSAIndexerInputs>(cldnn::paged_attention::block_size);

        pass_config->set_callback<ov::pass::ScaledDotProductAttentionDecomposition>([&](const std::shared_ptr<const ov::Node> node){
            // Never decompose if mlir-path is enabled
            if (config.get_enable_mlir()) {
                return true;
            }

            if (!config.get_enable_sdpa_optimization()) {
                return false;
            }

            auto sdpa = ov::as_type_ptr<const ov::op::v13::ScaledDotProductAttention>(node);

            // The SDPA kernels take an integer key or value only as a compressed KV cache, which
            // carries scale operands this op does not have. Decompose instead, which converts it
            // to the query's type as the op specification defines.
            if (ov::op::util::sdpa_has_integer_kv(*sdpa)) {
                return false;
            }

            // TODO: sdpa_opt is not supporting sink_input for 1st token case yet
            constexpr size_t sink_idx = cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::SINK;
            if (sdpa->get_input_size() > sink_idx && !device_info.supports_immad) {
                return false;
            }

            const auto& query_ps = sdpa->get_input_partial_shape(0);
            const auto& key_ps = sdpa->get_input_partial_shape(1);
            const auto& value_ps = sdpa->get_input_partial_shape(2);

            // Known limitations:
            // - The data type of SDPA should be fp16 or bf16
            if (sdpa->get_output_element_type(0) != ov::element::f16 && sdpa->get_output_element_type(0) != ov::element::bf16) {
                return false;
            }

            // - SDPABooleanMaskToAdditive normally rewrites a boolean mask to the additive form before this runs;
            //   a boolean mask that still reaches here is decomposed, since the kernels read the mask as 16-bit floats.
            if (!sdpa->get_causal() && sdpa->get_input_size() >= 4 && sdpa->get_input_element_type(3) == ov::element::boolean) {
                return false;
            }

            // - The number of dimensions for each input is expected to be 4 or 3
            if ((query_ps.size() != 3 && query_ps.size() != 4) || (key_ps.size() != 3 && key_ps.size() != 4) ||
                (value_ps.size() != 3 && value_ps.size() != 4)) {
                return false;
            }

            // - The head size of all Q, K, and V inputs should be the same static value
            if (query_ps[query_ps.size() - 1].is_dynamic() || key_ps[key_ps.size() - 1].is_dynamic() || value_ps[value_ps.size() - 1].is_dynamic()) {
                return false;
            }

            // sdpa_opt will be selected for 3d-tensor sdpa, except where it stays fused on sdpa_ocl (is_fused_sdpa_ocl_3d_faster()).
            // sdpa_opt has performance issue on GPUs with XMX. If memory size allows, it is preferrable to decompose sdpa.
            // If intermediate buffer is expected to be very large, we need to use sdpa_opt to be functional.
            const auto max_size = m_context->get_engine().get_max_memory_size();
            if (device_info.supports_immad && !is_fused_sdpa_ocl_3d_faster(device_info, config.get_enable_sdpa_micro(), sdpa) &&
                should_decompose_sdpa_for_memory_size(max_size, sdpa)) {
                GPU_DEBUG_TRACE << " Expect sdpa_usage with systolic-arry architectures. mem size is decomposable. Q*K size : query " << query_ps
                                << " key " << key_ps << " dt " << sdpa->get_element_type().size() << std::endl;
                 return false;
            }

            const auto head_size = static_cast<uint64_t>(query_ps[query_ps.size() - 1].get_length());
            // The DPAS SDPA kernel serves the op: sdpa_ocl on its lane (no oneDNN microkernel support needed). Other XMX
            // devices (xe_hp, unknown arch) take the rules below. The 256 limit is not sdpa_ocl's (it serves heads up to
            // 512); raising it would change which models keep SDPA fused.
            if (device_info.supports_immad && cldnn::paged_attention::sdpa_ocl_selected(device_info) && head_size <= 256) {
                return true;
            }

            // - Head size should be 128 for any model type; or should be in the range of 64 to 512 for stateful LLMs because of performance
            // reasons and implementation limitations (see sdpa micro and sdpa opt kernels).
            //   This limitations is recommended to prevent performance drop in models with small head size, such as SD,
            //   until the SDPA operation is optimized for these cases
            bool valid_head_size = (head_size >= 64 && head_size <= std::min(device_info.max_work_group_size, static_cast<uint64_t>(512)));
            if (!valid_head_size || head_size % 2 != 0) { // head_size should be an even number (until the SDPA opt kernel is fixed for odd head size)
                return false;
            }

            const auto optimal_subgroup_size = 16;
            // sdpa_opt is not supporting compressed KV yet for unaligned head size
            if (head_size % optimal_subgroup_size != 0) {
                if (ov::element::Type(sdpa->get_input_element_type(1)).size() < 2 || ov::element::Type(sdpa->get_input_element_type(2)).size() < 2) {
                    return false;
                }
            }
            return true;
        });

        manager.register_pass<ov::pass::WrapInterpolateIntoTransposes>();
        manager.register_pass<ov::pass::TransposeSinking>();

        if (!unroll_loop) {
            manager.register_pass<ov::pass::BidirectionalLSTMSequenceDecomposition>();
            manager.register_pass<ov::pass::BidirectionalGRUSequenceDecomposition>();
            manager.register_pass<ov::pass::BidirectionalRNNSequenceDecomposition>();
        }

        manager.register_pass<ov::intel_gpu::ConvertBinaryConvolutionToConvolution>();
        manager.register_pass<ov::pass::ConvertSequenceToTensorIterator>();
        manager.register_pass<ov::pass::ConvertOpSet3ToOpSet2>();
        manager.register_pass<ov::pass::ConvertOpSet2ToOpSet1>();

        manager.register_pass<ov::pass::LSTMCellDecomposition>();
        manager.register_pass<ov::pass::GRUCellDecomposition>();
        manager.register_pass<ov::pass::RNNCellDecomposition>();

        if (unroll_loop) {
            manager.register_pass<ov::pass::BidirectionalLSTMSequenceDecomposition>();
            manager.register_pass<ov::pass::BidirectionalGRUSequenceDecomposition>();
            manager.register_pass<ov::pass::BidirectionalRNNSequenceDecomposition>();
        }

        // Disable Bidirectional LSTM decomposition if node is supported by XeTLA
        pass_config->set_callback<ov::pass::BidirectionalLSTMSequenceDecomposition>(
                [&](const_node_ptr &node) -> bool {
                    const auto &lstm_seq = ov::as_type_ptr<const ov::op::v5::LSTMSequence>(node);

                    auto &engine = m_context->get_engine();
                    if (!cldnn::check_cm_jit_support(engine, config) || engine.get_device_info().arch != cldnn::gpu_arch::xe2 || !config.get_use_cm()) {
                        return false;
                    }

                    // Only a finite positive clip requires decomposition; invalid values are ignored as no-clip.
                    if (ov::op::util::classify_rnn_clip(lstm_seq->get_clip()) == ov::op::util::RNNClipMode::CLAMP) {
                        return false;
                    }

                    const auto &activations = lstm_seq->get_activations();
                    if (activations.size() != 3 || activations[0] != "sigmoid" || activations[1] != "tanh" || activations[2] != "tanh") {
                        return false;
                    }

                    if (lstm_seq->get_output_element_type(0) != ov::element::f16) {
                        return false;
                    }

                    if (lstm_seq->is_dynamic()) {
                        return false;
                    }
                    const auto &input = lstm_seq->get_input_shape(0);
                    const auto &output = lstm_seq->get_output_shape(0);
                    if (input.size() != 3 || output.size() != 4) {
                        return false;
                    }
                    auto batch_size = input[0];
                    auto input_size = input[2];
                    auto num_dir = output[1];
                    auto hidden_size = output[3];

                    return hidden_size == 128 && batch_size == 1 && num_dir == 2 && (input_size == 64 || input_size == 256);
                });

        manager.register_pass<ConvertShapeOf1To3>();
        manager.register_pass<ov::pass::ConvertNMS1ToNMS9>();
        manager.register_pass<ov::pass::ConvertNMS3ToNMS9>();
        manager.register_pass<ov::pass::ConvertNMS4ToNMS9>();
        manager.register_pass<ov::pass::ConvertNMS5ToNMS9>();
        manager.register_pass<ov::pass::ConvertNMS9ToNMSIEInternal>();
        manager.register_pass<ov::pass::ConvertNMSRotatedToNMSIEInternal>();
        manager.register_pass<ov::pass::ConvertGP9ToGPIEInternal>();
        manager.register_pass<ov::pass::ConvertMatrixNmsToMatrixNmsIE>();
        manager.register_pass<ov::pass::ConvertGather0D>();
        manager.register_pass<ov::pass::ConvertPriorBox8To0, false>();
        manager.register_pass<ov::pass::ConvertMulticlassNmsToMulticlassNmsIE>();
        manager.register_pass<ov::pass::ConvertPad12ToPad1, false>();
        manager.register_pass<DecomposeReduceForScalarOutput>();

        precisions_map int_convert_precision_map{
            {ov::element::i64, ov::element::i32},
            {ov::element::u64, ov::element::i32},
            {ov::element::i16, ov::element::i32},
            {ov::element::u16, ov::element::i32},
            {ov::element::u32, ov::element::i32},
            {ov::element::boolean, ov::element::u8},
            {ov::element::i4, ov::element::i8},
            {ov::element::u4, ov::element::u8},
        };

        const bool keep_precision_sensitive_in_fp32_2 = true;

        // To convert to f16 input to boolean which is converted to u8, add abs + ceiling + clamp before convert.
        type_to_fuse_map type_to_fuse = {{ov::opset10::Convert::get_type_info_static(), fuse_type_to_convert}};
        manager.register_pass<ov::pass::ConvertPrecision>(int_convert_precision_map,
                                                          type_to_fuse,
                                                          keep_precision_sensitive_in_fp32_2,
                                                          convert_input_output_precision);

        pass_config->disable<ov::pass::EyeDecomposition>();

        // disable conversion to legacy and use the new mixed precision
        // in which precision sensitive nodes are kept in FP32
        pass_config->disable<ov::pass::ConvertCompressedOnlyToLegacy>();

        // SpaceToDepth/DepthToSpace node implementation supports only equal input/output tensors with rank <= 5
        pass_config->set_callback<ov::pass::ConvertSpaceToDepth, ov::pass::ConvertDepthToSpace>([](const_node_ptr& node) -> bool {
            return node->input_value(0).get_partial_shape().size() <= 5LU &&
                   node->input_value(0).get_partial_shape().size() == node->get_output_partial_shape(0).size();
        });

        pass_config->set_callback<ov::pass::ConvertBatchToSpace,
                                  ov::pass::ConvertSpaceToBatch>(
                [](const_node_ptr &node) -> bool {
                    const auto& rank = node->input(0).get_partial_shape().rank().get_length();
                    return rank <= 5;
                });

        // Convert reduce to reshape expected to be optimized out
        manager.register_pass<ov::pass::ConvertReduceToReshape>();

        if (device_info.supports_immad) {
            // oneDNN reduction is used
            pass_config->disable<ov::pass::ConvertReduceSumToPooling>();
            pass_config->disable<ov::pass::ConvertReduceMeanToPooling>();
            pass_config->disable<ov::pass::ConvertReduceMaxToPooling>();
            manager.register_pass<ConvertAvgPoolingToReduce>();
            manager.register_pass<DecomposeReduceForFalseKeepDims>();
        } else {
            pass_config->set_callback<ov::pass::ConvertReduceSumToPooling>(
            [](const_node_ptr &node) -> bool {
                return disable_reduce_decomposition<ov::op::v1::ReduceSum>(node);
            });

            pass_config->set_callback<ov::pass::ConvertReduceMeanToPooling>(
            [](const_node_ptr &node) -> bool {
                return disable_reduce_decomposition<ov::op::v1::ReduceMean>(node);
            });

            pass_config->set_callback<ov::pass::ConvertReduceMaxToPooling>(
            [](const_node_ptr &node) -> bool {
                return disable_reduce_decomposition<ov::op::v1::ReduceMax>(node);
            });
        }

        auto isCellPrimitiveSupported = [](const_node_ptr &node) -> bool {
            if (ov::as_type_ptr<const ov::op::v0::RNNCell>(node)) {
                return false;
            }
            if (ov::as_type_ptr<const ov::op::v3::GRUCell>(node)) {
                return false;
            }
            if (const auto& lstm_cell = ov::as_type_ptr<const ov::op::v4::LSTMCell>(node)) {
                return false;
            }
            if (const auto& lstm_cell_v1 = ov::as_type_ptr<const ov::op::v0::LSTMCell>(node)) {
                // clip == 0 and clip == inf both mean "no clipping" (see RNNCellBase::clip), so treat inf as no-clip
                return ov::op::util::classify_rnn_clip(lstm_cell_v1->get_clip()) == ov::op::util::RNNClipMode::NONE &&
                       lstm_cell_v1->get_activations() == std::vector<std::string>{"sigmoid", "tanh", "tanh"};
            }
            return false;
        };

        // Sequences supported by the plugin shouldn't be converted to TensorIterator.
        // Real sequence_lengths is not supported in all onednn Sequences, so if is_seq_len_provided() == true, we
        // should always convert to TensorIterator.
        // (WA) We can ignore real sequence_lengths input for batch_size == 1 case when seq_length in first input is dynamic.
        // This WA applies to GRUSequence only.
        // RNN Sequence is not supported in GPU plugin and is always converted to TensorIterator
        // LSTM Sequence is supported when clipping is not required and activations have default values.
        // GRU Sequence is supported when clipping is not required and activations have default values.
        auto isSequencePrimitiveSupported = [](const_node_ptr &node) -> bool {
            const auto& data = node->input(0);
            const auto& data_pshape = data.get_partial_shape();
            auto max_seq_len = data_pshape[1];

            if (ov::as_type_ptr<const ov::op::v5::RNNSequence>(node)) {
                return false;
            }
            if (const auto& gru_seq = ov::as_type_ptr<const ov::op::v5::GRUSequence>(node)) {
                bool is_batch_one_with_dynamic_seq_len = data_pshape[0] == 1 && !data_pshape[1].is_static();
                // Invalid clip values are ignored as no-clip by the native primitive.
                return ov::op::util::classify_rnn_clip(gru_seq->get_clip()) != ov::op::util::RNNClipMode::CLAMP &&
                       gru_seq->get_activations() == std::vector<std::string>{"sigmoid", "tanh"} && max_seq_len != 1 &&
                       (!ov::op::util::is_seq_len_provided(gru_seq->get_input_node_shared_ptr(0), gru_seq->get_input_node_shared_ptr(2)) ||
                        is_batch_one_with_dynamic_seq_len) &&
                       gru_seq->get_linear_before_reset();
            }
            if (const auto& lstm_seq = ov::as_type_ptr<const ov::op::v5::LSTMSequence>(node)) {
                if (!data_pshape[1].is_static()) {
                    return false;
                }
                // Invalid clip values are ignored as no-clip by the native primitive.
                return (ov::op::util::classify_rnn_clip(lstm_seq->get_clip()) != ov::op::util::RNNClipMode::CLAMP &&
                        lstm_seq->get_activations() == std::vector<std::string>{"sigmoid", "tanh", "tanh"} && max_seq_len != 1 &&
                        !ov::op::util::is_seq_len_provided(lstm_seq->get_input_node_shared_ptr(0), lstm_seq->get_input_node_shared_ptr(3)));
            }
            return false;
        };

        pass_config->set_callback<ov::pass::RNNCellDecomposition,
                                  ov::pass::GRUCellDecomposition,
                                  ov::pass::LSTMCellDecomposition>(
            [isCellPrimitiveSupported](const_node_ptr &node) -> bool {
                return isCellPrimitiveSupported(node);
            });

        pass_config->set_callback<ov::pass::LSTMCellFusion>(
            [isCellPrimitiveSupported](const_node_ptr &node) -> bool {
                return !isCellPrimitiveSupported(node);
            });
        if (unroll_loop) {
            pass_config->set_callback<ov::pass::ConvertRNNSequenceToTensorIterator,
                    ov::pass::ConvertGRUSequenceToTensorIterator,
                    ov::pass::ConvertLSTMSequenceToTensorIterator>(
                    [isSequencePrimitiveSupported](const_node_ptr &node) -> bool {
                        return isSequencePrimitiveSupported(node);
                    });
        }

        pass_config->set_callback<ov::pass::ConvertLoopToLSTMSequence,
                                  ov::pass::FuseReverseLSTMSequence,
                                  ov::pass::FuseLSTMSequencesToBidirectionalLSTMSequence>(
                [isSequencePrimitiveSupported](const_node_ptr &node) -> bool {
                    return !isSequencePrimitiveSupported(node);
                });

        pass_config->set_callback<ov::pass::MVN6Decomposition>(
            [](const_node_ptr &node) -> bool {
                const auto mvn = ov::as_type_ptr<const ov::op::v6::MVN>(node);
                if (mvn != nullptr && node->get_input_size() == 2) {
                    if (auto* axes_node = ov::as_type<ov::op::v0::Constant>(mvn->get_input_node_ptr(1))) {
                        auto mvn_axes = axes_node->cast_vector<int64_t>();
                        auto out_rank = mvn->get_output_partial_shape(0).size();
                        ov::util::try_normalize_axes(mvn_axes, out_rank, *mvn);

                        std::sort(mvn_axes.begin(), mvn_axes.end());

                        // Supported cases:
                        // 2 <= out_rank <= 5
                        // axes set: [out_rank - 1, out_rank - 2, ... r] where r > 1
                        // basically impl supports cases when tensor can be reshaped to [d1, d2]
                        // so that d2 is set of dimensions for normalization

                        // Skip unsupported ranks
                        if (out_rank == 1 || out_rank > 5) {
                            return false;
                        }

                        // check axes set
                        for (size_t i = 0; i < mvn_axes.size(); i++) {
                            auto axis = mvn_axes[mvn_axes.size() - i - 1];
                            if (axis != static_cast<int64_t>(out_rank - i - 1) || axis == 0) {
                                  return false;
                            }
                        }
                        return true;
                    }
                }
                return false;
            });

        // ReduceSum would causes fp16 out of range.
        // To avoid the out of range, use fp32 nodes for NormalizeL2Decomposition.
        bool use_fp32_internal_nodes = (infer_precision == ov::element::f16);
        manager.register_pass<ov::intel_gpu::NormalizeL2Decomposition>(use_fp32_internal_nodes);
        pass_config->set_callback<ov::intel_gpu::NormalizeL2Decomposition>(
            [](const_node_ptr &node) -> bool {
            // Condition to filter out axes such as [0, 1, 2] which is not supported currently.
            const auto norm = ov::as_type_ptr<const ov::op::v0::NormalizeL2>(node);
            const auto inputRank = norm->get_input_partial_shape(0).size();
            auto axesNode = ov::as_type_ptr<const ov::op::v0::Constant>(norm->get_input_node_shared_ptr(1));
            const auto axes = axesNode->cast_vector<size_t>();
            const auto isSupportedAxes = [](const std::vector<size_t> &axes, const size_t inputRank) {
                if (axes.size() == 1 && axes[0] == 1) {
                    return true;
                }
                if (axes.size() == inputRank - 1) {
                    auto sortAxes = axes;
                    std::sort(sortAxes.begin(), sortAxes.end());
                    for (size_t i = 0; i < sortAxes.size(); i++) {
                        if (sortAxes[i] != i + 1) {
                            return false;
                        }
                    }
                    return true;
                }
                return false;
            };

            return isSupportedAxes(axes, inputRank) || ov::shape_size(axesNode->get_shape()) == 0;
            });

        pass_config->enable<ov::pass::SoftmaxDecomposition>();
        pass_config->set_callback<ov::pass::SoftmaxDecomposition>(
            [&](const_node_ptr &node) -> bool {
                OPENVINO_ASSERT(node->input_value(0).get_partial_shape().rank().is_static(),
                    node->get_friendly_name() + " has dynamic rank!");
                return node->input_value(0).get_partial_shape().rank().get_length() <= 5;
            });

        pass_config->set_callback<ov::pass::ConvertNMS9ToNMSIEInternal>(
            [&](const_node_ptr &node) -> bool {
            // Convert to NMSIEInternal when input shape is static
            // Otherwise keep NMS op
            return node->get_input_partial_shape(0).is_dynamic();
        });

        // List of enabled/disabled transformations
        pass_config->disable<ov::pass::ConvertGELU>();
        pass_config->disable<ov::pass::Gelu7Downgrade>();
        pass_config->disable<ov::pass::ConvertMod>();
        pass_config->disable<ov::pass::ConvertShuffleChannels3>();
        pass_config->disable<ov::pass::HSwishDecomposition>();
        pass_config->disable<ov::pass::HSigmoidDecomposition>();
        pass_config->disable<ov::pass::ReduceL1Decomposition>();
        pass_config->disable<ov::pass::ReduceL2Decomposition>();
        pass_config->disable<ov::pass::SoftPlusDecomposition>();
        pass_config->disable<ov::pass::LogSoftmaxDecomposition>();
        pass_config->disable<ov::pass::ConvertBroadcast3>();
        pass_config->disable<ov::pass::WeightsDequantizeToFakeQuantize>();
        pass_config->disable<ov::pass::SimplifyCTCGreedyDecoderSeqLen>();
        pass_config->disable<ov::pass::ConvertSoftMax8ToSoftMax1>();
        pass_config->disable<ov::pass::ConvertShapeOf3>();
        pass_config->disable<ov::pass::ConvertGather8ToGather7>();
        pass_config->disable<ov::pass::ConvertGather7ToGather1>();
        pass_config->disable<ov::pass::ConvertTopK11ToTopK3>();
        pass_config->disable<ov::pass::GroupNormalizationDecomposition>();

        pass_config->enable<ov::pass::ConvertInterpolate1ToInterpolate4>();

        if (enableInt8) {
            pass_config->set_callback<ov::pass::ConvertQuantizeDequantize>([&](const_node_ptr &node) -> bool {
                return ov::pass::low_precision::NetworkHelper::areQuantizeAndDequantizeSupportedForMultiply(node, defaultPrecisions);
            });
        }

        manager.register_pass<ov::pass::LoraSubgraphFusion>();
        pass_config->set_callback<ov::pass::LoraSubgraphFusion>(
            [&](const_node_ptr& add) -> bool {
                auto first_dep = add->get_input_node_shared_ptr(0);
                auto second_dep = add->get_input_node_shared_ptr(1);
                return !config.get_enable_lora_operation() ||
                       device_info.supports_immad ||
                       ov::is_type<ov::op::v1::Convolution>(first_dep) ||
                       ov::is_type<ov::op::v1::Convolution>(second_dep);
        });

        if (enableInt8 && infer_precision == ov::element::f16) {
            manager.register_pass<RemoveFakeQuantizeBeforeDepthwiseConv>();
        }

        manager.run_passes(func);
    }

    if (enableInt8) {
        apply_low_precision_transformations(func, infer_precision, defaultPrecisions);
    }

    {
        OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "TransformationsPipeline::apply::run_passes");
        ov::pass::Manager manager("GPU:UnrollTensorIterator");
        // This ConstantFolding pass is added to fold reshapes added for constant inputs on NMS internal operation which prevents upper-bound calculation
        // TODO: check why we have these reshapes
        manager.register_pass<ov::pass::ConstantFolding>();

        manager.register_pass<ov::pass::UnrollTensorIterator>();
        auto pass_config = manager.get_pass_config();
        pass_config->set_callback<ov::pass::UnrollTensorIterator>(
            [unroll_loop](const std::shared_ptr<const ov::Node> &node) -> bool {
                auto sub_graph_op = ov::as_type_ptr<const ov::op::util::SubGraphOp>(node);
                int64_t num_iter = sub_graph_op->get_num_iterations();
                if (!unroll_loop) {
                    return num_iter != 1;
                }
                return num_iter >= 16;
            });

        manager.run_passes(func);
    }

    {
        // Re-apply i64->i32 conversion after loop unrolling.
        // UnrollTensorIterator replaces the current_iteration Parameter with a
        // Constant(i64) regardless of the original parameter type. GPU kernels
        // do not support i64 operands (e.g. ScatterUpdate indices),
        // so convert these newly introduced i64 nodes to i32.
        OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "TransformationsPipeline::apply::post_unroll_convert_precision");
        ov::pass::Manager manager("GPU:PostUnrollConvertPrecision");
        precisions_map post_unroll_int_map{{ov::element::i64, ov::element::i32}};
        type_to_fuse_map post_unroll_type_to_fuse = {};
        manager.register_pass<ov::pass::ConvertPrecision>(post_unroll_int_map, post_unroll_type_to_fuse, false, false);
        manager.run_passes(func);
    }

    apply_activation_scaling_transformations(func, infer_precision);

    if (config.get_enable_mlir()) {
        // Guarded by OV_GPU_MLIR_BACKEND_LINKED rather than ENABLE_MLIR_FOR_GPU: this file is also
        // compiled into ov_gpu_unit_tests, which does not link the MLIR objects providing transformMLIR().
#ifdef OV_GPU_MLIR_BACKEND_LINKED
        ov::intel_gpu::mlir::transformMLIR(func, config, device_info.device_id);
#else
        OPENVINO_THROW("[GPU] Property 'GPU_ENABLE_MLIR' (or OV_GPU_ENABLE_MLIR env var) is enabled, "
                        "but this binary was built without Graph Compiler support. "
                        "Rebuild OpenVINO with -DENABLE_MLIR_FOR_GPU=ON to enable MLIR execution.");
#endif  // OV_GPU_MLIR_BACKEND_LINKED
    }

    {
        ov::pass::Manager manager("GPU:PostLPT");
        manager.set_per_pass_validation(false);

        manager.register_pass<ov::pass::ConvertWeightCompressedConv1x1ToMatmul>();
        manager.register_pass<ov::intel_gpu::IncreaseRMSInputPrecision>();
        manager.register_pass<ov::intel_gpu::ClampFP16Output>();
        manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>(device_info.supports_immad);
        manager.register_pass<ov::pass::MoveFCReshapeToWeights<ov::intel_gpu::op::FullyConnected>>();
        if (!device_info.supports_immad) {
            manager.register_pass<ov::intel_gpu::ReduceFCDimensions>();
        }
        manager.register_pass<ov::intel_gpu::ConvertFullyConnectedToFullyConnectedCompressed>(device_info, cm_jit_supported);
        manager.register_pass<ov::intel_gpu::FoldActivationTranspose>();

        const bool disable_horizontal_fc_fusion = GPU_DEBUG_VALUE_OR(config.get_disable_horizontal_fc_fusion(), false);
        const bool disable_fc_swiglu_fusion = GPU_DEBUG_VALUE_OR(config.get_disable_fc_swiglu_fusion(), false);

        // Ternary (u2) checkpoints on the TernOCL path run faster with gate/up merged into
        // one FC followed by the SwiGLU primitive.
        const auto runtime = m_context->get_engine().runtime_type();
        const bool ternocl_int2 = (runtime == cldnn::runtime_types::ocl || runtime == cldnn::runtime_types::ze) && config.get_enable_ternocl_int2() &&
                                  device_info.arch >= cldnn::gpu_arch::xe2 && device_info.supports_immad;
        bool has_u2_weights = false;
        for (const auto& op : func->get_ops()) {
            const auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
            if (c && c->get_element_type() == ov::element::u2) {
                has_u2_weights = true;
                break;
            }
        }
        const bool int2_merge_mlp = ternocl_int2 && has_u2_weights && !disable_fc_swiglu_fusion;
        bool fuse_mlp_swiglu = !config.get_use_onednn() &&
                               !device_info.supports_immad &&
                               device_info.execution_units_count >= 128 &&
                               !disable_fc_swiglu_fusion;
        // Not bound by the 128-EU floor: on the 64-EU integrated Xe2 the merged int2 projection is still faster.
        fuse_mlp_swiglu |= int2_merge_mlp;
        if (!disable_horizontal_fc_fusion) {
            const bool evict_folded_weights = config.get_offload_ratio() == 0;
            manager.register_pass<ov::intel_gpu::FullyConnectedHorizontalFusion>(fuse_mlp_swiglu, evict_folded_weights);

            if (config.get_enable_lora_operation()) {
                manager.register_pass<ov::intel_gpu::LoRASubgraphHorizontalFusion>();
            }

            // Temporary disabling for BMG due to regression
            if (device_info.arch != cldnn::gpu_arch::xe2 && (!config.get_enable_lora_operation() || device_info.supports_immad)) {
                manager.register_pass<ov::intel_gpu::LoRAHorizontalFusion>();
            }
        }
        // After the horizontal fusion, so that the scales of a merged gate/up FC are the ones scaled.
        // ActivationsScaling, when enabled, already scales every MatMul.
        if (infer_precision == ov::element::f16 && !(config.get_activations_scale_factor() > 0.F)) {
            manager.register_pass<ov::intel_gpu::ScaleDownGatedMLPInput>();
        }

        // After the horizontal fusion so a merged gate/up FC absorbs the shared
        // rotation once. Only the TernOCL impl applies a fused rotation, so without it
        // the rotation stays in the graph.
        if (ternocl_int2 && GPU_DEBUG_VALUE_OR(config.get_enable_hadamard_fc_fusion(), true)) {
            manager.register_pass<ov::intel_gpu::FuseHadamardIntoFC>();
        }

        // ZP should not be folded for FC. But still, ZP should be folded for Gather.
        // Therefore, run MarkDequantization again to fold ZP constant.
        manager.register_pass<ov::pass::MarkDequantization>(supported_woq_types, true);
        if (device_info.supports_immad) {
            if (disable_horizontal_fc_fusion) {
                manager.register_pass<ov::pass::ConstantFolding>();
            }
        }
        if (!disable_horizontal_fc_fusion) {
            manager.register_pass<ov::pass::ConstantFolding>();
        }

        manager.register_pass<ov::pass::SDPAScaleFusion>();
        manager.register_pass<ov::pass::ConvertGatherToGatherCompressed>(
            std::vector<ov::element::Type>{ov::element::u8, ov::element::i8, ov::element::u4, ov::element::i4, ov::element::u2});
        auto pass_config = manager.get_pass_config();
        pass_config->set_callback<ov::intel_gpu::KVCacheFusionMatcher>([](const_node_ptr& node) -> bool {
            const auto& rank = node->input(0).get_partial_shape().rank().get_length();
            return rank != 4;
        });
        manager.register_pass<ov::intel_gpu::KVCacheFusion>();
        manager.register_pass<ov::intel_gpu::FullyConnectedConvertFusion>();
        manager.register_pass<ov::intel_gpu::TransposeFusion>(device_info.supports_immad);
        // Absorb a trailing Transpose({0,2,1,3}) into the SDPA output order so
        // the attention output-projection FC reads a contiguous [S, H*D] input.
        manager.register_pass<ov::intel_gpu::SDPATransposeFusion>();

        if (!device_info.supports_immad) {
            manager.register_pass<ov::intel_gpu::UnsqueezeBroadcastReshapeMatmulFusion>();
        }
        manager.register_pass<ov::intel_gpu::ExpandBroadcastReshapeSDPAFusion>();
        manager.register_pass<ov::intel_gpu::StatelessKVFusion>();

        manager.register_pass<ov::pass::GLUFusion>();
        // SparseAttention becomes the GPU SparseSDPA op, whose caches IndirectKVCache and KVCacheCompression handle.
        manager.register_pass<ov::intel_gpu::ConvertSparseAttentionToInternal>();
        manager.register_pass<ov::intel_gpu::IndirectKVCache>();

        if (!has_shared_kv_cache_vars(func)) {
            auto kv_cache_compression_dt = config.get_kv_cache_precision();
            manager.register_pass<ov::intel_gpu::KVCacheCompression>(kv_cache_compression_dt, device_info.supports_immad);
        }

        manager.register_pass<ov::intel_gpu::ConvertConvolutionToInternal>();
        manager.register_pass<ov::intel_gpu::FusePagedGatedDeltaNetGates>();

        // This pass should be done after asymmetric quantization matching as it can move zp subtraction upper in the graph
        manager.register_pass<ov::pass::MoveEltwiseUpThroughDataMovPerChannel>();
        manager.register_pass<ov::pass::MoveEltwiseUpThroughDataMovFusableProducer>(std::vector<ov::DiscreteTypeInfo>{
            ov::intel_gpu::op::FullyConnected::get_type_info_static(),
            ov::op::v0::MatMul::get_type_info_static(),
            ov::op::v1::Transpose::get_type_info_static(),
        });

        manager.register_pass<ov::intel_gpu::ConvertStridedSlicesToVariadicSplit>();

        const size_t zp_pad_size = device_info.supports_immad ? 16 : 32;
        manager.register_pass<ov::intel_gpu::BroadcastAndPadZeroPointBuffers>(zp_pad_size, device_info.supports_immad);

        manager.register_pass<ov::intel_gpu::FuseAvgDown>();

        manager.register_pass<ov::pass::TransposeToReshape>(); // Should be after all transformations that can produce transposes

        manager.register_pass<ov::intel_gpu::OptimizeSubsequentReshapes>();

        manager.register_pass<ov::intel_gpu::SinkReshape>();

        if (device_info.supports_immad && config.get_use_onednn()) {
            const bool asymmetric_dyn_quant = config.get_asym_dynamic_quantization();
            auto dynamic_quantization_group_size = config.get_dynamic_quantization_group_size();
            auto dynamic_quantization_group_size_max = config.get_dynamic_quantization_group_size_max();
            const bool precomputed_reduction = config.get_dynamic_quantization_precomputed_reduction() != 0U;
            const bool use_fp4_activations = config.get_dynamic_quantization_fp4_activations();

            // WA: hybrid linear-attention (Mamba2 / Gated DeltaNet) models are unstable
            // under per-token INT8 dyn-quant on `linear_attn.out_proj`. Force gs=128 for
            // the whole model if a linear-attention block is detected.
            const bool use_gs128_for_linear_attention = is_hybrid_linear_attention_model(*func);
            const bool use_gs128_for_int8_per_token = m_context->get_engine().get_device_info().arch >= cldnn::gpu_arch::xe2;

            // Read outside the lambda: config is a member, and capturing this is unused in release builds
            [[maybe_unused]] const int64_t dyn_quan_bisect = GPU_DEBUG_VALUE_OR(config.get_dynamic_quantization_bisect(), 0);    // 0 will be ignored from GPU_DEBUG_IF
            [[maybe_unused]] const int64_t dyn_quan_single = GPU_DEBUG_VALUE_OR(config.get_dynamic_quantization_single(), 0);    // 0 will be ignored from GPU_DEBUG_IF

            // Init-captures keep apply() within clang-tidy's statement limit
            pass_config->set_callback<ov::intel_gpu::DynamicQuantizeFullyConnected>([=,
                                                                                     arch = m_context->get_engine().get_device_info().arch,
                                                                                     dynamic_quantization_threshold =
                                                                                         config.get_dynamic_quantization_threshold()](
                                                                                        const_node_ptr& root) -> bool {
                GPU_DEBUG_IF(dyn_quan_bisect != std::numeric_limits<int64_t>::max() ||
                                dyn_quan_single >= 0) {
                    static int64_t fc_count = 0;

                    if (++fc_count > dyn_quan_bisect) {
                        return true;
                    }

                    if (dyn_quan_single >= 0) {
                        if (fc_count != dyn_quan_single) {
                            return true;
                        }
                        GPU_DEBUG_COUT << "Try to apply dyn_quan only to " << root->get_friendly_name() << std::endl;
                    }
                }

                for (size_t i = 0 ; i < root->get_input_node_shared_ptr(0)->get_output_size(); ++i) {
                    if (root->get_input_node_shared_ptr(0)->get_output_element_type(i) == ov::element::Type_t::f32) {
                        GPU_DEBUG_TAGGED(TRACE, "dynquan") << root->get_friendly_name() << " turned off: f32 input is not supported" << std::endl;
                        return true;
                    }
                }
                uint64_t adj_group_size = dynamic_quantization_group_size;
                const bool is_wei_i8u8 = cldnn::one_of(root->get_input_element_type(1), {ov::element::i8, ov::element::u8});
                if (ov::intel_gpu::DynamicQuantizeFullyConnected::ShouldUseGs128(is_wei_i8u8, use_gs128_for_int8_per_token, adj_group_size, use_gs128_for_linear_attention)) {
                    adj_group_size = 128;
                }

                const auto& input_shape = root->get_input_partial_shape(0);
                const size_t input_rank = input_shape.size();
                if (input_rank > 3) {
                    GPU_DEBUG_TAGGED(TRACE, "dynquan")
                        << root->get_friendly_name() << " turned off: input rank " << input_rank << " > 3 is not supported" << std::endl;
                    return true;
                }

                auto fc = ov::as_type_ptr<const ov::intel_gpu::op::FullyConnectedCompressed>(root);
                const auto weight_dims = ov::intel_gpu::op::fc_weight_dims(fc->get_input_partial_shape(1), fc->get_weights_layout());
                const size_t innermost_size = weight_dims.K.get_length();
                const size_t simd = 16;
                if (innermost_size < 32 || (innermost_size % (simd * 2) != 0)) {
                    GPU_DEBUG_TAGGED(TRACE, "dynquan") << root->get_friendly_name() << " turned off: K " << innermost_size
                                                       << " is smaller than 32 or not aligned to simd*2 (" << simd * 2 << ")" << std::endl;
                    return true;
                }
                if (root->get_input_element_type(1) == ov::element::u2 &&
                    !ov::intel_gpu::DynamicQuantizeFullyConnected::u2_fc_takes_int8_activations(*fc,
                                                                                                arch,
                                                                                                adj_group_size,
                                                                                                asymmetric_dyn_quant,
                                                                                                dynamic_quantization_threshold)) {
                    GPU_DEBUG_TRACE << root->get_friendly_name() << "  dyn_quan is turned off: no oneDNN int8-activation kernel for this u2 FC" << std::endl;
                    return true;
                }

                // AZP does not support grouped size dyn-quan
                GPU_DEBUG_IF(asymmetric_dyn_quant && (adj_group_size != UINT64_MAX)) {
                    GPU_DEBUG_TAGGED(TRACE, "dynquan")
                        << root->get_friendly_name() << " turned off: asym_dynamic_quantization does not support grouped quantization (group_size "
                        << adj_group_size << ")" << std::endl;
                    return true;
                }

                bool has_wzp = root->get_input_size() > 4;

                if (has_wzp && !cldnn::one_of(root->get_input_element_type(4), {ov::element::i8, ov::element::u8, ov::element::i4, ov::element::u4})) {
                    GPU_DEBUG_TAGGED(TRACE, "dynquan")
                        << root->get_friendly_name() << " turned off: unsupported weight zp type " << root->get_input_element_type(4) << std::endl;
                    return true;
                }

                // A single output feature (N == 1) FC has a matmul too small to amortize
                // the cost of dynamically quantizing its activation
                const auto& n_dim = weight_dims.N;
                if (n_dim.is_static() && n_dim.get_length() == 1) {
                    GPU_DEBUG_TAGGED(TRACE, "dynquan") << root->get_friendly_name()
                                                       << " turned off: N == 1 (activation quantization is unprofitable;"
                                                          " keep weight-only quantization with f16 activation)"
                                                       << std::endl;
                    return true;
                }

                return false;
            });

            const bool model_allows_group_size = dynamic_quantization_group_size_max >= dynamic_quantization_group_size;
            if (!model_allows_group_size) {
                GPU_DEBUG_TAGGED(INFO, "dynquan") << "turned off for all FCs: group_size " << dynamic_quantization_group_size
                                                  << " is larger than dynamic_quantization_group_size_max " << dynamic_quantization_group_size_max << std::endl;
            } else {
                if (dynamic_quantization_group_size == 0) {
                    GPU_DEBUG_TAGGED(INFO, "dynquan") << "turned off for all FCs: dynamic_quantization_group_size is 0" << std::endl;
                }
                manager.register_pass<ov::intel_gpu::DynamicQuantizeFullyConnected>(dynamic_quantization_group_size,
                                                                                    asymmetric_dyn_quant,
                                                                                    precomputed_reduction,
                                                                                    use_gs128_for_int8_per_token,
                                                                                    use_gs128_for_linear_attention,
                                                                                    use_fp4_activations);
                // Deduplicate identical DynamicQuantize nodes sharing same input
                manager.register_pass<ov::pass::SharedOpOptimization>();
            }
        } else {
            GPU_DEBUG_TAGGED(INFO, "dynquan") << "graph pass is not used (no XMX or oneDNN disabled); fully_connected_bf_tiled kernel "
                                              << "quantizes activations internally with group_size " << config.get_dynamic_quantization_group_size()
                                              << std::endl;
        }

        // Remove Pad in front of MaxPool if both the pads_begin and pads_end are zero.
        manager.register_pass<ov::pass::EliminatePad>();

        manager.register_pass<ov::pass::ConstantsReduce>();
        manager.register_pass<ov::pass::MultiScaleDeformableAttnGridSampleFusion>();

        manager.register_pass<ov::intel_gpu::PreserveSingleSelectiveSSMOutput>();
        manager.register_pass<ov::intel_gpu::MarkUniformScatterIndices>();

        // This is supposed to be the last pass to ensure that we don't have name collisions until
        // GPU plugin stops using friendly names for program creation
        manager.register_pass<ov::pass::ResolveNameCollisions>(true);
        GPU_DEBUG_IF(ExecutionConfig::get_verbose() >= 1) {
            manager.register_pass<ov::intel_gpu::PrintModelStatistics>();
        }
        manager.register_pass<ov::pass::Validate>();
        manager.run_passes(func);
    }
#ifdef GPU_DEBUG_CONFIG
    {
        const auto& forced_types = config.get_force_fp32_layer_types();
        const auto& forced_names = config.get_force_fp32_layer_names();

        if (!forced_types.empty() || !forced_names.empty()) {
            ov::pass::Manager fp32_manager;
            fp32_manager.register_pass<ov::intel_gpu::ForceFP32Selective>(forced_types, forced_names);
            fp32_manager.run_passes(func);
        }
    }
#endif
}
}  // namespace ov::intel_gpu
