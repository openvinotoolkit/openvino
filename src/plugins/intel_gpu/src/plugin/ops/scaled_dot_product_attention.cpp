// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"

#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/op/indirect_sdpa.hpp"

#include "openvino/op/constant.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"

#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "intel_gpu/primitives/reshape.hpp"

namespace ov {
namespace op {
namespace internal {
using SDPA = ov::intel_gpu::op::SDPA;
using IndirectSDPA = ov::intel_gpu::op::IndirectSDPA;
}  // namespace internal
}  // namespace op
}  // namespace ov

namespace ov::intel_gpu {

constexpr size_t value_idx = cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::VALUE;
constexpr size_t mask_idx = cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::ATTN_MASK;
constexpr size_t scale_idx = cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::SCALE;
constexpr size_t sink_idx = cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::SINK;
constexpr size_t cnt_inputs_with_qkv = value_idx + 1;
constexpr size_t cnt_inputs_with_mask = mask_idx + 1;
constexpr size_t cnt_inputs_with_scale = scale_idx + 1;
constexpr size_t cnt_inputs_with_sink = sink_idx + 1;

static std::shared_ptr<ov::op::v0::Constant> GetScalarConstInput(const std::shared_ptr<ov::op::Op>& op, size_t idx) {
    std::shared_ptr<ov::op::v0::Constant> constOp = nullptr;
    if (op->get_input_size() > idx && !op->get_input_partial_shape(idx).is_dynamic() && ov::shape_size(op->get_input_shape(idx)) == 1) {
        constOp = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(idx));
    }
    return constOp;
}

static void ReshapeInput(ProgramBuilder& p, const std::shared_ptr<ov::op::Op>& op, std::vector<cldnn::input_info>& inputs) {
    if (!p.use_new_shape_infer()) {
        auto layer_name = layer_type_name_ID(op);
        auto output_pshape = op->get_output_partial_shape(0);
        auto output_rank = output_pshape.size() < 4 ? 4 : output_pshape.size();

        for (size_t idx = 0; idx < op->get_input_size(); ++idx) {
            if (op->get_input_partial_shape(idx).rank().get_length() < 4) {
                auto &input = inputs[idx];
                auto input_pshape = op->get_input_partial_shape(idx);
                auto input_rank = input_pshape.size();

                auto input_shape = op->get_input_shape(idx);
                input_shape.insert(input_shape.begin(), output_rank - input_rank, 1UL);

                auto target_input_shape = tensor_from_dims(input_shape);
                auto input_reshape_name = layer_name + "_input_" + std::to_string(idx) + "_reshape";
                auto input_reshape_prim = cldnn::reshape(input_reshape_name, input, target_input_shape);
                p.add_primitive(*op, input_reshape_prim);
                input.pid = input_reshape_name;
            }
        }
    }
}

static void GetNewOrder(ProgramBuilder&p, const std::shared_ptr<ov::op::internal::SDPA>& op, std::vector<std::vector<int64_t>>& transpose_orders) {
    transpose_orders[0] = op->get_input0_transpose_order();
    transpose_orders[1] = op->get_input1_transpose_order();
    transpose_orders[2] = op->get_input2_transpose_order();
    transpose_orders[3] = op->get_output_transpose_order();

    if (!p.use_new_shape_infer() && op->get_input_partial_shape(0).rank().get_length() < 4) {
        for (auto &order : transpose_orders) {
            for (auto &dim : order) ++dim;
            order.insert(order.begin(), 0);
        }
    }
}

static void CreateScaledDotProductAttentionOp(ProgramBuilder& p, const std::shared_ptr<ov::op::v13::ScaledDotProductAttention>& op) {
    // if transpose fusion is disabled, this is used

    validate_inputs_count(op, {cnt_inputs_with_qkv, cnt_inputs_with_mask, cnt_inputs_with_scale, cnt_inputs_with_sink});
    auto inputs = p.GetInputInfo(op);
    auto layerName = layer_type_name_ID(op);

    auto scalar_scale = GetScalarConstInput(op, scale_idx);
    auto scalar_attn_mask = GetScalarConstInput(op, mask_idx);

    ReshapeInput(p, op, inputs);

    bool is_causal = op->get_causal();
    auto order = ov::op::internal::SDPA::default_order(op->get_output_partial_shape(0).size());
    auto sdpa_prim = cldnn::scaled_dot_product_attention(layerName,
                                                         inputs,
                                                         is_causal,
                                                         -1,
                                                         order,
                                                         order,
                                                         order,
                                                         order);

    if (scalar_scale) {
        sdpa_prim.scale_val = scalar_scale->cast_vector<float>()[0];
    }

    if (scalar_attn_mask) {
        sdpa_prim.attn_mask_val = scalar_attn_mask->cast_vector<float>()[0];
    }

    p.add_primitive(*op, sdpa_prim);
}

static void CreateSDPAOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::SDPA>& op) {
    auto inputs = p.GetInputInfo(op);
    auto layerName = layer_type_name_ID(op);

    auto scalar_scale = GetScalarConstInput(op, scale_idx);
    auto scalar_attn_mask = GetScalarConstInput(op, mask_idx);

    ReshapeInput(p, op, inputs);

    std::vector<std::vector<int64_t>> transpose_orders(4);
    GetNewOrder(p, op, transpose_orders);

    bool is_causal = op->get_causal();
    int64_t indirect_axis = -1;

    // When the KV cache is compressed (int8/int4), the op carries extra scale (and, for asymmetric
    // quantization, zero-point) inputs after the data inputs. Account for them in the input-count
    // validation and forward the quantization attributes to the primitive so the kernel dequantizes
    // the cache on the fly. get_compression_inputs_num() is 0 for the non-compressed path.
    const auto compression_inputs = op->get_compression_inputs_num();
    validate_inputs_count(op, {cnt_inputs_with_qkv + compression_inputs,
                               cnt_inputs_with_mask + compression_inputs,
                               cnt_inputs_with_scale + compression_inputs,
                               cnt_inputs_with_sink + compression_inputs});

    auto sdpa_prim = cldnn::scaled_dot_product_attention(layerName,
                                                         inputs,
                                                         is_causal,
                                                         indirect_axis,
                                                         transpose_orders[0],
                                                         transpose_orders[1],
                                                         transpose_orders[2],
                                                         transpose_orders[3],
                                                         op->get_quantization_attrs(),
                                                         op->get_kv_compressed(),
                                                         op->get_causal_mask_alignment() ==
                                                             op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
    sdpa_prim.sliding_window = op->get_sliding_window_size();

    if (scalar_scale) {
        sdpa_prim.scale_val = scalar_scale->cast_vector<float>()[0];
    }

    if (scalar_attn_mask) {
        sdpa_prim.attn_mask_val = scalar_attn_mask->cast_vector<float>()[0];
    }

    p.add_primitive(*op, sdpa_prim);
}

static void CreateIndirectSDPAOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::IndirectSDPA>& op) {
    auto inputs = p.GetInputInfo(op);
    auto layerName = layer_type_name_ID(op);

    auto scalar_scale = GetScalarConstInput(op, scale_idx);
    auto scalar_attn_mask = GetScalarConstInput(op, mask_idx);

    ReshapeInput(p, op, inputs);

    std::vector<std::vector<int64_t>> transpose_orders(4);
    GetNewOrder(p, op, transpose_orders);

    bool is_causal = op->get_causal();
    const auto compression_inputs = op->get_compression_inputs_num();
    validate_inputs_count(op,
                          {cnt_inputs_with_mask + compression_inputs,
                           cnt_inputs_with_scale + compression_inputs,
                           cnt_inputs_with_sink + compression_inputs,
                           cnt_inputs_with_sink + 1 + compression_inputs});

    int64_t indirect_axis = op->get_indirect_axis();
    auto sdpa_prim = cldnn::scaled_dot_product_attention(layerName,
                                                         inputs,
                                                         is_causal,
                                                         indirect_axis,
                                                         transpose_orders[0],
                                                         transpose_orders[1],
                                                         transpose_orders[2],
                                                         transpose_orders[3],
                                                         op->get_quantization_attrs(),
                                                         op->get_kv_compressed(),
                                                         op->get_causal_mask_alignment() == op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
    sdpa_prim.sliding_window = op->get_sliding_window_size();
    if (scalar_scale) {
        sdpa_prim.scale_val = scalar_scale->cast_vector<float>()[0];
    }

    if (scalar_attn_mask) {
        sdpa_prim.attn_mask_val = scalar_attn_mask->cast_vector<float>()[0];
    }

    p.add_primitive(*op, sdpa_prim);
}

REGISTER_FACTORY_IMPL(internal, SDPA);
REGISTER_FACTORY_IMPL(internal, IndirectSDPA);
REGISTER_FACTORY_IMPL(v13, ScaledDotProductAttention);

}  // namespace ov::intel_gpu
