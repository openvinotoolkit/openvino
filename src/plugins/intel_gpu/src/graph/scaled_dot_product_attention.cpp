// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scaled_dot_product_attention_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>
#include <vector>

#include "scaled_dot_product_attention_shape_inference.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "ov_ops/dynamic_quantize.hpp"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(scaled_dot_product_attention)

bool scaled_dot_product_attention_inst::is_int4_kv_cache(const kernel_impl_params& impl_param) {
    const auto kv_cache_dt = impl_param.get_program().get_config().get_kv_cache_precision();
    const auto prim = impl_param.typed_desc<scaled_dot_product_attention>();
    return ov::element::Type(kv_cache_dt).bitwidth() == 4 || ov::element::Type(prim->quantization_attributes.quantization_dt).bitwidth() == 4;
}

layout scaled_dot_product_attention_inst::calc_output_layout(scaled_dot_product_attention_node const& /* node */,
                                                             kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<scaled_dot_product_attention>();
    auto transpose_shape = [](const ov::PartialShape& shape, const std::vector<int64_t>& order) {
        if (order.empty()) {
            return shape;
        }

        auto shape_transposed = ov::PartialShape(shape);
        auto rank_diff = shape.size() - order.size();

        for (size_t i = 0; i < order.size(); i++) {
            size_t idx = static_cast<size_t>(order[i]);
            shape_transposed[i + rank_diff] = shape[idx + rank_diff];
        }

        return shape_transposed;
    };

    auto input0_layout = impl_param.get_input_layout(0);
    auto input1_layout = impl_param.get_input_layout(1);
    auto input2_layout = impl_param.get_input_layout(2);

    auto default_out_dt = data_type_traits::is_floating_point(input0_layout.data_type) ? input0_layout.data_type : data_types::f32;
    auto output_type = desc->output_data_types[0].value_or(default_out_dt);
    auto output_format = input0_layout.format;
    auto q_shape = transpose_shape(input0_layout.get_partial_shape(),
                                desc->input_q_transpose_order);
    auto output_shape = q_shape;
    auto v_shape = transpose_shape(input2_layout.get_partial_shape(),
                                desc->input_v_transpose_order);
    output_shape[output_shape.size() - 1] = v_shape[v_shape.size() - 1];

    // The batch dim is numpy-broadcast across Q, K and V.
    auto k_shape = transpose_shape(input1_layout.get_partial_shape(), desc->input_k_transpose_order);
    if (k_shape.rank() == q_shape.rank() && v_shape.rank() == q_shape.rank()) {
        const bool batch_compatible = ov::Dimension::broadcast_merge(output_shape[0], output_shape[0], k_shape[0]) &&
                                      ov::Dimension::broadcast_merge(output_shape[0], output_shape[0], v_shape[0]);
        OPENVINO_ASSERT(batch_compatible, "[GPU] SDPA: Q/K/V batch sizes cannot be broadcast");
    }

    output_shape = transpose_shape(output_shape, desc->output_transpose_order);

    return { layout{output_shape, output_type, output_format, desc->output_paddings[0]} };
}

template<typename ShapeType>
std::vector<layout> scaled_dot_product_attention_inst::calc_output_layouts(scaled_dot_product_attention_node const& /*node*/,
                                                                           const kernel_impl_params& impl_param) {
    auto prim = impl_param.typed_desc<scaled_dot_product_attention>();
    const auto& input0_layout = impl_param.get_input_layout(0);

    auto default_out_dt = data_type_traits::is_floating_point(input0_layout.data_type) ? input0_layout.data_type : data_types::f32;
    auto output_type = prim->output_data_types[0].value_or(default_out_dt);

    if (impl_param.has_fused_primitives()) {
        output_type = impl_param.get_output_element_type();
    }

    ov::intel_gpu::op::SDPA op;

    std::vector<ShapeType> input_shapes;
    for (size_t i = 0; i < impl_param.input_layouts.size(); i++) {
        input_shapes.push_back(impl_param.get_input_layout(i).get<ShapeType>());
    }

    // For INT4 KV-cache, restore logical head size from query for shape inference: on the stored axis that the input's
    // transpose order makes the head (axis 2 of a [B, H, head size / 2, S] V with order {0, 1, 3, 2}).
    if (prim->is_kv_compressed && scaled_dot_product_attention_inst::is_int4_kv_cache(impl_param) && input_shapes.size() >= 3) {
        const auto head_axis = [](const ShapeType& shape, const std::vector<int64_t>& order) {
            const size_t last = shape.size() - 1;
            return order.size() > 1 && order.size() <= shape.size() ? static_cast<size_t>(order.back()) + (shape.size() - order.size()) : last;
        };
        const auto q_head_size = input_shapes[0][head_axis(input_shapes[0], prim->input_q_transpose_order)];
        input_shapes[1][head_axis(input_shapes[1], prim->input_k_transpose_order)] = q_head_size;
        input_shapes[2][head_axis(input_shapes[2], prim->input_v_transpose_order)] = q_head_size;
    }

    std::vector<ShapeType> output_shapes = ov::intel_gpu::op::shape_infer(&op,
                                                                          input_shapes,
                                                                          prim->input_q_transpose_order,
                                                                          prim->input_k_transpose_order,
                                                                          prim->input_v_transpose_order,
                                                                          prim->output_transpose_order);

    cldnn::format output_format = input0_layout.format;

    return { layout{output_shapes[0], output_type, output_format, prim->output_paddings[0]} };
}

template std::vector<layout> scaled_dot_product_attention_inst::calc_output_layouts<ov::PartialShape>(scaled_dot_product_attention_node const& node,
                                                                                                      const kernel_impl_params& impl_param);

std::string scaled_dot_product_attention_inst::to_string(scaled_dot_product_attention_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();
    auto& input = node.input();

    std::stringstream primitive_description;

    json_composite scaled_dot_product_attention_info;
    scaled_dot_product_attention_info.add("input id", input.id());
    scaled_dot_product_attention_info.add("is_causal", desc->is_causal);
    scaled_dot_product_attention_info.add("is_kv_compressed", desc->is_kv_compressed);
    scaled_dot_product_attention_info.add("output_storage_type", static_cast<int>(node.get_primitive()->quantization_attributes.output_storage_type));
    scaled_dot_product_attention_info.add("group_size", desc->quantization_attributes.group_sizes);
    scaled_dot_product_attention_info.add("quantization_type", static_cast<int>(node.get_primitive()->quantization_attributes.quantization_type));
    scaled_dot_product_attention_info.add("quantization_dt", desc->quantization_attributes.quantization_dt);
    scaled_dot_product_attention_info.add("scale_dt", desc->quantization_attributes.scale_dt);
    scaled_dot_product_attention_info.add("zp_dt", desc->quantization_attributes.zp_dt);
    scaled_dot_product_attention_info.add("indirect_axis", desc->indirect_axis);
    scaled_dot_product_attention_info.add("has_attn_mask_input", desc->has_attn_mask_input);
    scaled_dot_product_attention_info.add("has_scale_input", desc->has_scale_input);
    scaled_dot_product_attention_info.add("input_q_transpose_order", desc->input_q_transpose_order);
    scaled_dot_product_attention_info.add("input_k_transpose_order", desc->input_k_transpose_order);
    scaled_dot_product_attention_info.add("input_v_transpose_order", desc->input_v_transpose_order);
    scaled_dot_product_attention_info.add("output_transpose_order", desc->output_transpose_order);

    node_info->add("scaled_dot_product_attention_info", scaled_dot_product_attention_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

scaled_dot_product_attention_inst::typed_primitive_inst(network& network, scaled_dot_product_attention_node const& node)
    : parent(network, node) {}

}  // namespace cldnn
