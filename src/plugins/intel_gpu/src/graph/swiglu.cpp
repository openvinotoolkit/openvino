// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/glu.hpp"
#include "intel_gpu/op/swiglu_with_clamp.hpp"
#include "dynamic_quantize_inst.h"
#include "glu_shape_inference.hpp"
#include "swiglu_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(swiglu);

layout swiglu_inst::calc_output_layout(swiglu_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<swiglu>();
    auto input_layout = impl_param.get_input_layout();
    auto output_type = impl_param.desc->output_data_types[0].value_or(input_layout.data_type);
    auto output_format = input_layout.format;

    if (impl_param.has_fused_primitives()) {
        output_type = impl_param.get_output_element_type();
    }

    return layout(output_type, output_format, desc->output_size);
}

template<typename ShapeType>
std::vector<layout> swiglu_inst::calc_output_layouts(swiglu_node const& /*node*/, const kernel_impl_params& impl_param) {
    auto desc = impl_param.typed_desc<swiglu>();
    auto input_layout = impl_param.get_input_layout();
    auto output_type = impl_param.desc->output_data_types[0].value_or(input_layout.data_type);
    auto output_format = input_layout.format;
    std::vector<ShapeType> input_shapes = {impl_param.get_input_layout(0).get<ShapeType>()};

    layout out_layout;
    if (desc->clamp_max != std::numeric_limits<float>::max() || desc->clamp_min != std::numeric_limits<float>::lowest()) {
        std::vector<ov::PartialShape> clamp_input_shapes = {impl_param.get_input_layout(0).get_partial_shape()};
        ov::intel_gpu::op::SwiGluWithClamp op;
        op.set_glu_stride(desc->glu_stride);
        op.set_axis(desc->axis);
        std::vector<ov::PartialShape> output_shapes = shape_infer(&op, clamp_input_shapes);
        out_layout = layout(output_shapes[0], output_type, output_format);
    } else {
        ov::op::internal::GLU op;
        op.set_axis(desc->axis);
        op.set_split_lengths(desc->glu_stride);

        std::vector<ShapeType> output_shapes = shape_infer(&op, input_shapes);
        out_layout = layout(output_shapes[0], output_type, output_format);
    }

    if (impl_param.has_fused_primitives()) {
        if (const auto dq_layouts = get_fused_dynamic_quantize_output_layouts(impl_param, out_layout)) {
            return *dq_layouts;
        }
        out_layout.data_type = impl_param.get_output_element_type();
    }

    return {out_layout};
}

template std::vector<layout> swiglu_inst::calc_output_layouts<ov::PartialShape>(swiglu_node const& node,
                                                                                const kernel_impl_params& impl_param);

std::string swiglu_inst::to_string(swiglu_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();
    auto& input = node.input();

    std::stringstream primitive_description;

    json_composite swiglu_info;
    swiglu_info.add("input_id", input.id());
    swiglu_info.add("axis", desc->axis);
    swiglu_info.add("glu_stride", desc->glu_stride);
    swiglu_info.add("gate_idx", desc->gate_idx);
    swiglu_info.add("swish_beta", desc->swish_beta);
    swiglu_info.add("up_add_val", desc->up_add_val);
    swiglu_info.add("scale_factor", desc->scale_factor);
    if (desc->clamp_max != std::numeric_limits<float>::max()) {
        swiglu_info.add("clamp_max", desc->clamp_max);
    }
    if (desc->clamp_min != std::numeric_limits<float>::lowest()) {
        swiglu_info.add("clamp_min", desc->clamp_min);
    }

    node_info->add("swiglu_info", swiglu_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

swiglu_inst::typed_primitive_inst(network& network, swiglu_node const& node) : parent(network, node) {}

}  // namespace cldnn
