// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>

#include "dynamic_quantize_inst.h"
#include "json_object.h"
#include "ov_ops/dynamic_quantize.hpp"
#include "primitive_type_base.h"
#include "rms_inst.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(rms);

template <typename ShapeType>
std::vector<layout> rms_inst::calc_output_layouts(rms_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<rms>();
    auto input_layout = impl_param.get_input_layout();
    auto output_type = desc->output_data_types[0].value_or(input_layout.data_type);

    if (impl_param.has_fused_primitives()) {
        if (const auto dq_layouts = get_fused_dynamic_quantize_output_layouts(impl_param, input_layout)) {
            return *dq_layouts;
        }
        output_type = impl_param.get_output_element_type();
    }

    return {layout(input_layout.get_partial_shape(), output_type, input_layout.format)};
}

template std::vector<layout> rms_inst::calc_output_layouts<ov::PartialShape>(
    rms_node const& node,
    const kernel_impl_params& impl_param);

layout rms_inst::calc_output_layout(rms_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<rms>();
    auto input_layout = impl_param.get_input_layout();
    auto output_type = desc->output_data_types[0].value_or(input_layout.data_type);

    if (impl_param.has_fused_primitives()) {
        output_type = impl_param.get_output_element_type();
    }

    return layout(output_type, input_layout.format, input_layout.get_tensor());
}

std::string rms_inst::to_string(rms_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite rms_info;
    rms_info.add("input_id", node.input(0).id());
    rms_info.add("epsilon", desc->epsilon);

    node_info->add("rms_info", rms_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

rms_inst::typed_primitive_inst(network& network, rms_node const& node) : parent(network, node) {}

}  // namespace cldnn
