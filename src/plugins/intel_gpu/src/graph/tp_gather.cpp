// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef ENABLE_MP

#include "tp_gather_inst.h"
#include "primitive_type_base.h"
#include "json_object.h"
#include "tp_gather_shape_inference.hpp"

#include <string>

namespace cldnn {

GPU_DEFINE_PRIMITIVE_TYPE_ID(tp_gather)

template <typename ShapeType>
std::vector<layout> tp_gather_inst::calc_output_layouts(const tp_gather_node& node, const kernel_impl_params& impl_param) {
    auto desc = impl_param.typed_desc<tp_gather>();
    auto input_layout = impl_param.get_input_layout();

    ov::op::internal::TPGather op;
    op.set_friendly_name(desc->id);
    op.set_group_rank(desc->rank);
    op.set_group_size(desc->world_size);
    op.set_axis(desc->axis);
    std::vector<ShapeType> input_shapes = {input_layout.get<ShapeType>()};
    std::vector<ShapeType> output_shapes = ov::op::internal::shape_infer(&op, input_shapes);
    return {layout{output_shapes[0], input_layout.data_type, input_layout.format}};
}

template std::vector<layout>
tp_gather_inst::calc_output_layouts<ov::PartialShape>(const tp_gather_node& node, const kernel_impl_params& impl_param);

layout tp_gather_inst::calc_output_layout(const tp_gather_node& node, const kernel_impl_params& impl_param) {
    return calc_output_layouts<ov::PartialShape>(node, impl_param)[0];
}

std::string tp_gather_inst::to_string(const tp_gather_node& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    json_composite tp_info;
    tp_info.add("collective_id", desc->collective_id);
    tp_info.add("rank", desc->rank);
    tp_info.add("world_size", desc->world_size);
    tp_info.add("axis", desc->axis);

    node_info->add("tp_gather params", tp_info);
    std::stringstream primitive_description;
    node_info->dump(primitive_description);
    return primitive_description.str();
}

tp_gather_inst::typed_primitive_inst(network& network, const tp_gather_node& node)
    : parent(network, node) {}

}  // namespace cldnn

#endif  // ENABLE_MP
