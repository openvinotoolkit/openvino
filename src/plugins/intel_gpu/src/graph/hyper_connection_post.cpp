// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <vector>

#include "gated_residual_shape_inference.hpp"
#include "hyper_connection_post_inst.h"
#include "json_object.h"
#include "openvino/op/gated_residual.hpp"
#include "primitive_type_base.h"
#include "to_string_utils.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(hyper_connection_post)

layout hyper_connection_post_inst::calc_output_layout(const hyper_connection_post_node& node, const kernel_impl_params& impl_param) {
    return calc_output_layouts<ov::PartialShape>(node, impl_param)[0];
}

template <typename ShapeType>
std::vector<layout> hyper_connection_post_inst::calc_output_layouts(const hyper_connection_post_node& /*node*/, const kernel_impl_params& impl_param) {
    const auto desc = impl_param.typed_desc<hyper_connection_post>();
    OPENVINO_ASSERT(impl_param.input_layouts.size() == 4, "[GPU] hyper_connection_post expects 4 inputs");
    OPENVINO_ASSERT(desc->n_streams > 0 && desc->hidden_size > 0, "[GPU] hyper_connection_post expects positive C and D");

    // The core op validates every input shape, also at runtime when the inputs are dynamic: the kernel indexes all
    // four inputs and the output with the same row count, C and D.
    using GatedResidual = ov::op::internal::GatedResidual;
    GatedResidual op;
    GatedResidual::Config config;
    config.kind = GatedResidual::Kind::MANIFOLD;
    config.mode = GatedResidual::Mode::WRITE;
    config.hc_count = static_cast<size_t>(desc->n_streams);
    config.hidden_size = static_cast<size_t>(desc->hidden_size);
    op.set_config(config);

    // The primitive takes y first; the core op takes the residual first.
    using Input = GatedResidual::ManifoldWriteInput;
    std::vector<ShapeType> input_shapes(4);
    input_shapes[Input::SUBLAYER_Y] = impl_param.get_input_layout(0).get<ShapeType>();
    input_shapes[Input::RESIDUAL] = impl_param.get_input_layout(1).get<ShapeType>();
    input_shapes[Input::POST] = impl_param.get_input_layout(2).get<ShapeType>();
    input_shapes[Input::COMB] = impl_param.get_input_layout(3).get<ShapeType>();
    const auto output_shapes = ov::op::internal::shape_infer(&op, input_shapes);

    const auto& res = impl_param.get_input_layout(1);
    const auto& out_shape = output_shapes[0];
    const auto out_format = out_shape.rank().is_static() ? format::get_default_format(out_shape.size()) : res.format;
    return {layout{out_shape, res.data_type, out_format}};
}

template std::vector<layout> hyper_connection_post_inst::calc_output_layouts<ov::PartialShape>(const hyper_connection_post_node& node,
                                                                                               const kernel_impl_params& impl_param);

std::string hyper_connection_post_inst::to_string(const hyper_connection_post_node& node) {
    auto node_info = node.desc_to_json();
    std::stringstream primitive_description;
    json_composite info;
    info.add("y", node.input(0).id());
    info.add("residual", node.input(1).id());
    info.add("n_streams", node.get_primitive()->n_streams);
    info.add("hidden_size", node.get_primitive()->hidden_size);
    node_info->add("hyper_connection_post_info", info);
    node_info->dump(primitive_description);
    return primitive_description.str();
}

hyper_connection_post_inst::typed_primitive_inst(network& network, const hyper_connection_post_node& node) : parent(network, node) {}
}  // namespace cldnn
