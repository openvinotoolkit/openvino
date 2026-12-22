// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <vector>

#include "gated_residual_shape_inference.hpp"
#include "hyper_connection_pre_inst.h"
#include "json_object.h"
#include "openvino/op/gated_residual.hpp"
#include "primitive_type_base.h"
#include "to_string_utils.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(hyper_connection_pre)

layout hyper_connection_pre_inst::calc_output_layout(const hyper_connection_pre_node& node, const kernel_impl_params& impl_param) {
    return calc_output_layouts<ov::PartialShape>(node, impl_param)[0];
}

template <typename ShapeType>
std::vector<layout> hyper_connection_pre_inst::calc_output_layouts(const hyper_connection_pre_node& /*node*/, const kernel_impl_params& impl_param) {
    const auto& desc = impl_param.typed_desc<hyper_connection_pre>();
    const bool has_unfolded_inputs = impl_param.input_layouts.size() == 6;
    OPENVINO_ASSERT(impl_param.input_layouts.size() == 4 || has_unfolded_inputs,
                    "[GPU] hyper_connection_pre expects four kernel inputs and optionally the original gain and fn");
    OPENVINO_ASSERT(desc->n_streams == 4 && desc->hidden_size > 0, "[GPU] hyper_connection_pre expects C=4 and D>0");
    using GatedResidual = ov::op::internal::GatedResidual;
    GatedResidual op;
    GatedResidual::Config config;
    config.kind = GatedResidual::Kind::MANIFOLD;
    config.mode = GatedResidual::Mode::READ;
    config.hc_count = static_cast<size_t>(desc->n_streams);
    config.hidden_size = static_cast<size_t>(desc->hidden_size);
    config.produce_write_gate = true;
    op.set_config(config);

    // The gain has already been folded into fn. Validate concrete layouts again for dynamic inputs.
    using Input = GatedResidual::ManifoldReadInput;
    std::vector<ShapeType> shapes(5);
    shapes[Input::RESIDUAL] = impl_param.get_input_layout(0).get<ShapeType>();
    shapes[Input::NORM_WEIGHT] = ShapeType{static_cast<ov::Dimension::value_type>(config.hc_count * config.hidden_size)};
    shapes[Input::FN] = impl_param.get_input_layout(1).get<ShapeType>();
    shapes[Input::SCALE] = impl_param.get_input_layout(2).get<ShapeType>();
    shapes[Input::BASE] = impl_param.get_input_layout(3).get<ShapeType>();
    if (has_unfolded_inputs) {
        auto original = shapes;
        original[Input::NORM_WEIGHT] = impl_param.get_input_layout(4).get<ShapeType>();
        original[Input::FN] = impl_param.get_input_layout(5).get<ShapeType>();
        ov::op::internal::shape_infer(&op, original);
    }
    const auto outputs = ov::op::internal::shape_infer(&op, shapes);
    std::vector<layout> result;
    for (const auto& shape : outputs) {
        OPENVINO_ASSERT(shape.rank().is_static(), "[GPU] hyper_connection_pre requires a static rank");
        result.emplace_back(shape, impl_param.get_input_layout(0).data_type, format::get_default_format(shape.size()));
    }
    return result;
}

template std::vector<layout> hyper_connection_pre_inst::calc_output_layouts<ov::PartialShape>(const hyper_connection_pre_node& node,
                                                                                              const kernel_impl_params& impl_param);

std::string hyper_connection_pre_inst::to_string(const hyper_connection_pre_node& node) {
    auto node_info = node.desc_to_json();
    auto desc = node.get_primitive();
    std::stringstream primitive_description;
    json_composite info;
    info.add("residual", node.input(0).id());
    info.add("n_streams", desc->n_streams);
    info.add("hidden_size", desc->hidden_size);
    info.add("sinkhorn_iterations", desc->sinkhorn_iterations);
    info.add("eps", desc->eps);
    info.add("rms_eps", desc->rms_eps);
    node_info->add("hyper_connection_pre_info", info);
    node_info->dump(primitive_description);
    return primitive_description.str();
}

hyper_connection_pre_inst::typed_primitive_inst(network& network, const hyper_connection_pre_node& node) : parent(network, node) {}
}  // namespace cldnn
