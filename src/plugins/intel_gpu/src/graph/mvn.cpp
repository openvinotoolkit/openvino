// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <string>

#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
#include "json_object.h"
#include "mvn_inst.h"
#include "ov_ops/dynamic_quantize.hpp"
#include "primitive_type_base.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(mvn)

layout mvn_inst::calc_output_layout(const mvn_node& node, const kernel_impl_params& impl_param) {
    auto output_layouts = calc_output_layouts<ov::PartialShape>(node, impl_param);
    return output_layouts[0];
}

template <typename ShapeType>
std::vector<layout> mvn_inst::calc_output_layouts(const mvn_node& node, const kernel_impl_params& impl_param) {
    auto in_layout = impl_param.get_input_layout(0);
    auto output_type = impl_param.desc->output_data_types[0].value_or(in_layout.data_type);

    // Normalized output is fractional: an i8/u8 output type is only valid via a fused quantize.
    if (impl_param.has_fused_primitives()) {
        auto dq_it = std::find_if(impl_param.fused_desc.begin(), impl_param.fused_desc.end(), [](const cldnn::fused_primitive_desc& f) {
            return f.is_type<dynamic_quantize>();
        });
        if (dq_it != impl_param.fused_desc.end()) {
            OPENVINO_ASSERT(std::addressof(*dq_it) == std::addressof(impl_param.fused_desc.back()), "Dynamic quantize should be the last fused operation!");
            auto dq_attrs = impl_param.fused_desc.back().typed_desc<dynamic_quantize>()->attrs;
            ov::op::internal::DynamicQuantize dq_op;
            dq_op.set_attrs(dq_attrs);
            const auto output_shapes = ov::op::internal::DynamicQuantize::shape_infer(&dq_op, {in_layout.get_partial_shape()});
            std::vector<layout> output_layouts = {
                layout{output_shapes[0], dq_attrs.quantization_dt, in_layout.format},
                layout{output_shapes[1], dq_attrs.scale_dt, in_layout.format}
            };
            if (dq_attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric &&
                dq_attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar) {
                output_layouts.emplace_back(layout{output_shapes[2], dq_attrs.zp_dt, in_layout.format});
            }
            if (dq_attrs.precomputed_reduction) {
                OPENVINO_ASSERT(output_layouts.size() == 2,
                                "Dynamic quantization in MVN is supposed to have 2 outputs before precomputed reduction, but got: ",
                                output_layouts.size());
                output_layouts.emplace_back(layout{output_shapes[2], dq_attrs.precomputed_reduction_dt, in_layout.format});
            }

            if (!cldnn::data_type_traits::is_floating_point(dq_attrs.quantization_dt) &&
                node.is_dynamic() &&
                in_layout.is_static()) {
                const auto& users = node.get_users();
                const bool all_users_fc = !users.empty() && std::all_of(users.begin(), users.end(), [](const program_node* u) {
                    return u->is_type<fully_connected>();
                });
                if (all_users_fc) {
                    size_t input_batch = in_layout.batch();
                    if (in_layout.format == format::bfyx && in_layout.get_partial_shape().size() != 2) {
                        input_batch = in_layout.batch() * in_layout.feature();
                    }
                    if (input_batch > 0 && node.get_program().get_config().get_dynamic_quantization_threshold() >= input_batch) {
                        const auto unfused_dt = dq_it->input_layout.data_type;
                        output_layouts[0] = layout{in_layout.get_partial_shape(), unfused_dt, in_layout.format};
                        for (size_t i = 1; i < output_layouts.size(); ++i) {
                            output_layouts[i].set_partial_shape(ov::PartialShape(ov::Shape(output_shapes[i].size(), 1)));
                        }
                    }
                }
            }
            return output_layouts;
        }
        output_type = impl_param.get_output_element_type();
    } else if (data_type_traits::is_i8_u8(in_layout.data_type)) {
        output_type = data_types::f32;
    }

    return {layout(in_layout.get<ShapeType>(), output_type, in_layout.format)};
}

template std::vector<layout> mvn_inst::calc_output_layouts<ov::PartialShape>(mvn_node const& node,
                                                                             const kernel_impl_params& impl_param);

std::string mvn_inst::to_string(mvn_node const& node) {
    auto node_info = node.desc_to_json();
    auto desc = node.get_primitive();
    auto epsilon = desc->epsilon;
    auto axes = desc->reduction_axes;
    const auto* normalize_variance = desc->normalize_variance ? "true" : "false";
    const auto* eps_inside_sqrt = desc->eps_inside_sqrt ? "true" : "false";
    auto& input = node.input();

    std::stringstream primitive_description;

    json_composite mvn_info;
    mvn_info.add("input id", input.id());
    mvn_info.add("epsilon", epsilon);
    mvn_info.add("reduction axes", std::move(axes));
    mvn_info.add("normalize_variance region", normalize_variance);
    mvn_info.add("eps_inside_sqrt region", eps_inside_sqrt);

    node_info->add("mvn info", mvn_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

mvn_inst::typed_primitive_inst(network& network, mvn_node const& node) : parent(network, node) {}
}  // namespace cldnn
