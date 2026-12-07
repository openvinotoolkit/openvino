// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <string>

#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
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

    std::vector<layout> output_layouts;
    if (impl_param.has_fused_primitives()) {
        auto dq_it = std::find_if(impl_param.fused_desc.begin(), impl_param.fused_desc.end(), [](const cldnn::fused_primitive_desc& f) {
            return f.is_type<dynamic_quantize>();
        });
        if (dq_it != impl_param.fused_desc.end()) {
            OPENVINO_ASSERT(std::addressof(*dq_it) == std::addressof(impl_param.fused_desc.back()), "Dynamic quantize should be the last fused operation!");
            auto dq_attrs = impl_param.fused_desc.back().typed_desc<dynamic_quantize>()->attrs;
            ov::op::internal::DynamicQuantize dq_op;
            dq_op.set_attrs(dq_attrs);
            const auto output_shapes = ov::op::internal::DynamicQuantize::shape_infer(&dq_op, {input_layout.get_partial_shape()});
            output_layouts = {layout{output_shapes[0], dq_attrs.quantization_dt, input_layout.format},
                              layout{output_shapes[1], dq_attrs.scale_dt, input_layout.format}};
            if (dq_attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric &&
                dq_attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar) {
                output_layouts.emplace_back(layout{output_shapes[2], dq_attrs.zp_dt, input_layout.format});
            }
            if (dq_attrs.precomputed_reduction) {
                OPENVINO_ASSERT(output_layouts.size() == 2,
                                "Dynamic quantization in RMS is supposed to have 2 outputs before precomputed reduction, but got: ",
                                output_layouts.size());
                output_layouts.emplace_back(layout{output_shapes[2], dq_attrs.precomputed_reduction_dt, input_layout.format});
            }

            if (!cldnn::data_type_traits::is_floating_point(dq_attrs.quantization_dt) &&
                node.is_dynamic() &&
                input_layout.is_static()) {
                const auto& users = node.get_users();
                const bool all_users_fc = !users.empty() && std::all_of(users.begin(), users.end(), [](const program_node* u) {
                    return u->is_type<fully_connected>();
                });
                if (all_users_fc) {
                    size_t input_batch = input_layout.batch();
                    if (input_layout.format == format::bfyx && input_layout.get_partial_shape().size() != 2) {
                        input_batch = input_layout.batch() * input_layout.feature();
                    }
                    if (input_batch > 0 && node.get_program().get_config().get_dynamic_quantization_threshold() >= input_batch) {
                        const auto unfused_dt = dq_it->input_layout.data_type;
                        output_layouts[0] = layout{input_layout.get_partial_shape(), unfused_dt, input_layout.format};
                        for (size_t i = 1; i < output_layouts.size(); ++i) {
                            output_layouts[i].set_partial_shape(ov::PartialShape(ov::Shape(output_shapes[i].size(), 1)));
                        }
                    }
                }
            }
        } else {
            output_type = impl_param.get_output_element_type();
        }
    }
    if (output_layouts.empty()) {
        output_layouts = {layout(input_layout.get_partial_shape(), output_type, input_layout.format)};
    }

    return output_layouts;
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
