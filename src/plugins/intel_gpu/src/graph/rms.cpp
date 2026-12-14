// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <string>

#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
#include "intel_gpu/op/fc_weights_layout.hpp"
#include "json_object.h"
#include "ov_ops/dynamic_quantize.hpp"
#include "primitive_type_base.h"
#include "reshape_inst.h"
#include "rms_inst.h"
#include "shape_of_inst.h"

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
                node.is_dynamic() && input_layout.is_static()) {
                const auto& input_shape = input_layout.get_partial_shape();
                const size_t data_size =
                    (input_shape.rank().is_static() && input_shape.size() > 0 && input_shape.rbegin()->is_static())
                        ? static_cast<size_t>(input_shape.rbegin()->get_length())
                        : 0;
                const auto& users = node.get_users();
                bool has_port0_user = false;
                bool all_port0_users_fc = true;
                bool has_reshape_fc_user = false;
                size_t rows_per_token = 1;
                bool rows_per_token_set = false;
                for (const auto* user : users) {
                    bool consumes_port0 = false;
                    for (const auto& dependency : user->get_dependencies()) {
                        if (dependency.first == &node && dependency.second == 0) {
                            consumes_port0 = true;
                            break;
                        }
                    }
                    if (!consumes_port0 || user->is_type<shape_of>()) {
                        continue;
                    }
                    has_port0_user = true;
                    size_t user_rows_per_token = 1;
                    if (user->is_type<fully_connected>()) {
                        user_rows_per_token = 1;
                    } else if (user->is_type<reshape>() && user->get_users().size() == 1 &&
                               user->get_users().front()->is_type<fully_connected>()) {
                        has_reshape_fc_user = true;
                        const auto& fc_node = user->get_users().front()->as<fully_connected>();
                        size_t fc_input_width = 0;
                        const auto& fc_input_shape = fc_node.get_input_layout(0).get_partial_shape();
                        if (fc_input_shape.rank().is_static() && fc_input_shape.size() >= 2 && fc_input_shape.rbegin()->is_static()) {
                            fc_input_width = static_cast<size_t>(fc_input_shape.rbegin()->get_length());
                        } else if (fc_node.get_dependencies().size() > 1) {
                            const auto width = ov::intel_gpu::op::fc_weight_dims(
                                fc_node.get_input_layout(1).get_partial_shape(), fc_node.get_primitive()->weights_layout).K;
                            if (width.is_static()) {
                                fc_input_width = static_cast<size_t>(width.get_length());
                            }
                        }
                        if (data_size > 0 && fc_input_width > data_size && (fc_input_width % data_size) == 0) {
                            user_rows_per_token = fc_input_width / data_size;
                        }
                    } else {
                        all_port0_users_fc = false;
                        break;
                    }
                    if (!rows_per_token_set) {
                        rows_per_token = user_rows_per_token;
                        rows_per_token_set = true;
                    } else if (rows_per_token != user_rows_per_token) {
                        all_port0_users_fc = false;
                        break;
                    }
                }
                if (has_port0_user && all_port0_users_fc) {
                    size_t input_batch = input_layout.batch();
                    if (input_layout.format == format::bfyx && input_shape.size() != 2) {
                        input_batch = input_layout.batch() * input_layout.feature();
                    }
                    const size_t threshold = node.get_program().get_config().get_dynamic_quantization_threshold();
                    if (input_batch > 0 && threshold * rows_per_token >= input_batch) {
                        const auto unfused_type = dq_it->input_layout.data_type;
                        output_layouts[0] = layout{input_shape, unfused_type, input_layout.format};
                        size_t skipped_rows = 1;
                        if (has_reshape_fc_user) {
                            bool port1_reshape_has_pattern = false;
                            for (const auto* user : users) {
                                if (!user->is_type<reshape>()) {
                                    continue;
                                }
                                for (const auto& dependency : user->get_dependencies()) {
                                    if (dependency.first == &node && dependency.second == 1) {
                                        port1_reshape_has_pattern = !user->as<reshape>().get_primitive()->output_pattern.empty();
                                        break;
                                    }
                                }
                            }
                            skipped_rows = port1_reshape_has_pattern
                                               ? rows_per_token
                                               : ((rows_per_token > 0 && input_batch % rows_per_token == 0)
                                                      ? input_batch / rows_per_token
                                                      : 1);
                        }
                        for (size_t idx = 1; idx < output_layouts.size(); ++idx) {
                            ov::Shape skipped_shape(output_shapes[idx].size(), 1);
                            if (!skipped_shape.empty()) {
                                skipped_shape[0] = skipped_rows;
                            }
                            output_layouts[idx].set_partial_shape(ov::PartialShape(skipped_shape));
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
    if (desc->emit_residual_sum) {
        output_layouts.emplace_back(layout(input_layout.get_partial_shape(), input_layout.data_type, input_layout.format));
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
    rms_info.add("has_residual_input", desc->has_residual_input);
    rms_info.add("emit_residual_sum", desc->emit_residual_sum);

    node_info->add("rms_info", rms_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

rms_inst::typed_primitive_inst(network& network, rms_node const& node) : parent(network, node) {}

}  // namespace cldnn
