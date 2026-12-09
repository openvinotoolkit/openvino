// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "activation_inst.h"
#include "batch_to_space_inst.h"
#include "broadcast_inst.h"
#include "condition_inst.h"
#include "crop_inst.h"
#include "cum_sum_inst.h"
#include "depth_to_space_inst.h"
#include "dynamic_quantize_inst.h"
#include "eltwise_inst.h"
#include "embedding_bag_inst.h"
#include "extract_image_patches_inst.h"
#include "fully_connected_inst.h"
#include "gather_elements_inst.h"
#include "gather_inst.h"
#include "gather_matmul_inst.h"
#include "gather_nd_inst.h"
#include "gemm_inst.h"
#include "group_normalization_inst.h"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "loop_inst.h"
#include "lora_inst.h"
#include "lrn_inst.h"
#include "mvn_inst.h"
#include "normalize_inst.h"
#include "pass_manager.h"
#include "permute_inst.h"
#include "pooling_inst.h"
#include "program_helpers.h"
#include "proposal_inst.h"
#include "quantize_inst.h"
#include "reduce_inst.h"
#include "reorder_inst.h"
#include "resample_inst.h"
#include "reshape_inst.h"
#include "reverse_sequence_inst.h"
#include "rms_inst.h"
#include "roi_pooling_inst.h"
#include "scatter_elements_update_inst.h"
#include "scatter_nd_update_inst.h"
#include "scatter_update_inst.h"
#include "shape_of_inst.h"
#include "shuffle_channels_inst.h"
#include "softmax_inst.h"
#include "space_to_batch_inst.h"
#include "space_to_depth_inst.h"
#include "strided_slice_inst.h"
#include "swiglu_inst.h"
#include "registry/registry.hpp"
#ifdef ENABLE_ONEDNN_FOR_GPU
#include <impls/onednn/utils.hpp>
#endif

#if OV_GPU_WITH_CM
#include "impls/cm/fully_connected_woq_u2.hpp"
#endif
#if OV_GPU_WITH_OCL
#endif

using namespace cldnn;

void prepare_primitive_fusing::run(program& p) {
    GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 0) {
        size_t value = GPU_DEBUG_VALUE_OR(p.get_config().get_disable_post_ops_fusions(), 0);
        switch (value) {
            case 2:
                fuse_reorders(p); return;
            case 3:
                remove_redundant_reshape(p); return;
            case 4:
                fuse_swiglu(p); return;
            case 5:
                fuse_bias(p); return;
            case 6:
                fuse_simple_primitives(p); return;
            case 7:
                fuse_constant_transposes(p); return;
            case 8:
                optimize_fused_ops(p); return;
            default:
                return;
        }
    }

    fuse_reorders(p);
    remove_redundant_reshape(p);
    fuse_swiglu(p);
    fuse_bias(p);
    fuse_simple_primitives(p);
    fuse_constant_transposes(p);
    optimize_fused_ops(p);
}

static std::optional<size_t> find_eltwise_const_dep_idx(const eltwise_node& node) {
    for (size_t i = 0; i < node.get_dependencies().size(); ++i) {
        if (node.get_dependency(i).is_constant()) {
            return i;
        }
    }

    return std::nullopt;
}

void prepare_primitive_fusing::remove_redundant_reshape(program &p) {
    auto node_itr = p.get_processing_order().begin();
    while (node_itr != p.get_processing_order().end()) {
        auto* node = (*node_itr++);
        program_helpers::do_for_types<reshape>(*node, [&p](reshape_node& node) {
            for (const auto& prev : node.get_dependencies()) {
                if (!prev.first->is_type<reshape>()) {
                    return;
                }
                if (prev.first->get_users().size() > 1 || prev.first->get_dependencies().size() > 1) {
                    return;
                }
                if (prev.first->as<reshape>().get_input_layout() == node.get_output_layout()) {
                    p.add_optimized_primitive_info(prev.first->id());
                    p.add_optimized_primitive_info(node.id());
                    p.extract_and_remove(*prev.first);
                    p.extract_and_remove(node);
                }
            }
        });
    }

    node_itr = p.get_processing_order().begin();
    while (node_itr != p.get_processing_order().end()) {
        auto* node = (*node_itr++);
        program_helpers::do_for_types<reshape>(*node, [&p](reshape_node& node) {
            auto input_lay = node.get_input_layout();
            auto output_lay = node.get_output_layout();

            if (!node.is_in_place()) {
                return;
            }

            if (input_lay.identical(output_lay)) {
                p.add_optimized_primitive_info(node.id());
                p.extract_and_remove(node);
            }
        });
    }

    node_itr = p.get_processing_order().begin();
    while (node_itr != p.get_processing_order().end()) {
        auto* node = (*node_itr++);
        program_helpers::do_for_types<reorder>(*node, [&p](reorder_node& node) {
            auto& input_node = node.input();
            if (input_node.get_users().size() > 1 || node.get_users().size() > 1 || node.is_endpoint() || input_node.is_input()) {
                return;
            }
            auto input_lay = input_node.get_output_layout();
            auto output_lay = node.get_output_layout();
            auto* user_node = *node.get_users().begin();
            if (input_lay.identical(output_lay)) {
                if (node.has_mean() || !node.get_primitive()->subtract_per_feature.empty()) {
                    return;
                }
                if (!node.get_users().empty() && user_node->is_type<reshape>()) {
                    return;
                }
                p.add_optimized_primitive_info(node.id());
                p.extract_and_remove(node);
            }
        });
    }
}

void prepare_primitive_fusing::fuse_reorders(program &p) {
    // This loop tries fusing several reorders one by one (if present) into one reorder
    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        auto node_itr = itr++;
        const auto& node = (*node_itr);

        if (node->is_output()) {
            continue;
        }

        program_helpers::do_for_types<reorder>(*node, [&p](reorder_node& node) {
            auto& input = node.input();

            // Restrictions:
            // - inputs cannot be padded
            // - primitives input cannot be output
            // - input was optimized
            if (node.has_padded_dependency() || input.is_output() || node.get_dependencies().size() != 1 || input.can_be_optimized()) {
                return;
            }

            // - check if previous node is reorder with 1 user (and if the layouts are the same - remove reorder)
            // - do not fuse if current node has mean subtract
            if (input.get_users().size() != 1 || !input.is_type<reorder>() || input.get_output_layout() != node.get_output_layout() || node.has_mean() ||
                !node.get_primitive()->subtract_per_feature.empty() || node.get_primitive()->has_surface_input()) {
                return;
            }

            p.add_optimized_primitive_info(node.id());

            auto output_layout = node.get_output_layout();
            input.set_output_layout(output_layout, false);
            p.extract_and_remove(node);
        });
    }
}

void prepare_primitive_fusing::fuse_swiglu(program &p) {
    bool disable_fc_swiglu_fusion = GPU_DEBUG_VALUE_OR(p.get_config().get_disable_fc_swiglu_fusion(), false);
    // Apply only for high performant GPU
    if (disable_fc_swiglu_fusion || p.get_engine().get_device_info().execution_units_count < 128) {
        return;
    }

    const bool supports_immad = p.get_engine().get_device_info().supports_immad;

    // TODO: to support other glu types && other weight data types
    auto itr = p.get_processing_order().begin();
    std::map<primitive_id, std::vector<std::pair<primitive_id, size_t>>> fusing_history;
    while (itr != p.get_processing_order().end()) {
        auto node_itr = itr++;
        const auto& node = (*node_itr);
        if (!node->is_type<swiglu>() || node->has_fused_primitives()) {
            continue;
        }

        auto swiglu_prim = node->get_kernel_impl_params()->typed_desc<swiglu>();
        if (node->get_dependencies().size() > 1) {
            continue;
        }
        if (swiglu_prim->glu_type != ov::op::internal::GLU::GluType::Swish ||
            (swiglu_prim->axis != -1 && swiglu_prim->axis != static_cast<int64_t>(node->get_output_layout(false).get_partial_shape().size()) - 1)) {
            continue;
        }

        auto& dep_node = node->get_dependency(0);

        // FC + SwiGLU fusion (non-systolic platforms only)
        if (!supports_immad && dep_node.is_type<fully_connected>()) {
            if (!dep_node.get_fused_primitives().empty()) {
                continue;
            }
            auto in_dt = dep_node.get_input_layout(0).data_type;
            if (in_dt != data_types::f16) {
                continue;
            }
            auto wt_dt = dep_node.get_input_layout(1).data_type;
            if (!data_type_traits::is_i4_u4(wt_dt)) {
                continue;
            }
            GPU_DEBUG_TRACE_DETAIL << node->id() << " : fuse swiglu to FC " << dep_node.id() << std::endl;
            p.fuse_nodes(dep_node, *node, &fusing_history);
            continue;
        }

        // GatherMatmul + SwiGLU fusion (systolic platforms)
        if (dep_node.is_type<gather_matmul>()) {
            if (!dep_node.get_fused_primitives().empty()) {
                continue;
            }
            auto in_dt = dep_node.get_input_layout(0).data_type;
            if (in_dt != data_types::f16) {
                continue;
            }
            auto wt_dt = dep_node.get_input_layout(1).data_type;
            if (!data_type_traits::is_i4_u4(wt_dt)) {
                continue;
            }
            GPU_DEBUG_TRACE_DETAIL << node->id() << " : fuse swiglu to GatherMatmul " << dep_node.id() << std::endl;
            GPU_DEBUG_TRACE_DETAIL << " - glu stride : " << swiglu_prim->glu_stride << std::endl;
            GPU_DEBUG_TRACE_DETAIL << " - gate idx : " << swiglu_prim->gate_idx << std::endl;
            p.fuse_nodes(dep_node, *node, &fusing_history);
            continue;
        }
    }
}

void prepare_primitive_fusing::fuse_bias(program &p) {
    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        auto node_itr = itr++;
        const auto& node = (*node_itr);

        if (node->is_output() || node->is_constant() || !node->is_type<eltwise>()) {
            continue;
        }

        auto& eltw_node = node->as<eltwise>();
        auto const_dep_idx = find_eltwise_const_dep_idx(eltw_node);
        bool is_bias_add = eltw_node.get_primitive()->mode == eltwise_mode::sum &&
                           eltw_node.get_dependencies().size() == 2 &&
                           const_dep_idx.has_value() &&
                           const_dep_idx.value() < 2;

        if (!is_bias_add) {
            continue;
        }

        OPENVINO_ASSERT(const_dep_idx.has_value(), " Eltwise should have a const dependency to be fused as bias");

        auto non_const_dep_idx = 1 - const_dep_idx.value();

        for (const auto& dep : eltw_node.get_dependencies()) {
            auto& fused_prims = dep.first->get_fused_primitives();
            if (std::any_of(fused_prims.begin(), fused_prims.end(), [](const fused_primitive_desc& f_desc) {
                return f_desc.is_type<swiglu>();
            })) {
                GPU_DEBUG_TRACE_DETAIL << "Skip fusing " << eltw_node.id() << " to " << dep.first->id() << " because "
                                       << dep.first->id() << " has fused swiglu." << std::endl;
                continue;
            }
        }

        auto is_3d_fully_connected = [](program_node& node) {
            if (!node.is_type<fully_connected>()) {
                return false;
            }

            return node.as<fully_connected>().get_primitive()->input_size == 3;
        };

        auto broadcast_type = eltw_node.get_primitive()->broadcast_spec.m_type;
        if (node->get_output_layout().is_dynamic()) {
            if (eltw_node.get_dependency(non_const_dep_idx).is_type<fully_connected>()) {
                if (broadcast_type != ov::op::AutoBroadcastType::NUMPY && broadcast_type != ov::op::AutoBroadcastType::NONE) {
                    continue;
                }

                // Numpy broadcast rule requires the dimension size which is not one to be same as the corresponding dimension of the other operand.
                // So we can ensure that the feature size is same for this broadcasting rule, thereby being considered as bias.
                auto const_shape = eltw_node.get_dependency(const_dep_idx.value()).get_output_layout().get_shape();
                int32_t count_elements_not_one = 0;
                int32_t idx_element_not_one = -1;
                for (size_t i = 0; i < const_shape.size(); ++i) {
                    if (const_shape[i] != 1) {
                        count_elements_not_one++;
                        idx_element_not_one = static_cast<int32_t>(i);
                    }
                    if (count_elements_not_one > 1) {
                        break;
                    }
                }

                if (count_elements_not_one != 1 ||
                    (idx_element_not_one != (static_cast<int32_t>(const_shape.size()) - 1))) {
                    continue;
                }
            } else if (!eltw_node.get_dependency(non_const_dep_idx).is_type<convolution>()) {
                continue;
            }
        } else {
            ov::Dimension::value_type out_features = node->get_output_layout().feature();
            bool is_3d_fc = false;

            // Change out_features value to proper dimension for 3D FC case
            if (is_3d_fully_connected(node->get_dependency(0))) {
                out_features = node->get_input_layout(0).spatial(1);
                is_3d_fc = true;
            } else if (is_3d_fully_connected(node->get_dependency(1))) {
                out_features = node->get_input_layout(1).spatial(1);
                is_3d_fc = true;
            }
            auto& const_dep = eltw_node.get_dependency(const_dep_idx.value());
            if ((const_dep.get_output_layout().feature() != out_features && !is_3d_fc) ||
                const_dep.get_output_layout().count() != static_cast<size_t>(out_features)) {
                continue;
            }
            // Handle eltw as a bias only when eltw's shape is to be broadcasted to parent node
            if (const_dep.get_output_layout().count() > node->get_dependency(non_const_dep_idx).get_output_layout().count()) {
                continue;
            }
        }
        auto& bias_node = eltw_node.get_dependency(const_dep_idx.value());
        primitive_id bias_name = bias_node.id();
        auto& replace_candidate = eltw_node.get_dependency(non_const_dep_idx);

        if (bias_node.get_output_layout().data_type != replace_candidate.get_output_layout().data_type) {
            continue;
        }

        if (replace_candidate.users.size() > 1) {
            continue;
        }

        auto fuse_bias_f = [&p](program_node& prev_node, program_node& new_node, program_node& bias_node, program_node& eltw_node) {
            auto eltw_id = eltw_node.id();
            p.replace(prev_node, new_node);
            // Insert bias_node into 3-rd position in dependencies vector to get correct order in case of asymmetric quantization
            // which means that node can have > 2 dependencies even without bias
            auto port_idx = new_node.get_port_from_deps(bias_node.id());
            new_node.dependencies.insert(new_node.dependencies.begin() + 2, {&bias_node, port_idx});
            bias_node.users.push_back(&new_node);

            // Remove all edges connected with peer node
            while (!eltw_node.get_dependencies().empty()) {
                auto& dep = eltw_node.get_dependency(eltw_node.get_dependencies().size() - 1);
                program::remove_connection(dep, eltw_node);
            }

            program::replace_all_usages(eltw_node, new_node);

            p.add_optimized_primitive_info(eltw_id, {new_node.id()});

            new_node.recalc_output_layout();
        };

        auto recalculate_biases = [&](data_node& original_node, data_node& second_node) -> bool {
            auto original_mem = original_node.get_attached_memory_ptr();
            auto second_mem = second_node.get_attached_memory_ptr();
            if (original_mem->count() != second_mem->count() || original_mem->get_layout().data_type != second_mem->get_layout().data_type) {
                return false;
            }

            switch (original_mem->get_layout().data_type) {
                case data_types::f32: {
                    cldnn::memory_ptr new_mem = p.get_engine().allocate_memory(original_mem->get_layout());
                    mem_lock<float, mem_lock_type::write> new_bias_mem(new_mem, p.get_stream());
                    mem_lock<float, mem_lock_type::read> original_bias_mem(original_mem, p.get_stream());
                    mem_lock<float, mem_lock_type::read> second_bias_mem(second_mem, p.get_stream());
                    float* original_data = original_bias_mem.data();
                    float* new_data = second_bias_mem.data();
                    for (size_t i = 0; i < original_bias_mem.size(); i++) {
                        new_bias_mem[i] = original_data[i] + new_data[i];
                    }

                    original_node.attach_memory(new_mem);
                    break;
                }
                case data_types::f16: {
                    cldnn::memory_ptr new_mem = p.get_engine().allocate_memory(original_mem->get_layout());
                    mem_lock<ov::float16, mem_lock_type::write> new_bias_mem(new_mem, p.get_stream());
                    mem_lock<ov::float16, mem_lock_type::read> original_bias_mem(original_mem, p.get_stream());
                    mem_lock<ov::float16, mem_lock_type::read> second_bias_mem(second_mem, p.get_stream());
                    ov::float16* original_data = original_bias_mem.data();
                    ov::float16* new_data = second_bias_mem.data();
                    for (size_t i = 0; i < original_bias_mem.size(); i++) {
                        new_bias_mem[i] = original_data[i] + new_data[i];
                    }

                    original_node.attach_memory(new_mem);
                    break;
                }
                default:
                    return false;
            }
            return true;
        };

        if (replace_candidate.is_type<convolution>()) {
            auto& conv = replace_candidate.as<convolution>();
            auto desc = conv.get_primitive();
            // XXX: deformable convolution does not support bias fusing at this moment.
            // It is just not tested and deformable_mode value is not properly handled below.
            if (desc->deformable_mode) {
                continue;
            }
            primitive_id biases = bias_name;

            // If the primitive has biases, then we try to combine the values, or do nothing and keep as fused sum.
            if (conv.bias_term()) {
                if (conv.bias().is_type<data>() && bias_node.is_type<data>()) {
                    if (recalculate_biases(conv.bias().as<data>(), bias_node.as<data>())) {
                        program::replace_all_usages(eltw_node, conv);
                        p.add_optimized_primitive_info(eltw_node.id(), {conv.id()});
                        program::remove_all_connections(eltw_node);
                        p.remove_if_dangling(eltw_node);
                    }
                }
                continue;
            }

            auto conv_with_bias_prim = std::make_shared<convolution>(desc->id + "_tmp",
                                                                     desc->input[0],
                                                                     desc->weights.pid,
                                                                     biases,
                                                                     desc->weights_zero_points.pid,
                                                                     desc->activations_zero_points.pid,
                                                                     desc->compensation.pid,
                                                                     desc->groups,
                                                                     desc->stride,
                                                                     desc->dilation,
                                                                     desc->padding_begin,
                                                                     desc->padding_end,
                                                                     desc->grouped_weights_shape,
                                                                     conv.get_output_layout().data_type,
                                                                     desc->auto_pad);

            // Copy transposed flag to new prim as convolution node might be produced by deconv -> conv replacement before this pass
            conv_with_bias_prim->transposed = desc->transposed;
            conv_with_bias_prim->activations_zero_point_per_tensor = desc->activations_zero_point_per_tensor;
            auto& new_conv_node = p.get_or_create(conv_with_bias_prim);

            fuse_bias_f(conv, new_conv_node, bias_node, eltw_node);
        } else if (replace_candidate.is_type<deconvolution>()) {
            auto& deconv = replace_candidate.as<deconvolution>();
            auto desc = deconv.get_primitive();

            // If the primitive has biases, then we try to combine the values, or do nothing and keep as fused sum.
            if (deconv.bias_term()) {
                if (deconv.bias().is_type<data>() && bias_node.is_type<data>()) {
                    if (recalculate_biases(deconv.bias().as<data>(), bias_node.as<data>())) {
                        program::replace_all_usages(eltw_node, deconv);
                        p.add_optimized_primitive_info(eltw_node.id(), {deconv.id()});
                        program::remove_all_connections(eltw_node);
                        p.remove_if_dangling(eltw_node);
                    }
                }
                continue;
            }

            auto deconv_with_bias_prim = std::make_shared<deconvolution>(desc->id + "_tmp",
                                                                         desc->input[0],
                                                                         desc->weights.pid,
                                                                         bias_name,
                                                                         desc->groups,
                                                                         desc->stride,
                                                                         desc->pad,
                                                                         desc->dilations,
                                                                         deconv.get_output_layout().get_tensor(),
                                                                         desc->grouped_weights_shape);

            deconv_with_bias_prim->pads_begin = desc->pads_begin;
            deconv_with_bias_prim->pads_end = desc->pads_end;
            deconv_with_bias_prim->out_padding = desc->out_padding;
            deconv_with_bias_prim->auto_pad = desc->auto_pad;
            auto& new_deconv_node = p.get_or_create(deconv_with_bias_prim);
            fuse_bias_f(deconv, new_deconv_node, bias_node, eltw_node);
        } else if (replace_candidate.is_type<fully_connected>()) {
            auto& fc = replace_candidate.as<fully_connected>();
            auto desc = fc.get_primitive();
#if OV_GPU_WITH_CM
            if (fc.get_input_layout(1).data_type == data_types::u2 && ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::accepts_post_op_fusion(fc)) {
                const auto N = ov::intel_gpu::op::fc_weight_dims(fc.get_input_layout(1).get_partial_shape(), desc->weights_layout).N.get_length();
                if (!fc.get_fused_primitives().empty() ||
                    !ov::intel_gpu::cm::woq_u2_check_epi_operand(bias_node.get_output_layout(), eltw_node.get_output_layout(), N).empty()) {
                    continue;
                }
            }
#endif

            // If the primitive has biases, then we try to combine the values, or do nothing and keep as fused sum.
            if (fc.bias_term()) {
                if (fc.bias().is_type<data>() && bias_node.is_type<data>()) {
                    if (recalculate_biases(fc.bias().as<data>(), bias_node.as<data>())) {
                        program::replace_all_usages(eltw_node, fc);
                        p.add_optimized_primitive_info(eltw_node.id(), {fc.id()});
                        program::remove_all_connections(eltw_node);
                        p.remove_if_dangling(eltw_node);
                    }
                }
                continue;
            }

            auto fc_with_bias_prim = desc->typed_clone();
            fc_with_bias_prim->id = desc->id + "_tmp";
            fc_with_bias_prim->bias = bias_name;
            fc_with_bias_prim->output_data_types = {optional_data_type{fc.get_output_layout().data_type}};

            auto& new_fc_node = p.get_or_create(fc_with_bias_prim);
            fuse_bias_f(fc, new_fc_node, bias_node, eltw_node);
        }
    }
}

void prepare_primitive_fusing::fuse_simple_primitives(program &p) {
    bool recalc_processing_order = false;
    std::map<primitive_id, std::vector<std::pair<primitive_id, size_t>>> fusing_history;

    auto& lo = p.get_layout_optimizer();

    const size_t disable_post_ops_val = GPU_DEBUG_VALUE_OR(p.get_config().get_disable_post_ops_fusions(), 0);
    if (disable_post_ops_val == 0 || disable_post_ops_val == 14) {
        // 1. Redirect shape_of users upstream off rms / mvn / activation / shape-preserving eltwise / simple reorder
        //    (in reverse topological order so chains like mvn -> prod -> sum -> shape_of walk all the way upstream in one pass).
        for (auto r_itr = p.get_processing_order().rbegin(); r_itr != p.get_processing_order().rend(); ++r_itr) {
            auto* cur = *r_itr;
            if (cur->is_input() || cur->is_constant() || cur->in_shape_of_subgraph || cur->get_outputs_count() != 1) {
                continue;
            }
            const bool is_candidate =
                cur->is_type<rms>() ||
                cur->is_type<mvn>() ||
                cur->is_type<activation>() ||
                (cur->is_type<eltwise>() &&
                 cur->as<eltwise>().get_primitive()->stride.empty() &&
                 cldnn::one_of(cur->as<eltwise>().get_primitive()->mode,
                               {eltwise_mode::sum, eltwise_mode::prod, eltwise_mode::sub, eltwise_mode::div})) ||
                (cur->is_type<reorder>() && cur->as<reorder>().is_simple_reorder());
            if (!is_candidate) {
                continue;
            }

            std::vector<program_node*> shape_users;
            bool has_non_shape_user = cur->is_output();
            for (auto* u : cur->get_users()) {
                if (u->is_type<shape_of>() && u->get_dependencies().size() == 1 &&
                    u->get_dependency_with_port(0) == std::make_pair(cur, int32_t{0})) {
                    shape_users.push_back(u);
                } else {
                    has_non_shape_user = true;
                }
            }
            if (shape_users.empty() || !has_non_shape_user) {
                continue;
            }

            const layout out_lay = cur->get_output_layout(false, 0);
            if (!out_lay.get_partial_shape().rank().is_static()) {
                continue;
            }

            const size_t max_cand_deps = std::min<size_t>(cur->is_type<eltwise>() ? 2 : 1, cur->get_dependencies().size());
            std::pair<program_node*, int32_t> target_dep{nullptr, 0};
            for (size_t d_idx = 0; d_idx < max_cand_deps; ++d_idx) {
                auto [dep_ptr, dep_port] = cur->get_dependency_with_port(d_idx);
                if (dep_ptr->is_constant()) {
                    continue;
                }
                const layout dep_lay = dep_ptr->get_output_layout(false, static_cast<size_t>(dep_port));
                if (dep_lay.get_partial_shape() == out_lay.get_partial_shape() &&
                    cldnn::one_of(dep_lay.format, {format::bfyx, format::byxf, format::bfzyx, format::bfwzyx, format::bfuwzyx, format::bfvuwzyx}) &&
                    cldnn::one_of(dep_lay.data_type,
                                  {data_types::f32, data_types::f16, data_types::bf16, data_types::u8,
                                   data_types::i8, data_types::i32, data_types::i64, data_types::f8e4m3, data_types::f8e5m2})) {
                    target_dep = {dep_ptr, dep_port};
                    break;
                }
            }
            if (target_dep.first == nullptr) {
                continue;
            }

            for (auto* su : shape_users) {
                su->replace_dependency(0, target_dep, false);
                if (!su->desc->input.empty()) {
                    su->desc->input[0] = input_info(target_dep.first->id(), target_dep.second);
                }
            }
        }

        // 2. Fold simple dtype-cast reorder (e.g. f32 -> f16/bf16) into single-user rms/mvn when feeding dynamic_quantize,
        //    because remove_redundant_reorders normally runs after prepare_primitive_fusing.
        auto r_itr = p.get_processing_order().begin();
        while (r_itr != p.get_processing_order().end()) {
            auto* cur = *r_itr++;
            if (!cur->is_type<reorder>() || cur->is_output() || cur->is_constant() || cur->in_shape_of_subgraph ||
                cur->get_dependencies().size() != 1 || cur->has_fused_primitives()) {
                continue;
            }
            auto& r_node = cur->as<reorder>();
            if (!r_node.is_simple_reorder() || !r_node.have_user_with_type<dynamic_quantize>()) {
                continue;
            }
            auto [in_ptr, in_port] = r_node.get_dependency_with_port(0);
            if (in_port != 0 || (!in_ptr->is_type<rms>() && !in_ptr->is_type<mvn>())) {
                continue;
            }
            auto& norm_node = *in_ptr;
            if (norm_node.is_output() || norm_node.is_constant() || norm_node.in_shape_of_subgraph ||
                norm_node.get_users().size() != 1 || norm_node.get_outputs_count() != 1) {
                continue;
            }
            const auto old_out_layout = norm_node.get_output_layout(false, 0);
            const auto new_out_layout = r_node.get_output_layout(false, 0);
            if (old_out_layout.format != new_out_layout.format ||
                !cldnn::one_of(old_out_layout.format, {format::bfyx, format::bfzyx}) ||
                old_out_layout.get_partial_shape() != new_out_layout.get_partial_shape() ||
                old_out_layout.data_padding || old_out_layout.data_padding.is_dynamic() ||
                new_out_layout.data_padding || new_out_layout.data_padding.is_dynamic() ||
                !cldnn::one_of(old_out_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                !cldnn::one_of(new_out_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                !lo.can_fuse_reorder_to_prev(norm_node, r_node, old_out_layout.format, new_out_layout.format)) {
                continue;
            }

            auto new_out_copy = new_out_layout;
            norm_node.set_output_layout(new_out_copy, false);
            if (norm_node.type()->has_impl_for(norm_node)) {
                fused_primitive_desc local_desc(r_node.get_primitive());
                local_desc.f_param = r_node.get_fuse_params();
                local_desc.total_num_deps = r_node.get_dependencies().size();
                local_desc.input_layout = old_out_layout;
                local_desc.output_layouts = {new_out_layout};
                norm_node.add_fused_primitive(local_desc);
                r_node.can_be_optimized(true);
                p.add_optimized_primitive_info(r_node.id(), {norm_node.id()});
                p.extract_and_remove(r_node);
            } else {
                auto old_copy = old_out_layout;
                norm_node.set_output_layout(old_copy, false);
            }
        }
    }

    if (disable_post_ops_val == 0) {
        // 3. Fuse pre-RMS residual Eltwise(sum):
        //    - 1-user Add -> RMS: RMS(A, [gamma,] B) -> normed_out
        //    - Multi-user Add -> {RMS, residual_consumers...}: RMS(A, [gamma,] B) -> (normed_out, sum_out)
        bool need_recalc_after_add_rms = false;
        auto a_itr = p.get_processing_order().begin();
        while (a_itr != p.get_processing_order().end()) {
            auto* cur = *a_itr++;
            if (!cur->is_type<rms>() || cur->is_constant() || cur->in_shape_of_subgraph) {
                continue;
            }
            auto& r_node = cur->as<rms>();
            const auto rms_prim = r_node.get_primitive();
            if (rms_prim->has_residual_input) {
                continue;
            }

            const bool only_simple_reorder_fused = std::all_of(
                r_node.get_fused_primitives().begin(),
                r_node.get_fused_primitives().end(),
                [](const fused_primitive_desc& f) {
                    return f.is_type<reorder>() && !f.has_outer_dep();
                });
            if (!only_simple_reorder_fused) {
                continue;
            }

            const size_t expected_deps = rms_prim->elementwise_affine ? 2 : 1;
            if (r_node.get_dependencies().size() != expected_deps) {
                continue;
            }
            if (rms_prim->elementwise_affine) {
                if (!r_node.get_dependency(1).is_constant()) {
                    continue;
                }
                const layout gamma_lay = r_node.get_input_layout(1);
                if (!gamma_lay.is_static() || gamma_lay.data_padding || gamma_lay.data_padding.is_dynamic() ||
                    (gamma_lay.count() != 1 && gamma_lay.count() < 16)) {
                    continue;
                }
            }

            const layout rms_in_lay = r_node.get_input_layout(0);
            const layout rms_out_lay = r_node.get_output_layout(false, 0);
            const ov::PartialShape rms_pshape = rms_in_lay.get_partial_shape();
            if (!rms_pshape.rank().is_static() || rms_pshape.size() < 1 || rms_pshape.size() > 5) {
                continue;
            }
            const int64_t rank = static_cast<int64_t>(rms_pshape.size());
            const int64_t norm_axis = rms_prim->axis < 0 ? rms_prim->axis + rank : rms_prim->axis;
            if (norm_axis != rank - 1 || !rms_pshape[rank - 1].is_static()) {
                continue;
            }
            const int64_t data_size = rms_pshape[rank - 1].get_length();
            if (data_size < 16 ||
                !cldnn::one_of(rms_in_lay.format, {format::bfyx, format::bfzyx}) ||
                rms_out_lay.format != rms_in_lay.format ||
                !cldnn::one_of(rms_in_lay.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                rms_in_lay.data_padding || rms_in_lay.data_padding.is_dynamic() ||
                rms_out_lay.data_padding || rms_out_lay.data_padding.is_dynamic()) {
                continue;
            }

            auto [in0_ptr, in0_port] = r_node.get_dependency_with_port(0);
            if (in0_port != 0 || !in0_ptr->is_type<eltwise>()) {
                continue;
            }
            auto& eltw_node = in0_ptr->as<eltwise>();
            const auto eltw_prim = eltw_node.get_primitive();
            if (eltw_prim->mode != eltwise_mode::sum ||
                eltw_node.get_dependencies().size() != 2 ||
                eltw_node.has_fused_primitives() ||
                !eltw_prim->coefficients.empty() ||
                !eltw_prim->stride.empty() ||
                eltw_node.is_output() ||
                eltw_node.is_constant() ||
                eltw_node.in_shape_of_subgraph ||
                (rms_prim->elementwise_affine && &r_node.get_dependency(1) == &eltw_node)) {
                continue;
            }

            auto [depA, portA] = eltw_node.get_dependency_with_port(0);
            auto [depB, portB] = eltw_node.get_dependency_with_port(1);
            if (depA->is_constant() || depB->is_constant()) {
                continue;
            }

            const layout layA = depA->get_output_layout(false, static_cast<size_t>(portA));
            const layout layB = depB->get_output_layout(false, static_cast<size_t>(portB));
            const layout layE = eltw_node.get_output_layout(false, 0);
            if (layA.data_type != rms_in_lay.data_type || layB.data_type != rms_in_lay.data_type || layE.data_type != rms_in_lay.data_type ||
                layA.format != rms_in_lay.format || layB.format != rms_in_lay.format || layE.format != rms_in_lay.format ||
                layE.get_partial_shape() != rms_pshape ||
                layA.data_padding || layA.data_padding.is_dynamic() ||
                layB.data_padding || layB.data_padding.is_dynamic() ||
                layE.data_padding || layE.data_padding.is_dynamic()) {
                continue;
            }

            const auto& psA = layA.get_partial_shape();
            const auto& psB = layB.get_partial_shape();
            if (!psA.rank().is_static() || !psB.rank().is_static() ||
                psA.size() != rms_pshape.size() || psB.size() != rms_pshape.size() ||
                !psA[rank - 1].is_static() || psA[rank - 1].get_length() != data_size ||
                !psB[rank - 1].is_static() || psB[rank - 1].get_length() != data_size) {
                continue;
            }
            const bool a_matches_rms = (psA == rms_pshape);
            const bool b_matches_rms = (psB == rms_pshape);
            if (!a_matches_rms && !b_matches_rms) {
                continue;
            }
            if (!(a_matches_rms && b_matches_rms)) {
                if (rank < 2) {
                    continue;
                }
                const auto& other_pshape = a_matches_rms ? psB : psA;
                bool prefix_ok = true;
                for (int64_t d = 0; d < rank - 1; ++d) {
                    const auto& od = other_pshape[d];
                    const auto& rd = rms_pshape[d];
                    const bool same_dim = od.compatible(rd) && (od.is_static() == rd.is_static());
                    const bool bcast_one = od.is_static() && od.get_length() == 1;
                    if (!same_dim && !bcast_one) {
                        prefix_ok = false;
                        break;
                    }
                }
                if (!prefix_ok) {
                    continue;
                }
            }
            if (!a_matches_rms && b_matches_rms) {
                std::swap(depA, depB);
                std::swap(portA, portB);
            }

            const bool single_user = (eltw_node.get_users().size() == 1 && eltw_node.get_users().front() == &r_node);
            const bool emit_sum = !single_user;
            const auto& layE_pshape = layE.get_partial_shape();
            auto can_parent_absorb_postop_add = [&layE_pshape](program_node* p_node, int32_t port) -> bool {
                if (p_node == nullptr || port != 0 || p_node->get_outputs_count() != 1 ||
                    p_node->get_users().size() != 1 || p_node->is_output() ||
                    p_node->is_constant() || p_node->in_shape_of_subgraph) {
                    return false;
                }
                const auto p_pshape = p_node->get_output_layout(false, static_cast<size_t>(port)).get_partial_shape();
                if (!layE_pshape.rank().is_static() || !p_pshape.rank().is_static() ||
                    layE_pshape.rank() != p_pshape.rank()) {
                    return false;
                }
                for (size_t i = 0; i < layE_pshape.size(); ++i) {
                    if (layE_pshape[i].is_static() && p_pshape[i].is_static()) {
                        if (layE_pshape[i].get_length() != p_pshape[i].get_length()) {
                            return false;
                        }
                    } else if (!layE_pshape[i].is_static() && p_pshape[i].is_static() && p_pshape[i].get_length() == 1) {
                        return false;
                    }
                }
                const auto& fused = p_node->get_fused_primitives();
                if (!std::none_of(fused.begin(), fused.end(), [p_node](const fused_primitive_desc& fd) {
                        return fd.is_type<dynamic_quantize>() ||
                               (p_node->is_type<fully_connected>() && fd.is_type<swiglu>());
                    })) {
                    return false;
                }
                return p_node->is_type<fully_connected>() || p_node->is_type<convolution>() ||
                       p_node->is_type<deconvolution>() || p_node->is_type<gemm>() ||
                       p_node->is_type<rms>() || p_node->is_type<mvn>() ||
                       p_node->is_type<swiglu>();
            };
            auto can_parent_absorb_inplace_sum = [&can_parent_absorb_postop_add](program_node* p_node, int32_t port) -> bool {
                return can_parent_absorb_postop_add(p_node, port) &&
                       (p_node->is_type<fully_connected>() || p_node->is_type<convolution>() ||
                        p_node->is_type<deconvolution>() || p_node->is_type<gemm>());
            };
            if (emit_sum) {
                if (r_node.is_output() || (data_size % 16) != 0) {
                    continue;
                }
                const bool has_control_flow_user = std::any_of(
                    eltw_node.get_users().begin(),
                    eltw_node.get_users().end(),
                    [](const program_node* u) {
                        return u->is_type<loop>() || u->is_type<condition>();
                    });
                if (has_control_flow_user) {
                    continue;
                }
                if (can_parent_absorb_postop_add(depA, portA) || can_parent_absorb_postop_add(depB, portB)) {
                    continue;
                }
            } else if (can_parent_absorb_inplace_sum(depA, portA) || can_parent_absorb_inplace_sum(depB, portB)) {
                continue;
            }

            const auto eltw_id = eltw_node.id();
            const auto saved_sum_lay = layE;
            r_node.replace_dependency(0, {depA, portA}, false);
            r_node.dependencies.push_back({depB, portB});
            depB->users.push_back(&r_node);
            r_node.fuse_residual_input(input_info(depA->id(), portA), input_info(depB->id(), portB), emit_sum);

            if (emit_sum) {
                std::vector<layout> new_outs = {rms_out_lay, saved_sum_lay};
                r_node.set_output_layouts(new_outs, false);
                const std::list<program_node*> remaining_users(eltw_node.users);
                for (auto* u : remaining_users) {
                    for (size_t dep_i = 0; dep_i < u->dependencies.size(); ++dep_i) {
                        if (u->dependencies[dep_i].first == &eltw_node) {
                            u->replace_dependency(dep_i, {&r_node, 1}, false);
                        }
                    }
                    for (auto& in_info : u->desc->input) {
                        if (in_info.pid == eltw_id) {
                            in_info = input_info(r_node.id(), 1);
                        }
                    }
                }
                need_recalc_after_add_rms = true;
            }

            p.add_optimized_primitive_info(eltw_id, {r_node.id()});
            while (!eltw_node.get_dependencies().empty()) {
                auto& dep = eltw_node.get_dependency(eltw_node.get_dependencies().size() - 1);
                program::remove_connection(dep, eltw_node);
            }
            p.remove_if_dangling(eltw_node);
            r_node.recalc_output_layouts(false);
        }

        if (need_recalc_after_add_rms) {
            p.get_processing_order().calc_processing_order(p);
        }
    }

    const auto supports_immad = p.get_engine().get_device_info().supports_immad;
    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        auto node_itr = itr++;
        const auto& node = (*node_itr);

        auto& fused_primitives = node->get_fused_primitives();
        if (std::any_of(fused_primitives.begin(), fused_primitives.end(), [](const fused_primitive_desc& f_desc) {
                return f_desc.is_type<dynamic_quantize>();
            })) {
            GPU_DEBUG_TRACE_DETAIL << node->id() << " has fused dynamic_quantize. Skip fusing more primitives" << std::endl;
            continue;
        }

        if (node->is_output() || node->is_constant()) {
            continue;
        }

        auto is_grouped_conv = [](convolution_node& node) -> bool {
            auto in_layout = node.get_input_layout(0);
            return (node.get_groups() > 1 && node.get_groups() != static_cast<uint32_t>(in_layout.feature()));
        };

        auto conv_supports_fusings = [&](convolution_node& node) -> bool {
            if (lo.has_all_enabled_onednn_impls_optimization_attribute() &&
                lo.get_preferred_impl_type(node, format::byxf /*dummy value to disable format checking*/) == impl_types::onednn) {
                return true;
            }

            if (node.get_output_layout().is_dynamic() || node.get_input_layout().is_dynamic()) {
                return true;
            }

            if (node.get_primitive()->deformable_mode) {
                return false;
            }

            // Since reorder inputs is called after this pass
            // we have to check that blocked formats can be used in the network and layer is optimized for it.
            if ((node.get_output_layout().format == format::b_fs_yx_fsv16 || lo.should_select_b_fs_yx_fsv16_layout(node, node.get_input_layout(1))) &&
                !is_grouped_conv(node)) {
                return true;
            }

            if ((node.get_output_layout().format == format::bfzyx &&
                 ((lo.get_optimization_attributes().b_fs_zyx_fsv16_network == 0) || !lo.is_format_optimized(node, format::b_fs_zyx_fsv16)))) {
                return true;
            }

            if ((node.get_output_layout().format == format::fs_b_yx_fsv32 ||
                 ((lo.get_optimization_attributes().fs_b_yx_fsv32_network != 0) && lo.is_format_optimized(node, format::fs_b_yx_fsv32) &&
                  node.get_primitive()->groups == 1))) {
                return true;
            }

            const size_t in_feature = node.get_input_layout(0).feature();
            if ((node.get_output_layout().format == format::b_fs_zyx_fsv16 ||
                 (lo.is_format_optimized(node, format::b_fs_zyx_fsv16) && (lo.get_optimization_attributes().b_fs_zyx_fsv16_network != 0))) &&
                in_feature != 3) {
                return true;
            }

            if ((node.get_output_layout().format == format::bs_fs_yx_bsv16_fsv16 ||
                 (lo.is_format_optimized(node, format::bs_fs_yx_bsv16_fsv16) && (lo.get_optimization_attributes().bs_fs_yx_bsv16_fsv16_network != 0))) &&
                node.get_primitive()->groups == 1) {
                return true;
            }

            if (node.get_output_layout().format == format::bs_fs_yx_bsv32_fsv32 || lo.is_format_optimized(node, format::bs_fs_yx_bsv32_fsv32)) {
                return true;
            }

            if (node.get_output_layout().format == format::bs_fs_yx_bsv32_fsv16 || lo.is_format_optimized(node, format::bs_fs_yx_bsv32_fsv16)) {
                return true;
            }

            auto in_dt = node.get_input_layout(0).data_type;

            // TODO: check if that's enough for correct work
            return data_type_traits::is_i8_u8(in_dt);
        };

        auto fc_supports_fusings = [&](fully_connected_node& node) -> bool {
            auto& fused_prims = node.get_fused_primitives();
            if (std::any_of(fused_prims.begin(), fused_prims.end(), [](const fused_primitive_desc& f_desc) {
                    return f_desc.is_type<swiglu>();
                })) {
                GPU_DEBUG_TRACE_DETAIL << node.id() << " has fused swiglu. Skip fusing more primitives" << std::endl;
                return false;
            }
#if OV_GPU_WITH_CM
            // u2 FCs the CM kernels can run take post-ops in static shapes too: the kernels apply a bias /
            // fused add / fused SwiGLU themselves. A bias and fused primitives cannot be combined.
            if (node.get_input_layout(1).data_type == data_types::u2 &&
                ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::accepts_post_op_fusion(node)) {
                return !node.bias_term();
            }
#endif
#if OV_GPU_WITH_OCL
#endif
            if (lo.has_all_enabled_onednn_impls_optimization_attribute() && lo.get_preferred_impl_type(node, format::any /*dummy*/) == impl_types::onednn) {
                return true;
            }
            auto in_dt = node.get_input_layout(0).data_type;
            return node.is_dynamic() || data_type_traits::is_i8_u8(in_dt);
        };

        auto gemm_supports_fusings = [](gemm_node& node) -> bool {
            bool does_support_fusings = false;
            auto in0_dt = node.get_input_layout(0).data_type;
            auto in1_dt = node.get_input_layout(1).data_type;
            auto in0_fmt = node.get_input_layout(0).format;
            auto in1_fmt = node.get_input_layout(1).format;

            if (data_type_traits::is_floating_point(in0_dt) && data_type_traits::is_floating_point(in1_dt)) {
                does_support_fusings = true;
            }

            if (data_type_traits::is_i8_u8(in0_dt) && in0_fmt == format::bfyx &&
                data_type_traits::is_i8_u8(in1_dt) && in1_fmt == format::bfyx) {
                if (node.get_inputs_count() == 3) {
                    auto in2_dt = node.get_input_layout(2).data_type;
                    auto in2_fmt = node.get_input_layout(2).format;
                    does_support_fusings = data_type_traits::is_i8_u8(in2_dt) && in2_fmt == format::bfyx;
                } else {
                    does_support_fusings = true;
                }
            }

            auto gemm_prim = node.get_primitive();
            for (size_t idx = 0; idx < gemm_prim->output_transpose_order.size(); ++idx) {
                size_t output_order_idx = static_cast<size_t>(gemm_prim->output_transpose_order[idx]);
                if (idx != output_order_idx) {
                    does_support_fusings = false;
                    break;
                }
            }

            return does_support_fusings;
        };

        // An MVN which requires alignment is executed on a virtually flattened iteration space:
        // mvn_impl::static_canonicalize_shapes() folds every axis below the first reduced axis into batch and
        // every reduced axis into the innermost one, e.g. [6,108,108,256] with axes={3} becomes [69984,1,1,256].
        // Post-op peer tensors keep their original shape, so a peer may only be fused when its element index
        // survives that fold:
        //   - the reduced axes are always the trailing contiguous block (see the MVN6Decomposition callback in
        //     transformations_pipeline.cpp, which is the only way a non-decomposed MVN reaches this point), so
        //     the innermost axis keeps unit stride inside the folded innermost dim;
        //   - MVNKernelBfyxOpt indexes peers with FUSED_OP_n_INPUTm_GET_INDEX_SAFE(b, f, y, x), which takes each
        //     index modulo that axis' size, so `x % peer_size_x` still yields the original innermost index.
        //     In ACROSS_CHANNELS mode, idx_order similarly indexes the innermost dim with
        //     ((in_data_set_idx + iteration_in_data_set_offset) % OUTPUT_SIZE_X), so x % peer_size_x recovers the
        //     same innermost index as well.
        // A peer which varies along any other axis (e.g. a full-shape eltwise peer) would be indexed with a
        // batch value that runs over the whole folded outer dim and must not be fused.
        auto mvn_flattened_peer_is_indexable = [](const mvn_node& node, const layout& peer_layout) -> bool {
            const auto& in_pshape = node.get_input_layout(0).get_partial_shape();
            const auto& peer_pshape = peer_layout.get_partial_shape();
            if (peer_pshape.is_dynamic()) {
                return false;
            }
            // Scalar peers are broadcast without any index calculation
            if (peer_layout.count() == 1) {
                return true;
            }
            if (in_pshape.rank().is_dynamic() || peer_pshape.size() != in_pshape.size()) {
                return false;
            }
            const auto last_axis = peer_pshape.size() - 1;
            for (size_t i = 0; i < last_axis; i++) {
                if (peer_pshape[i].get_length() != 1) {
                    return false;
                }
            }
            // Only the innermost input dim must be static: the folded outer dims never index the peer.
            return in_pshape[last_axis].is_static() &&
                   peer_pshape[last_axis].get_length() == in_pshape[last_axis].get_length();
        };

        auto mvn_supports_fusings = [&](mvn_node& node, const std::vector<layout>& peer_layouts) -> bool {
            auto in_layout = node.get_input_layout(0);
            if (!node.get_primitive()->requires_alignment(in_layout.get_partial_shape())) {
                return true;
            }

            return std::all_of(peer_layouts.begin(), peer_layouts.end(), [&](const layout& peer_layout) {
                return mvn_flattened_peer_is_indexable(node, peer_layout);
            });
        };

        auto dts_supports_fusings = [](depth_to_space_node& node) -> bool {
            bool input_conv = node.get_dependency(0).is_type<convolution>();
            bool out_eltw = node.get_users().front()->is_type<eltwise>();
            if (input_conv && out_eltw) {
                if (node.is_dynamic()) {
                    return false;
                }
                const auto& eltw = static_cast<const eltwise&>(*node.get_users().front()->get_primitive());
                auto& conv = node.get_dependency(0).as<convolution>();
                auto eltw_mode = eltw.mode == eltwise_mode::sum;
                auto conv_size = conv.get_input_layout(0).spatial(0) % 128 == 0 &&
                                 conv.get_input_layout(0).spatial(1) % 2 == 0;
                auto format = conv.get_output_layout().format == format::bfyx;
                auto dt = conv.get_output_layout().data_type == data_types::f16;
                if (eltw_mode && conv_size && format && dt) {
                    return false;
                }
            }

            return true;
        };

        auto reduce_supports_fusings = [&](reduce_node& node) -> bool {
            auto keep_dims = node.as<reduce>().get_primitive()->keep_dims;

            return keep_dims;
        };

        auto eltwise_supports_fusings = [&](eltwise_node& node) -> bool {
            auto has_reorder_behind_mvn = [&]() -> bool {
                // MVN with rank size 3 always requires Reorder and Reshape. This pattern always run simple formats(bfyx..).
                if (!node.get_dependencies().empty() && node.get_dependency(0).is_type<reshape>()) {
                    auto& reshape_node = node.get_dependency(0);
                    if (!reshape_node.get_dependencies().empty() && reshape_node.get_dependency(0).is_type<reorder>()) {
                        auto& reorder_node = reshape_node.get_dependency(0);
                        if (!reorder_node.get_dependencies().empty() && reorder_node.get_dependency(0).is_type<mvn>()) {
                            return true;
                        }
                    }
                }
                return false;
            };

            auto out_layout = node.get_output_layout();
            // Do not fuse if the estimated format is fs_b_yx_fsv32 because the optimized kernel does not support fusion
            return (out_layout.data_type != data_types::f16 && out_layout.data_type != data_types::bf16) || !out_layout.is_static() || out_layout.batch() <= 1 ||
                   (((lo.get_optimization_attributes().fs_b_yx_fsv32_network == 0) ||
                     lo.has_all_enabled_onednn_impls_optimization_attribute() || has_reorder_behind_mvn()) &&
                    out_layout.format != format::fs_b_yx_fsv32);
        };

        auto get_users_from_fusing_history = [&](const primitive_id& id) {
            std::vector<primitive_id> users;
            for (auto fusing_info : fusing_history) {
                auto key = fusing_info.first;
                auto dep_info_vec = fusing_info.second;
                auto iter = std::find_if(dep_info_vec.begin(), dep_info_vec.end(), [&](std::pair<primitive_id, size_t>& dep_info) {
                    return (id == dep_info.first);
                });
                if (iter != dep_info_vec.end()) {
                    users.push_back(key);
                }
            }
            return users;
        };

        auto input_data_supports_fusings = [&](cldnn::program_node& input_data, primitive_id current_node_id) -> bool {
            if (input_data.get_users().size() != 1) {
                // If input_data has fused primitives,
                // find original dependency of current_node using fusing_history
                // and check the number of users of it.
                // If the node has multiple users it's not fusible.
                if (!supports_immad && input_data.has_fused_primitives()) {
                    size_t num_original_dependencies = 0;
                    auto iter = fusing_history.find(current_node_id);
                    if (iter != fusing_history.end()) {
                        // Find current_node's original dependency list
                        for (auto& prim_id : iter->second) {
                            // find input_data's fused_prims in the prim_deps_ids
                            auto& fused_descs = input_data.get_fused_primitives();
                            auto origin_input_iter = std::find_if(fused_descs.begin(), fused_descs.end(),
                                                                    [&](cldnn::fused_primitive_desc& desc) {
                                return (desc.desc->id == prim_id.first);
                            });
                            if (origin_input_iter != fused_descs.end()) {
                                auto users = get_users_from_fusing_history(origin_input_iter->desc->id);
                                if (users.size() != 1) {
                                    return false;
                                }
                                num_original_dependencies++;
                            }
                        }
                    }
                    // If num_original_dependencies is zero, input_data is original parent
                    if (num_original_dependencies == 0) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            return true;
        };

        auto lora_supports_fusings = [&](lora_node& node) -> bool {
            const auto& lora_dep = node.get_dependency(0);
            bool lora_is_single_user = lora_dep.get_users().size() == 1;

            size_t lora_count = (node.get_kernel_impl_params()->desc->input_size() - 2) / 3;
            bool is_simple_lora = lora_count == 1;

            return lora_is_single_user && is_simple_lora;
        };

        auto broadcast_supports_fusings = [&](broadcast_node& bcast_node) -> bool {
            if (bcast_node.get_outputs_count() != 1) {
                return false;
            }

            const auto& consumer = bcast_node.get_users().front();
            if (consumer->is_type<quantize>()) {
                return true;
            }

            if (consumer->is_type<eltwise>()) {
                const auto& input_layout = bcast_node.get_output_layout();
                const auto& output_layout = consumer->get_output_layout();
                return input_layout.data_type == output_layout.data_type;
            }

            return false;
        };

        auto fuse_activation_f = [&](activation_node& activation_node) {
            GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 0) {
                GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 11)
                    return;
            }
            auto activation_func = activation_node.get_primitive()->activation_function;
            if (supports_immad && activation_func == cldnn::activation_func::hyperbolic_tan) {
                return;
            }


            if (activation_func == cldnn::activation_func::swoosh) {
                return;
            }

            auto [input_ptr, input_port] = activation_node.get_dependency_with_port(0);
            auto& input = *input_ptr;
            if (input_port != 0 || input.get_outputs_count() != 1 || activation_node.get_dependencies().size() >= 3) {
                return;
            }

            if (!input_data_supports_fusings(input, activation_node.id()) || input.get_dependencies().empty()) {
                return;
            }

            if (input.in_shape_of_subgraph || node->in_shape_of_subgraph) {
                return;
            }

            if (lo.has_all_enabled_onednn_impls_optimization_attribute()) {
                if (input.is_type<reshape>() || input.is_type<concatenation>()) {
                    return;
                }

                // Activation should not be fused if oneDNN does NOT support it
                if (layout_optimizer::is_primitive_implemented_for_onednn(input)) {
#ifdef ENABLE_ONEDNN_FOR_GPU
                    try {
                        onednn::convert_activation_func(activation_func);
                    } catch (...) {
                        return;
                    }
#endif
                }
            }

            bool should_fuse = input.is_type<convolution>() && conv_supports_fusings(input.as<convolution>());

            should_fuse |= input.is_type<fully_connected>() && fc_supports_fusings(input.as<fully_connected>());

            should_fuse |= input.is_type<gemm>() && gemm_supports_fusings(input.as<gemm>());

            should_fuse |= input.is_type<pooling>();

            should_fuse |= input.is_type<resample>();

            should_fuse |= input.is_type<mvn>();

            should_fuse |= input.is_type<rms>();

            should_fuse |= input.is_type<group_normalization>();

            should_fuse |= input.is_type<normalize>() && data_type_traits::is_i8_u8(input.get_input_layout(0).data_type);

            should_fuse |= input.is_type<deconvolution>();

            should_fuse |= input.is_type<permute>();

            should_fuse |= input.is_type<activation>();

            should_fuse |= input.is_type<lrn>();

            should_fuse |= input.is_type<gather>();

            should_fuse |= input.is_type<gather_nd>();

            should_fuse |= input.is_type<gather_elements>();

            should_fuse |= input.is_type<scatter_update>();

            should_fuse |= input.is_type<scatter_nd_update>();

            should_fuse |= input.is_type<scatter_elements_update>();

            should_fuse |= input.is_type<depth_to_space>();

            should_fuse |= input.is_type<space_to_depth>();

            should_fuse |= input.is_type<batch_to_space>();

            should_fuse |= input.is_type<space_to_batch>();

            should_fuse |= input.is_type<reduce>() && reduce_supports_fusings(input.as<reduce>());

            should_fuse |= input.is_type<eltwise>() && eltwise_supports_fusings(input.as<eltwise>());

            should_fuse |= input.is_type<strided_slice>();

            should_fuse |= input.is_type<lora>() && lora_supports_fusings(input.as<lora>());

            should_fuse |= input.is_type<swiglu>();

            bool legacy_fusion = activation_node.get_dependencies().size() == 1 &&
                                 !input.can_be_optimized() &&
                                 !activation_node.is_constant() &&
                                 !activation_node.has_fused_primitives() &&
                                 (input.is_type<concatenation>() ||
                                  input.is_type<convolution>() ||
                                  input.is_type<crop>() ||
                                  input.is_type<eltwise>() ||
                                  input.is_type<fully_connected>() ||
                                  input.is_type<normalize>() ||
                                  input.is_type<reorder>() ||
                                  (input.is_type<reshape>() && !input.is_dynamic()) ||
                                  input.is_type<roi_pooling>() ||
                                  input.is_type<softmax>() ||
                                  input.is_type<depth_to_space>() ||
                                  input.is_type<shuffle_channels>() ||
                                  input.is_type<strided_slice>() ||
                                  input.is_type<cum_sum>() ||
                                  input.is_type<reverse_sequence>() ||
                                  input.is_type<embedding_bag>() ||
                                  input.is_type<extract_image_patches>());

            if (!should_fuse && legacy_fusion) {
                GPU_DEBUG_LOG << activation_node.id() << " is fused by legacy conditions! Consider adding selected kernel with fused ops support\n";
            }

            should_fuse |= legacy_fusion;

            if (!should_fuse) {
                return;
            }

#if OV_GPU_WITH_CM
            if (input.is_type<fully_connected>() && input.get_input_layout(1).data_type == data_types::u2 &&
                ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::accepts_post_op_fusion(input)) {
                auto& fc = input.as<fully_connected>();
                const auto act_prim = activation_node.get_primitive();
                bool can_form_swiglu = !fc.bias_term() && fc.get_fused_primitives().empty() && !activation_node.has_fused_primitives() &&
                                       act_prim->activation_function == activation_func::swish && !act_prim->additional_params_input.is_valid() &&
                                       act_prim->additional_params.a == 1.0F && activation_node.get_users().size() == 1;
                if (can_form_swiglu) {
                    auto& user = *activation_node.get_users().front();
                    if (!user.is_type<eltwise>() || user.is_output() || user.has_fused_primitives() || user.get_inputs_count() != 2) {
                        can_form_swiglu = false;
                    } else {
                        const auto eltw_prim = user.as<eltwise>().get_primitive();
                        const auto& deps = user.get_dependencies();
                        const auto& peer_dep = deps[0].first == &activation_node ? deps[1] : deps[0];
                        auto& peer = *peer_dep.first;
                        const auto& peer_layout = peer.get_output_layout(false, static_cast<size_t>(peer_dep.second));
                        const auto N =
                            ov::intel_gpu::op::fc_weight_dims(fc.get_input_layout(1).get_partial_shape(), fc.get_primitive()->weights_layout).N.get_length();
                        const bool coeffs_ok = std::all_of(eltw_prim->coefficients.begin(), eltw_prim->coefficients.end(), [](float c) {
                            return c == 1.0F;
                        });
                        can_form_swiglu = eltw_prim->mode == eltwise_mode::prod && eltw_prim->stride.empty() && coeffs_ok && &peer != &fc &&
                                          ov::intel_gpu::cm::woq_u2_check_epi_operand(peer_layout, user.get_output_layout(), N).empty();
                    }
                }
                if (!can_form_swiglu) {
                    return;
                }
            }
#endif

            // Onednn reorder does not support eltwise nor binary post operation
            if (lo.has_all_enabled_onednn_impls_optimization_attribute() && input.is_type<reorder>()) {
                return;
            }

            p.fuse_nodes(input, activation_node, &fusing_history);
        };

        auto fuse_quantize_f = [&](quantize_node& quantize_node) {
            GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 0) {
                GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 12)
                    return;
            }
            auto [input_data_ptr, input_data_port] = quantize_node.get_dependency_with_port(0);
            auto& input_data = *input_data_ptr;
            if (input_data_port != 0 || input_data.get_outputs_count() != 1 ||
                input_data.get_users().size() != 1 || input_data.get_dependencies().empty()) {
                return;
            }

            if (input_data.in_shape_of_subgraph || node->in_shape_of_subgraph) {
                return;
            }

            auto out_layout = quantize_node.get_output_layout();
            auto in_layout = input_data.get_output_layout();

            // Layouts of the quantize parameters, i.e. of every fused-op tensor the post-op code may index.
            // program::fuse_nodes() drops the per-tensor ones before they can be indexed, but they are reported
            // here as well rather than duplicating that drop logic - per-tensor parameters are scalars in
            // practice, which every consumer of this list accepts anyway.
            auto quantize_param_layouts = [&]() {
                std::vector<layout> layouts;
                for (size_t i = 1; i < quantize_node.get_dependencies().size(); i++) {
                    layouts.push_back(quantize_node.get_input_layout(i));
                }
                return layouts;
            };

            // In dynamic shape, quantize-fusion is disable in only cldnn convolution
            if ((in_layout.is_dynamic() || out_layout.is_dynamic()) &&
                (input_data.is_type<convolution>() && !lo.has_all_enabled_onednn_impls_optimization_attribute())) {
                return;
            }

            auto out_dt = out_layout.data_type;
            auto in_dt = input_data.get_input_layout(0).data_type;
            auto out_dt_is_i8_u8 = data_type_traits::is_i8_u8(out_dt);
            auto in_dt_is_i8_u8 = data_type_traits::is_i8_u8(in_dt);

            bool should_fuse = input_data.is_type<convolution>() && conv_supports_fusings(input_data.as<convolution>()) &&
                           quantize_node.get_scale_shift_opt() &&
                           ((out_dt == data_types::f32 || out_dt == data_types::f16)  ||
                            in_layout.format == format::b_fs_yx_fsv16 ||
                            in_layout.format == format::bs_fs_yx_bsv32_fsv16 ||
                           // Avoid fusing to b_fs_yx_fsv16 (and similar) kernels
                           (lo.has_all_enabled_onednn_impls_optimization_attribute()) ||
                           (in_dt_is_i8_u8 && out_dt_is_i8_u8) ||
                           (lo.should_select_b_fs_yx_fsv16_layout(input_data.as<convolution>(), input_data.get_input_layout(1)) &&
                            !is_grouped_conv(input_data.as<convolution>())));

            should_fuse |= input_data.is_type<pooling>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<fully_connected>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<lrn>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<gemm>() && gemm_supports_fusings(input_data.as<gemm>()) &&
                           quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<resample>() &&
                           quantize_node.get_scale_shift_opt() &&
                           out_dt_is_i8_u8;

            should_fuse |= input_data.is_type<mvn>() &&
                           mvn_supports_fusings(input_data.as<mvn>(), quantize_param_layouts()) &&
                           quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<activation>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<normalize>() && quantize_node.get_scale_shift_opt() &&
                           in_dt_is_i8_u8;

            // oneDNN deconv uses conv backward-data internally, which does not support
            // float-to-int8 output narrowing (e.g., f16->u8). Prevent fusion in this case
            // to keep deconv output as float (optimized kernel) + separate quantize.
            should_fuse |= input_data.is_type<deconvolution>() && quantize_node.get_scale_shift_opt() &&
                           (!lo.has_all_enabled_onednn_impls_optimization_attribute() ||
                             in_dt_is_i8_u8 || !out_dt_is_i8_u8);

            should_fuse |= input_data.is_type<gather>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<gather_nd>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<gather_elements>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<scatter_update>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<scatter_nd_update>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<scatter_elements_update>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<permute>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<depth_to_space>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<space_to_depth>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<batch_to_space>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<space_to_batch>() && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<reduce>() &&
                           reduce_supports_fusings(input_data.as<reduce>())
                           && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<eltwise>() && eltwise_supports_fusings(input_data.as<eltwise>()) && quantize_node.get_scale_shift_opt();

            should_fuse |= input_data.is_type<softmax>() &&
                           input_data.as<softmax>().get_primitive()->dimension == 1 &&
                           quantize_node.has_per_tensor_values();

            should_fuse |= input_data.is_type<broadcast>() && broadcast_supports_fusings(input_data.as<broadcast>());

            if (!should_fuse) {
                return;
            }

#if OV_GPU_WITH_CM
            if (input_data.is_type<fully_connected>() && input_data.get_input_layout(1).data_type == data_types::u2 &&
                ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::accepts_post_op_fusion(input_data)) {
                return;
            }
#endif

            p.fuse_nodes(input_data, quantize_node, &fusing_history);
        };

        auto fuse_eltwise_f = [&](eltwise_node& node) {
            GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 0) {
                GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 13)
                    return;
            }
            std::shared_ptr<const cldnn::eltwise> prim = node.get_primitive();
            const std::vector<eltwise_mode> supported_modes = {
                eltwise_mode::sum,
                eltwise_mode::prod,
                eltwise_mode::sub,
                eltwise_mode::div
            };

            if (node.is_output() || node.get_inputs_count() != 2 ||
                std::find(supported_modes.begin(), supported_modes.end(), prim->mode) == supported_modes.end() || !prim->stride.empty()) {
                return;
            }

            std::vector<std::pair<program_node*, int32_t>> parents = node.get_dependencies();
            auto get_parent_layout = [&](size_t idx) -> const layout& {
                return parents[idx].first->get_output_layout(false, static_cast<size_t>(parents[idx].second));
            };
            auto get_parent_pshape = [&](size_t idx) -> ov::PartialShape {
                return parents[idx].first->get_output_pshape(static_cast<size_t>(parents[idx].second));
            };
            auto has_fused_dq = [](const program_node& p_node) -> bool {
                const auto& fp = p_node.get_fused_primitives();
                return std::any_of(fp.begin(), fp.end(), [](const fused_primitive_desc& fd) {
                    return fd.is_type<dynamic_quantize>();
                });
            };

            std::vector<bool> can_fuse_parents = { false, false };

            for (size_t i = 0; i < parents.size(); i++) {
                if (parents[i].second != 0 || parents[i].first->get_outputs_count() != 1 || has_fused_dq(*parents[i].first)) {
                    can_fuse_parents[i] = false;
                    continue;
                }
                can_fuse_parents[i] = (parents[i].first->is_type<convolution>() &&
                                       conv_supports_fusings(parents[i].first->as<convolution>())) ||
                                      (parents[i].first->is_type<mvn>() &&
                                       mvn_supports_fusings(parents[i].first->as<mvn>(),
                                                            { get_parent_layout(parents.size() - 1 - i) })) ||
                                      (parents[i].first->is_type<group_normalization>()) ||
                                      (parents[i].first->is_type<rms>()) ||
                                      (parents[i].first->is_type<deconvolution>()) ||
                                      (parents[i].first->is_type<permute>()) ||
                                      (parents[i].first->is_type<resample>()) ||
                                      (parents[i].first->is_type<space_to_depth>()) ||
                                      (parents[i].first->is_type<fully_connected>() &&
                                       fc_supports_fusings(parents[i].first->as<fully_connected>())) ||
                                      (parents[i].first->is_type<gemm>() &&
                                       gemm_supports_fusings(parents[i].first->as<gemm>())) ||
                                      (parents[i].first->is_type<batch_to_space>()) ||
                                      (parents[i].first->is_type<space_to_batch>()) ||
                                      (parents[i].first->is_type<eltwise>() &&
                                       eltwise_supports_fusings(parents[i].first->as<eltwise>())) ||
                                      (parents[i].first->is_type<gather_nd>()) ||
                                      (parents[i].first->is_type<gather_elements>()) ||
                                      (parents[i].first->is_type<scatter_nd_update>()) ||
                                      (parents[i].first->is_type<scatter_elements_update>()) ||
                                      (parents[i].first->is_type<pooling>()) ||
                                      (parents[i].first->is_type<depth_to_space>() &&
                                       dts_supports_fusings(parents[i].first->as<depth_to_space>())) ||
                                      (parents[i].first->is_type<gather>()) ||
                                      (parents[i].first->is_type<reduce>() &&
                                       reduce_supports_fusings(parents[i].first->as<reduce>())) ||
                                      (parents[i].first->is_type<lrn>()) ||
                                      (parents[i].first->is_type<lora>() &&
                                       lora_supports_fusings(parents[i].first->as<lora>())) ||
                                      (parents[i].first->is_type<broadcast>() &&
                                       broadcast_supports_fusings(parents[i].first->as<broadcast>())) ||
                                      parents[i].first->is_type<swiglu>();
            }

            // Disable fusion to a node on constant path when second input is in data flow
            for (size_t i = 0; i < parents.size(); i++) {
                can_fuse_parents[i] = can_fuse_parents[i] && (!parents[i].first->is_constant() || parents[parents.size() - 1 - i].first->is_constant());
            }

            if (node.in_shape_of_subgraph || parents[0].first->in_shape_of_subgraph || parents[1].first->in_shape_of_subgraph) {
                return;
            }

            // Filter out parents that would fail merge_allowed upfront so the other parent can still be chosen.
            for (size_t i = 0; i < parents.size(); i++) {
                if (!can_fuse_parents[i]) {
                    continue;
                }
                const auto* p_node = parents[i].first;
                const auto* peer = parents[parents.size() - 1 - i].first;
                const bool is_non_immad_conv = !supports_immad && p_node->is_type<convolution>();
                if (!is_non_immad_conv && p_node->get_users().size() != 1) {
                    can_fuse_parents[i] = false;
                    continue;
                }
                const bool allow_skip_conn_conv =
                    (is_non_immad_conv && p_node->get_users().size() > 1) ||
                    (supports_immad && p_node->is_type<convolution>() &&
                     get_parent_layout(parents.size() - 1 - i).data_type != cldnn::data_types::f32);
                if (!allow_skip_conn_conv) {
                    for (const auto& dep : p_node->get_dependencies()) {
                        if (dep.first->id() == peer->id()) {
                            can_fuse_parents[i] = false;
                            break;
                        }
                    }
                }
            }

            auto parent1 = parents[0];
            auto parent2 = parents[1];
            const auto& parent1_layout = get_parent_layout(0);
            const auto& parent2_layout = get_parent_layout(1);

            if (parent1_layout.is_static() && parent2_layout.is_static()) {
                auto p1_raw_size = parent1_layout.get_tensor().sizes();
                auto p2_raw_size = parent2_layout.get_tensor().sizes();
                for (unsigned k = 0; k < p1_raw_size.size(); k++) {
                    if (p1_raw_size[k] < p2_raw_size[k]) {
                        if (p1_raw_size[k] != 1) {
                            return;
                        }
                        can_fuse_parents[0] = false;
                    } else if (p2_raw_size[k] < p1_raw_size[k]) {
                        if (p2_raw_size[k] != 1) {
                            return;
                        }
                        can_fuse_parents[1] = false;
                    }
                }
            } else {
                // In case of dynamic shapes we check that parent & peer shapes are compatible to allow merge
                // This is required to avoid an issue when shape is partially defined and incorrectly propagated to further nodes
                // which may ruin shape inference
                // E.g. parent1 [?,?,768], parent2 [?,?,1]
                // expected eltw out shape: [?,?,768]
                // but w/o this check we can fuse eltwise to parent2 and return [?,?,1] as output shape which is unexpected
                auto parent1_pshape = get_parent_pshape(0);
                auto parent2_pshape = get_parent_pshape(1);
                auto out_pshape = node.get_output_pshape(0);

                auto are_compatible = [](const ov::PartialShape& out_shape, const ov::PartialShape& in_shape) -> bool {
                    if (out_shape.rank().get_length() != in_shape.rank().get_length()) {
                        return false;
                    }
                    bool compatible = true;
                    for (size_t i = 0; i < out_shape.size(); i++) {
                        const auto& od = out_shape[i];
                        const auto& id = in_shape[i];

                        if (od.is_static() && id.is_static()) {
                            compatible &= od.get_length() == id.get_length();
                        } else if (id.is_static()) {
                            compatible &= id.get_length() != 1;
                        }
                    }
                    return compatible;
                };

                can_fuse_parents[0] = can_fuse_parents[0] && are_compatible(out_pshape, parent1_pshape);
                can_fuse_parents[1] = can_fuse_parents[1] && are_compatible(out_pshape, parent2_pshape);
            }

#if OV_GPU_WITH_CM
            // A u2 FC eligible for the CM kernels (including any GNK FC) can only fuse post-ops supported by
            // woq_u2_epilogue and woq_u2_check_epi_operand: a single eltwise::sum, or eltwise::prod completing SwiGLU.
            for (size_t i = 0; i < parents.size(); i++) {
                auto& fc = *parents[i].first;
                if (!can_fuse_parents[i] || !fc.is_type<fully_connected>() || fc.get_input_layout(1).data_type != data_types::u2 ||
                    !fc.get_input_layout(1).is_static() || !ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::accepts_post_op_fusion(fc)) {
                    continue;
                }
                const auto& fc_node = fc.as<fully_connected>();
                const auto& fused = fc_node.get_fused_primitives();
                const bool coeffs_ok = std::all_of(prim->coefficients.begin(), prim->coefficients.end(), [](float c) {
                    return c == 1.0F;
                });
                const bool mode_ok = !fc_node.bias_term() && !node.has_fused_primitives() && coeffs_ok &&
                                     ((fused.empty() && prim->mode == eltwise_mode::sum) ||
                                      (fused.size() == 1 && fused[0].is_type<activation>() && prim->mode == eltwise_mode::prod));
                const auto N =
                    ov::intel_gpu::op::fc_weight_dims(fc.get_input_layout(1).get_partial_shape(), fc_node.get_primitive()->weights_layout).N.get_length();
                const auto& peer_layout = get_parent_layout(parents.size() - 1 - i);
                if (!mode_ok || !ov::intel_gpu::cm::woq_u2_check_epi_operand(peer_layout, node.get_output_layout(), N).empty()) {
                    can_fuse_parents[i] = false;
                }
            }
#endif

            // We should have at least one node to fuse
            if (!can_fuse_parents[0] && !can_fuse_parents[1]) {
                return;
            }

            // Choose node to fuse
            size_t fused_idx = can_fuse_parents[0] ? 0 : 1;
            size_t peer_idx  = can_fuse_parents[0] ? 1 : 0;

            auto can_swap_parents = [&]() -> bool {
                // Swap in below two cases
                //     1. Both branches have same data type. Select branch with lower processing number.
                //     2. Peer node has fp32 output type, but fused node - int8.
                //         - In that case we have to fuse to the branch with fp32 out type to avoid fp32 blobs in the quantized graph.
                //
                if (can_fuse_parents[peer_idx]) {
                    auto p1_pnum = p.get_processing_order().get_processing_number(parents[fused_idx].first);
                    auto p2_pnum = p.get_processing_order().get_processing_number(parents[peer_idx].first);
                    auto p1_dt = get_parent_layout(fused_idx).data_type;
                    auto p2_dt = get_parent_layout(peer_idx).data_type;
                    // Notice:
                    //     - If current node has two parent nodes and one of the parent nodes is what has been fused with some nodes,
                    //       and which is not the last one of the fused primitives, the current node should be fused to that node.
                    //     - See example graph and description below.
                    //         : Where [convolution1 - parent1 - eltwise1] have been fused to convolution1,
                    //               1) if parent1 exists in fusing_history as the node to which the current node will be fused,
                    //               2) and parent1 is not the last one among the primitives fused to convolution1
                    //                  (e.g. eltwise1, eltwise2, eltwise3 and eltwise4 will be fused to convolution1 the last one is eltwise4),
                    //           current node should be fused into [convolution1 - parent1 - eltwise1] without index swapping.
                    //         : There is no problem with swapping index when eltwise1 has not yet been fused at the time of fusing current node.
                    //
                    //                convolution1    convolution2
                    //                      |             |
                    //                   parent1       parent2
                    //                   /     \       /
                    //           eltwise1       current
                    //               |             |
                    //           eltwise2          |
                    //                \            |
                    //             eltwise3 -- eltwise4
                    //
                    for (auto& fused_prim : parents[fused_idx].first->get_fused_primitives()) {
                        auto iter = fusing_history.find(node.id());
                        if (iter != fusing_history.end()) {
                            for (auto id : iter->second) {
                                if (id.first == fused_prim.desc->id &&
                                    id.first != parents[fused_idx].first->get_fused_primitives().back().desc->id) {
                                    return false;
                                }
                            }
                        }
                    }
                    if (p1_pnum < p2_pnum && p1_dt == p2_dt) {
                        return true;
                    }
                    if (data_type_traits::is_floating_point(p2_dt) && !data_type_traits::is_floating_point(p1_dt)) {
                        return true;
                    }
                }
                return false;
            };

            if (can_swap_parents()) {
                std::swap(fused_idx, peer_idx);
            }

            auto* fused_node = parents[fused_idx].first;
            auto* peer_node = parents[peer_idx].first;

            // Avoid fusing with GEMM from the LoRA pattern, that can be optimized in case of empty adapters
            if (fused_node->is_type<gemm>()) {
                bool is_fc_lora = peer_node->is_type<fully_connected>() ||
                                  (peer_node->is_type<crop>() &&
                                   peer_node->get_dependency(0).is_type<fully_connected>());

                bool is_conv_lora = peer_node->is_type<convolution>();

                bool is_gemm_lora = peer_node->is_type<gemm>() &&
                                    fused_node->get_input_pshape().rbegin()->is_dynamic();

                if (is_fc_lora || is_conv_lora || is_gemm_lora) {
                    if (!can_fuse_parents[peer_idx]) {
                        return;
                    }
                    std::swap(peer_node, fused_node);
                    std::swap(peer_idx, fused_idx);
                }
            }

            if (lo.has_all_enabled_onednn_impls_optimization_attribute() && layout_optimizer::is_primitive_implemented_for_onednn(*fused_node)) {
                auto eltw_in_size = get_parent_layout(peer_idx);
                if (eltw_in_size.is_dynamic()
                    // this whitelist condition is temporarily and to be relaxed soon.
                    && !fused_node->is_type<fully_connected>() && !fused_node->is_type<convolution>() && !fused_node->is_type<gemm>()) {
                    return;
                }
            }
            if (parent1.first->is_type<convolution>() && !conv_supports_fusings(parent1.first->as<convolution>())) {
                return;
            }

            if (parent2.first->is_type<convolution>() && !conv_supports_fusings(parent2.first->as<convolution>())) {
                return;
            }

            bool merge_allowed = true;
            // If fused node is not convolution and fused node has multiple users,
            //  follow the legacy checking rule
            if (!supports_immad && fused_node->is_type<convolution>() && fused_node->get_users().size() > 1) {
                // Allowed new pattern: Elt1, Act, Elt2, Elt3, Elt4 are fused to Conv1
                // * Conv1 -> Eltw1(Add) -> Act(Clamp) -> Eltw2(Mul) -> Eltw3(Mul) -> Eltw4(Add) -> Conv2
                // *   \–----------------------------------->/                          \---------> Eltw5(Div)
                //
                // Extended eltwise fusiblity checking rules
                //
                // 1. All fusing nodes should be eltwise or activation node
                // 2. All intermediate fusing nodes except last fusing node(i.e. Elt4) should have only eltwise or activation node as user.
                // 3. Currently eltwise and activations are allowed to be fused from multiple branches,
                //      but technically other fusable operations can be allowed too in the future.
                // 4. When node_queue has only one node, the while loop is ended and this node is fused to fused node(Conv1)
                //      node_queue having one node means all user nodes from fused node(Conv1) converge at that node.
                // 5. if node_queue has multiple nodes even if the level of current_node is max_levels, it cannot be fused.
                std::deque<std::pair<cldnn::program_node*, size_t>> node_queue; //std::pair<cldnn::program_node*, layer level>
                std::vector<cldnn::program_node*> node_history;
                node_queue.push_back(std::make_pair(fused_node, 0));

                const uint8_t max_levels = 5;
                do {
                    // Pop the current node from node_queue
                    // Add the current node to the node_history to verfiy the trace of checking
                    auto current_node = node_queue.front();
                    node_queue.pop_front();
                    if (std::find(node_history.begin(), node_history.end(), current_node.first) == node_history.end()) {
                        node_history.push_back(current_node.first);
                    }

                    if (current_node.second > max_levels) {
                        return;
                    }

                    // Push node to node_queue
                    // If the node is already existed in node_queue, do not add it to the node_queue.
                    auto push_node_queue = [&](cldnn::program_node* in_node, size_t level) {
                        auto iter = std::find_if(node_queue.begin(), node_queue.end(), [&](std::pair<cldnn::program_node*, size_t> element) {
                            return (in_node->id() == element.first->id());
                        });
                        if (iter == node_queue.end()) {
                            node_queue.push_back(std::make_pair(in_node, level));
                        }
                    };

                    // If the any user node is not eltwise(mul / add mode) and activation,
                    // the current node will be considered as last node and put it back into the node_queue
                    auto curr_users = current_node.first->get_users();
                    auto invalid_user_iter = std::find_if(curr_users.begin(), curr_users.end(), [&](cldnn::program_node* user) {
                        return (user->is_output() ||
                                    ((!user->is_type<eltwise>() || user->get_primitive()->input.size() != 2 ||
                                        !(std::find(supported_modes.begin(), supported_modes.end(),
                                        (user->as<eltwise>()).get_primitive()->mode) != supported_modes.end())) &&
                                    (!user->is_type<activation>() || user->get_dependency(0).get_users().size() != 1)));
                    });

                    if (invalid_user_iter != curr_users.end()) {
                        // If fused_node(i.e. Conv1) have invalid user node(that is not activation and eltwise ndoe), it cannot be fused
                        if (fused_node->id() == current_node.first->id()) {
                            return;
                        }
                        push_node_queue(current_node.first, (current_node.second+1));
                        continue;
                    }

                    // Add user node in current node to the queue
                    // But, do not add the node that passed once, it is checked using node_history
                    for (auto& user : curr_users) {
                        auto iter = std::find(node_history.begin(), node_history.end(), user);
                        if (iter == node_history.end()) {
                            push_node_queue(user, current_node.second + 1);
                        }
                    }
                } while (node_queue.size() > 1);
            } else if (supports_immad && fused_node->is_type<convolution>() && get_parent_layout(peer_idx).data_type != cldnn::data_types::f32) {
                // For convolution, peer_node can be a parent of fused_node in case of skip connections
                // For f32, fusing results in poorer performance
                merge_allowed = fused_node->get_users().size() == 1;
            } else {
                merge_allowed = fused_node->get_users().size() == 1;
                for (const auto& parent : fused_node->get_dependencies()) {
                    if (parent.first->id() == peer_node->id()) {
                        merge_allowed = false;
                    }
                }
            }

            if (!merge_allowed) {
                return;
            }

            if (p.get_processing_order().get_processing_number(fused_node) < p.get_processing_order().get_processing_number(peer_node)) {
                recalc_processing_order = true;
            }

            // [WA]: Resample + Eltwise fusing causes accuracy issues without processing order update.
            // As in both cases processing order is valid, the issue might be connected with memory pool
            if (fused_node->is_type<resample>()) {
                recalc_processing_order = true;
            }

            p.fuse_nodes(*fused_node, node, &fusing_history);
        };

        auto fuse_dynamic_quantize_f = [&](dynamic_quantize_node& dynamic_quantize_node) {
            GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 0) {
                GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 14)
                    return;
            }
            auto [input_ptr, input_port] = dynamic_quantize_node.get_dependency_with_port(0);
            auto& input_data = *input_ptr;
            const bool is_rms_parent = input_data.is_type<rms>();
            const bool is_mvn_parent = input_data.is_type<mvn>();
            if ((!is_rms_parent && !is_mvn_parent) || input_port != 0 || input_data.get_dependencies().empty()) {
                return;
            }
            if (is_rms_parent && input_data.as<rms>().get_primitive()->emit_residual_sum) {
                if (input_data.is_output()) {
                    return;
                }
                bool has_port0_dq_user = false;
                for (const auto* u : input_data.get_users()) {
                    for (const auto& dep : u->get_dependencies()) {
                        if (dep.first == &input_data && dep.second == 0) {
                            if (u != &dynamic_quantize_node) {
                                return;
                            }
                            has_port0_dq_user = true;
                        }
                    }
                }
                if (!has_port0_dq_user) {
                    return;
                }
            } else if (input_data.get_users().size() != 1) {
                return;
            }

            if (input_data.in_shape_of_subgraph || dynamic_quantize_node.in_shape_of_subgraph) {
                return;
            }

            if (is_rms_parent) {
                // Incompatible with feature axis.
                const auto rms_prim = input_data.as<rms>().get_primitive();
                const auto& in_ps = input_data.get_input_layout(0).get_partial_shape();
                if (in_ps.rank().is_dynamic() || in_ps.size() < 1) {
                    return;
                }
                const int64_t rank = static_cast<int64_t>(in_ps.size());
                const int64_t norm_axis = rms_prim->axis < 0 ? rms_prim->axis + rank : rms_prim->axis;
                if (norm_axis != rank - 1) {
                    return;
                }
            } else if (is_mvn_parent) {
                const auto mvn_prim = input_data.as<mvn>().get_primitive();
                const auto in_pshape = input_data.get_input_layout(0).get_partial_shape();
                if (in_pshape.rank().is_dynamic() || in_pshape.size() < 2 || in_pshape.size() > 4) {
                    return;
                }
                const int64_t rank = static_cast<int64_t>(in_pshape.size());
                auto axes = mvn_prim->reduction_axes;
                for (auto& a : axes) {
                    if (a < 0) {
                        a += rank;
                    }
                }
                bool valid_mvn_axes = false;
                if (rank == 2) {
                    valid_mvn_axes = (axes.size() == 1 && axes[0] == 1);
                } else if (rank == 3) {
                    valid_mvn_axes = !mvn_prim->across_channels() && (axes.size() == 1 && axes[0] == 2);
                } else if (rank == 4) {
                    valid_mvn_axes = !mvn_prim->across_channels() &&
                                     !mvn_prim->requires_alignment(in_pshape) &&
                                     in_pshape[2].is_static() && in_pshape[2].get_length() == 1 &&
                                     std::find(axes.begin(), axes.end(), int64_t{3}) != axes.end() &&
                                     std::find(axes.begin(), axes.end(), int64_t{0}) == axes.end();
                }
                if (!valid_mvn_axes) {
                    return;
                }
            }

            auto dyn_quan_prim = dynamic_quantize_node.get_primitive();
            auto attrs = dyn_quan_prim->attrs;

            bool is_mxfp8 = is_rms_parent &&
                            attrs.scale_dt == ov::element::f8e8m0 &&
                            (attrs.quantization_dt == ov::element::f8e4m3 || attrs.quantization_dt == ov::element::f8e5m2) &&
                            !attrs.group_sizes.empty() && attrs.group_sizes.back() == 32;

            bool is_int8_sym = false;
            if (!is_mxfp8) {
                const layout norm_in_layout = input_data.get_input_layout(0);
                const layout act_layout = input_data.get_output_layout();
                dynamic_quantize_node.get_output_layouts();
                const layout dq_out_layout = std::as_const(dynamic_quantize_node).get_output_layout(0);
                const auto pshape = act_layout.get_partial_shape();
                const bool is_dyn = dynamic_quantize_node.is_dynamic() || input_data.is_dynamic();
                const auto unfused_dt = act_layout.data_type;

                bool dq_outputs_unpadded = true;
                for (size_t out_i = 0; out_i < dynamic_quantize_node.get_outputs_count(); ++out_i) {
                    const auto& out_lay = std::as_const(dynamic_quantize_node).get_output_layout(out_i);
                    if (out_lay.data_padding || out_lay.data_padding.is_dynamic()) {
                        dq_outputs_unpadded = false;
                        break;
                    }
                }

                const bool plain_unpadded =
                    cldnn::one_of(norm_in_layout.format, {format::bfyx, format::bfzyx}) &&
                    cldnn::one_of(act_layout.format, {format::bfyx, format::bfzyx}) &&
                    cldnn::one_of(dq_out_layout.format, {format::bfyx, format::bfzyx}) &&
                    (!is_dyn || (norm_in_layout.format == format::bfyx &&
                                 act_layout.format == format::bfyx &&
                                 dq_out_layout.format == format::bfyx &&
                                 (pshape.size() == 2 || pshape.size() == 3 ||
                                  (pshape.size() == 4 && pshape[2].is_static() && pshape[2].get_length() == 1)))) &&
                    norm_in_layout.get_partial_shape() == pshape &&
                    !norm_in_layout.data_padding &&
                    !norm_in_layout.data_padding.is_dynamic() &&
                    !act_layout.data_padding &&
                    !act_layout.data_padding.is_dynamic() &&
                    dq_outputs_unpadded &&
                    cldnn::one_of(norm_in_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) &&
                    (is_dyn ? cldnn::one_of(unfused_dt, {data_types::f16, data_types::bf16})
                            : cldnn::one_of(unfused_dt, {data_types::f16, data_types::bf16, data_types::f32}));

                const int64_t data_size =
                    (pshape.rank().is_static() && pshape.rank().get_length() > 0 && pshape.rbegin()->is_static())
                        ? pshape.rbegin()->get_length()
                        : 0;

                bool valid_gamma = true;
                if (is_rms_parent && input_data.as<rms>().get_primitive()->elementwise_affine) {
                    if (input_data.get_dependencies().size() < 2) {
                        valid_gamma = false;
                    } else {
                        const auto& gamma_layout = input_data.get_input_layout(1);
                        if (!gamma_layout.is_static() || gamma_layout.data_padding || gamma_layout.data_padding.is_dynamic() ||
                            (gamma_layout.count() != 1 && gamma_layout.count() < 16)) {
                            valid_gamma = false;
                        }
                    }
                }

                bool valid_fused_ops = true;
                for (const auto& f : input_data.get_fused_primitives()) {
                    if (f.is_type<reorder>()) {
                        const auto r_prim = f.typed_desc<reorder>();
                        if (r_prim->has_surface_input() ||
                            !r_prim->subtract_per_feature.empty() ||
                            f.has_outer_dep() ||
                            f.output_layouts.empty() ||
                            f.input_layout.format != act_layout.format ||
                            f.get_output_layout().format != act_layout.format ||
                            f.input_layout.get_partial_shape() != pshape ||
                            f.get_output_layout().get_partial_shape() != pshape ||
                            f.get_output_layout().data_padding ||
                            f.get_output_layout().data_padding.is_dynamic() ||
                            !cldnn::one_of(f.get_output_layout().data_type, {data_types::f16, data_types::bf16, data_types::f32})) {
                            valid_fused_ops = false;
                            break;
                        }
                        continue;
                    }
                    if (!f.is_type<eltwise>() && !f.is_type<activation>()) {
                        valid_fused_ops = false;
                        break;
                    }
                    if (f.output_layouts.empty() ||
                        !cldnn::one_of(f.get_output_layout().data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                        f.get_output_layout().data_padding ||
                        f.get_output_layout().data_padding.is_dynamic()) {
                        valid_fused_ops = false;
                        break;
                    }
                    if (f.has_outer_dep()) {
                        for (size_t dep_i = 0; dep_i < f.deps.size(); ++dep_i) {
                            const size_t in_idx = static_cast<size_t>(f.outer_dep_start_idx) + dep_i;
                            if (in_idx >= input_data.get_dependencies().size()) {
                                valid_fused_ops = false;
                                break;
                            }
                            const auto& dep_layout = input_data.get_input_layout(in_idx);
                            const auto& dep_pshape = dep_layout.get_partial_shape();
                            if (dep_pshape.rank().is_dynamic() ||
                                dep_layout.data_padding || dep_layout.data_padding.is_dynamic() ||
                                !cldnn::one_of(dep_layout.format, {format::bfyx, format::bfzyx})) {
                                valid_fused_ops = false;
                                break;
                            }
                            const bool is_static_scalar = dep_layout.is_static() && dep_layout.count() == 1;
                            if (!is_static_scalar) {
                                if (dep_layout.format != act_layout.format || dep_pshape.size() != pshape.size() ||
                                    dep_pshape.size() == 0) {
                                    valid_fused_ops = false;
                                    break;
                                }
                                const size_t last_d = pshape.size() - 1;
                                if (!dep_pshape[last_d].is_static() ||
                                    (dep_pshape[last_d].get_length() != 1 && dep_pshape[last_d].get_length() != data_size)) {
                                    valid_fused_ops = false;
                                    break;
                                }
                                for (size_t d = 0; d < last_d; ++d) {
                                    if (pshape[d].is_dynamic()) {
                                        if (dep_pshape[d].is_static() && dep_pshape[d].get_length() == 1) {
                                            continue;
                                        }
                                        if (!pshape[d].compatible(dep_pshape[d])) {
                                            valid_fused_ops = false;
                                            break;
                                        }
                                    } else if (!dep_pshape[d].is_static() ||
                                               (dep_pshape[d].get_length() != 1 && dep_pshape[d].get_length() != pshape[d].get_length())) {
                                        valid_fused_ops = false;
                                        break;
                                    }
                                }
                                if (!valid_fused_ops) {
                                    break;
                                }
                            }
                        }
                        if (!valid_fused_ops) {
                            break;
                        }
                    }
                }

                bool all_users_fc = !dynamic_quantize_node.get_users().empty();
                size_t dq_rows_per_tok = 1;
                bool dq_rows_per_tok_set = false;
                for (const auto& user : dynamic_quantize_node.get_users()) {
                    const fully_connected_node* fc_u = nullptr;
                    bool via_reshape = false;
                    if (user->is_type<fully_connected>()) {
                        fc_u = &user->as<fully_connected>();
                    } else if (user->is_type<reshape>() &&
                               user->get_users().size() == 1 &&
                               user->get_users().front()->is_type<fully_connected>()) {
                        fc_u = &user->get_users().front()->as<fully_connected>();
                        via_reshape = true;
                    } else {
                        all_users_fc = false;
                        break;
                    }

                    bool consumes_port0 = false;
                    for (const auto& dep : user->get_dependencies()) {
                        if (dep.first == &dynamic_quantize_node && dep.second == 0) {
                            consumes_port0 = true;
                            break;
                        }
                    }
                    if (consumes_port0) {
                        size_t user_rows_per_tok = 1;
                        if (via_reshape && data_size > 0) {
                            size_t fc_K = 0;
                            const auto& fc_in0_ps = fc_u->get_input_layout(0).get_partial_shape();
                            if (fc_in0_ps.rank().is_static() && fc_in0_ps.size() >= 2 && fc_in0_ps.rbegin()->is_static()) {
                                fc_K = static_cast<size_t>(fc_in0_ps.rbegin()->get_length());
                            } else if (fc_u->get_dependencies().size() > 1) {
                                const auto w_k = ov::intel_gpu::op::fc_weight_dims(
                                    fc_u->get_input_layout(1).get_partial_shape(),
                                    fc_u->get_primitive()->weights_layout).K;
                                if (w_k.is_static()) {
                                    fc_K = static_cast<size_t>(w_k.get_length());
                                }
                            }
                            const size_t ds_u = static_cast<size_t>(data_size);
                            if (fc_K > ds_u && (fc_K % ds_u) == 0) {
                                user_rows_per_tok = fc_K / ds_u;
                            }
                        }
                        if (!dq_rows_per_tok_set) {
                            dq_rows_per_tok = user_rows_per_tok;
                            dq_rows_per_tok_set = true;
                        } else if (dq_rows_per_tok != user_rows_per_tok) {
                            all_users_fc = false;
                            break;
                        }
                    }
                }

                bool valid_skip_policy = false;
                if (is_dyn) {
                    valid_skip_policy = all_users_fc;
                } else {
                    size_t input_batch = act_layout.batch();
                    if (act_layout.format == format::bfyx && pshape.size() != 2) {
                        input_batch = act_layout.batch() * act_layout.feature();
                    }
                    valid_skip_policy =
                        !all_users_fc ||
                        (input_batch > p.get_config().get_dynamic_quantization_threshold() * dq_rows_per_tok);
                }

                const bool valid_precomp_reduction =
                    !attrs.precomputed_reduction ||
                    (!attrs.group_sizes.empty() && attrs.group_sizes.back() == 128 &&
                     attrs.precomputed_reduction_dt == ov::element::i32);
                const bool valid_gs = attrs.group_sizes.back() == 128 ||
                                      (attrs.group_sizes.back() == UINT64_MAX && !attrs.precomputed_reduction);
                const bool valid_attrs =
                    attrs.quantization_dt == ov::element::i8 &&
                    attrs.scale_dt == ov::element::f16 &&
                    attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
                    attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar &&
                    !attrs.group_sizes.empty() &&
                    std::all_of(attrs.group_sizes.begin(), attrs.group_sizes.end() - 1, [](uint64_t g) {
                        return g == 1;
                    }) &&
                    valid_gs &&
                    valid_precomp_reduction;

                bool valid_tiling = data_size >= 128 && (data_size % 128) == 0;
                if (valid_tiling) {
                    const auto& dev_info = p.get_engine().get_device_info();
                    const size_t in_elem_bytes = ov::element::Type(norm_in_layout.data_type).size();
                    const size_t max_lws = std::min<size_t>(
                        dev_info.max_work_group_size,
                        in_elem_bytes > 0 ? (dev_info.max_local_mem_size / (2 * in_elem_bytes)) : dev_info.max_work_group_size);
                    const size_t groups_128 = static_cast<size_t>(data_size) / 128;
                    if (is_mvn_parent) {
                        const bool is_per_token = !attrs.group_sizes.empty() && attrs.group_sizes.back() == UINT64_MAX;
                        const size_t mvn_lws = (is_per_token && (data_size % 256) == 0 && max_lws >= 256) ? 256 : 128;
                        const size_t mvn_iters = static_cast<size_t>(data_size) / mvn_lws;
                        valid_tiling = dev_info.supports_work_group_collective_functions &&
                                       max_lws >= 128 &&
                                       mvn_iters >= 1 &&
                                       mvn_iters <= 64;
                    } else {
                        const size_t max_sg = std::min<size_t>({size_t{32}, groups_128, max_lws / 16});
                        bool found_sg = false;
                        for (size_t num_sg = max_sg; num_sg >= 1; --num_sg) {
                            if ((groups_128 % num_sg) == 0 && (groups_128 / num_sg) * 8 <= 64) {
                                found_sg = true;
                                break;
                            }
                        }
                        valid_tiling = found_sg;
                    }
                }

                is_int8_sym = plain_unpadded &&
                              valid_gamma &&
                              valid_skip_policy &&
                              valid_fused_ops &&
                              valid_attrs &&
                              valid_tiling;
            }

            if (!is_mxfp8 && !is_int8_sym) {
                return;
            }

            p.fuse_nodes(input_data, dynamic_quantize_node, &fusing_history);
        };

        // Debug config DISABLE_POST_OPS_FUSION=11 to 14 specify enabling only one of fusions activation, quantize, eltwise and dynamic quantize
        program_helpers::do_for_types<activation, quantize, eltwise, dynamic_quantize>(*node,
                fuse_activation_f,
                fuse_quantize_f,
                fuse_eltwise_f,
                fuse_dynamic_quantize_f);
    }

    // Need to update processing order to handle cases when peer node processing number is greater
    // than fused node one
    if (recalc_processing_order) {
        p.get_processing_order().calc_processing_order(p);
    }
}

void prepare_primitive_fusing::fuse_constant_transposes(program& p) {
    auto& lo = p.get_layout_optimizer();

    std::function<const program_node*(const program_node*)> get_weightable_node = [&get_weightable_node](const program_node* node) -> const program_node* {
        if (node->get_users().empty()) {
            return nullptr;
        }

        const auto* next_node = node->get_users().front();

        if (next_node->is_type<fully_connected>() ||
            next_node->is_type<deconvolution>() ||
            next_node->is_type<convolution>()) {
            size_t weights_offset = next_node->get_primitive()->input_size();
            std::vector<size_t> valid_weights_indices = {next_node->get_primitive()->input_size()};
            if (next_node->is_type<fully_connected>()) {
                const auto& fc = next_node->as<fully_connected>();
                auto desc = fc.get_primitive();
                if (desc->compressed_weights) {
                    size_t scale_idx = weights_offset + (fc.bias_term() ? 2 : 1);
                    valid_weights_indices.push_back(scale_idx);
                    if (desc->decompression_zero_point.is_valid()) {
                        valid_weights_indices.push_back(scale_idx + 1);
                    }
                }
            }

            for (auto& widx : valid_weights_indices) {
                if (&next_node->get_dependency(widx) == node) {
                    return next_node;
                }
            }
            return nullptr;
        }

        if (node->is_constant() && node->get_users().size() == 1) {
            return get_weightable_node(next_node);
        }

        return nullptr;
    };

    auto convert_data_format_by_order = [](format fmt, const std::vector<uint16_t>& order) -> format {
        const auto& old_order = fmt.dims_order();
        auto new_order = old_order;

        for (size_t i = 0; i < order.size(); ++i) {
            new_order[i] = old_order[order[i]];
        }

        return format::find_format(new_order, fmt.block_sizes());
    };

    std::vector<std::pair<program_node*, program_node*>> to_replace_nodes;

    auto& proc_order = p.get_processing_order();
    auto itr = proc_order.begin();
    while (itr != proc_order.end()) {
        const auto& node = *itr++;

        if (!node->is_type<permute>()) {
            continue;
        }

        auto& permute_node = node->as<permute>();

        const auto* weightable_node = get_weightable_node(&permute_node);

        if (weightable_node == nullptr || !permute_node.get_dependency(0).is_type<data>()) {
            continue;
        }

        auto& prev_const = permute_node.get_dependency(0).as<data>();

        if (prev_const.get_users().size() != 1) {
            continue;
        }

        const bool is_onednn = lo.get_preferred_impl_type(const_cast<program_node&>(*weightable_node), format::any /*dummy*/) == impl_types::onednn;
        auto permute_order = permute_node.get_primitive()->permute_order;
        // Assumption that fc weights will be reshaped to 2d
        if (permute_order.size() != 2 && weightable_node->is_type<fully_connected>()) {
            // The onednn reorder below works on the N-D layout, where {1,0} doesn't swap the last two dims; the kept permute is constant-folded.
            if (is_onednn) {
                continue;
            }
            if (permute_order == std::vector<uint16_t>{0, 2, 1} ||
                permute_order == std::vector<uint16_t>{0, 1, 3, 2}) {
                // The {1, 0} order swaps the two outermost dims of the constant layout. That equals the original
                // permute only when the constant data lives in those two dims, i.e. it is already 2d
                // (e.g. [N, K, 1] or a rank-2 constant). A constant such as [1, N, K] keeps its data in the inner
                // dims, and swapping the outer ones would reinterpret the [N, K] buffer as [K, N].
                const auto& const_pshape = prev_const.get_output_layout().get_partial_shape();
                if (const_pshape.is_dynamic()) {
                    continue;
                }
                bool data_in_outer_dims = true;
                for (size_t i = 2; i < const_pshape.size(); ++i) {
                    if (const_pshape[i].get_length() != 1) {
                        data_in_outer_dims = false;
                        break;
                    }
                }
                if (!data_in_outer_dims) {
                    continue;
                }
                permute_order = {1, 0};
            } else {
                continue;
            }
        }

        format new_fmt = format::any;
        try {
            new_fmt = convert_data_format_by_order(prev_const.get_output_layout().format, permute_order);
        } catch(ov::Exception&) {
            continue;
        }

        layout updated_const_layout = prev_const.get_output_layout();
        updated_const_layout.format = new_fmt;
        updated_const_layout.set_partial_shape(permute_node.get_output_pshape());

        p.extract_and_remove(permute_node);

        const auto& new_mem = p.get_engine().reinterpret_buffer(prev_const.get_attached_memory(), updated_const_layout);

        auto new_const_prim = std::make_shared<data>(prev_const.id() + "_fused_with_transpose", new_mem);
        auto& new_const_node = p.get_or_create(new_const_prim);

        p.replace(prev_const, new_const_node);
        new_const_node.recalc_output_layout(false);

        // Add format reorder in case of onednn to avoid overhead during execution on weights memory allocation
        if (is_onednn) {
            const auto& const_users = new_const_node.get_users();
            auto* next_node = const_users.front();
            bool can_be_fused = const_users.size() == 1 &&
                                next_node->is_type<reorder>() &&
                                next_node->as<reorder>().is_simple_reorder() &&
                                next_node->get_users().size() == 1;
            if (can_be_fused) {
                layout reorder_layout = next_node->get_output_layout();
                reorder_layout.format = format::bfyx;

                auto new_reorder = std::make_shared<reorder>(next_node->id() + "_reorder_fmt", new_const_node.id(), reorder_layout);
                auto& new_reorder_node = p.get_or_create(new_reorder);
                to_replace_nodes.emplace_back(std::make_pair(next_node, &new_reorder_node));
            } else {
                layout reorder_layout = new_const_node.get_output_layout();
                reorder_layout.format = format::bfyx;

                auto new_reorder = std::make_shared<reorder>(new_const_node.id() + "_reorder_fmt", new_const_node.id(), reorder_layout);
                auto& new_reorder_node = p.get_or_create(std::move(new_reorder));
                p.add_intermediate(new_reorder_node,
                                   *next_node,
                                   new_const_node,
                                   /*connect_int_node_with_old_dep=*/true,
                                   /*move_usrs_of_prev_to_node=*/true);
                new_reorder_node.recalc_output_layout(false);
            }
        }
    }

    for (auto& nodes : to_replace_nodes) {
        p.replace(*nodes.first, *nodes.second);
        nodes.second->recalc_output_layout(false);
    }
}

void prepare_primitive_fusing::optimize_fused_ops(program& p) {
    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        auto node_itr = itr++;
        const auto& node = (*node_itr);

        if (!node->has_fused_primitives()) {
            continue;
        }

        // TODO: try more optimizations:
        // 1. clamp optimization
        // 2. fuse conv bias to quantize shift
        auto& fused_prims = node->get_fused_primitives();

        auto remove_deps_of_node = [&](cldnn::fused_primitive_desc& desc) {
            for (auto& prim : fused_prims) {
                if (desc.desc->id == prim.desc->id) {
                    continue;
                }
                auto rm_iter = prim.fused_deps.find(desc.desc->id);
                if (rm_iter != prim.fused_deps.end()) {
                    prim.fused_deps.erase(rm_iter);
                    prim.fused_deps.insert(desc.fused_deps.begin(), desc.fused_deps.end());
                }
            }
        };

        // Drop relu if the next fused op is quantize with u8 output and no in_shift
        auto fp_itr = fused_prims.begin();
        while (fp_itr != fused_prims.end()) {
            auto curr_itr = fp_itr++;
            if (fp_itr == fused_prims.end()) {
                break;
            }

            auto& fp = *curr_itr;
            auto& fp_next = *fp_itr;
            if (fp.is_type<activation>() && fp_next.is_type<quantize>()) {
                const auto& act_prim = fp.typed_desc<activation>();
                const auto& quant_param = fp_next.get_typed_fuse_params<QuantizeFuseParams>();

                bool can_skip = fp.deps.empty() && data_type_traits::is_i8_u8(fp_next.get_output_layout().data_type);
                can_skip &= ((act_prim->activation_function == activation_func::relu) && (act_prim->additional_params.a == 0.0F));
                can_skip &= (quant_param->_scale_shift_opt && !quant_param->_need_pre_shift);

                if (can_skip) {
                    remove_deps_of_node(fp);
                    fp_itr = fused_prims.erase(curr_itr);
                }
            }
        }
    }
}
