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
#include "paged_causal_conv1d_inst.h"
#include "pass_manager.h"
#include "permute_inst.h"
#include "pooling_inst.h"
#include "program_helpers.h"
#include "proposal_inst.h"
#include "quantize_inst.h"
#include "reduce_inst.h"
#include "registry/registry.hpp"
#include "resample_inst.h"
#include "reshape_inst.h"
#include "reverse_sequence_inst.h"
#include "rms_inst.h"
#include "roi_pooling_inst.h"
#include "scatter_elements_update_inst.h"
#include "scatter_nd_update_inst.h"
#include "scatter_update_inst.h"
#include "select_inst.h"
#include "shape_of_inst.h"
#include "shuffle_channels_inst.h"
#include "softmax_inst.h"
#include "space_to_batch_inst.h"
#include "space_to_depth_inst.h"
#include "strided_slice_inst.h"
#include "swiglu_inst.h"
#ifdef ENABLE_ONEDNN_FOR_GPU
#include <impls/onednn/utils.hpp>
#endif

#if OV_GPU_WITH_CM
#include "impls/cm/fully_connected_woq_u2.hpp"
#endif

using namespace cldnn;

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
// The oneDNN FullyConnected kernel is the only implementation that executes the non-transposed (KN)
// weight layout, and for uncompressed f16/bf16 weights it only produces {f16, f32, i8} output
// (fully_connected_onednn.hpp f16f16_case / bf16bf16_case). The OCL FC implementations do accept u8
// output, but they reject non-transposed weights (fully_connected_impls.cpp requires weights_transposed).
// Hence an uncompressed f16/bf16 FC with weights_transposed == false and a final u8 output has no
// executable implementation. Declining the quantize fusion keeps the FC on its float output type and
// leaves the u8 conversion to the separate quantize primitive, which is executable on every backend and
// leaves the KN layout selection untouched.
//
// The predicate is deliberately narrow: only the impossible intersection is rejected. f32 and i8/u8
// inputs keep u8-output fusion (oneDNN f32f32_case has no output restriction and u8s8_case accepts u8),
// transposed (NK) f16 FCs keep it on the OCL path, and compressed/WOQ FCs run their own kernels with
// their own post-op admission.
bool fc_output_dtype_is_executable(const program_node& fc, const data_types out_dt) {
    if (!fc.is_type<fully_connected>() || out_dt != data_types::u8) {
        return true;
    }
    const auto& prim = fc.as<fully_connected>().get_primitive();
    if (prim->compressed_weights || prim->weights_transposed) {
        return true;
    }
    const auto in_dt = fc.get_input_layout(0).data_type;
    const bool uncompressed_half = in_dt == data_types::f16 || in_dt == data_types::bf16;
    return !uncompressed_half;
}
}  // namespace
#endif  // ENABLE_ONEDNN_FOR_GPU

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

// Equal partial shapes do not prove equal shapes: a dynamic dimension of a broadcasting eltwise can be 1 in one input only.
// Returns true if the shape of the given input is the output shape for any runtime value of the dynamic dimensions.
static bool defines_eltwise_output_shape(const eltwise_node& node, size_t input_index) {
    const auto target = node.get_input_layout(input_index).get_partial_shape();
    for (size_t i = 0; i < node.get_primitive()->input.size(); i++) {
        if (i == input_index) {
            continue;
        }
        const auto other = node.get_input_layout(i).get_partial_shape();
        if (other.size() != target.size()) {
            return false;
        }
        for (size_t d = 0; d < target.size(); d++) {
            const bool other_is_one = other[d].is_static() && other[d].get_length() == 1;
            const bool target_is_not_one = target[d].is_static() && target[d].get_length() != 1;
            if (!other_is_one && !target_is_not_one) {
                return false;
            }
        }
    }
    return true;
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

        // fuse_bias_f() replaces the node by a new one, which would lose the fused swiglu
        bool has_fused_swiglu = false;
        for (const auto& dep : eltw_node.get_dependencies()) {
            auto& fused_prims = dep.first->get_fused_primitives();
            if (std::any_of(fused_prims.begin(), fused_prims.end(), [](const fused_primitive_desc& f_desc) {
                return f_desc.is_type<swiglu>();
            })) {
                GPU_DEBUG_TRACE_DETAIL << "Skip fusing " << eltw_node.id() << " to " << dep.first->id() << " because "
                                       << dep.first->id() << " has fused swiglu." << std::endl;
                has_fused_swiglu = true;
                break;
            }
        }
        if (has_fused_swiglu) {
            continue;
        }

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
            } else if (eltw_node.get_dependency(non_const_dep_idx).is_type<deconvolution>()) {
                if (broadcast_type != ov::op::AutoBroadcastType::NUMPY && broadcast_type != ov::op::AutoBroadcastType::NONE) {
                    continue;
                }
                // Same per channel check as for static shapes; the output may be dynamic, so take the features from the weights
                auto& deconv = eltw_node.get_dependency(non_const_dep_idx).as<deconvolution>();
                const auto& weights_layout = deconv.weights().get_output_layout();
                if (weights_layout.is_dynamic()) {
                    continue;
                }
                const auto oiyx_weights = weights_layout.convert_to_weights_layout(deconv.get_primitive()->grouped_weights_shape);
                const auto out_features = oiyx_weights.group() * oiyx_weights.ofm();
                const auto& const_layout = eltw_node.get_dependency(const_dep_idx.value()).get_output_layout();
                // NUMPY broadcasting right-aligns a lower rank constant, so its dim 1 would not be the channel axis
                if (const_layout.get_partial_shape().size() != deconv.get_output_layout().get_partial_shape().size() ||
                    const_layout.feature() != out_features || const_layout.count() != static_cast<size_t>(out_features)) {
                    continue;
                }
            } else if (!eltw_node.get_dependency(non_const_dep_idx).is_type<convolution>()) {
                continue;
            }
        } else {
            auto& non_const_dep = eltw_node.get_dependency(non_const_dep_idx);
            const auto& const_layout = eltw_node.get_dependency(const_dep_idx.value()).get_output_layout();
            ov::Dimension::value_type out_features = node->get_output_layout().feature();
            ov::Dimension::value_type const_features = const_layout.feature();

            // FC computes its output features in the innermost of its input_size dimensions
            if (non_const_dep.is_type<fully_connected>()) {
                const auto& fc_layout = non_const_dep.get_output_layout();
                if (fc_layout.is_dynamic()) {
                    continue;
                }
                if (p.is_new_shape_infer()) {
                    // NUMPY broadcasting aligns the constant with the innermost dimensions of the output
                    const auto& fc_pshape = fc_layout.get_partial_shape();
                    const auto& const_pshape = const_layout.get_partial_shape();
                    if (const_pshape.size() > fc_pshape.size() ||
                        (const_pshape.size() < fc_pshape.size() && broadcast_type != ov::op::AutoBroadcastType::NUMPY)) {
                        continue;
                    }
                    out_features = fc_pshape[fc_pshape.size() - 1].get_length();
                    const_features = const_pshape.size() > 0 ? const_pshape[const_pshape.size() - 1].get_length() : 1;
                } else {
                    // Legacy shape infer aligns the layouts as tensors, which keep the output features in the feature axis of a 2D FC,
                    // in y of a 3D FC and in x of a 4D or 5D FC. It may flatten higher ranks, so these are not fused
                    const auto input_size = non_const_dep.as<fully_connected>().get_primitive()->input_size;
                    if (input_size > 5) {
                        continue;
                    }
                    auto get_features = [input_size](const layout& l) {
                        if (input_size < 3) {
                            return l.feature();
                        }
                        return l.spatial(input_size == 3 ? 1 : 0);
                    };
                    out_features = get_features(fc_layout);
                    const_features = get_features(const_layout);
                }
            }
            // The constant is a bias only when all its values lie along the output features
            if (const_features != out_features || const_layout.count() != static_cast<size_t>(out_features)) {
                continue;
            }
            // Handle eltw as a bias only when eltw's shape is to be broadcasted to parent node
            if (const_layout.count() > non_const_dep.get_output_layout().count()) {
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
            // The sum is attached to original_node, so its other users or a requested output would see it as well
            if (original_node.is_output() || original_node.get_users().size() != 1) {
                return false;
            }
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
            // A requested output must keep the unbiased value
            if (deconv.is_output()) {
                continue;
            }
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

            auto deconv_with_bias_prim = desc->typed_clone();
            deconv_with_bias_prim->id = desc->id + "_tmp";
            deconv_with_bias_prim->bias = bias_name;
            if (deconv.get_output_layout().is_static()) {
                deconv_with_bias_prim->with_output_size = true;
                deconv_with_bias_prim->output_size = deconv.get_output_layout().get_tensor();
            }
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

// Fusion rules of the block quantizer (one sub group per block) in the fused MVN and RMS kernels. It serves
// static shapes with a fixed group size only.
static bool can_fuse_block_dynamic_quantize(program& p, program_node& input_data, dynamic_quantize_node& dq_node) {
    const bool base_is_rms = input_data.is_type<rms>();
    // Both fused kernels read unpadded rows, so a padded base node has no fused impl.
    const auto unpadded = [](const layout& l) {
        const auto& pad = l.get_padding();
        return !static_cast<bool>(pad) && !pad.is_dynamic();
    };

    const auto dq_prim = dq_node.get_primitive();
    const auto& attrs = dq_prim->attrs;
    if (base_is_rms) {
        // Incompatible with feature axis.
        const auto rms_prim = input_data.as<rms>().get_primitive();
        if (rms_prim->axis != static_cast<int64_t>(input_data.get_output_layout().get_rank()) - 1 && rms_prim->axis != -1) {
            return false;
        }
    } else {
        // The fused kernel normalizes one row per work group; the DQ row must be that row.
        const auto mvn_prim = input_data.as<mvn>().get_primitive();
        const auto out_layout = input_data.get_output_layout();
        const auto in_layout = input_data.get_input_layout(0);
        const auto mvn_declared_dt = mvn_prim->output_data_types[0].value_or(in_layout.data_type);
        const auto row_size = mvn_prim->reduction_row_size(out_layout.get_partial_shape());
        // Reject mixed-type MVN (e.g., f32 MVN with an f16 post-op or output type) because the fused
        // kernel caches and quantizes in the MVN activation type rather than the DQ input type.
        if (!mvn_prim->normalize_variance || out_layout.is_dynamic() || out_layout.format != format::bfyx || mvn_declared_dt != in_layout.data_type ||
            out_layout.data_type != in_layout.data_type || row_size == 0 || row_size != dq_prim->innermost_size || !unpadded(out_layout) ||
            !unpadded(in_layout)) {
            return false;
        }
    }

    // The fused path must reproduce the standalone dynamic_quantize math.
    if (attrs.quantization_type != ov::op::internal::DynamicQuantize::QuantizationType::Symmetric || attrs.quantization_dt != ov::element::i8 ||
        attrs.scale_dt != ov::element::f16) {
        return false;
    }

    // Every quantization block has to be a part of exactly one normalized row.
    const auto rank = dq_prim->input_size;
    const auto row_size = dq_prim->innermost_size;
    const uint64_t group_size = attrs.group_sizes.back();
    // The RMS kernel addresses the row as dim 1, so only ranks 2 and 3 work.
    const bool rank_is_served = base_is_rms ? (rank == 2 || rank == 3) : true;
    // Other axes need one scale per batch element; the fused kernel has one row index.
    const bool other_axes_are_alone = std::all_of(attrs.group_sizes.begin(), attrs.group_sizes.end() - 1, [](uint64_t g) {
        return g == 1;
    });
    if (!rank_is_served || !other_axes_are_alone || row_size == 0 || group_size < 32 || group_size > row_size || row_size % group_size != 0) {
        return false;
    }
    // Fused kernels write scales flat, so only identity scales_zp_output_order may fuse.
    for (size_t i = 0; i < attrs.scales_zp_output_order.size(); ++i) {
        if (attrs.scales_zp_output_order[i] != i) {
            return false;
        }
    }

    // Keep 16/64 in sync with the block dispatch of mvn_kernel_bfyx_opt.cpp and rms_kernel_bfyx_opt.cpp.
    const size_t subgroup_size = 16;
    const size_t max_items_num = 64;
    const auto& device_info = p.get_engine().get_device_info();
    const auto in_layout = input_data.get_input_layout(0);
    // The reduction needs 2 local-memory elements per work item, in the input type.
    const auto local_mem_per_wi = 2 * ov::element::Type(in_layout.data_type).size();
    const auto max_lws = std::min<uint64_t>(device_info.max_work_group_size, device_info.max_local_mem_size / local_mem_per_wi);
    if (group_size % subgroup_size != 0) {
        return false;
    }

    if (!base_is_rms) {
        const size_t blocks = row_size / group_size;
        for (size_t blocks_per_subgroup = 1; blocks_per_subgroup <= blocks; ++blocks_per_subgroup) {
            if (blocks % blocks_per_subgroup == 0 && (blocks / blocks_per_subgroup) * subgroup_size <= max_lws &&
                blocks_per_subgroup * (group_size / subgroup_size) <= max_items_num) {
                return true;
            }
        }
        return false;
    }

    // Mirrors RMSKernelBfyxOpt::Validate so the fused node always gets an impl.
    const auto rms_output = input_data.get_output_layout();
    const auto rms_prim = input_data.as<rms>().get_primitive();
    const auto rms_declared_dt = rms_prim->output_data_types[0].value_or(in_layout.data_type);
    const auto lws = (row_size / group_size) * subgroup_size;
    // Keep mixed-precision RMS unfused: the fused kernel stages in the input type rather than
    // RMS's declared output type.
    return !rms_output.is_dynamic() && rms_output.format == format::bfyx && in_layout.format == format::bfyx && rms_declared_dt == in_layout.data_type &&
           rms_output.data_type == in_layout.data_type && unpadded(rms_output) && unpadded(in_layout) && group_size / subgroup_size <= max_items_num &&
           lws <= max_lws;
}

// True when the block quantizer takes the dynamic quantize that follows the RMS, directly or after the elementwise
// operations which become RMS post-ops. It has no residual input, so the residual add then stays a separate node.
static bool is_followed_by_block_dynamic_quantize(program& p, program_node& rms_node) {
    program_node* node = &rms_node;
    while (node->get_users().size() == 1) {
        auto* user = node->get_users().front();
        if (user->is_type<dynamic_quantize>()) {
            auto& dq_node = user->as<dynamic_quantize>();
            const auto& group_sizes = dq_node.get_primitive()->attrs.group_sizes;
            return !rms_node.is_dynamic() && !dq_node.is_dynamic() && !group_sizes.empty() && group_sizes.back() != UINT64_MAX &&
                   can_fuse_block_dynamic_quantize(p, rms_node, dq_node);
        }
        if (!user->is_type<eltwise>() && !user->is_type<activation>()) {
            break;
        }
        node = user;
    }
    return false;
}

void prepare_primitive_fusing::fuse_simple_primitives(program &p) {
    bool recalc_processing_order = false;
    std::map<primitive_id, std::vector<std::pair<primitive_id, size_t>>> fusing_history;

    auto& lo = p.get_layout_optimizer();

    const size_t disable_post_ops_val = GPU_DEBUG_VALUE_OR(p.get_config().get_disable_post_ops_fusions(), 0);
    if (disable_post_ops_val == 0 || disable_post_ops_val == 14) {
        auto is_shape_candidate = [](program_node& node) {
            return !node.is_input() && !node.is_constant() && !node.in_shape_of_subgraph && node.get_outputs_count() == 1 &&
                   (node.is_type<rms>() || node.is_type<mvn>() || node.is_type<activation>() ||
                    (node.is_type<eltwise>() && node.as<eltwise>().get_primitive()->stride.empty() &&
                     cldnn::one_of(node.as<eltwise>().get_primitive()->mode, {eltwise_mode::sum, eltwise_mode::prod, eltwise_mode::sub, eltwise_mode::div})) ||
                    (node.is_type<reorder>() && node.as<reorder>().is_simple_reorder()));
        };
        // The dependency which has the same shape as the node, so a ShapeOf of the node can read it instead
        auto find_same_shape_dependency = [](program_node& node) -> std::pair<program_node*, int32_t> {
            const layout output_layout = node.get_output_layout(false, 0);
            if (!output_layout.get_partial_shape().rank().is_static()) {
                return {nullptr, 0};
            }
            const size_t dependency_limit = std::min<size_t>(node.is_type<eltwise>() ? 2 : 1, node.get_dependencies().size());
            for (size_t dependency_index = 0; dependency_index < dependency_limit; ++dependency_index) {
                auto [dependency, dependency_port] = node.get_dependency_with_port(dependency_index);
                if (dependency->is_constant()) {
                    continue;
                }
                const layout dependency_layout = dependency->get_output_layout(false, static_cast<size_t>(dependency_port));
                if (dependency_layout.get_partial_shape() == output_layout.get_partial_shape() &&
                    (!node.is_type<eltwise>() || defines_eltwise_output_shape(node.as<eltwise>(), dependency_index)) &&
                    cldnn::one_of(dependency_layout.format, {format::bfyx, format::byxf, format::bfzyx, format::bfwzyx, format::bfuwzyx, format::bfvuwzyx}) &&
                    cldnn::one_of(dependency_layout.data_type,
                                  {data_types::f32,
                                   data_types::f16,
                                   data_types::bf16,
                                   data_types::u8,
                                   data_types::i8,
                                   data_types::i32,
                                   data_types::i64,
                                   data_types::f8e4m3,
                                   data_types::f8e5m2})) {
                    return {dependency, dependency_port};
                }
            }
            return {nullptr, 0};
        };
        // RMSNorm and MVN are not fused into their producers, the other candidates can be. A ShapeOf which stops above one of
        // those would prevent that fusion, so it only moves when it ends above an RMSNorm or MVN.
        auto ends_above_normalization = [&](program_node* node) {
            while (node != nullptr && is_shape_candidate(*node)) {
                if (node->is_type<rms>() || node->is_type<mvn>()) {
                    return true;
                }
                node = find_same_shape_dependency(*node).first;
            }
            return false;
        };

        for (auto reverse = p.get_processing_order().rbegin(); reverse != p.get_processing_order().rend(); ++reverse) {
            auto* current = *reverse;
            if (!is_shape_candidate(*current)) {
                continue;
            }

            std::vector<program_node*> shape_users;
            bool has_non_shape_user = current->is_output();
            for (auto* user : current->get_users()) {
                if (user->is_type<shape_of>() && user->get_dependencies().size() == 1 &&
                    user->get_dependency_with_port(0) == std::make_pair(current, int32_t{0})) {
                    shape_users.push_back(user);
                } else {
                    has_non_shape_user = true;
                }
            }
            if (shape_users.empty() || !has_non_shape_user || !ends_above_normalization(current)) {
                continue;
            }

            const auto target_dependency = find_same_shape_dependency(*current);
            if (target_dependency.first == nullptr) {
                continue;
            }

            for (auto* shape_user : shape_users) {
                shape_user->replace_dependency(0, target_dependency, false);
                if (!shape_user->desc->input.empty()) {
                    shape_user->desc->input[0] = input_info(target_dependency.first->id(), target_dependency.second);
                }
            }
        }

        auto reorder_iterator = p.get_processing_order().begin();
        while (reorder_iterator != p.get_processing_order().end()) {
            auto* current = *reorder_iterator++;
            if (!current->is_type<reorder>() || current->is_output() || current->is_constant() || current->in_shape_of_subgraph ||
                current->get_dependencies().size() != 1 || current->has_fused_primitives()) {
                continue;
            }
            auto& reorder_node = current->as<reorder>();
            if (!reorder_node.is_simple_reorder() || !reorder_node.have_user_with_type<dynamic_quantize>()) {
                continue;
            }
            auto [input_ptr, input_port] = reorder_node.get_dependency_with_port(0);
            if (input_port != 0 || (!input_ptr->is_type<rms>() && !input_ptr->is_type<mvn>())) {
                continue;
            }
            auto& normalization = *input_ptr;
            if (normalization.is_output() || normalization.is_constant() || normalization.in_shape_of_subgraph || normalization.get_users().size() != 1 ||
                normalization.get_outputs_count() != 1) {
                continue;
            }

            const auto old_output_layout = normalization.get_output_layout(false, 0);
            const auto new_output_layout = reorder_node.get_output_layout(false, 0);
            if (old_output_layout.format != new_output_layout.format || !cldnn::one_of(old_output_layout.format, {format::bfyx, format::bfzyx}) ||
                old_output_layout.get_partial_shape() != new_output_layout.get_partial_shape() || old_output_layout.data_padding ||
                old_output_layout.data_padding.is_dynamic() || new_output_layout.data_padding || new_output_layout.data_padding.is_dynamic() ||
                !cldnn::one_of(old_output_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                !cldnn::one_of(new_output_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                (!lo.can_fuse_reorder_to_prev(normalization, reorder_node, old_output_layout.format, new_output_layout.format) &&
                 !reorder_node.only_precision_changed())) {
                continue;
            }

            auto replacement_layout = new_output_layout;
            normalization.set_output_layout(replacement_layout, false);
            if (normalization.type()->has_impl_for(normalization)) {
                fused_primitive_desc fused_reorder(reorder_node.get_primitive());
                fused_reorder.f_param = reorder_node.get_fuse_params();
                fused_reorder.total_num_deps = reorder_node.get_dependencies().size();
                fused_reorder.input_layout = old_output_layout;
                fused_reorder.output_layouts = {new_output_layout};
                normalization.add_fused_primitive(fused_reorder);
                reorder_node.can_be_optimized(true);
                p.add_optimized_primitive_info(reorder_node.id(), {normalization.id()});
                p.extract_and_remove(reorder_node);
            } else {
                auto old_layout = old_output_layout;
                normalization.set_output_layout(old_layout, false);
            }
        }
    }

    if (disable_post_ops_val == 0) {
        bool need_recalc_after_add_rms = false;
        auto rms_itr = p.get_processing_order().begin();
        while (rms_itr != p.get_processing_order().end()) {
            auto* current = *rms_itr++;
            if (!current->is_type<rms>() || current->is_constant() || current->in_shape_of_subgraph) {
                continue;
            }
            auto& rms_node = current->as<rms>();
            const auto rms_prim = rms_node.get_primitive();
            if (rms_prim->has_residual_input || is_followed_by_block_dynamic_quantize(p, rms_node)) {
                continue;
            }

            const bool only_simple_reorder_fused =
                std::all_of(rms_node.get_fused_primitives().begin(), rms_node.get_fused_primitives().end(), [](const fused_primitive_desc& fused) {
                    return fused.is_type<reorder>() && !fused.has_outer_dep();
                });
            if (!only_simple_reorder_fused) {
                continue;
            }

            const size_t expected_dependencies = rms_prim->elementwise_affine ? 2 : 1;
            if (rms_node.get_dependencies().size() != expected_dependencies) {
                continue;
            }
            if (rms_prim->elementwise_affine) {
                if (!rms_node.get_dependency(1).is_constant()) {
                    continue;
                }
                const layout gamma_layout = rms_node.get_input_layout(1);
                if (!gamma_layout.is_static() || gamma_layout.data_padding || gamma_layout.data_padding.is_dynamic() ||
                    (gamma_layout.count() != 1 && gamma_layout.count() < 16)) {
                    continue;
                }
            }

            const layout rms_input_layout = rms_node.get_input_layout(0);
            const layout rms_output_layout = rms_node.get_output_layout(false, 0);
            const ov::PartialShape rms_shape = rms_input_layout.get_partial_shape();
            if (!rms_shape.rank().is_static() || rms_shape.size() < 1 || rms_shape.size() > 5) {
                continue;
            }
            const int64_t rank = static_cast<int64_t>(rms_shape.size());
            const int64_t norm_axis = rms_prim->axis < 0 ? rms_prim->axis + rank : rms_prim->axis;
            if (norm_axis != rank - 1 || !rms_shape[rank - 1].is_static()) {
                continue;
            }
            const int64_t data_size = rms_shape[rank - 1].get_length();
            if (data_size < 16 || !cldnn::one_of(rms_input_layout.format, {format::bfyx, format::bfzyx}) ||
                rms_output_layout.format != rms_input_layout.format ||
                !cldnn::one_of(rms_input_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) || rms_input_layout.data_padding ||
                rms_input_layout.data_padding.is_dynamic() || rms_output_layout.data_padding || rms_output_layout.data_padding.is_dynamic()) {
                continue;
            }

            auto [input_ptr, input_port] = rms_node.get_dependency_with_port(0);
            if (input_port != 0 || !input_ptr->is_type<eltwise>()) {
                continue;
            }
            auto& add_node = input_ptr->as<eltwise>();
            const auto add_prim = add_node.get_primitive();
            if (add_prim->mode != eltwise_mode::sum || add_node.get_dependencies().size() != 2 || add_node.has_fused_primitives() ||
                !add_prim->coefficients.empty() || !add_prim->stride.empty() || add_node.is_output() || add_node.is_constant() ||
                add_node.in_shape_of_subgraph || (rms_prim->elementwise_affine && &rms_node.get_dependency(1) == &add_node)) {
                continue;
            }

            auto [left_node, left_port] = add_node.get_dependency_with_port(0);
            auto [right_node, right_port] = add_node.get_dependency_with_port(1);
            if (left_node->is_constant() || right_node->is_constant()) {
                continue;
            }

            const layout left_layout = left_node->get_output_layout(false, static_cast<size_t>(left_port));
            const layout right_layout = right_node->get_output_layout(false, static_cast<size_t>(right_port));
            const layout sum_layout = add_node.get_output_layout(false, 0);
            if (left_layout.data_type != rms_input_layout.data_type || right_layout.data_type != rms_input_layout.data_type ||
                sum_layout.data_type != rms_input_layout.data_type || left_layout.format != rms_input_layout.format ||
                right_layout.format != rms_input_layout.format || sum_layout.format != rms_input_layout.format || sum_layout.get_partial_shape() != rms_shape ||
                left_layout.data_padding || left_layout.data_padding.is_dynamic() || right_layout.data_padding || right_layout.data_padding.is_dynamic() ||
                sum_layout.data_padding || sum_layout.data_padding.is_dynamic()) {
                continue;
            }

            const auto& left_shape = left_layout.get_partial_shape();
            const auto& right_shape = right_layout.get_partial_shape();
            if (!left_shape.rank().is_static() || !right_shape.rank().is_static() || left_shape.size() != rms_shape.size() ||
                right_shape.size() != rms_shape.size() || !left_shape[rank - 1].is_static() || left_shape[rank - 1].get_length() != data_size ||
                !right_shape[rank - 1].is_static() || right_shape[rank - 1].get_length() != data_size) {
                continue;
            }
            const bool left_matches = left_shape == rms_shape;
            const bool right_matches = right_shape == rms_shape;
            if (!left_matches && !right_matches) {
                continue;
            }
            if (!(left_matches && right_matches)) {
                if (rank < 2) {
                    continue;
                }
                const auto& broadcast_shape = left_matches ? right_shape : left_shape;
                bool prefix_matches = true;
                for (int64_t dimension = 0; dimension < rank - 1; ++dimension) {
                    const auto& source_dim = broadcast_shape[dimension];
                    const auto& target_dim = rms_shape[dimension];
                    const bool same_dim = source_dim.compatible(target_dim) && (source_dim.is_static() == target_dim.is_static());
                    const bool broadcast_one = source_dim.is_static() && source_dim.get_length() == 1;
                    if (!same_dim && !broadcast_one) {
                        prefix_matches = false;
                        break;
                    }
                }
                if (!prefix_matches) {
                    continue;
                }
            }
            if (!left_matches && right_matches) {
                std::swap(left_node, right_node);
                std::swap(left_port, right_port);
            }

            const bool single_user = add_node.get_users().size() == 1 && add_node.get_users().front() == &rms_node;
            const bool emit_sum = !single_user;
            const auto& sum_shape = sum_layout.get_partial_shape();
            auto can_parent_absorb_sum = [&sum_shape](program_node* parent, int32_t port) -> bool {
                if (parent == nullptr || port != 0 || parent->get_outputs_count() != 1 || parent->get_users().size() != 1 || parent->is_output() ||
                    parent->is_constant() || parent->in_shape_of_subgraph) {
                    return false;
                }
                const auto parent_shape = parent->get_output_layout(false, static_cast<size_t>(port)).get_partial_shape();
                if (!sum_shape.rank().is_static() || !parent_shape.rank().is_static() || sum_shape.rank() != parent_shape.rank()) {
                    return false;
                }
                for (size_t dimension = 0; dimension < sum_shape.size(); ++dimension) {
                    if (sum_shape[dimension].is_static() && parent_shape[dimension].is_static()) {
                        if (sum_shape[dimension].get_length() != parent_shape[dimension].get_length()) {
                            return false;
                        }
                    } else if (!sum_shape[dimension].is_static() && parent_shape[dimension].is_static() && parent_shape[dimension].get_length() == 1) {
                        return false;
                    }
                }
                const auto& fused = parent->get_fused_primitives();
                if (std::any_of(fused.begin(), fused.end(), [parent](const fused_primitive_desc& descriptor) {
                        return descriptor.is_type<dynamic_quantize>() || (parent->is_type<fully_connected>() && descriptor.is_type<swiglu>());
                    })) {
                    return false;
                }
                return parent->is_type<fully_connected>() || parent->is_type<convolution>() || parent->is_type<deconvolution>() || parent->is_type<gemm>() ||
                       parent->is_type<rms>() || parent->is_type<mvn>() || parent->is_type<swiglu>();
            };
            auto can_parent_absorb_in_place_sum = [&can_parent_absorb_sum](program_node* parent, int32_t port) -> bool {
                return can_parent_absorb_sum(parent, port) &&
                       (parent->is_type<fully_connected>() || parent->is_type<convolution>() || parent->is_type<deconvolution>() || parent->is_type<gemm>());
            };
            if (emit_sum) {
                if (rms_node.is_output() || (data_size % 16) != 0) {
                    continue;
                }
                const bool has_control_flow_user = std::any_of(add_node.get_users().begin(), add_node.get_users().end(), [](const program_node* user) {
                    return user->is_type<loop>() || user->is_type<condition>();
                });
                if (has_control_flow_user || can_parent_absorb_sum(left_node, left_port) || can_parent_absorb_sum(right_node, right_port)) {
                    continue;
                }
            } else if (can_parent_absorb_in_place_sum(left_node, left_port) || can_parent_absorb_in_place_sum(right_node, right_port)) {
                continue;
            }

            const auto add_id = add_node.id();
            const auto saved_sum_layout = sum_layout;
            rms_node.replace_dependency(0, {left_node, left_port}, false);
            rms_node.dependencies.push_back({right_node, right_port});
            right_node->users.push_back(&rms_node);
            rms_node.fuse_residual_input(input_info(left_node->id(), left_port), input_info(right_node->id(), right_port), emit_sum);

            if (emit_sum) {
                std::vector<layout> fused_outputs{rms_output_layout, saved_sum_layout};
                rms_node.set_output_layouts(fused_outputs, false);
                const std::list<program_node*> remaining_users(add_node.users);
                for (auto* user : remaining_users) {
                    for (size_t dep_idx = 0; dep_idx < user->dependencies.size(); ++dep_idx) {
                        if (user->dependencies[dep_idx].first == &add_node) {
                            user->replace_dependency(dep_idx, {&rms_node, 1}, false);
                        }
                    }
                    for (auto& input : user->desc->input) {
                        if (input.pid == add_id) {
                            input = input_info(rms_node.id(), 1);
                        }
                    }
                }
                need_recalc_after_add_rms = true;
            }

            p.add_optimized_primitive_info(add_id, {rms_node.id()});
            while (!add_node.get_dependencies().empty()) {
                auto& dependency = add_node.get_dependency(add_node.get_dependencies().size() - 1);
                program::remove_connection(dependency, add_node);
            }
            p.remove_if_dangling(add_node);
            rms_node.recalc_output_layouts(false);
        }

        if (need_recalc_after_add_rms) {
            p.get_processing_order().calc_processing_order(p);
        }
    }

    const auto supports_immad = p.get_engine().get_device_info().supports_immad;
    auto has_fused_dynamic_quantize = [](const program_node& n) {
        const auto& fused = n.get_fused_primitives();
        return std::any_of(fused.begin(), fused.end(), [](const fused_primitive_desc& f_desc) {
            return f_desc.is_type<dynamic_quantize>();
        });
    };

    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        auto node_itr = itr++;
        const auto& node = (*node_itr);

        if (has_fused_dynamic_quantize(*node)) {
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

        auto select_supports_fusings = [&p](select_node& node, eltwise_node& post_op, program_node& peer) -> bool {
            // The fused eltwise code computes in floating point and ignores per-input coefficients, so integer arithmetic
            // and weighted sums stay in a standalone eltwise. Keeping the select type also keeps the eltwise accumulator type.
            const auto data_type = node.get_output_layout().data_type;
            if (!cldnn::one_of(data_type, {data_types::f32, data_types::f16, data_types::bf16}) || post_op.get_output_layout().data_type != data_type) {
                return false;
            }
            const auto& coefficients = post_op.get_primitive()->coefficients;
            if (std::any_of(coefficients.begin(), coefficients.end(), [](float c) {
                    return c != 1.0F;
                })) {
                return false;
            }

            // The select output shape is inferred from the select inputs only, so the eltwise must keep the select shape.
            // Fused inputs are extended from the front, while inserted layout reorders (e.g. bfyx -> byxf/yxfb) and
            // legacy shape inference extend lower-rank peers from the back. Allow only same-rank peers, or rank-0
            // scalars under new shape inference.
            const auto select_shape = node.get_output_pshape();
            const auto eltwise_shape = post_op.get_output_pshape();
            const auto peer_rank = peer.get_output_pshape().rank();
            const auto rank = select_shape.rank();
            if (rank.is_dynamic() || peer_rank.is_dynamic() || rank != eltwise_shape.rank() ||
                (peer_rank != rank && (!p.is_new_shape_infer() || peer_rank != 0)) ||
                (select_shape.is_static() && eltwise_shape.is_static() && select_shape != eltwise_shape)) {
                return false;
            }

            // The fused-op code skips a fused reorder, so an eltwise fused after it would miss its type conversion.
            const auto& fused_prims = node.get_fused_primitives();
            return std::none_of(fused_prims.begin(), fused_prims.end(), [](const fused_primitive_desc& fd) {
                return fd.is_type<reorder>();
            });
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

            auto& input = activation_node.get_dependency(0);
            if (has_fused_dynamic_quantize(input) || activation_node.get_dependencies().size() >= 3) {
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
                    // oneDNN can't take this slope, so fusing it would move the producer to OCL; keep the PReLU separate
                    if (activation_func == cldnn::activation_func::relu_negative_slope && activation_node.get_primitive()->additional_params_input.is_valid() &&
                        !onednn::is_supported_prelu_slope(input, input.get_output_layout(), activation_node.get_dependency(1).get_output_layout()) &&
                        lo.get_preferred_impl_type(input, format::any) == impl_types::onednn) {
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

            should_fuse |= input.is_type<paged_causal_conv1d>() && input.as<paged_causal_conv1d>().get_primitive()->dilation == 1 &&
                           !input.has_fused_primitives() && activation_node.get_dependencies().size() == 1 && !activation_node.has_fused_primitives() &&
                           !activation_node.get_primitive()->additional_params_input.is_valid() && input.get_output_layout(0).format == format::bfyx &&
                           one_of(input.get_output_layout(0).data_type, {data_types::f16, data_types::f32}) &&
                           activation_node.get_output_layout(0).data_type == input.get_output_layout(0).data_type;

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
                        const auto& peer = *(deps[0].first == &activation_node ? deps[1].first : deps[0].first);
                        const auto N =
                            ov::intel_gpu::op::fc_weight_dims(fc.get_input_layout(1).get_partial_shape(), fc.get_primitive()->weights_layout).N.get_length();
                        const bool coeffs_ok = std::all_of(eltw_prim->coefficients.begin(), eltw_prim->coefficients.end(), [](float c) {
                            return c == 1.0F;
                        });
                        can_form_swiglu = eltw_prim->mode == eltwise_mode::prod && eltw_prim->stride.empty() && coeffs_ok && &peer != &fc &&
                                          ov::intel_gpu::cm::woq_u2_check_epi_operand(peer.get_output_layout(), user.get_output_layout(), N).empty();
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
            auto& input_data = quantize_node.get_dependency(0);
            if (has_fused_dynamic_quantize(input_data) || input_data.get_users().size() != 1 || input_data.get_dependencies().empty()) {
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
                    layouts.push_back(quantize_node.get_dependency(i).get_output_layout());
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

            // oneDNN has no optimized static_sbzp kernel with an int8 output, so a flagged FC keeps its f16 output
            should_fuse |= input_data.is_type<fully_connected>() && quantize_node.get_scale_shift_opt() &&
                           !input_data.as<fully_connected>().get_primitive()->decompression_zero_point_after_scale;

#ifdef ENABLE_ONEDNN_FOR_GPU
            // A non-transposed (KN) f16/bf16 FullyConnected has no implementation that both executes the
            // layout and produces u8 output: oneDNN covers KN but not u8 out, OCL covers u8 out but not KN.
            // Do not fuse u8-typed quantize into the FC; keep it a separate primitive (float FC output).
            if (input_data.is_type<fully_connected>() && should_fuse &&
                !fc_output_dtype_is_executable(input_data, out_dt)) {
                return;
            }
#endif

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

            std::vector<bool> can_fuse_parents = { false, false };

            for (size_t i = 0; i < parents.size(); i++) {
                if (has_fused_dynamic_quantize(*parents[i].first)) {
                    continue;
                }
                can_fuse_parents[i] =
                    (parents[i].first->is_type<convolution>() && conv_supports_fusings(parents[i].first->as<convolution>())) ||
                    (parents[i].first->is_type<mvn>() &&
                     mvn_supports_fusings(parents[i].first->as<mvn>(), {parents[parents.size() - 1 - i].first->get_output_layout()})) ||
                    (parents[i].first->is_type<group_normalization>()) || (parents[i].first->is_type<rms>()) || (parents[i].first->is_type<deconvolution>()) ||
                    (parents[i].first->is_type<permute>()) || (parents[i].first->is_type<resample>()) || (parents[i].first->is_type<space_to_depth>()) ||
                    (parents[i].first->is_type<fully_connected>() && fc_supports_fusings(parents[i].first->as<fully_connected>())) ||
                    (parents[i].first->is_type<gemm>() && gemm_supports_fusings(parents[i].first->as<gemm>())) ||
                    (parents[i].first->is_type<batch_to_space>()) || (parents[i].first->is_type<space_to_batch>()) ||
                    (parents[i].first->is_type<eltwise>() && eltwise_supports_fusings(parents[i].first->as<eltwise>())) ||
                    (parents[i].first->is_type<gather_nd>()) || (parents[i].first->is_type<gather_elements>()) ||
                    (parents[i].first->is_type<scatter_nd_update>()) || (parents[i].first->is_type<scatter_elements_update>()) ||
                    (parents[i].first->is_type<pooling>()) ||
                    (parents[i].first->is_type<depth_to_space>() && dts_supports_fusings(parents[i].first->as<depth_to_space>())) ||
                    (parents[i].first->is_type<gather>()) || (parents[i].first->is_type<reduce>() && reduce_supports_fusings(parents[i].first->as<reduce>())) ||
                    (parents[i].first->is_type<lrn>()) || (parents[i].first->is_type<lora>() && lora_supports_fusings(parents[i].first->as<lora>())) ||
                    (parents[i].first->is_type<broadcast>() && broadcast_supports_fusings(parents[i].first->as<broadcast>())) ||
                    (parents[i].first->is_type<select>() &&
                     select_supports_fusings(parents[i].first->as<select>(), node, *parents[parents.size() - 1 - i].first)) ||
                    parents[i].first->is_type<swiglu>();
            }

            // Disable fusion to a node on constant path when second input is in data flow
            for (size_t i = 0; i < parents.size(); i++) {
                can_fuse_parents[i] = can_fuse_parents[i] && (!parents[i].first->is_constant() || parents[parents.size() - 1 - i].first->is_constant());
            }

            if (node.in_shape_of_subgraph || parents[0].first->in_shape_of_subgraph || parents[1].first->in_shape_of_subgraph) {
                return;
            }

            auto parent1 = parents[0];
            auto parent2 = parents[1];

            if (parent1.first->get_output_layout().is_static() && parent2.first->get_output_layout().is_static()) {
                auto p1_raw_size = parent1.first->get_output_layout().get_tensor().sizes();
                auto p2_raw_size = parent2.first->get_output_layout().get_tensor().sizes();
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
                if (p.is_new_shape_infer()) {
                    const auto& out_pshape = node.get_output_pshape(0);
                    can_fuse_parents[0] = can_fuse_parents[0] && parent1.first->get_output_pshape(0) == out_pshape;
                    can_fuse_parents[1] = can_fuse_parents[1] && parent2.first->get_output_pshape(0) == out_pshape;
                }
            } else {
                // In case of dynamic shapes we check that parent & peer shapes are compatible to allow merge
                // This is required to avoid an issue when shape is partially defined and incorrectly propagated to further nodes
                // which may ruin shape inference
                // E.g. parent1 [?,?,768], parent2 [?,?,1]
                // expected eltw out shape: [?,?,768]
                // but w/o this check we can fuse eltwise to parent2 and return [?,?,1] as output shape which is unexpected
                auto parent1_pshape = parent1.first->get_output_pshape(0);
                auto parent2_pshape = parent2.first->get_output_pshape(0);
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
                const auto& peer = *parents[parents.size() - 1 - i].first;
                if (!mode_ok || !ov::intel_gpu::cm::woq_u2_check_epi_operand(peer.get_output_layout(), node.get_output_layout(), N).empty()) {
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
                    auto p1_dt = parents[fused_idx].first->get_output_layout().data_type;
                    auto p2_dt = parents[peer_idx].first->get_output_layout().data_type;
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
                }
            }

            if (lo.has_all_enabled_onednn_impls_optimization_attribute() && layout_optimizer::is_primitive_implemented_for_onednn(*fused_node)) {
                auto eltw_in_size = peer_node->get_output_layout();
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
            } else if (supports_immad && fused_node->is_type<convolution>() && peer_node->get_output_layout().data_type != cldnn::data_types::f32) {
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

#ifdef ENABLE_ONEDNN_FOR_GPU
            // An eltwise fusion installs its own output dtype on the producer (program::fuse_nodes ->
            // set_output_layouts). Reject the same impossible KN + u8 combination the quantize path
            // rejects, so a non-transposed f16/bf16 FC cannot acquire a u8 output it cannot execute.
            if (!fc_output_dtype_is_executable(*fused_node, node.get_output_layout().data_type)) {
                return;
            }
#endif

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
                for (const auto* user : input_data.get_users()) {
                    for (const auto& dependency : user->get_dependencies()) {
                        if (dependency.first == &input_data && dependency.second == 0) {
                            if (user != &dynamic_quantize_node && !user->is_type<shape_of>()) {
                                return;
                            }
                            has_port0_dq_user = user == &dynamic_quantize_node || has_port0_dq_user;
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

            // Static graphs with a fixed group size use the block quantizer, which has no residual input or sum output.
            // Per-token quantization, dynamic-shape graphs with group size 128 and MXFP8 follow the rules below.
            const auto& dq_attrs = dynamic_quantize_node.get_primitive()->attrs;
            if (dq_attrs.quantization_dt == ov::element::i8 && !dynamic_quantize_node.is_dynamic() && !input_data.is_dynamic() &&
                !dq_attrs.group_sizes.empty() && dq_attrs.group_sizes.back() != UINT64_MAX) {
                const bool is_residual_rms =
                    is_rms_parent && (input_data.as<rms>().get_primitive()->has_residual_input || input_data.as<rms>().get_primitive()->emit_residual_sum);
                if (!is_residual_rms && can_fuse_block_dynamic_quantize(p, input_data, dynamic_quantize_node)) {
                    p.fuse_nodes(input_data, dynamic_quantize_node, &fusing_history);
                }
                return;
            }

            if (is_rms_parent) {
                const auto rms_prim = input_data.as<rms>().get_primitive();
                const auto& input_shape = input_data.get_input_layout(0).get_partial_shape();
                if (input_shape.rank().is_dynamic() || input_shape.size() < 1) {
                    return;
                }
                const int64_t rank = static_cast<int64_t>(input_shape.size());
                const int64_t normalization_axis = rms_prim->axis < 0 ? rms_prim->axis + rank : rms_prim->axis;
                if (normalization_axis != rank - 1) {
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
                    valid_mvn_axes = !mvn_prim->across_channels() && !mvn_prim->requires_alignment(in_pshape) && in_pshape[2].is_static() &&
                                     in_pshape[2].get_length() == 1 && std::find(axes.begin(), axes.end(), int64_t{3}) != axes.end() &&
                                     std::find(axes.begin(), axes.end(), int64_t{0}) == axes.end();
                }
                if (!valid_mvn_axes) {
                    return;
                }
            }

            auto dyn_quan_prim = dynamic_quantize_node.get_primitive();
            auto attrs = dyn_quan_prim->attrs;

            bool is_mxfp8 = is_rms_parent && attrs.scale_dt == ov::element::f8e8m0 &&
                            (attrs.quantization_dt == ov::element::f8e4m3 || attrs.quantization_dt == ov::element::f8e5m2) && !attrs.group_sizes.empty() &&
                            attrs.group_sizes.back() == 32;

            bool is_int8_sym = false;
            if (!is_mxfp8) {
                const auto& norm_in_layout = input_data.get_input_layout(0);
                const auto& act_layout = input_data.get_output_layout();
                dynamic_quantize_node.get_output_layouts();
                const auto& dq_out_layout = std::as_const(dynamic_quantize_node).get_output_layout(0);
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
                    cldnn::one_of(norm_in_layout.format, {format::bfyx, format::bfzyx}) && cldnn::one_of(act_layout.format, {format::bfyx, format::bfzyx}) &&
                    cldnn::one_of(dq_out_layout.format, {format::bfyx, format::bfzyx}) &&
                    (!is_dyn || (norm_in_layout.format == format::bfyx && act_layout.format == format::bfyx && dq_out_layout.format == format::bfyx &&
                                 (pshape.size() == 2 || pshape.size() == 3 || (is_mvn_parent && pshape.size() == 4)))) &&
                    norm_in_layout.get_partial_shape() == pshape && !norm_in_layout.data_padding && !norm_in_layout.data_padding.is_dynamic() &&
                    !act_layout.data_padding && !act_layout.data_padding.is_dynamic() && dq_outputs_unpadded &&
                    cldnn::one_of(norm_in_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32}) &&
                    (is_dyn ? cldnn::one_of(unfused_dt, {data_types::f16, data_types::bf16})
                            : cldnn::one_of(unfused_dt, {data_types::f16, data_types::bf16, data_types::f32}));

                const int64_t data_size =
                    (pshape.rank().is_static() && pshape.rank().get_length() > 0 && pshape.rbegin()->is_static()) ? pshape.rbegin()->get_length() : 0;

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
                        const auto reorder_primitive = f.typed_desc<reorder>();
                        if (reorder_primitive->has_surface_input() || !reorder_primitive->subtract_per_feature.empty() || f.has_outer_dep() ||
                            f.output_layouts.empty() || f.input_layout.format != act_layout.format || f.get_output_layout().format != act_layout.format ||
                            f.input_layout.get_partial_shape() != pshape || f.get_output_layout().get_partial_shape() != pshape ||
                            f.get_output_layout().data_padding || f.get_output_layout().data_padding.is_dynamic() ||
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
                    if (f.output_layouts.empty() || !cldnn::one_of(f.get_output_layout().data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
                        f.get_output_layout().data_padding || f.get_output_layout().data_padding.is_dynamic()) {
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
                            if (dep_pshape.rank().is_dynamic() || dep_layout.data_padding || dep_layout.data_padding.is_dynamic() ||
                                !cldnn::one_of(dep_layout.format, {format::bfyx, format::bfzyx})) {
                                valid_fused_ops = false;
                                break;
                            }
                            const bool is_static_scalar = dep_layout.is_static() && dep_layout.count() == 1;
                            if (!is_static_scalar) {
                                if (dep_layout.format != act_layout.format || dep_pshape.size() != pshape.size() || dep_pshape.size() == 0) {
                                    valid_fused_ops = false;
                                    break;
                                }
                                const size_t last_d = pshape.size() - 1;
                                if (!dep_pshape[last_d].is_static() || (dep_pshape[last_d].get_length() != 1 && dep_pshape[last_d].get_length() != data_size)) {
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
                size_t rows_per_token = 1;
                bool rows_per_token_set = false;
                std::vector<const program_node*> quantized_fc_users;
                for (const auto& user : dynamic_quantize_node.get_users()) {
                    const fully_connected_node* fc_user = nullptr;
                    bool through_reshape = false;
                    if (user->is_type<fully_connected>()) {
                        fc_user = &user->as<fully_connected>();
                    } else if (user->is_type<reshape>() && user->get_users().size() == 1 && user->get_users().front()->is_type<fully_connected>()) {
                        fc_user = &user->get_users().front()->as<fully_connected>();
                        through_reshape = true;
                    } else {
                        all_users_fc = false;
                        break;
                    }

                    bool consumes_quantized_output = false;
                    for (const auto& dependency : user->get_dependencies()) {
                        if (dependency.first == &dynamic_quantize_node && dependency.second == 0) {
                            consumes_quantized_output = true;
                            break;
                        }
                    }
                    if (consumes_quantized_output) {
                        quantized_fc_users.push_back(fc_user);
                        size_t user_rows_per_token = 1;
                        if (through_reshape && data_size > 0) {
                            size_t fc_input_width = 0;
                            const auto& fc_input_shape = fc_user->get_input_layout(0).get_partial_shape();
                            if (fc_input_shape.rank().is_static() && fc_input_shape.size() >= 2 && fc_input_shape.rbegin()->is_static()) {
                                fc_input_width = static_cast<size_t>(fc_input_shape.rbegin()->get_length());
                            } else if (fc_user->get_dependencies().size() > 1) {
                                const auto weight_width = ov::intel_gpu::op::fc_weight_dims(fc_user->get_input_layout(1).get_partial_shape(),
                                                                                            fc_user->get_primitive()->weights_layout)
                                                              .K;
                                if (weight_width.is_static()) {
                                    fc_input_width = static_cast<size_t>(weight_width.get_length());
                                }
                            }
                            const size_t quantized_width = static_cast<size_t>(data_size);
                            if (fc_input_width > quantized_width && fc_input_width % quantized_width == 0) {
                                user_rows_per_token = fc_input_width / quantized_width;
                            }
                        }
                        if (!rows_per_token_set) {
                            rows_per_token = user_rows_per_token;
                            rows_per_token_set = true;
                        } else if (rows_per_token != user_rows_per_token) {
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
                    // A static graph has no runtime skip, so small batches stay unfused.
                    valid_skip_policy = !all_users_fc || quantized_fc_users.empty() ||
                                        input_batch > get_dynamic_quantization_skip_threshold(quantized_fc_users) * rows_per_token;
                }

                const bool valid_precomp_reduction = !attrs.precomputed_reduction || (!attrs.group_sizes.empty() && attrs.group_sizes.back() == 128 &&
                                                                                      attrs.precomputed_reduction_dt == ov::element::i32);
                const bool valid_gs =
                    !attrs.group_sizes.empty() && (attrs.group_sizes.back() == 128 || (attrs.group_sizes.back() == UINT64_MAX && !attrs.precomputed_reduction));
                const bool valid_attrs = attrs.quantization_dt == ov::element::i8 && attrs.scale_dt == ov::element::f16 &&
                                         attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
                                         attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar &&
                                         !attrs.group_sizes.empty() &&
                                         std::all_of(attrs.group_sizes.begin(),
                                                     attrs.group_sizes.end() - 1,
                                                     [](uint64_t g) {
                                                         return g == 1;
                                                     }) &&
                                         valid_gs && valid_precomp_reduction;

                bool valid_tiling = data_size >= 128 && (data_size % 128) == 0;
                if (valid_tiling) {
                    const auto& dev_info = p.get_engine().get_device_info();
                    const size_t in_elem_bytes = ov::element::Type(norm_in_layout.data_type).size();
                    const size_t max_lws =
                        std::min<size_t>(dev_info.max_work_group_size,
                                         in_elem_bytes > 0 ? (dev_info.max_local_mem_size / (2 * in_elem_bytes)) : dev_info.max_work_group_size);
                    const size_t groups_128 = static_cast<size_t>(data_size) / 128;
                    if (is_mvn_parent) {
                        const bool is_per_token = !attrs.group_sizes.empty() && attrs.group_sizes.back() == UINT64_MAX;
                        const size_t mvn_lws = (is_per_token && (data_size % 256) == 0 && max_lws >= 256) ? 256 : 128;
                        const size_t mvn_iters = static_cast<size_t>(data_size) / mvn_lws;
                        valid_tiling = dev_info.supports_work_group_collective_functions && max_lws >= 128 && mvn_iters >= 1 && mvn_iters <= 64;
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

                is_int8_sym = plain_unpadded && valid_gamma && valid_skip_policy && valid_fused_ops && valid_attrs && valid_tiling;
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
