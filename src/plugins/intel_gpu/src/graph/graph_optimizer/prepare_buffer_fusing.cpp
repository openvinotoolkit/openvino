// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "prepare_buffer_fusing.h"
#include "pooling_inst.h"
#include "kv_cache_inst.h"
#include "gather_inst.h"
#include "primitive_inst.h"
#include "activation_inst.h"
#include "concatenation_inst.h"
#include "crop_inst.h"
#include "eltwise_inst.h"
#include "gemm_inst.h"
#include "assign_inst.h"
#include "read_value_inst.h"
#include "reshape_inst.h"
#include "permute_inst.h"
#include "depth_to_space_inst.h"
#include "resample_inst.h"
#include "loop_inst.h"
#include "lstm_cell_inst.h"
#include "strided_slice_inst.h"
#include "shape_of_inst.h"
#include "non_max_suppression_inst.h"
#include "experimental_detectron_roi_feature_extractor_inst.hpp"
#include "lstm_seq_inst.h"
#include "border_inst.h"
#include "lora_inst.h"
#include "mvn_inst.h"
#include "paged_qsa_indexer_inst.h"
#include "qsa_indexer_inst.h"
#include "sparse_pa_inst.h"
#include "sparse_sdpa_inst.h"
#include "scaled_dot_product_attention_inst.h"

#include "pass_manager.h"
#include "program_helpers.h"

#include <algorithm>
#include <utility>
#include <list>
#include <vector>

using namespace cldnn;

namespace cldnn {
bool concat_noop_optimization::match(concatenation_node& node) {
    if (node.is_output()) {
        return false;
    }
    if (node.is_dynamic()) {
        return false;
    }
    return node.get_dependencies().size() == 1 && !node.has_fused_primitives();
}

bool concat_noop_optimization::optimize(concatenation_node& node) {
    auto& dep = node.get_dependency(0);
    auto outputPadding = node.get_output_layout().data_padding;
    dep.merge_output_padding(outputPadding);
    prog.extract_and_remove(node);
    // Node has been removed, so no further optimizations.
    return true;
}

bool concat_in_place_optimization::match(concatenation_node& node) {
    std::vector<kernel_impl_params> pred_params;
    for (auto pred : node.get_dependencies()) {
        pred_params.push_back(*pred.first->get_kernel_impl_params());
    }
    return (match(node, *node.get_kernel_impl_params(), pred_params));
}

// reverted condition - if any of this node's inputs is used by more than one primitive
// and is not optimized concatenation then do not fuse buffers
// TODO: we need add padding support for all optimized kernels to remove this condition
auto available_pred = [](const program_node& input) {
    return input.is_type<pooling>() || input.is_type<convolution>() || input.is_type<quantize>() ||
        input.is_type<activation>() || input.is_type<deconvolution>() || input.is_type<concatenation>() ||
        input.is_type<crop>() || input.is_type<eltwise>() || input.is_type<resample>() ||
        input.is_type<reorder>() || (input.is_type<permute>() && !input.as<permute>().is_rotating_except_batch()) ||
        input.is_type<strided_slice>();
};

bool concat_in_place_optimization::match(const program_node& concat_node,
                                         kernel_impl_params& concat_params,
                                         std::vector<kernel_impl_params>& pred_params,
                                         bool is_runtime) {
    if (concat_node.is_output() || !concat_params.fused_desc.empty() || concat_node.is_in_shape_of_subgraph()) {
        return false;
    }
    bool do_runtime_buffer_fusing = true;
    GPU_DEBUG_IF(concat_node.get_config().get_disable_runtime_buffer_fusing()) {
        do_runtime_buffer_fusing = false;
    }

    auto concat_axis = concat_params.typed_desc<concatenation>()->axis;
    size_t concat_axis_index = concat_axis < 0 ? concat_axis + concat_params.get_output_layout().get_rank() : concat_axis;
    auto def_fmt = format::get_default_format(concat_params.get_output_layout().get_rank());
    // If static padding exists in non dyn_pad axis, returns false to avoid optimized out.
    if (concat_node.is_dynamic()) {
        for (size_t j = 0; j < concat_params.get_output_layout().get_rank(); j++) {
            if (j != concat_axis_index) {
                if ((concat_params.get_output_layout().data_padding._lower_size[j] != 0) ||
                    (concat_params.get_output_layout().data_padding._upper_size[j] != 0)) {
                    return false;
                }
            }
        }
    }

    const auto& pred_nodes = concat_node.get_dependencies();
    for (const auto& p : pred_nodes) {
        // TODO : In dynamic shape only one user is allowed for optimzied concat
        // It is mainly because of the limited flexibility of current exec order
        // For now, we are doing shape_infer for all pred nodes and concats when executing one of the predecessors for runtime buffer fusing
        // So we need to ensure that shape_infer of the all the parents of other predecessors are done.
        // We need to shuffle the exec order for that requirement, but currently only simple method is applied which is only applicable
        // for simple patterns where the concat is the only user of all the preds.
        // Also cascaded concat is not handled for dynamic shape. for now.
        // If we have more flexible exec order handling in the future we'll be able to remove this condition below
        if (p.first->is_dynamic() && (!do_runtime_buffer_fusing || p.first->get_users().size() > 1)) {
            return false;
        }
        if (concat_node.is_dynamic() && (!do_runtime_buffer_fusing || !p.first->is_dynamic())) {
            return false;
        }
    }
    // if this is called in primitive_inst::execute() and concat is static, that concat should already be optimized in build time, not in runtime.
    if (is_runtime && !concat_node.is_dynamic()) {
        return false;
    }
    bool is_onednn_impl = false;

    // For in place concatenation input layouts and data types must match.
    // Also, it checks whether data along f-axis is aligned properly for implicit concat.
    // Otherwise, use explicit concat instead.
    const auto& output_format = concat_params.get_output_layout().format;
    const auto& output_datatype = concat_params.get_output_layout().data_type;

    auto lower_padd_in_axis = concat_params.get_output_layout().data_padding._lower_size[concat_axis];
    lower_padd_in_axis = std::max(lower_padd_in_axis,
                                  pred_params[0].get_output_layout().data_padding._lower_size[concat_axis]);

    size_t idx = 0;
    size_t onednn_byte_offset = 0;
    for (const auto& pred : pred_nodes) {
        if (!available_pred(*pred.first)) {
            return false;
        }
        if (pred.first->is_output()) {
            return false;
        }
        // In-place concat forces offset padding on predecessor outputs, but shape-of subgraph
        // nodes run on CPU impls that don't support padded output. Skip optimization for them.
        if (pred.first->is_in_shape_of_subgraph()) {
            return false;
        }
        // if an input is marked as network output, prevent optimizations
        // which would affect a form of its output (unless debug flag is set),
        // we also need to restrict input types to those which support padding on all axis
        if (!pred.first->is_dynamic() || is_runtime) {
            if (!pred.first->is_padding_supported(static_cast<int>(concat_axis), static_cast<int>(lower_padd_in_axis))) {
                return false;
            }
        }
        // TODO: handle optimized reshape
        if (pred.first->is_type<reshape>() && pred.first->can_be_optimized()) {
            return false;
        }
        // TODO: Investigate if this condition is needed
        if (pred.first->get_users().size() > 2) {
            return false;
        }

       // Check that input isn't optimized out concatenation along different axis.
        if (pred.first->is_type<concatenation>() && pred.first->can_be_optimized()) {
            // cascaded concat opt is not supported for dynamic shape yet
            if (concat_node.is_dynamic() || is_runtime) {
                return false;
            }
            if (pred.first->as<concatenation>().get_primitive()->axis != concat_axis) {
                return false;
            }
        }
        // Check that input isn't optimized out non-concatenation.
        if (!pred.first->is_type<concatenation>() && pred.first->can_be_optimized()) {
            return false;
        }

        size_t concat_users = 0;
        for (const auto& user : pred.first->get_users()) {
            if (user->is_type<concatenation>()) {
                concat_users += 1;
            }
        }

        // If input is used by more than one concatenation then they may require different paddings.
        if (concat_users != 1) {
            return false;
        }

        const layout& pred_l = pred_params[idx].get_output_layout();
        if (output_format != pred_l.format || output_datatype != pred_l.data_type) {
            return false;
        }
        if (pred_l.format.block_sizes().size() > 1) {
            return false;
        }
        // TODO: Below condition should be moved to program_node::supports_padding.
        // This however will need updating the algorithm as it may make cascade adjustment impossible in some cases.
        // It however would make normal optimizations possible in others, so this is a trade-off to be investigated.
        if ((!concat_node.is_dynamic() || is_runtime) && (idx != concat_node.get_dependencies().size() - 1)) {
            if ((pred_l.format == format::b_fs_yx_fsv16 || pred_l.format == format::b_fs_zyx_fsv16) && (pred_l.feature() % 16 != 0 || concat_axis != 1)) {
                return false;
            }

            if ((pred_l.format == format::b_fs_yx_fsv32 || pred_l.format == format::b_fs_zyx_fsv32) && (pred_l.feature() % 32 != 0 || concat_axis != 1)) {
                return false;
            }

            if (pred_l.format == format::b_fs_yx_fsv4 && (pred_l.feature() != 4 || concat_axis != 1)) {
                return false;
            }
        }

        if (pred.first->get_preferred_impl_type() == impl_types::onednn) {
            // No implicit concat for spatial axes
            if (concat_axis > 1) {
                return false;
            }

            // Onednn requires memory pointers to be aligned at least at 64-bytes to avoid potential correctness issues.
            if (!concat_node.is_dynamic() || is_runtime) {
                if (onednn_byte_offset % 64 != 0) {
                    return false;
                }
            }

            for (const auto& fused_op : pred_params[idx].fused_desc) {
                auto add_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(*pred.first, fused_op, onednn_eltwise_fusing_helpers::add_fusing_query::guard_superset);
                if (add_type == add_fusing_type::sum) {
                    return false;
                }
            }

            // Optimized-out input node is no longer onednn impl.
            if (!pred.first->can_be_optimized()) {
                is_onednn_impl = true;
            }
        }
        const auto& input_padd = pred.first->get_output_layout().data_padding;

        // Check that there isn't already some padding between inputs in concat axis.
        // If node has already been optimized we skip this check - this is just cascade adjustment.
        if (!concat_node.can_be_optimized()) {
            if (idx != concat_node.get_dependencies().size() && input_padd._upper_size[concat_axis] != 0) {
                return false;
            }
            if (idx != 0 && input_padd._lower_size[concat_axis] != 0) {
                return false;
            }
        }
        if (!concat_node.is_dynamic() || is_runtime) {
            lower_padd_in_axis += pred_params[idx].get_output_layout().get_tensor().sizes(def_fmt)[concat_axis];
            // Accumulates byte offset for onednn 64-byte alignment. The assumption here is that onednn will support batch 1 case.
            onednn_byte_offset += pred_l.bytes_count();
        }

        idx++;
    }

    // Implicit concat for onednn only when use_usm and batch 1.
    if (is_onednn_impl) {
        bool use_usm = concat_node.get_program().get_engine().use_unified_shared_memory();
        const layout& concat_out_l = concat_params.get_output_layout();
        if (!use_usm) {
            return false;
        }
        if (concat_node.is_dynamic() && !is_runtime) {
            // Return true in build time, it will be checked again in runtime
            return true;
        }
        if (concat_out_l.batch() > 1) {
            return false;
        }
        const auto& dims_order = concat_out_l.format.dims_order();
        for (auto dim : dims_order) {
            if (dim == 0) {
                continue;
            }
            return dim == 1;
        }
    }
    return true;
}

void concat_in_place_optimization::optimize_cascade(concatenation_node& node, std::list<concatenation_node*>& need_reoptimization) {
     std::vector<layout> preds_layouts;
    for (auto dep : node.get_dependencies()) {
        if (dep.first->is_type<concatenation>() && dep.first->can_be_optimized()) {
            need_reoptimization.push_back(&dep.first->as<concatenation>());
        }
        preds_layouts.push_back(dep.first->get_output_layout());
    }
    layout concat_layout = node.get_output_layout();
    update_in_place_concat_paddings(concat_layout, preds_layouts, node.get_primitive()->axis, false);
    size_t i = 0;
    for (const auto& dep : node.get_dependencies()) {
        dep.first->set_output_layout(preds_layouts[i]);
        if (dep.first->is_type<data>()) {
            dep.first->can_share_buffer(false);
        }
        ++i;
    }
    node.set_output_layout(concat_layout);
    const auto certainty = node.is_dynamic() ? binding_certainty::may_alias : binding_certainty::must_alias;
    if (inplace_proposal_guard::propose_concat_slots(node, certainty)) {
        GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << node.id() << " can be optimized" << std::endl;
    }
}

void concat_in_place_optimization::update_in_place_concat_paddings(
                                                    layout& concat_out_layout,
                                                    std::vector<layout>& preds_layouts,
                                                    size_t concat_axis,
                                                    bool is_runtime) {
    if (concat_out_layout.is_dynamic() && !is_runtime) {
        // set dynamic pad dims for shape agnostic kernel
        for (auto& dep_output_layout : preds_layouts) {
            padding::DynamicDimsMask info_dynamic_pad;
            info_dynamic_pad[concat_axis] = true;
            dep_output_layout.data_padding._dynamic_dims_mask = info_dynamic_pad;
        }
        return;
    }

    // Select output padding by propagating all required input paddings.
    auto padd = concat_out_layout.data_padding;
    for (auto input : preds_layouts) {
        auto inputPadding = input.data_padding;
        padd = padding::max(padd, inputPadding);
    }

    std::vector<ov::Dimension::value_type> lower_padd, upper_padd;
    for (size_t i = 0; i < concat_out_layout.get_rank(); i++) {
        lower_padd.push_back(padd._lower_size[i]);
        upper_padd.push_back(padd._upper_size[i]);
    }

    // For cascade adjustment override padding in concat axis to output padding.
    // In other case match(...) already checked that only first/last input have lower/upper padding.
    lower_padd[concat_axis] = concat_out_layout.data_padding._lower_size[concat_axis];
    upper_padd[concat_axis] = concat_out_layout.data_padding._upper_size[concat_axis];
    padding::DynamicDimsMask dyn_pad_dims;
    dyn_pad_dims[concat_axis] = true;
    concat_out_layout.data_padding = padding(lower_padd, upper_padd);

    upper_padd[concat_axis] += concat_out_layout.get_dims()[concat_axis];

     // apply concatenation in place optimization
    for (auto& pred_layout : preds_layouts) {
        const auto& pshape = pred_layout.get_partial_shape();
        OPENVINO_ASSERT(pshape[concat_axis].is_static(), "[GPU] Dynamic dimension is not allowed for the concat axis when updating padding");
        auto input_length = pshape[concat_axis].get_length();

        // shrink upper pad so it points at the end of the input's buffer
        //
        //   |--- lower padd ---|                    |---------- upper padd -----------|
        //   |-- output padd ---| ----- input1 ------|----- input2 -----|-- out padd --|
        upper_padd[concat_axis] -= input_length;

        // set new padding for input
        if (is_runtime) {
            pred_layout.data_padding = padding(lower_padd, upper_padd, dyn_pad_dims);
        } else {
            pred_layout.data_padding = padding(lower_padd, upper_padd);
        }
        // move lower padd further
        //
        //   |-------------- lower padd -------------|---------- upper padd -----------|
        //   |-- output padd ---| ----- input1 ------|----- input2 -----|-- out padd --|
        lower_padd[concat_axis] += input_length;
    }
}
}  // namespace cldnn

static bool can_reshape_be_optimized(const reshape_node& node) {
    // In case if pad is not propagated, the primitive can't be optimized out
    if (!node.is_runtime_propagatable_padding()
        && node.get_input_layout(0).data_padding.is_dynamic()
        && !node.get_output_layout(0).data_padding.is_dynamic()) {
        return false;
    }

    if (node.has_fused_primitives()) {
        return false;
    }

    // Onednn supports padded input of outer axis
    if (!node.is_dynamic() && node.has_outer_padding_offset() && node.get_users().front()->get_preferred_impl_type() == impl_types::onednn) {
        return true;
    }

    return node.is_in_place();
}

static bool is_optimizable_padding_for_crop(const crop_node& node,
                                            const layout& crop_layout,
                                            const layout& input_layout,
                                            const tensor offsets) {
    if (input_layout.data_padding._lower_size[0] != 0 || input_layout.data_padding._upper_size[0] != 0 || input_layout.data_padding._lower_size[2] != 0 ||
        input_layout.data_padding._upper_size[2] != 0 || input_layout.data_padding._lower_size[3] != 0 || input_layout.data_padding._upper_size[3] != 0) {
        return false;
    }

    // For static shape, gemm ref kernel is selected if there is padding on the feature, x, or y axes.
    // In such cases, do not optimize out this crop to use the opt kernel.
    // TODO: Modify gemm_tiled_opt kernel to support padding even in static shape.
    auto output_layout = node.get_output_layout();
    bool is_input_lower_pad = offsets.feature[0] != 0 || offsets.spatial[0] != 0 || offsets.spatial[1] != 0;
    bool is_input_upper_pad = (output_layout.is_static() &&
        ((input_layout.feature() - offsets.feature[0] - output_layout.get_tensor().feature[0]) != 0 ||
        (input_layout.spatial(0) - offsets.spatial[0] - output_layout.get_tensor().spatial[0]) != 0 ||
        (input_layout.spatial(1) - offsets.spatial[1] - output_layout.get_tensor().spatial[1]) != 0));

    if (is_input_lower_pad || is_input_upper_pad) {
        for (const auto* user : node.get_users()) {
            if (user->is_type<gemm>() && user->get_dependency_index(node) < 2) {
                return false;
            }
        }
    }

    auto opt_lower_pad = offsets.feature[0];
    auto opt_upper_pad = input_layout.feature() - offsets.feature[0] - crop_layout.get_tensor().feature[0];

    // do not optimize crop if paddings are not properly aligned
    const auto& users = node.get_users();
    return std::all_of(users.begin(), users.end(), [opt_lower_pad, opt_upper_pad](const auto& usr) {
        auto usr_layout = usr->get_output_layout();
        if (usr_layout.format == format::b_fs_yx_fsv16 && (opt_lower_pad % 16 != 0 || opt_upper_pad % 16 != 0)) {
            return false;
        }

        // oneDNN doesn't support paddings
        return usr->get_preferred_impl_type() != impl_types::onednn;
    });
}

// Denylist, not allowlist: eltwise/reorder/rope/vl_sdpa already read padded/strided
// input correctly via the standard pitch-aware layout addressing; sdpa's 4 kernels
// (ref/opt/gen_opt/gen_micro) are the only ones known to assume contiguous memory.
// If another kernel is found to make the same assumption, add it here too.
// gemm is here for the same reason (ocl gemm_tiled_opt), reached when a non-f16 precision
// decomposes sdpa. Unconditional: preferred impl type is not the impl that gets built.
static bool requires_contiguous_input(const program_node& node) {
    return node.is_type<scaled_dot_product_attention>() || node.is_type<gemm>();
}

bool crop_in_place_optimization::can_crop_be_optimized_along_feature(const layout& crop_layout,
                                                                     const layout& input_layout) {
    auto format = crop_layout.format;
    const auto& crop_size = crop_layout.get_tensor();
    const auto& out_pad = crop_layout.data_padding;

    return format == format::bfyx && crop_size.batch[0] == input_layout.batch() &&
        crop_size.spatial[0] == input_layout.spatial(0) &&
        crop_size.spatial[1] == input_layout.spatial(1) && out_pad._lower_size[1] == 0 &&
        out_pad._upper_size[1] == 0 && out_pad._lower_size[0] == 0 &&
        out_pad._upper_size[0] == 0 && out_pad._lower_size[2] == 0 &&
        out_pad._lower_size[3] == 0 && out_pad._upper_size[2] == 0 &&
        out_pad._upper_size[3] == 0;
}

bool crop_in_place_optimization::can_crop_be_optimized_simple_data_format(const layout& crop_layout,
                                                                          const layout& input_layout) {
    auto format = crop_layout.format;
    const auto& in_padding = input_layout.data_padding;
    const auto& out_padding = crop_layout.data_padding;

    return format::is_simple_data_format(format) && !out_padding && !in_padding;
}

static bool can_read_value_be_optimize(const read_value_node& node) {
    // F14: an optimized read_value returns the variable buffer itself; a network output is read
    // after assign overwrites it. read_value bypasses run()::can_optimize's is_output/fused filter.
    // Old cached blobs keep the old flag (no recompute on import).
    if (node.is_output() || node.has_fused_primitives()) {
        return false;
    }
    std::unordered_set<const cldnn::program_node*> unique_users;
    for (const auto* const user : node.get_users()) {
        if (!user->is_type<shape_of>()) {
            unique_users.insert(user);
        }
    }
    if (unique_users.size() <= 1) {
        return true;
    }

    // following pattern should be optimized, otherwise it could lead to corruptted data.
    // readvalue's users eventually need to pass kvcache before assign, which makes kvcache node the dominator of assign node,
    // it could be safely treated as if readvalue is directly connecting to kvcache.
    // readvalue --> any
    //       |         |
    //       |         v
    //       ------> kvcache
    if (unique_users.size() == 2) {
        const auto* const user0 = *unique_users.begin();
        const auto* const user1 = *(++unique_users.begin());
        const bool is_user0_kvcache = user0->is_type<kv_cache>();
        const program_node* kvcache = nullptr;
        if (is_user0_kvcache) {
            kvcache = user0;
        } else if (user1->is_type<kv_cache>()) {
            kvcache = user1;
        }
        if (kvcache) {
            const auto* const other_user = is_user0_kvcache ? user1 : user0;
            const bool only_used_by_kvcache = std::none_of(other_user->get_users().begin(), other_user->get_users().end(), [kvcache](const auto user) {
                return user != kvcache && !user->template is_type<shape_of>();
            });
            if (only_used_by_kvcache) {
                return true;
            }
        }
    }

    return false;
}

static void propagate_padding_to_opt_out_users(program_node& node, cldnn::padding padding_data) {
    if (padding_data == cldnn::padding()) {
        return;
    }

    for (auto* user : node.get_users()) {
        if (user->can_be_optimized()) {
            user->merge_output_padding(padding_data);
            propagate_padding_to_opt_out_users(*user, padding_data);
        }
    }
}

bool crop_in_place_optimization::match(crop_node& node) {
    auto pred_param = node.get_dependency(0).get_kernel_impl_params();
    auto pred_layout = pred_param->get_output_layout();
    return (match(node, *node.get_kernel_impl_params(), pred_layout));
}

bool crop_in_place_optimization::match(const program_node& node,
                                       kernel_impl_params& crop_params,
                                       layout& input_layout,
                                       bool is_runtime) {
    if (!node.is_valid_output_layout()) {
        return false;
    }
    // if the node is marked as network output, prevent optimizations which would affect a form of its output,
    // unless debug flag is set
    if (node.is_output() || crop_params.has_fused_primitives() || node.is_in_shape_of_subgraph()) {
        return false;
    }

    // Treat crop as dynamic if its predecessor is dynamic, so that the
    // dyn-only guards below match the runtime path. Skipped at runtime
    // since the predecessor shape is already resolved there.
    const bool dyn_aware = node.is_dynamic() ||
                           (!is_runtime && !node.get_dependencies().empty() &&
                            node.get_dependency(0).is_dynamic());

    // The dynamic padding mask is indexed by the crop axis (padding::DynamicDimsMask is a bitset<SHAPE_RANK_MAX>). A crop built from the
    // reference/offset form carries axis=-1; indexing the mask with it is out of bounds (silent on libstdc++, access violation on MSVC).
    if (dyn_aware) {
        const auto crop_axis_value = crop_params.typed_desc<crop>()->axis;
        if (crop_axis_value < 0 || static_cast<size_t>(crop_axis_value) >= SHAPE_RANK_MAX) {
            return false;
        }
    }

    // Loop and If do not run do_runtime_in_place_crop(), so a dynamic crop offset stays 0.
    if (dyn_aware && !node.get_dependencies().empty() &&
        (node.get_dependency(0).is_type<loop>() || node.get_dependency(0).is_type<condition>())) {
        return false;
    }

    const auto& crop_layout = crop_params.get_output_layout();
    for (const auto* user : node.get_users()) {
        // If the user node's output shape is already static, the padding
        // w/ dyn pad mask will not be propagated properly at runtime
        if (dyn_aware && !user->get_output_pshape().is_dynamic()) {
            return false;
        }
        // do not optimize when next node is concatenation which is not output
        if (user->is_type<concatenation>() && !user->is_output()) {
            return false;
        }
        if (user->is_type<loop>() || user->is_type<condition>() || user->is_type<non_max_suppression>()) {
            return false;
        }
        // Read_value and assign don't handle data paddings internally, thus disable
        // crop optimization for now
        if (user->is_type<read_value>() || user->is_type<assign>()) {
            return false;
        }
        // If the input tensor of convolution includes dynamic padding, there is an issue
        // where the total size of tensor is not properly calculated and becomes 0
        // It causes issue for internal buffer allocation during runtime
        // TODO: Need to allow optimization for gemm user
        if (dyn_aware && (user->is_type<convolution>() || user->is_type<gemm>())) {
            return false;
        }
        if (user->is_type<reshape>()) {
            // runtime buffer fusing is only handled when there is only one reshape user
            if (dyn_aware && node.get_users().size() != 1) {
                return false;
            }
            const auto& reshape_node = user->as<reshape>();
            if (can_reshape_be_optimized(reshape_node) && (!dyn_aware || !reshape_node.is_runtime_propagatable_padding())) {
                return false;
            }
        }
        if (user->is_type<experimental_detectron_roi_feature_extractor>() && user->get_dependency_index(node) == 0) {
            return false;
        }
        if (user->is_type<lstm_seq>() || user->is_type<lstm_cell>()) {
            return false;
        }
        if (user->is_type<lora>()) {
            return false;
        }
        // The QSA kernels address their activations as dense arrays.
        if (user->is_type<qsa_indexer>() || user->is_type<paged_qsa_indexer>() || user->is_type<sparse_pa>() || user->is_type<sparse_sdpa>()) {
            return false;
        }
        // MVN canonicalizes the input shape and reads with contiguous pitches; a strided
        // sub-view from in-place crop would be read incorrectly.
        if (user->is_type<mvn>()) {
            const auto& mvn_prim = user->as<mvn>().get_primitive();
            if (mvn_prim->requires_alignment(crop_layout.get_partial_shape())) {
                return false;
            }
        }
    }

    // do not optimize crop, that must be calculated in propagate_constants
    if (node.is_constant()) {
        return false;
    }

    // Dynamic VariadicSplit sub-views feeding another crop can form chained
    // padded views that are unsafe for the current in-place optimization.
    // VariadicSplit shape inference also requires constant axis and split lengths.
    const auto& crop_node = node.as<crop>();
    const bool has_crop_user =
        std::any_of(node.get_users().begin(), node.get_users().end(), [](const program_node* user) {
            return user->is_type<crop>();
        });
    if ((crop_node.get_primitive()->op_mode == cldnn::crop_ngraph_op_mode::variadic_split) &&
        ((dyn_aware && has_crop_user) || !crop_node.get_dependency(1).is_constant() || !crop_node.get_dependency(2).is_constant())) {
        return false;
    }

    if (!node.get_users().empty()) {
        GPU_DEBUG_IF(node.get_config().get_disable_runtime_buffer_fusing() && dyn_aware) {
            return false;
        }

        // optimization is available for cropping across depth(features) or batch
        // if output padding has defined padding across features already it wouldn't
        // work because it expect to have zeros in the padded area.
        if ((!dyn_aware || is_runtime) && !is_optimizable_padding_for_crop(node, crop_layout, input_layout, crop_params.input_offsets[0])) {
            return false;
        }
        if (((dyn_aware && !is_runtime) || !can_crop_be_optimized_along_feature(crop_layout, input_layout)) &&
            !can_crop_be_optimized_simple_data_format(crop_layout, input_layout)) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

bool crop_in_place_optimization::optimize(crop_node& node) {
    auto crop_layout = node.get_output_layout();
    auto input_layout = node.get_input_layout(0);
    auto crop_params = node.get_kernel_impl_params();

    if (crop_params->has_fused_primitives()) {
        return false;
    }

    //  Regular crop
    //  crop input buffer
    //  |___________data____________|
    //
    //  crop output buffer
    //  |-------->| offsets[f]  |<--|
    //            |_____data____|
    //             <------------>
    //           reference size
    //
    //  In-place crop
    //  crop output buffer
    //  |_low_pad_|__data_size__|___|<-upper pad
    if (!node.is_dynamic() && can_crop_be_optimized_along_feature(crop_layout, input_layout)) {
        std::pair<const program_node*, layout> user_info;
        if (!update_in_place_crop_padding_along_feature(node,
                                                        crop_layout,
                                                        input_layout,
                                                        user_info,
                                                        crop_params->input_offsets[0],
                                                        node.get_primitive()->axis,
                                                        false)) {
            return false;
        }
    } else if (can_crop_be_optimized_simple_data_format(crop_layout, input_layout)) {
        std::pair<const program_node*, layout> user_info;
        if (node.get_users().front()->is_type<reshape>()) {
            auto& reshape_node = node.get_users().front()->as<reshape>();
            if (reshape_node.is_runtime_propagatable_padding()) {
                user_info.first = &reshape_node;
                user_info.second = reshape_node.get_output_layout();
            }
        }
        if (!update_in_place_crop_padding_simple_data_format(crop_layout,
                                                             input_layout,
                                                             user_info,
                                                             crop_params->input_offsets[0],
                                                             node.get_primitive()->axis,
                                                             false)) {
            return false;
        }
        if (user_info.first) {
            node.get_users().front()->set_output_layout(user_info.second);
        }
    }
    node.set_output_layout(crop_layout);
    const bool dyn_crop = node.is_dynamic() || crop_layout.data_padding.is_dynamic();
    const int64_t crop_byte_off =
        dyn_crop ? 0 : static_cast<int64_t>(crop_layout.get_linear_offset() * data_type_traits::size_of(crop_layout.data_type));
    if (inplace_proposal_guard::propose_view(node,
                                             0,
                                             0,
                                             dyn_crop ? binding_certainty::may_alias : binding_certainty::must_alias,
                                             dyn_crop ? offset_mode::runtime_dynamic : offset_mode::static_bytes,
                                             crop_byte_off,
                                             exec_mode::noop_skip)) {
        propagate_padding_to_opt_out_users(node, node.get_output_layout().data_padding);
        GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << node.id() << " can be optimized" << std::endl;
    }
    return false;
}

bool crop_in_place_optimization::update_in_place_crop_padding_along_feature(const program_node& node,
                                                                            layout& crop_layout,
                                                                            layout& input_layout,
                                                                            std::pair<const program_node*, layout>& user_info,
                                                                            const tensor offsets,
                                                                            size_t crop_axis,
                                                                            bool is_runtime) {
    // If it's build-time and node is dynamic, only dynamic padding is set first
    if ((crop_layout.is_dynamic() || input_layout.is_dynamic()) && !is_runtime) {
        padding::DynamicDimsMask info_dynamic_pad;
        info_dynamic_pad[crop_axis] = true;
        crop_layout.data_padding._dynamic_dims_mask = info_dynamic_pad;
        return true;
    }

    const auto& crop_size = crop_layout.get_tensor();
    const auto& out_pad = crop_layout.data_padding;

    auto opt_lower_pad = offsets.feature[0];
    auto opt_upper_pad = input_layout.feature() - offsets.feature[0] - crop_size.feature[0];

    auto& dep = node.get_dependency(0);
    //  feature num of pad should be accumulated if dep has been optimized out.
    if (dep.is_type<crop>() && dep.can_be_optimized()) {
        auto dep_pad = dep.get_output_layout().data_padding;
        opt_lower_pad += dep_pad._lower_size[1];
        opt_upper_pad += dep_pad._upper_size[1];
    }
    std::vector<ov::Dimension::value_type> lower_sizes;
    lower_sizes.push_back(out_pad._lower_size[0]);
    lower_sizes.push_back(opt_lower_pad);
    lower_sizes.push_back(out_pad._lower_size[2]);
    lower_sizes.push_back(out_pad._lower_size[3]);
    std::vector<ov::Dimension::value_type> upper_sizes;
    upper_sizes.push_back(out_pad._upper_size[0]);
    upper_sizes.push_back(opt_upper_pad);
    upper_sizes.push_back(out_pad._upper_size[2]);
    upper_sizes.push_back(out_pad._upper_size[3]);

    // set padding
    if (is_runtime) {
        padding::DynamicDimsMask dyn_pad_sizes;
        dyn_pad_sizes[crop_axis] = true;
        crop_layout.data_padding = padding(lower_sizes, upper_sizes, dyn_pad_sizes);

        // Explicitly propagate the crop's feature-axis padding into the
        // reshape output layout. reshape_inst::calc_output_layouts resets
        // padding to empty for reshape_mode::base, so relying on a follow-up
        // reshape_inst->update_shape() call would drop the padding silently.
        if (user_info.first && user_info.first->is_type<reshape>()) {
            const auto reshape_desc = user_info.first->as<reshape>().get_primitive();
            const auto reshape_mode = reshape_desc->mode;
            const auto reshape_ps = user_info.second.get_partial_shape();
            const auto output_rank = std::max(reshape_ps.size(), static_cast<size_t>(4));
            const auto crop_ps = crop_layout.get_partial_shape();
            const auto crop_dim_val = crop_ps[crop_axis].get_length();

            std::vector<ov::Dimension::value_type> reshape_lower_sizes(output_rank, 0);
            std::vector<ov::Dimension::value_type> reshape_upper_sizes(output_rank, 0);
            padding::DynamicDimsMask reshape_dyn_pad_mask;

            // TransposeSplitMatcher pattern: crop [L, 1, H, S(, ...)] cut on the
            // feature axis (crop_axis == 1, crop_dim_val == 1) feeding a base-mode
            // reshape that drops the size-1 feature dim ([L, H, S(, ...)]).
            //
            // With crop_dim_val == 1 the standard axis-mapping algorithm below
            // (mirrored from update_in_place_crop_padding_simple_data_format)
            // would place raw `k` on the reshape's last axis. That yields
            // get_linear_offset() == k and get_pitches()[0] == pshape[-1] +
            // pad, both of which are physically wrong for downstream CM/OCL
            // kernels that read the layout via those standard APIs.
            //
            // The parent buffer per-token stride is F * H * S(...) and slice-k
            // starts at k * H * S(...) inside it. To make the reshape output
            // layout carry those exact numbers we place scaled padding on the
            // reshape's dim 1 (bfyx feature position, which corresponds to
            // pshape[1] == H after the squeeze):
            //   _lower_size[1] = k       * H_size
            //   _upper_size[1] = (F-1-k) * H_size
            // yielding padded_dim[1] = F * H_size, therefore:
            //   get_pitches()[0]    = padded_dim[1] * padded_dim[2] * ... = F * H * S(...)
            //   get_linear_offset() = _lower_size[1] * pitch[1]          = k * H * S(...)
            // Only inner-axis padding contributes to pitches[0], so this
            // scaling cannot be represented on the L (batch) axis.
            const bool is_axis1_size1_squeeze = reshape_mode == reshape::reshape_mode::base && crop_axis == 1 && crop_dim_val == 1 &&
                                                reshape_ps.size() + 1 == crop_ps.size() && reshape_ps.size() >= 2 && reshape_ps[1].is_static();

            const auto& reshape_users = user_info.first->get_users();
            const bool feeds_unsafe_consumer = std::any_of(reshape_users.begin(), reshape_users.end(),
                [](const program_node* user) { return requires_contiguous_input(*user); });
            if (feeds_unsafe_consumer) {
                return false;
            }

            if (is_axis1_size1_squeeze) {
                const auto h_size = reshape_ps[1].get_length();
                reshape_lower_sizes[1] = lower_sizes[crop_axis] * h_size;
                reshape_upper_sizes[1] = upper_sizes[crop_axis] * h_size;
                reshape_dyn_pad_mask[1] = true;
            } else {
                // Fallback: mirror update_in_place_crop_padding_simple_data_format
                // axis-mapping so build-time (dyn mask) and runtime (mask +
                // explicit sizes) paths pick the same reshape axis for patterns
                // that do not need scaling.
                ov::Dimension::value_type divider = 1;
                int64_t reshape_axis = static_cast<int64_t>(reshape_ps.size());
                if (reshape_mode == reshape::reshape_mode::base) {
                    for (size_t i = reshape_ps.size(); i > 1; i--) {
                        const auto& dim = reshape_ps[i - 1];
                        if (dim.is_dynamic() || divider * dim.get_length() == crop_dim_val) {
                            break;
                        }

                        divider *= dim.get_length();
                        reshape_axis = static_cast<int64_t>(i - 1);
                    }
                    reshape_axis -= 1;
                } else if (reshape_mode == reshape::reshape_mode::unsqueeze || reshape_mode == reshape::reshape_mode::squeeze) {
                    reshape_axis = crop_axis;
                    const auto& output_pattern = reshape_desc->output_pattern;
                    for (size_t i = 0; i < output_pattern.size(); i++) {
                        if (output_pattern[i] <= reshape_axis) {
                            reshape_axis += reshape_mode == reshape::reshape_mode::unsqueeze ? 1 : -1;
                        }
                    }
                }

                OPENVINO_ASSERT(reshape_axis >= 0 && static_cast<size_t>(reshape_axis) < output_rank,
                                "[GPU] Calculated reshape_axis is out of range for along-feature crop propagation.");

                if (divider > 1 &&
                    (lower_sizes[crop_axis] % divider != 0 || upper_sizes[crop_axis] % divider != 0)) {
                    return false;
                }

                const auto reshape_axis_idx = static_cast<size_t>(reshape_axis);
                reshape_lower_sizes[reshape_axis_idx] = lower_sizes[crop_axis] / divider;
                reshape_upper_sizes[reshape_axis_idx] = upper_sizes[crop_axis] / divider;
                reshape_dyn_pad_mask[reshape_axis_idx] = true;
            }

            user_info.second.data_padding = padding(reshape_lower_sizes, reshape_upper_sizes, reshape_dyn_pad_mask);
        }
    } else {
        crop_layout.data_padding = padding(lower_sizes, upper_sizes);
    }
    return true;
}

bool crop_in_place_optimization::update_in_place_crop_padding_simple_data_format(layout& crop_layout,
                                                                                 layout& input_layout,
                                                                                 std::pair<const program_node*, layout>& user_info,
                                                                                 const tensor offsets,
                                                                                 size_t crop_axis,
                                                                                 bool is_runtime) {
    // If it's build-time and node is dynamic, only dynamic padding is set first
    if ((crop_layout.is_dynamic() || input_layout.is_dynamic()) && !is_runtime) {
        padding::DynamicDimsMask dyn_pad_sizes;
        dyn_pad_sizes[crop_axis] = true;
        crop_layout.data_padding._dynamic_dims_mask = dyn_pad_sizes;

        if (user_info.first && user_info.first->is_type<reshape>()) {
            auto reshape_desc = user_info.first->as<reshape>().get_primitive();
            auto reshape_mode = reshape_desc->mode;
            auto reshape_axis = crop_axis;
            if (reshape_mode == reshape::reshape_mode::base) {
                const auto crop_ps = crop_layout.get_partial_shape();
                const auto reshape_ps = user_info.second.get_partial_shape();

                // TransposeSplitMatcher pattern: crop_axis == 1 with a unit
                // slice feeding a base-mode reshape that drops the size-1
                // feature dim ([L, 1, H, S(, ...)] -> [L, H, S(, ...)]).
                //
                // The runtime along-feature helper (see
                // update_in_place_crop_padding_along_feature) places scaled
                // padding on the reshape's dim 1 (H axis) so that
                // get_linear_offset() == k * H * S(...) and get_pitches()[0]
                // == F * H * S(...). Downstream OCL consumers (RoPE,
                // eltwise, MVN, ...) JIT-compile against this build-time
                // layout snapshot and bake in "read pad from shape_info slot
                // for axis N" from the dyn-pad mask set here. If the
                // build-time mask sits on a different axis than the runtime
                // one, fill_shape_info_data writes 0 into the JIT-baked slot
                // and consumers walk the wrong memory. Mirror the runtime
                // helper's axis choice to keep build-time and runtime in
                // sync.
                const bool is_axis1_size1_squeeze = crop_axis == 1 && crop_ps[crop_axis].is_static() &&
                                                    crop_ps[crop_axis].get_length() == 1 &&
                                                    reshape_ps.size() + 1 == crop_ps.size() && reshape_ps.size() >= 2 &&
                                                    reshape_ps[1].is_static();

                if (is_axis1_size1_squeeze) {
                    reshape_axis = 1;
                } else if (crop_axis == 0 && !crop_ps[0].is_dynamic() && crop_ps[0].get_length() == 1 &&
                           !reshape_desc->output_pattern.empty() && reshape_desc->output_pattern[0] != 0 &&
                           reshape_desc->output_pattern[0] != 1) {
                    // The crop produces exactly batch=1 per slice and the reshape squeezes that dim.
                    // output_pattern[0] == -1 means the batch dim is absorbed (squeezed).
                    reshape_axis = 0;
                } else {
                    ov::Dimension::value_type mul = 1;
                    reshape_axis = reshape_ps.size() - 1;
                    auto crop_dim_val = crop_ps[crop_axis].get_length();
                    for (size_t i = reshape_ps.size(); i > 1; i--) {
                        if (reshape_ps[i - 1].is_dynamic() || mul == crop_dim_val) {
                            break;
                        }

                        mul *= reshape_ps[i - 1].get_length();
                        reshape_axis = i - 1;
                    }
                }
            } else if (reshape_mode == reshape::reshape_mode::unsqueeze || reshape_mode == reshape::reshape_mode::squeeze) {
                auto output_pattern = reshape_desc->output_pattern;

                for (size_t i = 0; i < output_pattern.size(); i++) {
                    if (output_pattern[i] <= static_cast<int64_t>(reshape_axis)) {
                        reshape_axis += reshape_mode == reshape::reshape_mode::unsqueeze ? 1 : -1;
                    }
                }
            }

            auto reshape_dyn_pad_mask = padding::DynamicDimsMask();
            reshape_dyn_pad_mask[reshape_axis] = true;
            user_info.second.data_padding._dynamic_dims_mask = reshape_dyn_pad_mask;
        }
        return true;
    }

    const auto& crop_size = crop_layout.get_tensor();

    std::vector<ov::Dimension::value_type> lower_sizes;
    lower_sizes.push_back(offsets.batch[0]);
    lower_sizes.push_back(offsets.feature[0]);
    for (int32_t i = static_cast<int32_t>(input_layout.get_spatial_rank() - 1); i >= 0; i--) {
        lower_sizes.push_back(offsets.spatial[i]);
    }
    std::vector<ov::Dimension::value_type> upper_sizes;
    upper_sizes.push_back(input_layout.batch() - offsets.batch[0] - crop_size.batch[0]);
    upper_sizes.push_back(input_layout.feature() - offsets.feature[0] - crop_size.feature[0]);
    for (int32_t i = static_cast<int32_t>(input_layout.get_spatial_rank() - 1); i >= 0; i--) {
        upper_sizes.push_back(input_layout.spatial(i) - offsets.spatial[i] - crop_size.spatial[i]);
    }

    if (is_runtime) {
        padding::DynamicDimsMask dyn_pad_sizes;
        dyn_pad_sizes[crop_axis] = true;
        crop_layout.data_padding = padding(lower_sizes, upper_sizes, dyn_pad_sizes);
        if (user_info.first) {
            auto reshape_desc = user_info.first->as<reshape>().get_primitive();
            auto reshape_mode = reshape_desc->mode;
            if (reshape_mode == reshape::reshape_mode::base) {
                auto reshape_ps = user_info.second.get_partial_shape();
                auto crop_dim_val = crop_layout.get_partial_shape()[crop_axis].get_length();

                const auto output_rank = std::max(reshape_ps.size(), static_cast<size_t>(4));
                std::vector<ov::Dimension::value_type> reshape_lower_sizes(output_rank, 0);
                std::vector<ov::Dimension::value_type> reshape_upper_sizes(output_rank, 0);
                padding::DynamicDimsMask reshape_dyn_pad_mask;

                if (crop_axis == 0 && crop_dim_val == 1 &&
                    !reshape_desc->output_pattern.empty() &&
                    reshape_desc->output_pattern[0] != 0 && reshape_desc->output_pattern[0] != 1) {
                    // The crop splits on the batch axis with exactly batch=1 per slice
                    // and the reshape squeezes that batch=1 dim: [1, f, y, x] -> [f, y, x].
                    // Padding offsets are in units of one 4D batch slice (= f*y*x elements),
                    // but the 3D output counts elements at axis 0 directly, so multiply by f.
                    const auto batch_stride_factor = reshape_ps[0].get_length();
                    reshape_lower_sizes[0] = lower_sizes[0] * batch_stride_factor;
                    reshape_upper_sizes[0] = upper_sizes[0] * batch_stride_factor;
                    reshape_dyn_pad_mask[0] = true;
                } else {
                    ov::Dimension::value_type divider = 1;
                    auto reshape_axis = reshape_ps.size();
                    for (size_t i = reshape_ps.size(); i > 1; i--) {
                        const auto& dim_value = reshape_ps[i - 1].get_length();
                        if (divider * dim_value == crop_dim_val) {
                            break;
                        }

                        divider *= dim_value;
                        reshape_axis = i - 1;
                    }
                    reshape_axis -= 1;

                    // Padding values must be evenly divisible by the divider to correctly
                    // map crop padding into reshape space. If not divisible, the in-place
                    // optimization cannot be applied because the reshape would read data
                    // from wrong offsets in the parent buffer.
                    if (divider > 1 &&
                        (lower_sizes[crop_axis] % divider != 0 || upper_sizes[crop_axis] % divider != 0)) {
                        return false;
                    }

                    reshape_lower_sizes[reshape_axis] = lower_sizes[crop_axis];
                    reshape_upper_sizes[reshape_axis] = upper_sizes[crop_axis];
                    reshape_dyn_pad_mask[reshape_axis] = true;

                    if (reshape_lower_sizes[reshape_axis]) {
                        reshape_lower_sizes[reshape_axis] /= divider;
                    }
                    if (reshape_upper_sizes[reshape_axis]) {
                        reshape_upper_sizes[reshape_axis] /= divider;
                    }
                }

                user_info.second.data_padding = padding(reshape_lower_sizes, reshape_upper_sizes, reshape_dyn_pad_mask);
            } else {
                const auto reshape_ps = user_info.second.get_partial_shape();
                auto output_pattern = reshape_desc->output_pattern;

                int64_t reshape_axis = static_cast<int64_t>(crop_axis);
                for (size_t i = 0; i < output_pattern.size(); i++) {
                    if (output_pattern[i] <= reshape_axis) {
                        reshape_axis += reshape_mode == reshape::reshape_mode::unsqueeze ? 1 : -1;
                    }
                }

                const auto output_rank = std::max(reshape_ps.size(), static_cast<size_t>(4));
                std::vector<ov::Dimension::value_type> reshape_lower_sizes(output_rank, 0);
                std::vector<ov::Dimension::value_type> reshape_upper_sizes(output_rank, 0);
                padding::DynamicDimsMask reshape_dyn_pad_mask;

                OPENVINO_ASSERT(reshape_axis >= 0 && static_cast<size_t>(reshape_axis) < output_rank, "[GPU] Calculated reshape_axis is out of range.");

                reshape_lower_sizes[reshape_axis] = lower_sizes[crop_axis];
                reshape_upper_sizes[reshape_axis] = upper_sizes[crop_axis];
                reshape_dyn_pad_mask[reshape_axis] = true;

                user_info.second.data_padding = padding(reshape_lower_sizes, reshape_upper_sizes, reshape_dyn_pad_mask);
            }
        }
    } else {
        crop_layout.data_padding = padding(lower_sizes, upper_sizes);
    }
    return true;
}

// ToDo remove friendship relation from  program_node
void prepare_buffer_fusing::run(program& p) {
    /*
    We need to take care of proper ordering by types.
    1. Concats
    2. Crops
    3. Others
    Concat before crops is needed because of the crop fusing padding requirments.
    If crop is before concat there can be padding mismatch, since concat changes padding.
    */
    auto can_optimize = [](const program_node* node) {
        bool is_dynamic = node->is_dynamic();
        bool is_planar = format::is_default_format(node->get_output_layout().format);
        bool no_pad = !node->get_output_layout().data_padding && !node->get_input_layouts().empty() && !node->get_input_layout(0).data_padding;
        if (node->is_type<read_value>() || node->is_type<kv_cache>()) {
            return true;
        }

        if ((node->is_type<crop>() || node->is_type<reshape>()) && is_dynamic && is_planar && no_pad && !node->is_output() && !node->has_fused_primitives()) {
            return true;
        }

        return !is_dynamic && !node->is_output() && !node->has_fused_primitives() && !node->is_in_shape_of_subgraph();
    };

    // [1] First try to optimize all concats
    run_node_optimizations<concat_noop_optimization,
                           concat_in_place_optimization>(p);

    // [2] Then try to optimize all crops
    auto node_itr = p.get_processing_order().begin();
    while (node_itr != p.get_processing_order().end()) {
        const auto& node = (*node_itr++);
        if (!node->is_valid_output_layout()) {
            continue;
        }
        if (!can_optimize(node)) {
            continue;
        }

        program_helpers::do_for_types<crop>(*node, [](crop_node& node) {
            auto pred_param = node.get_dependency(0).get_kernel_impl_params();
            auto pred_layout = pred_param->get_output_layout();
            if (!crop_in_place_optimization::match(node, *node.get_kernel_impl_params(), pred_layout)) {
                return;
            }

            auto crop_layout = node.get_output_layout();
            auto crop_params = node.get_kernel_impl_params();
            if (!node.is_dynamic() && crop_in_place_optimization::can_crop_be_optimized_along_feature(crop_layout, pred_layout)) {
                std::pair<const program_node*, layout> user_info;
                if (!crop_in_place_optimization::update_in_place_crop_padding_along_feature(node,
                                                                                            crop_layout,
                                                                                            pred_layout,
                                                                                            user_info,
                                                                                            crop_params->input_offsets[0],
                                                                                            node.get_primitive()->axis,
                                                                                            false)) {
                    return;
                }
            } else if (crop_in_place_optimization::can_crop_be_optimized_simple_data_format(crop_layout, pred_layout)) {
                std::pair<const program_node*, layout> user_info;
                if (node.get_users().front()->is_type<reshape>()) {
                    auto& reshape_node = node.get_users().front()->as<reshape>();
                    if (reshape_node.is_runtime_propagatable_padding()) {
                        user_info.first = &reshape_node;
                        user_info.second = reshape_node.get_output_layout();
                    }
                }
                if (!crop_in_place_optimization::update_in_place_crop_padding_simple_data_format(crop_layout,
                                                                                                 pred_layout,
                                                                                                 user_info,
                                                                                                 crop_params->input_offsets[0],
                                                                                                 node.get_primitive()->axis,
                                                                                                 false)) {
                    return;
                }
                if (user_info.first) {
                    node.get_users().front()->set_output_layout(user_info.second);
                }

                // In case that the rank of weight node of gemm is less than 4 and,
                // it transforms to extend to 4 dims by adding 1 to begin().
                // Therefore, the padding of crop_layout should be shifted properly.
                const size_t TDIM = 4;
                auto* user = node.get_users().front();
                bool allow_new_shape_infer = node.get_program().is_new_shape_infer();
                if (!allow_new_shape_infer && user->is_type<gemm>() && user->get_dependency(1).id() == node.id()) {
                    auto input_rank = user->get_kernel_impl_params()->typed_desc<gemm>()->weight_rank;
                    if (input_rank < TDIM) {
                        std::vector<ov::Dimension::value_type> l_pad = {0, 0, 0, 0};
                        std::vector<ov::Dimension::value_type> u_pad = {0, 0, 0, 0};

                        //shift right
                        size_t shift_right = TDIM - input_rank;
                        std::copy_n(crop_layout.data_padding._lower_size.begin(), l_pad.size() - shift_right, l_pad.begin() + shift_right);
                        std::copy_n(crop_layout.data_padding._upper_size.begin(), u_pad.size() - shift_right, u_pad.begin() + shift_right);

                        crop_layout.data_padding = padding(l_pad, u_pad);
                    }
                }
            }
            node.set_output_layout(crop_layout);
            const bool dyn_crop = node.is_dynamic() || crop_layout.data_padding.is_dynamic();
            const int64_t crop_byte_off =
                dyn_crop ? 0 : static_cast<int64_t>(crop_layout.get_linear_offset() * data_type_traits::size_of(crop_layout.data_type));
            if (inplace_proposal_guard::propose_view(node,
                                                     0,
                                                     0,
                                                     dyn_crop ? binding_certainty::may_alias : binding_certainty::must_alias,
                                                     dyn_crop ? offset_mode::runtime_dynamic : offset_mode::static_bytes,
                                                     crop_byte_off,
                                                     exec_mode::noop_skip)) {
                propagate_padding_to_opt_out_users(node, node.get_output_layout().data_padding);
                GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << node.id() << " can be optimized" << std::endl;
            }
        });
    }

    // [3] Optimize all other primitives
    node_itr = p.get_processing_order().begin();
    while (node_itr != p.get_processing_order().end()) {
        const auto& node = (*node_itr++);
        if (!node->is_valid_output_layout()) {
            continue;
        }

        if (!can_optimize(node)) {
            continue;
        }

        program_helpers::do_for_types<reshape>(*node, [](reshape_node& node) {
            node.get_output_layout();

            // Optimizing at prepare_buffer_fusing could propagate a padded input of an input nodes to Reshape.
            // Reshape can be optimized out when only an outer axis(batch) has padding.
            // For this case , it should re-calculate output padding size.
            if (node.has_outer_padding_offset()) {
                node.adjust_output_padding();
            }

            if (can_reshape_be_optimized(node)) {
                const bool dyn = node.is_dynamic();
                const auto& out_l = node.get_output_layout(false);
                offset_mode off = offset_mode::zero;
                if (out_l.data_padding.is_dynamic()) {
                    off = offset_mode::runtime_dynamic;
                } else if (out_l.data_padding) {
                    off = offset_mode::layout_padding;
                }
                inplace_proposal_guard::propose_view(node,
                                                     0,
                                                     0,
                                                     dyn ? binding_certainty::may_alias : binding_certainty::must_alias,
                                                     off,
                                                     0,
                                                     dyn ? exec_mode::conditional_skip : exec_mode::noop_skip);
                GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << node.id() << " can be optimized" << std::endl;
            } else {
                node.can_be_optimized(false);
            }
        });
        program_helpers::do_for_types<kv_cache>(*node, [](kv_cache_node& node) {
            auto kv_out_layout = node.get_output_layout();

            program_node* rv_prim = nullptr;
            program_node* gather_prim = nullptr;
            if (node.get_dependency(0).is_type<read_value>()) {
                rv_prim = &node.get_dependency(0);
            } else {
                if (node.get_dependency(0).is_type<gather>()) {
                    gather_prim = &node.get_dependency(0);
                } else {
                    return;
                }

                if (gather_prim->get_dependency(0).is_type<read_value>()) {
                    rv_prim = &gather_prim->get_dependency(0);
                }
            }

            if (!rv_prim) {
                return;
            }

            if (kv_out_layout.data_type != rv_prim->get_output_layout().data_type) {
                return;
            }

            auto concat_axis = node.get_primitive()->concat_axis;

            if (kv_out_layout.is_dynamic()) {
                // set dynamic pad dims for shape agnostic kernel
                const auto& desc = node.get_primitive();
                padding::DynamicDimsMask info_dynamic_pad;
                info_dynamic_pad[concat_axis] = true;
                kv_out_layout.data_padding._dynamic_dims_mask = info_dynamic_pad;
                node.set_output_layout(kv_out_layout);
                node.can_share_buffer(false);

                auto update_dep = [](program_node* dep, padding::DynamicDimsMask& info_dynamic_pad, size_t idx) {
                    auto prev_layout = dep->get_output_layout(true, idx);
                    prev_layout.data_padding._dynamic_dims_mask = info_dynamic_pad;
                    dep->set_output_layout(prev_layout, true, idx);
                    dep->can_share_buffer(false);
                };

                auto update_scale_zp = [&](size_t kv_cache_output_idx, size_t read_value_output_idx) {
                    auto scales_out_layout = node.get_output_layout(false, kv_cache_output_idx);

                    const auto scales_zp_concat_axis = kv_cache_inst::get_scale_zp_sequence_axis();
                    padding::DynamicDimsMask info_dynamic_pad_scales;
                    info_dynamic_pad_scales[scales_zp_concat_axis] = true;
                    scales_out_layout.data_padding._dynamic_dims_mask = info_dynamic_pad_scales;
                    node.set_output_layout(scales_out_layout, true, kv_cache_output_idx);

                    update_dep(rv_prim, info_dynamic_pad_scales, read_value_output_idx);
                };

                if (rv_prim) {
                    update_dep(rv_prim, info_dynamic_pad, 0);
                }
                if (gather_prim) {
                    update_dep(gather_prim, info_dynamic_pad, 0);
                }

                if (desc->compressed) {
                    update_scale_zp(2, 1);

                    if (desc->get_compression_zp_inputs_num() > 0) {
                        update_scale_zp(3, 2);
                    }
                }
            }
        });
        program_helpers::do_for_types<read_value>(*node, [](read_value_node& node) {
            // Current implementation allows to avoid copy on read_value primitive
            // only in cases when it has single user
            // Otherwise we may face an issue with exeuction of read_value users and assign to the same variable
            // Graph below is an example of unsupported case
            //     ┌────────┐     ┌───────┐
            //     │ Param1 │     │ Const │
            //     └───┬────┘     └───┬───┘
            //         │              │
            //         │         ┌────┴──────┐
            //  .......│.........│ ReadValue │
            //  .      │         └────┬─────┬┘
            //  .      │              │     │
            //  .      │   ┌─────┐    │     │
            //  .      └───┤ Add ├────┘     │
            //  .          └──┬──┘          │
            //  .             │             │
            //  .             │             │
            //  . ┌────────┐  │    ┌─────┐  │
            //  ..│ Assign ├──┴────┤ Add ├──┘
            //    └────────┘       └──┬──┘
            //                        │
            //                        │
            //                   ┌────┴──────┐
            //                   │  Result   │
            //                   └───────────┘
            // If read_value here returns variable memory w/o copy, then based on Add-s and Assign execution order we may have different results
            // TODO: Allow optimizations for the case above too. Looks like it can be achieved by more careful
            // topological sort (i.e. if we ensure that all read_value users are completed before assign is run)
            if (can_read_value_be_optimize(node)) {
                const auto cert = node.is_dynamic() ? binding_certainty::may_alias : binding_certainty::must_alias;
                const size_t n_out = std::max<size_t>(1, node.get_outputs_count());
                for (size_t p_idx = 0; p_idx < n_out; ++p_idx) {
                    inplace_proposal_guard::propose_view(node, static_cast<uint16_t>(p_idx), -1, cert, offset_mode::zero, 0, exec_mode::noop_skip);
                }
            } else {
                node.can_be_optimized(false);
            }
            GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << node.id() << " can be optimized = " << node.can_be_optimized() << std::endl;
        });
        program_helpers::do_for_types<reorder>(*node, [](reorder_node& node) {
            // Allow optimization of reorder -> permute if input dimension order is same as the permute order
            if (node.has_mean() || !node.get_primitive()->subtract_per_feature.empty()) {
                return;
            }

            const auto& users = node.get_users();
            if (users.size() != 1 || !users.front()->is_type<permute>()) {
                return;
            }
            auto &permute_node = users.front()->as<permute>();
            if (!permute_node.get_fused_primitives().empty()) {
                return;
            }
            // F12: an optimized-out output permute would alias the network output onto the reorder's
            // input (often an input_layout) and drop set_output_memory() bindings at on_execute().
            // Old cached blobs keep the old flag (no recompute on import).
            if (permute_node.is_output()) {
                return;
            }

            // Permute rebinds its output to the memory of the (optimized) reorder, which in turn aliases the reorder input.
            // If a user of permute is an in-place concat, it may have already planned to write permute output into its own buffer
            // (concat in-place runs earlier and cannot see this later mark). Keep permute as a real primitive in that case.
            for (const auto* permute_user : permute_node.get_users()) {
                if (permute_user->is_type<concatenation>() && permute_user->can_be_optimized()) {
                    return;
                }
            }

            const auto& input_layout = node.get_input_layout(0);
            const auto& output_layout = node.get_output_layout(false);
            if (!format::is_simple_data_format(input_layout.format) || input_layout.data_type != output_layout.data_type) {
                return;
            }

            // The pair is a physical no-op only if both the reorder output and the permute output are in the default format
            // of their rank: then the permute order (equal to the source dims order) maps the logical bfyx-like view of the
            // reorder output onto the very same bytes of the source memory.
            const auto& permute_output_layout = permute_node.get_output_layout(false);
            if (output_layout.format != format::get_default_format(output_layout.get_rank()) ||
                permute_output_layout.format != format::get_default_format(permute_output_layout.get_rank())) {
                return;
            }

            auto input_order = input_layout.get_dims_order();
            auto permute_order = permute_node.get_permute_order();
            if (input_order.size() != permute_order.size()) {
                return;
            }
            for (size_t i = 0; i < permute_order.size(); i++) {
                if (permute_order[i] != input_order[i]) {
                    return;
                }
            }
            if (inplace_proposal_guard::propose_view(node, 0, 0, binding_certainty::must_alias, offset_mode::zero, 0, exec_mode::noop_skip) &&
                inplace_proposal_guard::propose_view(permute_node, 0, 0, binding_certainty::must_alias, offset_mode::zero, 0, exec_mode::noop_skip)) {
                GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << node.id() << " can be optimized" << std::endl;
                GPU_DEBUG_TRACE_DETAIL << "[prepare_buffer_fusing] : " << permute_node.id() << " can be optimized" << std::endl;
            } else {
                node.can_be_optimized(false);
                permute_node.can_be_optimized(false);
            }
        });
    }
}
