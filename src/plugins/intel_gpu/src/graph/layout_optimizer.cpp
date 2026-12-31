// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "layout_optimizer.h"

#include <algorithm>
#include <memory>
#include <openvino/op/constant.hpp>
#include <unordered_set>
#include <utility>
#include <vector>

#include "activation_inst.h"
#include "arg_max_min_inst.h"
#include "broadcast_inst.h"
#include "concatenation_inst.h"
#include "condition_inst.h"
#include "crop_inst.h"
#include "data_inst.h"
#include "deconvolution_inst.h"
#include "depth_to_space_inst.h"
#include "dft_inst.h"
#include "dynamic_quantize_inst.h"
#include "eltwise_inst.h"
#include "fully_connected_inst.h"
#include "gather_inst.h"
#include "gemm_inst.h"
#include "group_normalization_inst.h"
#include "grouped_matmul_inst.h"
#include "gru_seq_inst.h"
#include "impls/ocl/kernel_selector_helper.h"
#include "input_layout_inst.h"
#include "intel_gpu/primitives/implementation_desc.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "loop_inst.h"
#include "lstm_seq_inst.h"
#include "moe_gemm_inst.h"
#include "mvn_inst.h"
#include "non_max_suppression_inst.h"
#include "one_hot_inst.h"
#include "pass_manager.h"
#include "permute_inst.h"
#include "pooling_inst.h"
#include "primitive_inst.h"
#include "prior_box_inst.h"
#include "program_helpers.h"
#include "quantize_inst.h"
#include "range_inst.h"
#include "reduce_inst.h"
#include "region_yolo_inst.h"
#include "registry/implementation_manager.hpp"
#include "registry/registry.hpp"
#include "reorder_inst.h"
#include "resample_inst.h"
#include "reshape_inst.h"
#include "rms_inst.h"
#include "scaled_dot_product_attention_inst.h"
#include "scatter_nd_update_inst.h"
#include "select_inst.h"
#include "shape_of_inst.h"
#include "softmax_inst.h"
#include "strided_slice_inst.h"
#include "tile_inst.h"
#include "to_string_utils.h"
#if OV_GPU_WITH_OCL
#    include "impls/ocl_v2/fully_connected_gemv_woq_opt.hpp"
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl.hpp>
#endif

using namespace cldnn;

static size_t get_post_ops_count(const program_node& node) {
    size_t onednn_post_ops_count = 0;
    for (const auto& fo : node.get_fused_primitives()) {
        onednn_post_ops_count += fo.f_param->ops_count();
    }

    return onednn_post_ops_count;
}

// A rank-reducing reorder may be fused into a producer only when every higher-rank external eltwise
// peer has the same provable lower-rank representation that OCL fused-op canonicalization will use.
//
// Example graph this guards against: a Permute produces [1,2,8,6,10] (bfzyx) and has an Add fused into
// it as a post-op, whose second input ("peer") is an independent branch also shaped [1,2,8,6,10]. A
// downstream Reshape only needs [1,2,48,10] (bfyx), so the layout optimizer wants to fuse a rank-reducing
// Reorder into the Permute, making its *own* output layout 4D. The peer is a separate node reached only
// through this fused primitive and its own shape inference is untouched, so it stays 5D: the fused-op
// kernel would then read a 5D buffer using 4D indexing and produce wrong results. Folding the peer's
// shape to [1,2,48,10] (see fold_higher_rank_fused_peer) keeps the fusion; when no such fold exists (e.g.
// the peer broadcasts over an inner spatial axis, like [1,2,8,1,10]) the reorder fusion is declined here
// and the Permute keeps its native 5D output instead.
static bool fused_peers_can_fold_to_layout(const program_node& prev, const layout& reduced_layout) {
    if (!prev.has_fused_primitives()) {
        return true;
    }

    const size_t reduced_rank = reduced_layout.get_rank();
    if (prev.get_output_layout().get_rank() <= reduced_rank) {
        return true;
    }

    for (const auto& fd : prev.get_fused_primitives()) {
        if (!fd.is_type<eltwise>() || !fd.has_outer_dep()) {
            continue;
        }

        const auto outer_idx = static_cast<size_t>(fd.outer_dep_start_idx);
        const size_t outer_count = fd.deps.size();
        if (outer_idx >= prev.get_dependencies().size() || outer_count == 0 || outer_count > prev.get_dependencies().size() - outer_idx) {
            return false;
        }

        for (size_t i = 0; i < outer_count; ++i) {
            const auto peer_layout = prev.get_dependency(outer_idx + i).get_output_layout();
            if (peer_layout.get_rank() > reduced_rank && !fold_higher_rank_fused_peer(peer_layout, reduced_layout).has_value()) {
                return false;
            }
        }
    }

    return true;
}

std::pair<std::shared_ptr<reorder>, bool> reorder_factory::get_reorder(primitive_id src_id,
                                                                       int32_t src_port,
                                                                       const layout& in_layout,
                                                                       const layout& out_layout) {
    if (in_layout == out_layout) {
        return std::make_pair(nullptr, true);
    }

    reorder_cache_key ckey{ src_id + "." + std::to_string(src_port), out_layout };
    auto itr = _cached_reorders.find(ckey);
    if (itr != _cached_reorders.end()) {
        return std::make_pair(itr->second, true);
    }

    auto count = _cached_reorders.size();
    std::stringstream ss;
    ss << src_id << "_" << std::to_string(src_port) << "_reorder_" << count;

    auto reorder = std::make_shared<cldnn::reorder>(ss.str(), input_info{src_id, src_port}, out_layout);
    _cached_reorders[ckey] = reorder;

    return std::make_pair(reorder, false);
}

std::pair<std::shared_ptr<reorder>, bool> reorder_factory::get_reorder(primitive_id src_id,
                                                                       const layout& in_layout,
                                                                       const layout& out_layout) {
    return get_reorder(src_id, 0, in_layout, out_layout);
}

std::pair<std::shared_ptr<primitive>, bool> reorder_factory::get_weights_reorder(primitive_id input_id,
                                                                                 std::shared_ptr<WeightsReorderParams> reorder_params) {
    OPENVINO_ASSERT(reorder_params != nullptr, "[GPU] WeightsReorderParams is not initialized.");

    reorder_cache_key ckey{input_id, reorder_params->get_output_layout(), reorder_params->should_be_transposed()};
    auto itr = _cached_reorders.find(ckey);
    if (itr != _cached_reorders.end()) {
        return std::make_pair(itr->second, true);
    }
    auto count = _cached_reorders.size();
    std::string reorder_id = input_id + "_weights_reorder_" + std::to_string(count);

    auto reorder = std::make_shared<cldnn::reorder>(reorder_id, input_id, reorder_params);
    _cached_reorders[ckey] = reorder;
    return std::make_pair(reorder, false);
}

int64_t cldnn::get_convolution_channel_count(const convolution_node& conv_node, const layout& layout, bool is_input) {
    int64_t channel_count = -1;
    if (layout.get_partial_shape().size() > 1 && layout.get_partial_shape()[1].is_static()) {
        channel_count = layout.get_partial_shape()[1].get_length();
    }

    if (channel_count == -1) {
        auto weights_layout = conv_node.weights().get_output_layout();
        if (weights_layout.is_static()) {
            const auto& shape = weights_layout.get_partial_shape();
            const bool grouped_weights = conv_node.get_primitive()->grouped_weights_shape || format::is_grouped(weights_layout.format);
            const int64_t groups = static_cast<int64_t>(conv_node.get_groups());
            if (grouped_weights) {
                // Grouped weights shape is [G, O_per_group, I_per_group, ...]
                if (shape.size() >= 3) {
                    channel_count = groups * shape[is_input ? 2 : 1].get_length();
                }
            } else if (shape.size() >= 2) {
                // Non-grouped weights shape is [G * O_per_group, I_per_group, ...]
                channel_count = is_input ? groups * shape[1].get_length() : shape[0].get_length();
            }
        }
    }
    return channel_count;
}

bool layout_optimizer::is_format_supported(program_node& node, format::type fmt) {
    if (node.is_type<fully_connected>() && fmt == format::byxf) {
        return false;
    }

    if (node.is_type<input_layout>()) {
        return node.get_output_layout().format == fmt;
    }

    if (!_forcing_map.empty() && _forcing_map.count(node.id())) {
        return _forcing_map.at(node.id()).first == fmt;
    }

    return test_format<bool>(node, fmt, [](program_node& n) { return n.type()->has_impl_for(n); });
}

bool layout_optimizer::can_fuse_reorder(program_node& prev, program_node& next, format fmt_prev, format fmt_next) {
    auto prev_simple = fmt_prev == format::bfyx || fmt_prev == format::byxf || fmt_prev == format::yxfb;
    auto next_simple = fmt_next == format::bfyx || fmt_next == format::byxf || fmt_next == format::yxfb;
    auto prev_output_layout = prev.get_output_layout();
    auto next_output_layout = next.get_output_layout();
    auto prev_dt = prev.get_output_layout().data_type;
    auto next_dt = next.get_output_layout().data_type;
    auto use_onednn_impls = has_all_enabled_onednn_impls_optimization_attribute();

    // Under dynamic shape, skip reorder fusion except for primitives whose kernels handle
    // cross-layout inputs at runtime: convolution, and MVN (fsv16/fsv32, see rule below).
    if ((prev.is_dynamic() || next.is_dynamic()) && !next.is_type<convolution>() && !next.is_type<mvn>()) {
        return false;
    }

    // Not to fuse reorder if this removal changes input format of its next node which has reuse in fused_op
    if (next.get_preferred_impl_type() == impl_types::onednn) {
        for (auto& fused_op : next.get_fused_primitives()) {
            if (fused_op.is_type<eltwise>()) {
                auto out_layout = next.get_output_layout();
                auto add_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(next, fused_op, onednn_eltwise_fusing_helpers::add_fusing_query::guard_superset);
                if (add_type == add_fusing_type::sum && prev.get_output_layout().format != out_layout.format) {
                    return false;
                }
            }
        }
    }

    // depth_to_space is rank-preserving by op semantics.
    // Allow fusing only when the reorder does not change input rank for depth_to_space.
    if (next.is_type<depth_to_space>()) {
        const auto prev_rank = prev.get_output_layout().get_rank();
        const auto next_input_rank = next.get_input_layout(0).get_rank();
        return prev_rank == next_input_rank;
    }

    // Ref kernels are the main for region_yolo and strided_slice. It can do anything.
    if (next.is_type<region_yolo>() || (next.is_type<strided_slice>() && next.get_preferred_impl_type() != cldnn::impl_types::cpu)) {
        return true;
    }

    if (next.is_type<reorder>()) {
        return true;
    }

    // Do not remove reorder if it is necessary to fulfill required_input
    auto& reorder_node = next.get_dependency(0);
    auto reorder_layout = reorder_node.get_output_layout();
    if (reorder_layout.format == next.get_preferred_input_fmt(next.get_dependency_index(reorder_node)) && !reorder_layout.data_padding) {
        return false;
    }

    // resample_opt kernel can work cross-layout between fsv16 and fsv32
    if (next.is_type<resample>() &&
        (fmt_prev == format::b_fs_yx_fsv16 || fmt_prev == format::b_fs_yx_fsv32 || fmt_prev == format::bs_fs_yx_bsv16_fsv16 ||
         fmt_prev == format::bs_fs_yx_bsv16_fsv32 || fmt_prev == format::bs_fs_yx_bsv32_fsv16 || fmt_prev == format::bs_fs_yx_bsv32_fsv32) &&
        (fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::b_fs_yx_fsv32 || fmt_next == format::bs_fs_yx_bsv16_fsv16 ||
         fmt_next == format::bs_fs_yx_bsv16_fsv32 || fmt_next == format::bs_fs_yx_bsv32_fsv16 || fmt_next == format::bs_fs_yx_bsv32_fsv32)) {
        return true;
    }

    // MVN kernel can accept cross-layout input between fsv16 and fsv32.
    // Symmetric to the producer-direction rule in can_fuse_reorder_to_prev.
    if (next.is_type<mvn>() &&
        (fmt_prev == format::b_fs_yx_fsv16 || fmt_prev == format::b_fs_yx_fsv32 || fmt_prev == format::b_fs_zyx_fsv16 || fmt_prev == format::b_fs_zyx_fsv32) &&
        (fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::b_fs_yx_fsv32 || fmt_next == format::b_fs_zyx_fsv16 || fmt_next == format::b_fs_zyx_fsv32)) {
        return true;
    }

    if (next.is_type<pooling>() && (((prev_simple && next_simple) && (prev_dt == next_dt)) || ((fmt_prev == format::b_fs_yx_fsv4 && fmt_next == format::bfyx) &&
                                                                                               (prev_dt == data_types::u8 || prev_dt == data_types::i8)))) {
        return true;
    }

    if (next.is_type<eltwise>()) {
        if (prev_simple && next_simple) {
            return true;
        }
        if (use_onednn_impls && (fmt_prev == format::bfyx) && (fmt_next == format::bs_fs_yx_bsv4_fsv2) && prev.is_input() &&
            (prev_dt == data_types::u8 || prev_dt == data_types::i8)) {
            return true;
        }
    }

    // Check whether the reorder between prev and next is the first input of next.
    auto is_input_reorder = [](program_node& prev, program_node& next) {
        auto found_reorder = std::find_if(next.get_dependencies().begin(), next.get_dependencies().end(), [](const std::pair<program_node*, int32_t>& dep){
            return dep.first->is_type<reorder>();
        });
        // if there is no reorder between prev and next, it returns true.
        // This case is needed for can_fuse_reorder in reorder_inputs pass.
        if (found_reorder == std::end(next.get_dependencies()) && next.get_dependency_index(prev) == 0) {
            return true;
        }
        auto& next_dep = next.get_dependency(0);
        if (!next_dep.is_type<reorder>()) {
            return false;
        }
        for (const auto& prev_usr : prev.get_users()) {
            if (!prev_usr->is_type<reorder>()) {
                continue;
            }
            if (&next_dep == prev_usr && next.get_dependency_index(next_dep) == 0) {
                return true;
            }
        }
        return false;
    };

    if (next.is_type<fully_connected>() &&
        (fmt_prev == format::bfyx || fmt_prev == format::yxfb || fmt_prev == format::b_fs_yx_fsv16 || fmt_prev == format::fs_b_yx_fsv32 ||
         fmt_prev == format::b_fs_yx_fsv32 ||
         (fmt_prev == format::b_fs_yx_fsv4 && prev_output_layout.feature() % 32 == 0 && prev_output_layout.spatial(0) == 1 &&
          prev_output_layout.spatial(1) == 1)) &&
        is_input_reorder(prev, next)) {
        return true;
    }

    if (next.is_type<quantize>()) {
        if ((fmt_prev == format::bfyx || fmt_prev == format::bfzyx)) {
            if (prev.is_input() && (prev_dt == data_types::u8 || prev_dt == data_types::i8)) {
                return true;
            }
            if (fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::b_fs_zyx_fsv16 || fmt_next == format::bs_fs_yx_bsv16_fsv16 ||
                fmt_next == format::b_fs_yx_fsv4) {
                return true;
            }
        }
        if (use_onednn_impls && prev.get_users().size() == 1) {
            return true;
        }
    }

    if (use_onednn_impls) {
        const auto& node = prev.get_users().front();
        if (prev.get_output_layout().format == next.get_preferred_input_fmt() &&
            node->get_output_layout().data_padding == prev.get_output_layout().data_padding) {
            return true;
        }
    }

    if (next.is_type<convolution>()) {
        auto is_input_idx = [&](size_t idx) -> bool {
            if (&next.get_dependency(idx) == &prev) {
                return true;
            }
            return next.get_dependency(idx).is_type<reorder>() && &next.get_dependency(idx).get_dependency(0) == &prev;
        };

        auto& conv_node = next.as<convolution>();
        auto in_channel_count = get_convolution_channel_count(conv_node, prev_output_layout, true);
        auto out_channel_count = get_convolution_channel_count(conv_node, next_output_layout, false);

        if ((prev.is_dynamic() || next.is_dynamic()) && (in_channel_count == -1 || out_channel_count == -1)) {
            return false;
        }

        // Errata for onednn layout selection. First conv can receive both bfyx and byxf directly.
        if (next.get_preferred_impl_type() == impl_types::onednn &&
            ((fmt_prev == format::byxf && fmt_next == format::byxf) ||
             (fmt_prev == format::bfyx && fmt_next == format::byxf &&
              (prev_dt == data_types::f16 && get_convolution_channel_count(conv_node, next.get_input_layout(0), false) <= 8))) &&
            is_input_reorder(prev, next)) {
            return true;
        }

        if (fmt_prev == format::b_fs_yx_fsv16 && fmt_next == format::b_fs_yx_fsv4 && is_input_idx(0)) {
            return true;
        }

        if (!use_onednn_impls || next.get_preferred_impl_type() == impl_types::ocl) {
            if ((fmt_prev == format::bfyx || fmt_prev == format::bs_fs_yx_bsv4_fsv2) &&
                ((fmt_next == format::fs_b_yx_fsv32 && conv_node.get_primitive()->groups == 1) ||
                 (fmt_next == format::b_fs_yx_fsv32 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::bs_fs_yx_bsv32_fsv32 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::bs_fs_yx_bsv32_fsv16 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::bs_fs_yx_bsv16_fsv16 && out_channel_count % 16 == 0 && in_channel_count == 3) ||
                 (fmt_next == format::bs_fs_yx_bsv16_fsv16 && out_channel_count >= 16 && in_channel_count == 3 &&
                  (next_output_layout.data_type != data_types::i8 && next_output_layout.data_type != data_types::u8)))) {
                return true;
            }

            if (fmt_prev == format::bfyx && (fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::bs_fs_yx_bsv32_fsv16) && out_channel_count >= 16 &&
                in_channel_count <= 4 && !conv_node.get_primitive()->activations_zero_points.is_valid() &&
                !conv_node.get_primitive()->weights_zero_points.is_valid()) {
                return true;
            }

            if ((fmt_prev == format::b_fs_yx_fsv4 || fmt_prev == format::bs_fs_yx_bsv4_fsv4 || fmt_prev == format::bs_fs_yx_bsv8_fsv4) &&
                ((fmt_next == format::b_fs_yx_fsv32 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::bs_fs_yx_bsv32_fsv32 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::bs_fs_yx_bsv4_fsv4 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::bs_fs_yx_bsv8_fsv4 && (in_channel_count == 3 || in_channel_count == 4)) ||
                 (fmt_next == format::b_fs_yx_fsv16 && out_channel_count >= 16 &&
                  (in_channel_count == 3 || (in_channel_count == 4 && (prev_dt == data_types::u8 || prev_dt == data_types::i8)))))) {
                return true;
            }
        }

        if ((!prev.is_type<quantize>() || (prev_dt != data_types::i8 && prev_dt != data_types::u8)) &&
            (fmt_prev == format::b_fs_yx_fsv4 || fmt_prev == format::bfyx) && in_channel_count == 3 &&
            (fmt_next == format::b_fs_yx_fsv4 || fmt_next == format::bs_fs_yx_bsv16_fsv16)) {
            return true;
        }

        if (fmt_prev == format::bfyx &&
            ((fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::bs_fs_yx_bsv16_fsv16) && out_channel_count >= 16 && in_channel_count == 3)) {
            return true;
        }

        if (fmt_prev == format::bfzyx &&
            ((fmt_next == format::b_fs_zyx_fsv16 || fmt_next == format::bs_fs_zyx_bsv16_fsv16) && out_channel_count >= 16 && in_channel_count == 3)) {
            return true;
        }

        if (use_onednn_impls) {
            if ((fmt_prev == format::bfyx && fmt_next == format::bs_fs_yx_bsv32_fsv32) &&
                // Condition to avoid execution in reorder_inputs.
                prev.get_users().size() == 1 && prev.get_users().front()->is_type<reorder>()) {
                const auto& cur = prev.get_users().front();
                std::set<size_t> dep_idx_set;
                for (auto& p : next.get_fused_primitives()) {
                    // find eltwise sum primitive which has dependency nodes, and gather dependency indices of it.
                    if (p.is_type<eltwise>() && p.typed_desc<eltwise>()->mode == eltwise_mode::sum) {
                        for (size_t i = p.outer_dep_start_idx; i < p.outer_dep_start_idx + p.total_num_deps; i++) {
                            dep_idx_set.insert(i);
                        }
                    }
                }
                // The current reorder can be fused if it is a dependency of eltwise sum primitive fused.
                for (size_t i = 0; i < next.get_dependencies().size(); i++) {
                    auto& d_node = next.get_dependency(i);
                    if (cur->id() == d_node.id() && dep_idx_set.find(i) != dep_idx_set.end()) {
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

bool layout_optimizer::can_fuse_reorder_to_prev(program_node& prev, reorder_node& node, format fmt_prev, format fmt_next) {
    bool allow_new_shape_infer = node.get_program().is_new_shape_infer();

    const auto is_fp_to_int = [](data_types from, data_types to) {
        return data_type_traits::is_floating_point(from) && !data_type_traits::is_floating_point(to);
    };
    // A Convert from floating point to an integral type (reorder in truncate mode) truncates toward zero and wraps
    // out-of-range values. Except for select, whose kernel converts the same way, a previous node storing the
    // integral type directly converts in its own way (e.g. saturates), so keep such a reorder.
    if (node.get_primitive()->truncate && is_fp_to_int(prev.get_output_layout().data_type, node.get_output_layout().data_type) &&
        !prev.is_type<select>()) {
        return false;
    }
    // Once a node stores the truncated integral value of its floating-point result, another type conversion fused into
    // it would make it store the floating-point result in the new type directly, dropping the truncation. The reorder
    // chain shrinking keeps fp -> int -> fp reorders for the same reason.
    const auto& prev_fused_prims = prev.get_fused_primitives();
    const bool prev_truncates = std::any_of(prev_fused_prims.begin(), prev_fused_prims.end(), [&](const fused_primitive_desc& fd) {
        return fd.is_type<reorder>() && fd.typed_desc<reorder>()->truncate &&
               is_fp_to_int(fd.input_layout.data_type, fd.get_output_layout().data_type);
    });
    if (prev_truncates && prev.get_output_layout().data_type != node.get_output_layout().data_type) {
        return false;
    }
    // The select exemption above holds for its plain kernel only: with fused post-ops the fused-op code converts the result.
    const bool prev_has_post_ops = std::any_of(prev_fused_prims.begin(), prev_fused_prims.end(), [](const fused_primitive_desc& fd) {
        return !fd.is_type<reorder>();
    });
    if (prev.is_type<select>() && prev_has_post_ops && is_fp_to_int(prev.get_output_layout().data_type, node.get_output_layout().data_type)) {
        return false;
    }

    // DynamicQuantize must remain the last fused operation.
    if (std::any_of(prev.get_fused_primitives().begin(), prev.get_fused_primitives().end(), [](const fused_primitive_desc& fd) {
            return fd.is_type<dynamic_quantize>();
        })) {
        return false;
    }

    // Do not fuse a rank-reducing reorder into a producer whose fused higher-rank
    // eltwise peer cannot be indexed correctly at the reduced rank (inner-spatial
    // broadcast over the collapsed axes). Keeping the producer at its higher rank
    // keeps the fused peer rank-consistent so the fused-op kernel reads it right.
    if (!node.get_output_layout().is_dynamic() && !fused_peers_can_fold_to_layout(prev, node.get_output_layout())) {
        return false;
    }
    // Because kernels can work cross-layout, if reorder only performs type conversion,
    // fusing reorder to the previous node can be done even if it is a dynamic shape case
    if ((format::is_simple_data_format(fmt_prev) && format::is_simple_data_format(fmt_next)) &&
        // If the prev node is backedge of the loop, the type will be changed by fusing reorder.
        // We can void only that case if we can check whether the current node is backedge of the network.
        // However no such handle is existing yet. (To be done in the future when we need to optimize out the type converting
        // reorders in the body network)
        !node.get_program().is_body_program() && !prev.is_in_shape_of_subgraph() && prev.get_preferred_impl_type() != cldnn::impl_types::cpu) {
        // case for truncate mode
        if ((prev.is_type<mvn>() || prev.is_type<concatenation>() || prev.is_type<gather>() || prev.is_type<broadcast>() ||
            prev.is_type<select>() || prev.is_type<eltwise>() || prev.is_type<rms>()) &&
            node.is_type_conversion_only()) {
            return true;
        }

        // case for precision-change in onednn FC
        auto prev_layout = prev.get_output_layout();
        auto output_layout = node.get_output_layout();
        if (prev.is_type<fully_connected>() && (prev.get_preferred_impl_type() == cldnn::impl_types::onednn) &&
            node.only_precision_changed() && node.is_simple_reorder() && !output_layout.data_padding &&
            !data_type_traits::is_i8_u8(prev_layout.data_type) && !data_type_traits::is_i8_u8(output_layout.data_type)) {
            return true;
        }
    }

    bool is_dynamic = false;
    if (prev.is_dynamic() || (!node.get_users().empty() && node.get_users().front()->is_dynamic())) {
        if (!prev.is_type<permute>() &&
            !prev.is_type<group_normalization>() &&
            !prev.is_type<mvn>()) {
            return false;
        }
        is_dynamic = true;
    }

    // depth_to_space is rank-preserving by op semantics.
    // Allow fusing only when the reorder does not change output rank.
    if (prev.is_type<depth_to_space>()) {
        const auto prev_rank = prev.get_output_layout().get_rank();
        const auto reordered_rank = node.get_output_layout().get_rank();
        return prev_rank == reordered_rank;
    }

    // Ref kernels are the main for region_yolo and detection_output. It can do anything. Should not see next.
    if (prev.is_type<region_yolo>() || (prev.is_type<detection_output>() && prev.get_preferred_impl_type() != cldnn::impl_types::cpu)) {
        return true;
    }

    if (node.get_users().empty()) {
        return false;
    }

    auto* next = node.get_users().front();
    auto dt_prev = prev.get_output_layout().data_type;
    auto dt_next = next->get_output_layout().data_type;
    auto use_onednn_impls = contains_onednn_impls_optimization_attribute(&node) && contains_onednn_impls_optimization_attribute(&prev);

    if (prev.is_type<reorder>()) {
        return true;
    }

    if (prev.is_type<group_normalization>() && is_dynamic && !prev.has_fused_primitives() && fmt_prev == format::bfyx && fmt_next == format::b_fs_yx_fsv16 &&
        !prev.get_output_layout().data_padding && !next->get_output_layout().data_padding) {
        return true;
    }

    // resample_opt kernel can work cross-layout between fsv16 and fsv32
    if (prev.is_type<resample>() &&
        (fmt_prev == format::b_fs_yx_fsv16 || fmt_prev == format::b_fs_yx_fsv32 || fmt_prev == format::bs_fs_yx_bsv16_fsv16 ||
         fmt_prev == format::bs_fs_yx_bsv16_fsv32 || fmt_prev == format::bs_fs_yx_bsv32_fsv16 || fmt_prev == format::bs_fs_yx_bsv32_fsv32) &&
        (fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::b_fs_yx_fsv32 || fmt_next == format::bs_fs_yx_bsv16_fsv16 ||
         fmt_next == format::bs_fs_yx_bsv16_fsv32 || fmt_next == format::bs_fs_yx_bsv32_fsv16 || fmt_next == format::bs_fs_yx_bsv32_fsv32)) {
        return true;
    }

    // MVN kernel can work cross-layout between fsv16 and fsv32.
    // Actual kernel support is verified by has_impl_for check in remove_redundant_reorders.
    if (prev.is_type<mvn>() &&
        (fmt_prev == format::b_fs_yx_fsv16 || fmt_prev == format::b_fs_yx_fsv32 || fmt_prev == format::b_fs_zyx_fsv16 || fmt_prev == format::b_fs_zyx_fsv32) &&
        (fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::b_fs_yx_fsv32 || fmt_next == format::b_fs_zyx_fsv16 || fmt_next == format::b_fs_zyx_fsv32)) {
        return true;
    }

    if (prev.is_type<one_hot>() && !data_type_traits::is_floating_point(dt_prev) && data_type_traits::is_floating_point(dt_next) && fmt_prev == fmt_next) {
        return true;
    }

    if (prev.is_type<quantize>() && (fmt_next == format::b_fs_yx_fsv4 || fmt_next == format::b_fs_zyx_fsv32 || fmt_next == format::b_fs_yx_fsv32 ||
                                     fmt_next == format::b_fs_yx_fsv16 || fmt_next == format::b_fs_zyx_fsv16 || fmt_next == format::bs_fs_yx_bsv16_fsv16)) {
        return true;
    }

    if (prev.is_type<permute>()) {
        if (is_dynamic) {
            return !prev.has_fused_primitives() &&
                fmt_prev == format::bfyx && fmt_next == format::b_fs_yx_fsv16;
        }
        if (fmt_prev == format::b_fs_yx_fsv32 && fmt_next == format::byxf) {
            return true;
        }

        const auto& permute_order = prev.as<permute>().get_primitive()->permute_order;
        if ((fmt_prev == format::b_fs_yx_fsv4 || fmt_prev == format::b_fs_yx_fsv32 || fmt_prev == format::b_fs_zyx_fsv32 || fmt_prev == format::b_fs_yx_fsv16 ||
             fmt_prev == format::b_fs_zyx_fsv16 || fmt_prev == format::bs_fs_yx_bsv16_fsv16) &&
            permute_order.back() != 1 && (!prev.as<permute>().is_rotating_except_batch())) {
            return false;
        }
            // permute kernel doesn't support reorder fusion for ranks > 6
        if (fmt_prev.dimension() > 6 || fmt_next.dimension() > 6) {
            return false;
        }

            // Skip reorder fusing to permute when allow_new_shape_infer is True and input and output rank is different
            return !allow_new_shape_infer || (fmt_prev.dimension() == fmt_next.dimension());
    }


    // Remove Reorder after convolution if possible.
    if (use_onednn_impls) {
        auto reorder_layout = node.get_output_layout();
        if (reorder_layout.format == prev.get_preferred_output_fmt() && reorder_layout.data_padding == prev.get_output_layout().data_padding) {
            return true;
        }

        if (prev.is_type<eltwise>() && is_mixed_layout(prev, *next, false, {{format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv16}})) {
            return true;
        }
    }

    return false;
}

namespace {
bool should_use_winograd_2x3_s1(const convolution_node& node,
                                layout const& input_layout,
                                layout const& weights_layout,
                                bool output_size_handling_enabled) {
    bool disable_winograd_conv = node.get_program().get_config().get_disable_winograd_convolution();
    if (disable_winograd_conv) {
        return false;
    }

    auto prim = node.get_primitive();
    // count()/spatial() below require a static shape.
    if (input_layout.is_dynamic()) {
        return false;
    }
    return input_layout.data_type == data_types::f16
        && (!input_layout.is_static() || input_layout.feature() % 64 == 0)  // current algorithm is effective for ifm to be multiply of 64
        && weights_layout.spatial(0) == 3     // weights have to be 3x3 by definiton
        && weights_layout.spatial(1) == 3     // weights have to be 3x3 by definition
        && weights_layout.batch() % 64 == 0  // current algorithm is effective for ofm to be multiply of 64
        && !any_not_one(prim->stride)               // stride has to be 1x1 by definition
        && !any_not_one(prim->dilation)             // no support for dilation
        && prim->padding_begin == prim->padding_end  // symmetric padding only: the kernel derives the output size from padding_begin
        && std::all_of(prim->padding_begin.begin(), prim->padding_begin.end(), [](auto pad) { return pad >= 0; })  // non-negative: kernel pads are unsigned
        && !output_size_handling_enabled            // This condition is weird. Need to revise it and replace with something meaningful
        && (input_layout.count() <= 3000000)        // limit max input size as winograd consumes more memory
        && (input_layout.count() >= 50000)          // limit min input size as winograd is not effective for small input
        && (input_layout.spatial(0) >= 8 ||
            input_layout.spatial(1) >= 8)      // disable winograd for small spatials as perf is poor
        && prim->groups == 1;                    // disable winograd for groups
}
}  // namespace

layout_optimizer::layout_optimizer(bool output_size_handling_enabled)
    : _optimization_attributes(), _output_size_handling_enabled(output_size_handling_enabled), _total_conv(0) {
    for (const auto& format : optimized_formats) {
        _optimized_conv_count.insert({format, 0});
    }
}

bool layout_optimizer::is_depthwise(const convolution_node& node) {
    // feature() requires a static shape.
    if (node.get_input_layout(0).is_dynamic() || node.get_output_layout(0).is_dynamic()) {
        return false;
    }
    const auto output_channels = node.get_output_layout(0).feature();
    const auto input_channels = node.get_input_layout(0).feature();

    return node.get_groups() == static_cast<uint32_t>(input_channels) && input_channels == output_channels;
}

bool layout_optimizer::convolution_bfyx_opt(const layout& output_layout, const layout& weights_layout, std::shared_ptr<const convolution> conv) const {
    // A set of rules that define when bfyx mem format has better performance than yxfb
    return output_layout.batch() == 16 || output_layout.batch() % 16 != 0 ||
        output_layout.data_type != data_types::f16 || weights_layout.batch() % 16 != 0 ||
        ((weights_layout.spatial(0) != 1 || weights_layout.spatial(1) != 1) &&
          (weights_layout.spatial(0) < 5 || weights_layout.spatial(1) < 5) &&
          (conv->stride[0] <= 1 || conv->stride[1] <= 1) &&
          (weights_layout.feature() > 32 || output_layout.spatial(0) >= 224 ||
           output_layout.spatial(1) >= 224) &&
          (weights_layout.feature() > 64 || output_layout.spatial(0) >= 112 ||
           output_layout.spatial(1) >= 112) &&
          (weights_layout.feature() > 128 || output_layout.spatial(0) >= 56 ||
           output_layout.spatial(1) >= 56) &&
          (weights_layout.feature() > 256 || output_layout.spatial(0) >= 28 ||
           output_layout.spatial(1) >= 28) &&
          (weights_layout.feature() > 512 || output_layout.spatial(0) >= 14 ||
           output_layout.spatial(1) >= 14) &&
          (weights_layout.feature() > 1024 || output_layout.spatial(0) > 7 ||
           output_layout.spatial(1) > 7)) ||
        // WA for AgeGender, which has one convolution that is better on yxfb, but due to additonal reorder overall
        // performance is worse than bfyx
        (output_layout.spatial(0) == 82 && output_layout.spatial(1) == 82) ||
        (output_layout.batch() >= 128) ||
        (_optimization_attributes.bfyx_only_layer != 0);
}

bool layout_optimizer::convolution_byxf_opt(const layout& input_layout,
                                            const layout& output_layout,
                                            const layout& weights_layout,
                                            const convolution_node& node) const {
    auto conv = node.get_primitive();

    if (node.get_dependency(0).is_type<convolution>()) {
        auto& dep = node.get_dependency(0).as<convolution>();
        if (is_depthwise(dep)) {
            return false;
        }
    }

    // A set of rules that define when byxf mem format has better performance
    return (output_layout.data_type == data_types::f16 && weights_layout.spatial(0) == 1 &&
        all_ones(conv->dilation) &&
        !node.get_transposed() &&
         node.get_groups() == 1 &&
         (input_layout.is_static() && input_layout.feature() % 32 == 0) &&
         weights_layout.spatial(1) == 1 && output_layout.feature() % 64 == 0 &&
         weights_layout.batch() % 64 == 0 &&
         all_ones(conv->stride) &&
         all_zeroes(conv->padding_begin) &&
         all_zeroes(conv->padding_end)) ||
        // Winograd
        should_use_winograd_2x3_s1(node, input_layout, weights_layout, _output_size_handling_enabled);
}

bool layout_optimizer::convolution_b_fs_yx_fsv16_opt(const layout& input_layout,
                                                     const layout& output_layout,
                                                     const layout& weights_layout,
                                                     std::shared_ptr<const convolution> conv,
                                                     bool weak_restrictions) {
    // A set of rules that define when b_fs_yx_fsv16 mem format can be used for int8 case
    bool i8_dt_case = (input_layout.data_type == data_types::u8 || input_layout.data_type == data_types::i8) &&
                       weights_layout.data_type == data_types::i8;

    if (i8_dt_case) {
        auto ks_x = weights_layout.spatial(0);
        auto ks_y = weights_layout.spatial(1);

        size_t in_features_per_group = input_layout.feature() / conv->groups;
        size_t out_features_per_group = output_layout.feature() / conv->groups;

        // Check for non-grouped or depthwise convolution
        if (input_layout.format.dimension() == 4 &&
            ((ks_x == 7 && ks_y == 7) || (ks_x == 3 && ks_y == 3) || (ks_x == 1 && ks_y == 1) || (ks_x == 5 && ks_y == 5)) && output_layout.feature() >= 16 &&
            ((conv->groups == 1) || conv->groups == static_cast<uint32_t>(input_layout.feature()))) {
            return true;
        }
        // Check for grouped convolution
        if (input_layout.format.dimension() == 4 && input_layout.batch() < 16 && out_features_per_group >= 16 &&
            // Need to extend imad fsv4 kernel to handle e.g. 3 input features per group
            (in_features_per_group % 4 == 0) && ((conv->dilation[conv->dilation.size() - 1] + 1) * (ks_x - 1)) <= 16) {
            return true;
        }
        // Check for fsv16 imad kernel
        return (input_layout.format.dimension() == 4) &&
               ((in_features_per_group > 8) || (out_features_per_group >= 4));
    }
    // A set of rules that define when b_fs_yx_fsv16 mem format can be used for fp16/fp32 case
    int32_t feature_block_size = 16;
    bool correct_data_type = (input_layout.data_type == data_types::f16 || input_layout.data_type == data_types::f32) &&
                             (weights_layout.data_type == input_layout.data_type);
    bool correct_batch = (input_layout.batch() == 1) || (input_layout.batch() > 1 && input_layout.data_type == data_types::f32);
    bool correct_spatial_dims = input_layout.spatial(2) == 1 && input_layout.spatial(3) == 1;
    int32_t required_feature_num = weak_restrictions ? feature_block_size / 2 : feature_block_size;
    bool correct_in_feature = (input_layout.feature() >= required_feature_num &&
                                  output_layout.feature() >= required_feature_num);
    auto in_features_per_group = input_layout.feature() / conv->groups;
    auto out_features_per_group = output_layout.feature() / conv->groups;
    if (!correct_in_feature && input_layout.feature() <= 4 && out_features_per_group >= feature_block_size) {
        // Estimate register pressure of bfyx_to_b_fs_yx_fsv16 kernel's line_cache[] array.
        // Reject b_fs_yx_fsv16 when input_block_size > 64 to prevent CL_OUT_OF_RESOURCES
        // on register-constrained GPUs (e.g. Xe-LPG with 128 GRFs/thread).
        constexpr size_t default_block_width = 8;
        constexpr size_t sg_size = 16;
        size_t stride_x = conv->stride[conv->stride.size() - 1];
        size_t dilation_x = conv->dilation[conv->dilation.size() - 1] + 1;
        size_t filter_x = weights_layout.spatial(0);
        size_t filter_y = weights_layout.spatial(1);
        size_t input_line_size = stride_x * (default_block_width - 1) + (filter_x - 1) * dilation_x + 1;
        if (static_cast<size_t>(input_layout.spatial(0)) < input_line_size) {
            input_line_size = static_cast<size_t>(input_layout.spatial(0));
        }
        size_t input_block_size = (input_line_size * filter_y + sg_size - 1) / sg_size;
        if (input_block_size <= 64) {
            correct_in_feature = true;
        }
    }

    bool depthwise = conv->groups == static_cast<uint32_t>(input_layout.feature());  // depthwise conv
    bool grouped = ((feature_block_size % out_features_per_group == 0) &&
                       (feature_block_size % in_features_per_group == 0) &&
                       (feature_block_size / out_features_per_group > 1) &&
                       (feature_block_size / in_features_per_group > 1) &&
                       (out_features_per_group != 1) &&
                       (in_features_per_group != 1)) ||
                      ((out_features_per_group % feature_block_size == 0 || feature_block_size % out_features_per_group == 0) &&
                       (in_features_per_group % feature_block_size == 0));
    return correct_data_type &&
        correct_batch &&
        correct_spatial_dims &&
        correct_in_feature &&
        (conv->groups == 1 || depthwise || grouped);
}

static bool has_reorder_before_mvn(const program_node& node, size_t cur_depth, size_t max_depth, uint64_t reorder_size_threshold = 0) {
    // MVN with rank size 3 always requires Reorder and Reshape. Due to this pattern, too many Reorder may occur when used with Convolution,
    // which may cause performance degradation. It stands out in Stable-Diffusion Unet and Decoder.
    if (cur_depth > max_depth) return false;
    if (node.is_type<reorder>()) {
        if (node.get_users().size() == 1) {
            const auto* reorder_first_user = node.get_users().front();
            if (reorder_first_user->is_type<reshape>()) {
                for (const auto& reshape_user : reorder_first_user->get_users()) {
                    if (reshape_user->is_type<mvn>() && !node.get_output_layout().is_dynamic() &&
                        node.get_output_layout().get_linear_size() > reorder_size_threshold) {
                        GPU_DEBUG_LOG << node.id() << ": " << node.get_output_layout().to_short_string() << " : heavy reorder" << std::endl;
                        return true;
                    }
                }
            }
        }
    }
    bool res = false;
    for (const auto& usr : node.get_users()) {
        res |= has_reorder_before_mvn(*usr, cur_depth + 1, max_depth, reorder_size_threshold);
    }
    return res;
}

bool layout_optimizer::should_select_b_fs_yx_fsv16_layout(convolution_node const& node, layout const& weights_layout) {
    auto prim = node.get_primitive();
    auto input_layout = node.get_input_layout(0);
    const auto cond_denom = _total_conv > 0 ? 1.0F / static_cast<float>(_total_conv) : 1.0F;
    auto fully_support_conv_num = _optimized_conv_count.at({format::b_fs_yx_fsv16, false});
    auto partially_support_conv_num = _optimized_conv_count.at({format::b_fs_yx_fsv16, true});

    auto output_layout = node.calc_output_layout();

    auto current_conv_supports_layout = convolution_b_fs_yx_fsv16_opt(input_layout, output_layout, weights_layout,  prim);
    auto is_prev_conv_node_supports_layout = node.get_dependency(0).is_type<convolution>() &&
                                             is_format_optimized(node.get_dependency(0).as<convolution>(), format::b_fs_yx_fsv16);
    auto weak_restriction_cond = (partially_support_conv_num - fully_support_conv_num) * cond_denom < 0.15F;
    auto current_conv_partially_supports_layout = convolution_b_fs_yx_fsv16_opt(input_layout, output_layout, weights_layout, prim, true);
    auto may_use_weak_restrictions = is_prev_conv_node_supports_layout || weak_restriction_cond;

    return ((((_optimization_attributes.b_fs_yx_fsv16_network) != 0) &&
            (current_conv_supports_layout || (may_use_weak_restrictions && current_conv_partially_supports_layout))) ||
           input_layout.format == format::b_fs_yx_fsv16) &&
           !has_reorder_before_mvn(reinterpret_cast<program_node const&>(node), 0, 3, 8300000);
            // Decoder in Stable-Diffusion showed planar format Convolution without Reorder is better than
            // blocked format Convolution in case Reorder is larger than [1, 512, 128, 128].
}

bool layout_optimizer::convolution_b_fs_zyx_fsv16_opt(const layout& input_layout,
                                                      const layout& output_layout,
                                                      const layout& weights_layout,
                                                      std::shared_ptr<const convolution> conv) {
    // A set of rules that define when b_fs_zyx_fsv16 mem format can be used
    size_t in_features_per_group = input_layout.feature() / conv->groups;
    size_t out_features_per_group = output_layout.feature() / conv->groups;

    // Check for fsv16 imad kernel
    if ((input_layout.format.dimension() == 5) && (input_layout.data_type == data_types::i8 || input_layout.data_type == data_types::u8) &&
        (weights_layout.data_type == data_types::i8 || weights_layout.data_type == data_types::u8) &&
        ((in_features_per_group > 8) || (out_features_per_group >= 4))) {
        return true;
    }

    bool format_ver = (input_layout.format == format::bfzyx || input_layout.format == format::b_fs_zyx_fsv16 ||
                      input_layout.format == format::bs_fs_zyx_bsv16_fsv16);
    bool data_type_ver = input_layout.data_type == data_types::f16 || input_layout.data_type == data_types::f32;
    bool w_layout = weights_layout.data_type == input_layout.data_type;
    bool single_dilation = all_ones(conv->dilation);
    bool groups_ver = conv->groups == 1 || out_features_per_group % 16 == 0
        || (conv->groups > 1 && out_features_per_group == 8);

    return format_ver && data_type_ver && w_layout && single_dilation && groups_ver;
}
bool layout_optimizer::convolution_bs_fs_yx_bsv16_fsv16_opt(const layout& input_layout,
                                                            const layout& output_layout,
                                                            const layout& weights_layout,
                                                            std::shared_ptr<const convolution> conv) {
    // A set of rules that define when bs_fs_yx_bsv16_fsv16 mem format can be used
    bool correct_batch = input_layout.batch() > 16;
    bool correct_feature = (input_layout.feature() % 16 == 0 || input_layout.feature() == 3) && output_layout.feature() % 16 == 0;
    bool fp16_ver = input_layout.data_type == data_types::f16 && input_layout.batch() % 32 == 0;
    bool fp32_ver = input_layout.data_type == data_types::f32 && input_layout.batch() % 16 == 0;
    bool single_group = conv->groups == 1;

    bool int8_sup = (input_layout.data_type == data_types::i8 || input_layout.data_type == data_types::u8);
    if (int8_sup) {
        correct_batch = input_layout.batch() >= 16;
    }
    int8_sup &= (input_layout.batch() % 16 == 0 && weights_layout.data_type == data_types::i8 &&
                 !conv->activations_zero_points.is_valid() && !conv->weights_zero_points.is_valid());
    auto ks_x = weights_layout.spatial(0);
    auto ks_y = weights_layout.spatial(1);
    int8_sup &= (input_layout.spatial(2) == 1 && ((ks_x == 1 && ks_y == 1) || (ks_x == 3 && ks_y == 3) || (ks_x == 7 && ks_y == 7)) &&
                 output_layout.feature() % 32 == 0 && all_ones(conv->dilation));

    return (int8_sup || fp16_ver || fp32_ver) && correct_feature && correct_batch && single_group;
}

bool layout_optimizer::convolution_fs_b_yx_fsv32_opt(const layout& input_layout,
                                                     const layout& output_layout,
                                                     const layout& weights_layout,
                                                     std::shared_ptr<const convolution> conv,
                                                     bool weak_restrictions) {
    auto ofm = output_layout.feature();
    // A set of rules that define when fs_b_yx_fsv32 mem format can be used
    bool correct_batch = input_layout.batch() > 1;
    bool correct_in_feature = input_layout.feature() >= 16;
    bool correct_out_feature = weak_restrictions ? ofm >= 16 : ofm > 16;
    bool dw_conv = static_cast<int>(conv->groups) == input_layout.feature();
    if (!correct_in_feature && input_layout.feature() == 3 && conv->groups == 1) {   // bfyx with 3 feature -> fs_b_yx_fsv32 case
        correct_in_feature = true;
    }

    if (input_layout.data_type != data_types::f16 || weights_layout.data_type != data_types::f16) {
        return false;
    }

    return (input_layout.format == format::fs_b_yx_fsv32) || (correct_out_feature && correct_in_feature && correct_batch &&
        (dw_conv || conv->groups == 1) );
}

bool layout_optimizer::deconvolution_b_fs_zyx_fsv16_opt(layout const &input_layout,
                                                        const layout &/*weights_layout*/,
                                                        std::shared_ptr<const deconvolution> deconv) {
    // A set of rules that define when b_fs_zyx_fsv16 mem format can be used
    if ((input_layout.format == format::bfzyx || input_layout.format == format::b_fs_zyx_fsv16 || input_layout.format == format::bs_fs_zyx_bsv16_fsv16) &&
        (input_layout.data_type == data_types::f32 || input_layout.data_type == data_types::f16)) {
        return true;
    }

    return input_layout.format.dimension() == 5 &&
        (input_layout.data_type == data_types::i8 || input_layout.data_type == data_types::u8);
}

bool layout_optimizer::deconvolution_b_fs_yx_fsv16_opt(layout const &input_layout,
                                                       const layout &weights_layout,
                                                       std::shared_ptr<const deconvolution> deconv) {
    // A set of rules that define when b_fs_yx_fsv16 mem format can be used
    if ((input_layout.format == format::bfyx || input_layout.format == format::b_fs_yx_fsv16) &&
        (input_layout.data_type == data_types::f32 || input_layout.data_type == data_types::f16) &&
        (deconv->groups == 1 || (static_cast<int>(deconv->groups) == weights_layout.group()))) {
        return true;
    }

    return input_layout.format.dimension() == 4 &&
        (input_layout.data_type == data_types::i8 || input_layout.data_type == data_types::u8);
}

// This function is needed to avoid performance regressions for the convolutions with byxf layout
// Previously some topologies had scale operations which prevented byxf usage
// Now instead of scale we have eltwise + fused_ops which might enable byxf convolution in unexpected cases
// So here we check that given eltwise node is replacement of the old scale primitive
// TODO: Adjust byxf convolution selection logic
static bool is_scale_shift(const eltwise_node& node) {
    if (node.get_dependencies().size() != 2) {
        return false;
    }

    if (node.get_primitive()->mode != eltwise_mode::prod) {
        return false;
    }

    if (node.get_fused_primitives().empty()) {
        return false;
    }

    auto fused_op0 = node.get_fused_primitives().front();

    if (!fused_op0.is_type<eltwise>()) {
        return false;
    }

    return fused_op0.typed_desc<eltwise>()->mode == eltwise_mode::sum;
}

bool layout_optimizer::users_for_convolution_byxf_opt(program_node const& node, uint32_t depth) {
    // This function checks if byxf optimization can be applied to the required depth of node's users.
    // Setting depth to 1 will check only node's users, depth = 2 are user's users etc.
    if (depth == 0) {
        return true;
    }

    const auto& users = node.get_users();
    return std::all_of(users.begin(), users.end(), [this, &node, depth](const auto& user) {
        // primitives that support transitions byxf->other format and other format->byxf are valid for byxf opt
        if ((user->type() == cldnn::eltwise::type_id() && !is_scale_shift(user->template as<eltwise>())) || user->type() == cldnn::pooling::type_id()) {
            if (!users_for_convolution_byxf_opt(*user, depth - 1)) {
                return false;
            }
            // convolution that is capable to use byxf and is performant is also valid for byxf opt
        } else if (user->type() == cldnn::convolution::type_id()) {
            if (convolution_byxf_opt(node.get_output_layout(), user->calc_output_layout(), user->get_input_layout(1), user->template as<convolution>())) {
                if (!users_for_convolution_byxf_opt(*user, depth - 1)) {
                    return false;
                }
            } else {
                return false;
            }
        } else {
            return false;
        }
        return true;
    });
}

bool layout_optimizer::deps_for_convolution_byxf_opt(program_node const& node, uint32_t depth) {
    // This function checks if requested format is the same for node's users in the required depth.
    // Setting depth to 1 will check only node's dependencies, depth = 2 are dep's dependencies etc.
    if (depth == 0) {
        return true;
    }

    for (const auto& dep : node.get_dependencies()) {
        // skip data layers
        if (dep.first->is_type<data>()) {
            continue;
        }

        if (dep.first->is_type<convolution>()) {
            auto& conv_dep = dep.first->as<convolution>();
            if (!convolution_byxf_opt(conv_dep.get_input_layout(),
                                      conv_dep.get_output_layout(),
                                      conv_dep.weights().get_output_layout(),
                                      conv_dep)) {
                return false;
            }
        } else if ((!dep.first->is_type<pooling>() && !dep.first->is_type<eltwise>()) ||
                   (dep.first->is_type<eltwise>() && is_scale_shift(dep.first->as<eltwise>()))) {
            return false;
        }

        if (!deps_for_convolution_byxf_opt(*dep.first, depth - 1)) {
            return false;
        }
    }
    return true;
}

format layout_optimizer::imad_case(convolution_node const& node) const {
    auto dims_count = format::dimension(node.get_input_layout().format);

    bool is_grouped = node.get_groups() > 1;
    bool is_dw = is_depthwise(node);

    if (dims_count == 5 && is_grouped) {
        return format::bfzyx;
    }
    if (dims_count == 4 && is_grouped && !is_dw) {
        return format::b_fs_yx_fsv4;
    }

    bool asymmetric_quantization = node.activations_zero_points_term() || node.weights_zero_points_term();

    if (asymmetric_quantization && _optimization_attributes.b_fs_zyx_fsv32_network) {
        if (dims_count == 5) {
            return format::b_fs_zyx_fsv32;
        }
        return format::b_fs_yx_fsv32;
    }

    if (dims_count == 5) {
        return format::bfzyx;
    }

    return format::b_fs_yx_fsv4;
}

bool layout_optimizer::is_mixed_layout(program_node& prev, program_node& next, bool check_data_type, std::vector<std::pair<format, format>> custom_list) {
    auto prev_layout = prev.get_output_layout();
    auto prev_fmt = prev_layout.format;
    auto prev_dt = prev_layout.data_type;
    auto next_layout = next.get_output_layout();
    auto next_fmt = next_layout.format;
    auto next_dt = next_layout.data_type;

    // std::pair<i8_u8_format, float_format>
    std::vector<std::pair<format, format>> supported_list = {
        { format::b_fs_yx_fsv32, format::b_fs_yx_fsv16 },
        { format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv16 },
        { format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv16_fsv16 },
        { format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv16 },
        { format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv16 },
        { format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv16_fsv16 },
    };

    auto& check_list = !custom_list.empty() ? custom_list : supported_list;

    for (auto& pair : check_list) {
        if ((prev_fmt == pair.first && next_fmt == pair.second) &&
            (!check_data_type || (data_type_traits::is_i8_u8(prev_dt) && data_type_traits::is_floating_point(next_dt)))) {
            if ((next_fmt == format::bs_fs_yx_bsv32_fsv16 || next_fmt == format::bs_fs_zyx_bsv32_fsv16) && (next_dt == data_types::f32)) return false;
            return (next_fmt != format::bs_fs_yx_bsv16_fsv16 && next_fmt != format::bs_fs_zyx_bsv16_fsv16) || (next_dt != data_types::f16);
        }
        if ((next_fmt == pair.first && prev_fmt == pair.second) &&
            (!check_data_type || (data_type_traits::is_i8_u8(next_dt) && data_type_traits::is_floating_point(prev_dt)))) {
            if ((prev_fmt == format::bs_fs_yx_bsv32_fsv16 || prev_fmt == format::bs_fs_zyx_bsv32_fsv16) && (prev_dt == data_types::f32)) return false;
            return (prev_fmt != format::bs_fs_yx_bsv16_fsv16 && prev_fmt != format::bs_fs_zyx_bsv16_fsv16) || (prev_dt != data_types::f16);
        }
    }

    return false;
}

// Primitive types allowed next to a byxf oneDNN convolution (CVS-176149). See set_onednn_dyn_conv_preferred_format().
bool layout_optimizer::is_byxf_onednn_conv_compatible(primitive_type_id type) {
    static const std::unordered_set<primitive_type_id> byxf_onednn_conv_whitelist = {cldnn::activation::type_id(),
                                                                                     cldnn::arg_max_min::type_id(),
                                                                                     cldnn::broadcast::type_id(),
                                                                                     cldnn::concatenation::type_id(),
                                                                                     cldnn::convolution::type_id(),
                                                                                     cldnn::crop::type_id(),
                                                                                     cldnn::deconvolution::type_id(),
                                                                                     cldnn::eltwise::type_id(),
                                                                                     cldnn::fully_connected::type_id(),
                                                                                     cldnn::gather::type_id(),
                                                                                     cldnn::input_layout::type_id(),
                                                                                     cldnn::non_max_suppression::type_id(),
                                                                                     cldnn::non_max_suppression_gather::type_id(),
                                                                                     cldnn::permute::type_id(),
                                                                                     cldnn::pooling::type_id(),
                                                                                     cldnn::range::type_id(),
                                                                                     cldnn::reduce::type_id(),
                                                                                     cldnn::reorder::type_id(),
                                                                                     cldnn::reshape::type_id(),
                                                                                     cldnn::select::type_id(),
                                                                                     cldnn::shape_of::type_id(),
                                                                                     cldnn::softmax::type_id(),
                                                                                     cldnn::strided_slice::type_id(),
                                                                                     cldnn::tile::type_id()};
    return byxf_onednn_conv_whitelist.count(type) > 0;
}

namespace {
// IC, OC, kernel y / x, stride y / x, pad begin y / x, pad end y / x, dilation y / x, groups, input y / x.
constexpr std::array<std::array<int64_t, 15>, 10> dynamic_batch_byxf_conv_shapes = {{
    {64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 28, 28},
    {64, 128, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 28, 28},
    {64, 128, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 1, 28, 28},
    {128, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 14, 14},
    {128, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 14, 14},
    {128, 256, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 1, 14, 14},
    {256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 7},
    {256, 512, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 7, 7},
    {256, 512, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 1, 7, 7},
    {512, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4},
}};

bool is_dynamic_batch_byxf_shape_whitelisted(const convolution_node& node) {
    const auto prim = node.get_primitive();
    const auto& in_shape = node.get_input_layout(0).get_partial_shape();
    const auto& weights_shape = node.weights().get_output_layout().get_partial_shape();
    const auto ic = get_convolution_channel_count(node, node.get_input_layout(0), true);
    const auto oc = get_convolution_channel_count(node, node.get_output_layout(), false);
    if (ic < 0 || oc < 0 || weights_shape.is_dynamic() || in_shape[2].is_dynamic() || in_shape[3].is_dynamic()) {
        return false;
    }

    const auto kernel_y = weights_shape[weights_shape.size() - 2].get_length();
    const auto kernel_x = weights_shape[weights_shape.size() - 1].get_length();
    const std::array<int64_t, 15> key = {ic,
                                         oc,
                                         kernel_y,
                                         kernel_x,
                                         static_cast<int64_t>(prim->stride[0]),
                                         static_cast<int64_t>(prim->stride[1]),
                                         prim->padding_begin[0],
                                         prim->padding_begin[1],
                                         prim->padding_end[0],
                                         prim->padding_end[1],
                                         static_cast<int64_t>(prim->dilation[0]),
                                         static_cast<int64_t>(prim->dilation[1]),
                                         node.get_groups(),
                                         in_shape[2].get_length(),
                                         in_shape[3].get_length()};
    return std::find(dynamic_batch_byxf_conv_shapes.begin(), dynamic_batch_byxf_conv_shapes.end(), key) != dynamic_batch_byxf_conv_shapes.end();
}
}  // namespace

// Layout policy for dynamic oneDNN convolutions:
//
// Default:
// - The default layout uses blocked formats based on the data type and channel count.
//   For example, f16 uses b_fs_yx_fsv16.
// - With these formats, oneDNN jit:ir rejects runtime batch sizes of 16 or more.
//   The reference implementation runs instead.
//
// byxf selection:
// - byxf (bzyxf for rank 5) supports jit:ir at all tested batch sizes.
// - The optimizer selects byxf in the following cases:
//
// 1. Network-wide selection:
//    program::set_layout_optimizer_attributes() sets byxf_onednn_convolution.
//    The model has dynamic-batch oneDNN convolutions and data flow with rank <= 4.
//    All data-flow primitives pass is_byxf_onednn_conv_compatible().
//    An exception applies when the model has SDPA and at most 5 such convolutions.
//
// 2. Per-node selection:
//    The convolution has rank 4, uses f16, and has a dynamic batch.
//    Its non-constant inputs and users pass is_byxf_onednn_conv_compatible().
//    This check limits the risk of extra reorders and slower kernels in adjacent nodes.
//    Its static parameters match an entry in dynamic_batch_byxf_conv_shapes.
//    This list contains shapes from a customer video model with a dynamic batch.
//    For some convolutions with batch sizes below 16, jit:ir is slower with byxf than with b_fs_yx_fsv16.
//    The list restricts byxf selection because of this performance issue (CVS-196865).
//
// Static batch:
// - A convolution with a static batch and dynamic height or width keeps the default layout.
//   node.is_dynamic() is true, but the batch is fixed.
void layout_optimizer::set_onednn_dyn_conv_preferred_format(convolution_node& node) const {
    OPENVINO_ASSERT(node.is_dynamic());

    auto input_layout = node.get_input_layout(0);
    auto output_layout = node.get_output_layout();
    auto rank = input_layout.get_partial_shape().size();

    OPENVINO_ASSERT(rank == output_layout.get_partial_shape().size(), "Input and output ranks must match");
    OPENVINO_ASSERT(rank <= 5, "Not supported rank");

    auto byxf_compatible_neighbors = [&node]() {
        const auto& dependencies = node.get_dependencies();
        if (!std::all_of(dependencies.begin(), dependencies.end(), [](const auto& dep) {
                return dep.first->is_constant() || is_byxf_onednn_conv_compatible(dep.first->type());
            })) {
            return false;
        }
        const auto& users = node.get_users();
        return std::all_of(users.begin(), users.end(), [](const auto* user) {
            return is_byxf_onednn_conv_compatible(user->type());
        });
    };
    const bool dynamic_batch_byxf = rank == 4 && input_layout.data_type == data_types::f16 && output_layout.get_partial_shape()[0].is_dynamic() &&
                                    byxf_compatible_neighbors() && is_dynamic_batch_byxf_shape_whitelisted(node);

    if (_optimization_attributes.byxf_onednn_convolution || dynamic_batch_byxf) {
        if (rank <= 4) {
            node.set_preferred_input_fmt(0, cldnn::format::byxf);
            node.set_preferred_output_fmt(0, cldnn::format::byxf);
        } else {
            node.set_preferred_input_fmt(0, cldnn::format::bzyxf);
            node.set_preferred_output_fmt(0, cldnn::format::bzyxf);
        }
        return;
    }

    // Data type classification
    bool i8_u8_input = (input_layout.data_type == data_types::u8 || input_layout.data_type == data_types::i8);
    bool i8_u8_output = (output_layout.data_type == data_types::u8 || output_layout.data_type == data_types::i8);
    bool is_fp16_input = (input_layout.data_type == data_types::f16);
    bool is_fp32_input = (input_layout.data_type == data_types::f32);

    // Helper functions to get appropriate formats based on rank
    auto get_fsv32_format = [](size_t rank) {
        return (rank <= 4) ? cldnn::format::b_fs_yx_fsv32 : cldnn::format::b_fs_zyx_fsv32;
    };

    auto get_fsv16_format = [](size_t rank) {
        return (rank <= 4) ? cldnn::format::b_fs_yx_fsv16 : cldnn::format::b_fs_zyx_fsv16;
    };

    auto get_f_inner_planar_format = [](size_t rank) {
        return (rank <= 4) ? cldnn::format::byxf : cldnn::format::bzyxf;
    };

    // Get channel counts once
    auto input_channels = get_convolution_channel_count(node, input_layout, true);
    auto output_channels = get_convolution_channel_count(node, output_layout, false);

    if (i8_u8_input) {
        // Set default input format for i8/u8 input
        node.set_preferred_input_fmt(0, get_fsv32_format(rank));

        // Set output format based on output data type
        if (i8_u8_output) {
            node.set_preferred_output_fmt(0, get_fsv32_format(rank));
        } else {
            node.set_preferred_output_fmt(0, get_fsv16_format(rank));
        }

        // Override with planar format for shallow channels (≤ 16)
        if (input_channels > 0 && input_channels <= 16) {
            node.set_preferred_input_fmt(0, get_f_inner_planar_format(rank));
        }

        if (output_channels > 0 && output_channels <= 16) {
            node.set_preferred_output_fmt(0, get_f_inner_planar_format(rank));
        }
    } else if (is_fp16_input) {
        // Set default formats for FP16 input
        node.set_preferred_input_fmt(0, get_fsv16_format(rank));
        node.set_preferred_output_fmt(0, get_fsv16_format(rank));

        // Override with default planar format for small channels (<= 8).
        // Matches oneDNN jit:ir small-channel threshold for FP16 (get_default_mad_block(f16) / 2 = 8),
        // where fsv16 (aBcd16b) is rejected and falls back to ocl:ref:any.
        if (input_channels > 0 && input_channels <= 8) {
            node.set_preferred_input_fmt(0, format::get_default_format(rank));
        }

        if (output_channels > 0 && output_channels <= 8) {
            node.set_preferred_output_fmt(0, format::get_default_format(rank));
        }
    } else if (is_fp32_input) {
        node.set_preferred_input_fmt(0, format::get_default_format(rank));
        node.set_preferred_output_fmt(0, format::get_default_format(rank));
    }
}

format layout_optimizer::get_expected_format(convolution_node const& node) {
    auto prim = node.get_primitive();
    auto input_layout = node.get_input_layout(0);
    auto output_layout = node.get_output_layout(0);
    auto weights_layout = node.weights().get_output_layout().convert_to_weights_layout(prim->grouped_weights_shape);
    auto expected_format = output_layout.format;
    bool i8_u8_input = input_layout.data_type == data_types::u8 || input_layout.data_type == data_types::i8;

    if (prim->deformable_mode) {
        return format::adjust_to_rank(format::bfyx, output_layout.get_partial_shape().size());
    }

    bool onednn_valid_post_ops = get_post_ops_count(node) <= 32;
    bool use_onednn_impls = contains_onednn_impls_optimization_attribute(&node);

    // convolution_gpu_1d_small_ic_gemm declares no fused ops, but a single
    // dependency-free activation still reaches it through convolution_params::activations
    // (see use_legacy_fused_ops()). Anything else fused would make it reject the node.
    const auto& fused_prims = node.get_fused_primitives();
    const bool activation_only_fusion = fused_prims.empty() ||
        (fused_prims.size() == 1 && fused_prims[0].is_type<activation>() && fused_prims[0].deps.empty());

    // Use planar bfyx format for dynamic convolutions with explicit padding in clDNN
    if (node.is_dynamic() && output_layout.get_partial_shape().size() == 4 && node.use_explicit_padding() && !i8_u8_input &&
        (!use_onednn_impls || !onednn_valid_post_ops || node.has_padded_dependency())) {
        return format::bfyx;
    }

    if (input_layout.is_dynamic() || output_layout.is_dynamic()) {
        if (input_layout.get_partial_shape().size() <= 4) {
            expected_format = format::b_fs_yx_fsv16;
        } else if (input_layout.get_partial_shape().size() == 5) {
            expected_format = format::b_fs_zyx_fsv16;
        }
        return expected_format;
    }

    const float cond_denom = _total_conv > 0 ? 1.0F / static_cast<float>(_total_conv) : 1.0F;

    if (use_onednn_impls && onednn_valid_post_ops && node.get_preferred_output_fmt() != format::any) {
        expected_format = node.get_preferred_output_fmt();
    } else {
        /* *************************** Native impls format selection part ************************** */
        if (use_onednn_impls && i8_u8_input) {
            // It is here because of post operation condition for onednn.
            // Use fsv32 for onednn friendliness.
            if (node.get_input_layout(0).get_rank() == 4) {
                expected_format = cldnn::format::b_fs_yx_fsv32;
            } else {
                expected_format = cldnn::format::b_fs_zyx_fsv32;
            }
        } else if (input_layout.get_rank() == 4 && input_layout.feature() == 1 &&
                   input_layout.spatial(0) == 1 && weights_layout.spatial(0) == 1 &&
                   weights_layout.spatial(1) >= 256 && activation_only_fusion) {
            // Use bfyx format for 1d conv with feature size 1 and 1d kernel size >= 256
            expected_format = cldnn::format::bfyx;
        } else if (i8_u8_input) {
            if (((_optimization_attributes.b_fs_yx_fsv16_network != 0) &&
                convolution_b_fs_yx_fsv16_opt(input_layout, output_layout, weights_layout, prim))) {
                expected_format = cldnn::format::b_fs_yx_fsv16;
            } else if (((_optimization_attributes.b_fs_zyx_fsv16_network != 0) &&
                convolution_b_fs_zyx_fsv16_opt(input_layout, output_layout, weights_layout, prim))) {
                expected_format = cldnn::format::b_fs_zyx_fsv16;
            } else {
                expected_format = imad_case(node);
            }
        } else if ((_optimization_attributes.b_fs_zyx_fsv16_network != 0) &&
                convolution_b_fs_zyx_fsv16_opt(input_layout, output_layout, weights_layout, prim)) {
            if ((output_layout.data_type == data_types::f32 && output_layout.batch() % 16 == 0) ||
                (output_layout.data_type == data_types::f16 && output_layout.batch() % 32 == 0)) {
                expected_format = cldnn::format::bs_fs_zyx_bsv16_fsv16;
            } else {
                expected_format = cldnn::format::b_fs_zyx_fsv16;
            }

        } else if (output_layout.format == format::bfzyx) {
            expected_format = cldnn::format::bfzyx;
        } else if ((_optimization_attributes.bs_fs_yx_bsv16_fsv16_network != 0) &&
                convolution_bs_fs_yx_bsv16_fsv16_opt(node.get_input_layout(), output_layout, weights_layout, prim)) {
            expected_format = cldnn::format::bs_fs_yx_bsv16_fsv16;
        } else if ((_optimization_attributes.fs_b_yx_fsv32_network != 0) && !node.get_transposed() &&
                   ((convolution_fs_b_yx_fsv32_opt(input_layout, output_layout, weights_layout, prim) ||
                     (((node.get_dependency(0).is_type<convolution>() &&
                        is_format_optimized(node.get_dependency(0).as<convolution>(), format::fs_b_yx_fsv32)) ||
                       (_optimized_conv_count.at({format::fs_b_yx_fsv32, false}) * cond_denom > 0.8F)) &&
                      convolution_fs_b_yx_fsv32_opt(input_layout, output_layout, weights_layout, prim, true)))) &&
                   (!has_reorder_before_mvn(reinterpret_cast<const program_node&>(*node.get_users().front()), 0, 3, 1000000) ||
                    static_cast<bool>(prepare_padding::get_needed_padding_for_convolution(const_cast<convolution_node&>(node))))) {
            // Chose fs_b_yx_fsv32 layout in two cases: 1-st: the current conv primitive totally supports fs_b_yx_fsv32 layout
            //                                          2-nd: the previous conv primitive supports fs_b_yx_fsv32 layout and
            //                                                current conv primitives supports this one with weak restrictions -
            //                                                that should be cheaper than reordering data to another layout
            expected_format = format::fs_b_yx_fsv32;
        } else if (should_select_b_fs_yx_fsv16_layout(node, weights_layout)) {
            expected_format = cldnn::format::b_fs_yx_fsv16;
        } else if (output_layout.data_type == data_types::f16 && layout_optimizer::convolution_byxf_opt(input_layout, output_layout, weights_layout, node) &&
                   (users_for_convolution_byxf_opt(node, 2) || deps_for_convolution_byxf_opt(node, 2)) &&
                   // todo: remove this condition when yxfb optimizations will be disabled
                   output_layout.format != cldnn::format::yxfb && output_layout.batch() == 1) {
            expected_format = cldnn::format::byxf;
        } else if (output_layout.format == format::b_fs_yx_fsv4 || output_layout.format == format::os_is_yx_osv16_isv4) {
            // imad case
            // nothing to do, just go out from here.
        } else if (output_layout.batch() % 32 == 0 && output_layout.data_type == data_types::f32 && input_layout.spatial(0) == 1 &&
                   input_layout.spatial(1) > 1 && input_layout.get_rank() <= 4) {
            expected_format = cldnn::format::bs_fs_yx_bsv16_fsv16;
        } else if (layout_optimizer::convolution_bfyx_opt(output_layout, weights_layout, prim) || _output_size_handling_enabled || node.get_transposed()) {
            {
                if (output_layout.format == format::b_fs_zyx_fsv16 || output_layout.format == format::bs_fs_zyx_bsv16_fsv16) {
                    expected_format = cldnn::format::bfzyx;
                } else {
                    expected_format = cldnn::format::bfyx;
                }
            }
        } else {
            expected_format = cldnn::format::yxfb;
        }
    }

    return expected_format;
}

format layout_optimizer::get_expected_format(deconvolution_node const& node) {
    auto prim = node.get_primitive();
    auto input_layout = node.get_input_layout(0);
    auto output_layout = node.get_output_layout(0);
    auto weights_layout = node.weights().get_output_layout().convert_to_weights_layout(node.get_primitive()->grouped_weights_shape);
    auto expected_format = output_layout.format;

    if (input_layout.is_dynamic() || output_layout.is_dynamic()) {
        if (input_layout.get_partial_shape().size() <= 4) {
            expected_format = format::b_fs_yx_fsv16;
        } else if (input_layout.get_partial_shape().size() == 5) {
            expected_format = format::b_fs_zyx_fsv16;
        }
        return expected_format;
    }

    auto expected_shape = output_layout.get_shape();
    bool use_onednn_impls = contains_onednn_impls_optimization_attribute(&node);

    auto available = node.get_primitive()->type->get_available_impl_types(node);

    if (use_onednn_impls && available.count(impl_types::onednn) > 0) {
        // XXX: need to take the situation into consideration where it is called from prepare_primitive_fusing
        expected_format = node.get_preferred_output_fmt();
    } else if ((_optimization_attributes.b_fs_zyx_fsv16_network != 0) &&
        deconvolution_b_fs_zyx_fsv16_opt(output_layout, weights_layout, prim)) {
        if ((output_layout.data_type == data_types::f32 && expected_shape[0] % 16 == 0) ||
            (output_layout.data_type == data_types::f16 && expected_shape[0] % 32 == 0)) {
            expected_format = cldnn::format::bs_fs_zyx_bsv16_fsv16;
        } else {
            expected_format = cldnn::format::b_fs_zyx_fsv16;
        }
    } else if (((_optimization_attributes.b_fs_yx_fsv16_network) != 0) &&
               deconvolution_b_fs_yx_fsv16_opt(output_layout, weights_layout, prim)) {
        auto input_shape = input_layout.get_shape();
        auto input_features = input_shape[1];
        auto output_features = expected_shape[1];
        float f_cost = static_cast<float>(input_features * output_features) / (align_to(input_features, 16) * align_to(output_features, 16));
        float stride_cost = 1 / static_cast<float>(prim->stride[prim->stride.size() - 1]);
        if (f_cost * stride_cost > 0.1F) {
            expected_format = cldnn::format::b_fs_yx_fsv16;
        } else {
            expected_format = cldnn::format::bfyx;
        }
    }
    return expected_format;
}

format layout_optimizer::get_expected_format(quantize_node const& node) {
    auto layout = node.get_output_layout();
    auto expected = format::any;

    std::function<bool(const program_node& node)> only_gemm_users = [&](const program_node& node) {
        bool all_users_gemm = (!node.get_users().empty());

        for (const auto* user : node.get_users()) {
            if (user->is_type<reorder>() || user->is_type<reshape>()) {
                all_users_gemm &= only_gemm_users(*user);
            } else if (user->is_type<gemm>()) {
                all_users_gemm &= true;
            } else {
                return false;
            }
        }

        return all_users_gemm;
    };

    auto use_onednn_impls = has_all_enabled_onednn_impls_optimization_attribute();

    if (use_onednn_impls) {
        expected = format::any;
        const auto& users = node.get_users();
        if (!users.empty()) {
            const auto& user = users.front();
            if (user != nullptr && user->get_preferred_input_fmt(user->get_dependency_index(node)) != format::any) {
                expected = user->get_preferred_input_fmt(user->get_dependency_index(node));
            }
        }
    } else if (only_gemm_users(node)) {
        // TODO: Gemm is not supporting fsv layouts
        expected = format::get_default_format(node.get_output_layout().format.dimension());
        // TODO: check other types for first conv
    } else if (layout.is_static() && layout.format.spatial_num() == 2 &&
                (layout.data_type == data_types::i8 || layout.data_type == data_types::u8) &&
                layout.batch() % 16 == 0) {
        if (layout.feature() > 8) {
            expected = format::b_fs_yx_fsv16;
        } else {
            expected = format::b_fs_yx_fsv4;
        }
    } else if (layout.format.spatial_num() == 3 && (layout.data_type == data_types::i8 || layout.data_type == data_types::u8)) {
        expected = format::b_fs_zyx_fsv16;
    }

    // In case of input -> ... -> quantize -> concat
    if (layout.is_static() && expected == format::any
        && (node.get_users().size() == 1 && node.get_users().front()->is_type<concatenation>())
        && (layout.batch() < 4 && layout.feature() < 4)) {
        expected = format::get_default_format(layout.get_rank(), false, false);
    }

    return expected;
}

bool layout_optimizer::is_primitive_implemented_for_onednn(program_node& node) {
    return node.is_type<fully_connected>() || node.is_type<gemm>() || node.is_type<pooling>() ||
        node.is_type<convolution>() || node.is_type<deconvolution>() ||
        node.is_type<reduce>() || node.is_type<reorder>() || node.is_type<concatenation>() || node.is_type<lstm_seq>() || node.is_type<gru_seq>();
}

impl_types layout_optimizer::get_preferred_impl_type(program_node& node, format preferred_format) {
    if (!_forcing_map.empty() && _forcing_map.count(node.id()) != 0) {
        auto forced_impl = _forcing_map.at(node.id()).second;
        if (forced_impl != impl_types::any) {
            return forced_impl;
        }
    }

    auto shape_type = shape_types::any;

    auto impl = test_format<std::shared_ptr<ImplementationManager>>(node, preferred_format,
        [&shape_type](program_node& n) {
            return test_no_input_pad<std::shared_ptr<ImplementationManager>>(n, [&shape_type](program_node& n) {
                return n.type()->choose_impl(n, shape_type);
        });
    });

    if (impl) {
#if OV_GPU_WITH_OCL && OV_GPU_WITH_ONEDNN
        // `gemm_gemv_woq_opt` is an M=1 decode specialist sharing oneDNN's exact plain tensor formats;
        // dynamic FC nodes still execute M>1 prefill on oneDNN, so preserve `impl_types::onednn` as
        // `preferred_impl_type` for compile-time fusion, padding, and in-place buffer aliasing passes.
        if (node.is_type<fully_connected>() && node.is_dynamic() &&
            impl->get_type_info() == ov::intel_gpu::ocl::FullyConnectedGemvWoqOpt::get_type_info_static() &&
            contains_onednn_impls_optimization_attribute(&node)) {
            const bool onednn_supported = test_format<bool>(node, preferred_format, [&](program_node& n) {
                return test_no_input_pad<bool>(n, [&](program_node& n) {
                    return n.type()->has_impl_for(n, impl_types::onednn, shape_type);
                });
            });
            if (onednn_supported) {
                return impl_types::onednn;
            }
        }
#endif
        return impl->get_impl_type();
    }
    return impl_types::any;
}

format layout_optimizer::get_preferred_format(program_node& node) {
    format expected = format::any;
    auto output_layout = node.get_output_layout();
    bool use_onednn_impls = contains_onednn_impls_optimization_attribute(&node);

    bool allow_new_shape_infer = node.get_program().is_new_shape_infer();

    if (allow_new_shape_infer) {
        // Let reorder_input pass to check input format instead of output_format in forward investigation, vice versa
        auto out_lay_rank = node.get_output_layout(false).get_rank();

        if (node.is_type<shape_of>()) {
            return format::get_default_format(node.get_input_layout(0).get_rank());
        }

        auto dep_size = node.get_dependencies().size();
        for (size_t i = 0; i < dep_size; i++) {
            auto in_lay_rank = node.get_input_layout(i).get_rank();
            const auto& shape_infer_deps = node.get_shape_infer_dependencies();
            if (std::find(shape_infer_deps.begin(), shape_infer_deps.end(), i) != shape_infer_deps.end()) {
                auto fmt = format::get_default_format(in_lay_rank, false, false);
                node.set_preferred_input_fmt(i, fmt);
            } else if (in_lay_rank != out_lay_rank) {
                auto fmt = get_preferred_format(node.get_dependency(i));
                // Check if selected format can be adjusted to the required input and output rank.
                // If no, use default format instead.
                // There are many primitives such as reshape, gather, eltwise, etc., which have different input and output ranks.
                // Input fmt should be selected by considering the ranks of both input and output.
                // For example, when input fmt is 4-rank block format and output rank is 6 or higher,
                // input fmt should be selected as a default format. (blocked format, ranks higher than 6 are not supported.)
                try {
                    format::adjust_to_rank(fmt, in_lay_rank);
                    format::adjust_to_rank(fmt, out_lay_rank);
                } catch (ov::Exception&) {
                    fmt = format::get_default_format(in_lay_rank);
                }

                node.set_preferred_input_fmt(i, fmt);
            }
        }

        // shape_infer_dep should be plain format because the memory is being read by ngraph shape infer as is
        if (node.is_shape_infer_dep()) {
            expected = format::get_default_format(output_layout.get_rank(), false, false);
            node.set_preferred_output_fmt(0, expected);
            return expected;
        }
    }
    if (!_forcing_map.empty() && _forcing_map.count(node.id()) != 0) {
        expected = _forcing_map.at(node.id()).first;
    } else if (node.is_type<convolution>()) {
        expected = get_expected_format(node.as<convolution>());
        // Set expected input and output preferred format for onednn convolution in dynamic.
        // This is a temporal implementation because we are guessing required format for OneDNN conv. In the end, we should use byxf format.
        if (node.is_dynamic() && use_onednn_impls) {
            set_onednn_dyn_conv_preferred_format(node.as<convolution>());
        }
    } else if (node.is_type<quantize>()) {
        expected = get_expected_format(node.as<quantize>());
    } else if (node.is_type<reorder>() || node.is_type<input_layout>()) {
        if (node.is_type<reorder>() && node.as<reorder>().get_primitive()->has_surface_input()) {
            expected = format::nv12;
        } else {
            expected = node.get_output_layout().format;
        }
    } else if (node.is_type<reshape>()) {
        // Reshape from blocked to simple format is not acceptable
        auto dep_size = node.get_dependencies().size();
        for (size_t i = 0; i < dep_size; i++) {
            auto in_lay_rank = node.get_input_layout(i).get_rank();
            node.set_preferred_input_fmt(i, format::get_default_format(in_lay_rank));
        }

        expected = format::get_default_format(node.get_output_layout().get_rank());
    } else if (node.is_type<deconvolution>()) {
        expected = get_expected_format(node.as<deconvolution>());
    } else if (node.is_type<resample>()) {
        // if the resample is in the last part of the network and there are no users using blocked format,
        // it is better to reorder to bfyx before resample is done.
        // Skip all user format check when node is dynamic. It could cause endless recursive call in get_preferred_foramt()
        // A rank-changing user (e.g. reshape, gather) may query this resample's preferred format again while its users are
        // being checked, which would restart the user check and recurse endlessly. Such a re-entrant query returns any.
        expected = format::any;
        if (!node.is_dynamic()) {
            const bool is_reentrant = !_resample_users_check_in_progress.insert(&node).second;
            if (!is_reentrant) {
                struct in_progress_guard {
                    std::unordered_set<const program_node*>& nodes;
                    const program_node* node;
                    ~in_progress_guard() {
                        nodes.erase(node);
                    }
                } guard{_resample_users_check_in_progress, &node};
                if (all_users_simple_format_until_output(node, node, 0, 10)) {
                    const auto& dim = format::dimension(node.get_output_layout().format);
                    expected = format::get_default_format(dim, false, false);
                }
            }
        }
    } else if (node.is_type<permute>()) {
        if (node.get_dependencies().size() == 1 && node.get_dependencies().front().first->is_type<convolution>()) {
            auto& conv_node = node.get_dependencies().front().first->as<convolution>();
            const auto& fmt = get_preferred_format(conv_node);
            // if the preferred format of the previous conv of permute is fs_b_yx_fsv32,
            // it is better to set to b_fs_yx_fsv32 that supports tiled permute (permute_tile_8x8_4x4_fsv)
            // because fs_b_yx_fsv32 is only supported by permute_ref.
            if (node.as<permute>().is_rotating_except_batch() && fmt == format::fs_b_yx_fsv32) {
                expected = format::b_fs_yx_fsv32;
            }
        }
    } else if (node.is_type<reduce>()) {
        auto& reduce_node = node.as<reduce>();
        auto output_layout = reduce_node.get_output_layout();
        if (!use_onednn_impls && output_layout.is_dynamic()) {
            if (output_layout.format.dimension() > 4) {
                expected = format::get_default_format(output_layout.format.dimension());
            } else if (output_layout.format.dimension() == 4) {
                expected = format::any;
            }
        }
    } else if (node.is_type<arg_max_min>()) {
        // Set default format for issue 92967/98750
        // TODO: will remove when arg_max_min_ref supports blocked format
        expected = format::get_default_format(node.get_input_layouts()[0].get_rank(), false, false);
    } else if (node.is_type<fully_connected>() || node.is_type<gemm>()) {
        if (use_onednn_impls) {
            expected = node.get_preferred_output_fmt();
        }
        if (node.is_type<fully_connected>()) {
            if (allow_new_shape_infer) {
                // Plain input format is enforced because no available shape agnostic kernel supporting blocked format.
                // The condition will be relaxed once more shape agnostic kernels for other formats are enabled (e.g., fsv->bfyx FC optimized kernel(i8)))
                expected = format::get_default_format(node.get_input_layout(0).get_rank());
                node.set_preferred_input_fmt(0, expected);
            } else {
                if (!use_onednn_impls) {
                    auto& fc_node = node.as<fully_connected>();
                    auto input_layout = fc_node.get_input_layout();
                    if (input_layout.format.dimension() > 4) {
                        expected = format::bfyx;
                        node.set_preferred_input_fmt(0, format::bfyx);
                    }
                }
            }
        } else { // gemm
            if (!allow_new_shape_infer && node.get_preferred_output_fmt() == format::any) {
                // Plain input format is enforced because gemm opt kernels allow only plain formats.
                expected = format::get_default_format(node.get_output_layout(false).get_rank());
                node.set_preferred_input_fmt(0, expected);
            }
        }
    } else if (node.is_type<gather>()) {
        // Gather needs the original input/output rank because
        // the parameters as indices, batch_dims and axis depend on the rank.
        node.set_preferred_input_fmt(0, format::get_default_format(node.as<gather>().get_primitive()->input_rank));
    } else if (node.is_type<loop>()) {
        expected = format::get_default_format(node.get_output_layout().get_rank());
    } else if (node.is_type<dft>()) {
        if (node.as<dft>().get_primitive()->mode == dft_mode::real &&
            node.as<dft>().get_primitive()->direction == dft_direction::forward) {
            node.set_preferred_input_fmt(0, format::get_default_format(node.get_input_layouts()[0].get_rank()));
        }
    }

    if (allow_new_shape_infer && node.get_preferred_input_fmt() != format::any) {
        if (node.get_preferred_output_fmt() != format::any) {
            expected = node.get_preferred_output_fmt();
        }
        node.set_preferred_output_fmt(0, expected);
    }
    return expected;
}

bool layout_optimizer::all_users_simple_format_until_output(program_node& origin_node, program_node& cur_node, int32_t cur_depth, int32_t max_depth) {
    if (cur_node.is_output()) return true;
    if (cur_depth > max_depth) return false;

    if (cur_node.is_type<permute>()) {
        if (!cur_node.as<permute>().is_rotating_except_batch()) {
            return false;
        }
    }

    if (cur_node.is_in_data_flow() && (cur_node.type() != origin_node.type())) {
        const auto& fmt = get_preferred_format(cur_node);
        if (fmt != format::any && !format::is_simple_data_format(fmt)) {
            return false;
        }
    }

    bool res = true;
    for (const auto& usr : cur_node.get_users()) {
        res &= all_users_simple_format_until_output(origin_node, *usr, cur_depth + 1, max_depth);
    }
    return res;
}

void layout_optimizer::set_optimization_attribute(optimization_attributes_type attribute, int32_t val) {
    switch (attribute) {
        case optimization_attributes_type::group_convolution:
            _optimization_attributes.group_convolution = val;
            break;
        case optimization_attributes_type::byxf_onednn_convolution:
            _optimization_attributes.byxf_onednn_convolution = val;
            break;
        case optimization_attributes_type::bfyx_only_layer:
            _optimization_attributes.bfyx_only_layer = val;
            break;
        case optimization_attributes_type::fs_b_yx_fsv32_network:
            _optimization_attributes.fs_b_yx_fsv32_network = val;
            break;
        case optimization_attributes_type::b_fs_zyx_fsv32_network:
            _optimization_attributes.b_fs_zyx_fsv32_network = val;
            break;
        case optimization_attributes_type::b_fs_yx_fsv16_network:
            _optimization_attributes.b_fs_yx_fsv16_network = val;
            break;
        case optimization_attributes_type::b_fs_zyx_fsv16_network:
            _optimization_attributes.b_fs_zyx_fsv16_network = val;
            break;
        case optimization_attributes_type::bs_fs_yx_bsv16_fsv16_network:
            _optimization_attributes.bs_fs_yx_bsv16_fsv16_network = val;
            break;
        default:
            throw std::out_of_range("unsupported layout optimization attribute");
    }
}

void layout_optimizer::add_all_onednn_impls_optimization_attribute() {
    enable_onednn_for<concatenation>();
    enable_onednn_for<convolution>();
    enable_onednn_for<deconvolution>();
    enable_onednn_for<fully_connected>();
    enable_onednn_for<gemm>();
    enable_onednn_for<lstm_seq>();
    enable_onednn_for<gru_seq>();
    enable_onednn_for<pooling>();
    enable_onednn_for<reduce>();
    enable_onednn_for<reorder>();
    enable_onednn_for<moe_gemm>();
    enable_onednn_for<grouped_matmul>();
    enable_onednn_for<scaled_dot_product_attention>();
}

bool layout_optimizer::has_all_enabled_onednn_impls_optimization_attribute() {
    return is_enabled_onednn_for<concatenation>() && is_enabled_onednn_for<convolution>() && is_enabled_onednn_for<deconvolution>() &&
           is_enabled_onednn_for<fully_connected>() && is_enabled_onednn_for<gemm>() &&
           is_enabled_onednn_for<gru_seq>() && is_enabled_onednn_for<lstm_seq>() && is_enabled_onednn_for<pooling>() &&
           is_enabled_onednn_for<reduce>() && is_enabled_onednn_for<reorder>();
}

void layout_optimizer::set_value_onednn(primitive_type_id p_type, bool val) {
    _optimization_attributes.onednn_impls[p_type] = val;
}

bool layout_optimizer::contains_onednn_impls_optimization_attribute(const program_node* node) {
    auto* type_id = node->type();
    auto it = _optimization_attributes.onednn_impls.find(type_id);
    if (it == _optimization_attributes.onednn_impls.end()) {
        return false;
    }

    return it->second;
}

bool layout_optimizer::is_empty_onednn_impls_optimization_attribute() const {
    return _optimization_attributes.onednn_impls.empty();
}

void layout_optimizer::clear_onednn_impls_optimization_attribute() {
    _optimization_attributes.onednn_impls.clear();
}

bool layout_optimizer::is_format_optimized(const convolution_node& node, const format& format, bool use_weak_restrictions) const {
    auto input_layout = node.get_input_layout();
    auto weights_layout = node.weights().get_output_layout();
    auto output_layout = node.calc_output_layout();
    auto prim = node.get_primitive();

    if (input_layout.is_dynamic() || output_layout.is_dynamic()) {
        return true;
    }
    switch (format) {
        case format::b_fs_yx_fsv16:
            return convolution_b_fs_yx_fsv16_opt(input_layout, output_layout, weights_layout, prim, use_weak_restrictions) &&
                   // Work-around for inability to use b_fs_yx_fsv16 and winograd together
                   !should_use_winograd_2x3_s1(node, input_layout, weights_layout, _output_size_handling_enabled);
        case format::b_fs_zyx_fsv16:
        case format::bs_fs_zyx_bsv16_fsv16:
            return convolution_b_fs_zyx_fsv16_opt(input_layout, output_layout, weights_layout, prim);
        case format::fs_b_yx_fsv32:
            return convolution_fs_b_yx_fsv32_opt(input_layout, output_layout, weights_layout, prim);
        case format::bs_fs_yx_bsv16_fsv16:
            return convolution_bs_fs_yx_bsv16_fsv16_opt(input_layout, output_layout, weights_layout, prim);
        case format::bs_fs_yx_bsv32_fsv32:
        case format::bs_fs_yx_bsv32_fsv16:
            return false;
        default:
            throw std::invalid_argument(
                "[Layout optimizer] Other formats in is_format_optimized(...) method are not implemented!");
    }
}

void layout_optimizer::update_formats_map(const convolution_node &node) {
    for (const auto& format : optimized_formats) {
        if (is_format_optimized(node, format.first, format.second)) {
            _optimized_conv_count.at(format)++;
        }
    }
    _total_conv++;
}

size_t layout_optimizer::get_total_conv_count() const {
    return _total_conv;
}

size_t layout_optimizer::get_optimized_conv_count(const std::pair<format::type, bool>& format) {
    if (_optimized_conv_count.count(format) > 0) {
        return _optimized_conv_count.at(format);
    }
    return 0;
}

bool layout_optimizer::is_format_optimized(const deconvolution_node& node, const format& format) {
    auto input_layout = node.get_input_layout();
    auto weights_layout = node.weights().get_output_layout();
    auto prim = node.get_primitive();

    switch (format) {
    case format::b_fs_zyx_fsv16:
    case format::bs_fs_zyx_bsv16_fsv16:
        return deconvolution_b_fs_zyx_fsv16_opt(input_layout, weights_layout, prim);
    case format::b_fs_yx_fsv16:
        return deconvolution_b_fs_yx_fsv16_opt(input_layout, weights_layout, prim);
    default:
        throw std::invalid_argument(
            "[Layout optimizer] Other formats in is_format_optimized(...) method are not implemented!");
    }
}

void layout_optimizer::set_implementation_forcing(const ov::intel_gpu::ImplForcingMap& map) {
    for (const auto& kv : map) {
        _forcing_map.emplace(kv.first, std::make_pair(kv.second.output_format, kv.second.impl_type));
    }
}

const std::map<primitive_id, std::pair<format::type, impl_types>>& layout_optimizer::get_implementation_forcing() const {
    return _forcing_map;
}

const std::vector<std::pair<format::type, bool>> layout_optimizer::optimized_formats = {
        {format::b_fs_yx_fsv16, true},
        {format::b_fs_yx_fsv16, false},
        {format::b_fs_zyx_fsv16, false},
        {format::bs_fs_zyx_bsv16_fsv16, false},
        {format::bs_fs_yx_bsv16_fsv16, false},
        {format::fs_b_yx_fsv32, false}
};
