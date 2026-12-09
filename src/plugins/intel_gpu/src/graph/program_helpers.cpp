// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "program_helpers.h"

#include <algorithm>
#include <sstream>
#include <utility>
#include <vector>

#include "crop_inst.h"
#include "data_inst.h"
#include "fully_connected_inst.h"
#include "gemm_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "pooling_inst.h"
#include "read_value_inst.h"
#include "reshape_inst.h"
#include "transformations/symbolic_transformations/utils.hpp"

namespace cldnn {
void program_helpers::reshape_deconvolution_weights(const std::vector<float> &deconv_weights,
    const int channels,
    const int kernel_width,
    const int kernel_height,
    const int scale_factor,
    std::vector<std::vector<std::vector<float> > >& subpixel_weights) {

    std::vector<std::vector<float> > weights(channels);

    int pad_zero_x = kernel_width % 2 == 0 ? 0 : 1;
    int pad_zero_y = kernel_height % 2 == 0 ? 0 : 1;

    // reshape 9x9 deconv weights, for example 32 9x9 deconv weights to 32 10x10 conv weights
    for (int f = 0; f < channels; ++f) {
        for (int kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
            for (int kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
                int index = f * kernel_width * kernel_height + kernel_y * kernel_width + kernel_x;
                weights[f].push_back(deconv_weights[index]);
            }
            if (pad_zero_x == 1) {    // pad with zero on x axis
                weights[f].push_back(0.F);
            }
        }
        if (pad_zero_y == 1) {    // pad a line on y axis with zero
            for (int kernel_x = 0; kernel_x < kernel_width + pad_zero_x; ++kernel_x) {
                weights[f].push_back(0.F);
            }
        }
    }

    // reshape 32 10x10 weights to 4 32 5x5 weights
    for (int s = 0; s < scale_factor*scale_factor; ++s) {
        subpixel_weights[s].resize(channels);
    }

    const int kernel_sz = kernel_width + pad_zero_x;

    auto get_row_index = [](int index, const int kernel_sz)->int {
        bool isRowEven = (index / (kernel_sz)) % 2 == 0;
        bool isColEven = (index % 2) == 0;
        return (isRowEven ? 0 : 2) + (isColEven ? 0 : 1);
    };

    int feature_num = static_cast<int>(weights.size());
    for (int f = 0; f < feature_num; ++f) {
        for (int i = 0; i < static_cast<int>(weights[f].size()); ++i) {
            int row = get_row_index(i, kernel_sz);
            subpixel_weights[row][f].push_back(weights[f][i]);
        }
    }

    // dump the weights for the shuffled kernel
    int subpixel_conv_num = static_cast<int>(subpixel_weights.size());
    for (int s = 0; s < subpixel_conv_num; ++s) {
        for (int row = 0; row < static_cast<int>(subpixel_weights[s].size()); ++row) {
            std::reverse(std::begin(subpixel_weights[s][row]), std::end(subpixel_weights[s][row]));
        }
    }
}

static bool is_full_tensor(const layout& l) {
    return l.spatial(0) > 1 || l.spatial(1) > 1 || (l.get_spatial_rank() == 3 && l.spatial(2) > 1)
        || l.batch() > 1;
}

void onednn_eltwise_fusing_helpers::for_eltwise(
    const program_node& node, eltwise_mode mode,
    std::function<void(const program_node& p_node,
                    const fused_primitive_desc& desc)> func) {
    for (const auto& fo : node.get_fused_primitives()) {
        if (fo.is_type<eltwise>() && fo.typed_desc<eltwise>()->mode == mode) {
            func(node, fo);
        }
    }
}

static bool is_direct_ancestor(const program_node& child, const program_node& target) {
    // is_direct_ancestor function is added to detect pattern like below from get_add_fusing_type.
    // It is necessary to use onednn sum post operation in such case for better performance.
    // In such case, 'A' can have two connections.
    //   ┌───────┐
    //   │   A   │
    //   └──┬──┬─┘
    //      │  └────────────┐
    //      │           ┌───┴───┐
    //      │post_op    │   B   │
    //      │           └───┬───┘
    //      │  ┌────────────┘
    //   ┌──┴──┴─┐
    //   │   C   │
    //   └───────┘
    if (target.get_users().size() != 2) {
        return false;
    }

    // The walk follows dependency(0) only, so this bounds the length of the single-input chain
    // between the two nodes; the equality test precedes the hop, so a bound of N reaches a target
    // at most N - 1 hops away.
    //
    // An attention residual sits 6 hops up. Walking dependency(0) from the projection that carries
    // the post-op, on a graph dump of a multi-head attention block:
    //
    //     0  the output projection            <- carries the fused eltwise sum
    //     1  reshape                          <- heads folded back into the feature axis
    //     2  the attention op
    //     3  reshape                          <- feature axis split into heads
    //     4  the QKV matmul
    //     5  the norm
    //     6  the block input                  <- the residual root, two users
    //
    // 7 is therefore the smallest bound that reaches it, and the bound is kept at that minimum
    // deliberately. Note the two reshapes: it is easy to count this chain as 4 hops from the
    // operator list alone and conclude a bound of 5 or 6 is enough, and both leave every
    // attention residual demoted.
    //
    // Raising it beyond the minimum is not a compile-time cost -- the walk is a bounded pointer
    // chase. It is a trade. What the result decides is add_fusing_type::sum versus binary_add, and
    // both are post-ops on the same onednn primitive: sum lets onednn accumulate into the added
    // tensor's buffer, at the price of disabling implicit concat on that predecessor
    // (prepare_buffer_fusing), inhibiting reorder elimination in two passes (layout_optimizer and
    // remove_redundant_reorders) and blocking buffer sharing (basic_memory_dependencies). So a
    // longer chain should only be admitted against a workload that is measured to want it.
    static constexpr int max_ancestor_walk_depth = 7;

    const auto* iter = &child;
    for (int i = 0; i < max_ancestor_walk_depth; i++) {
        if (iter == &target) {
            return true;
        }
        if (iter->get_dependencies().empty()) {
            break;
        }
        iter = &iter->get_dependency(0);
    }
    return false;
}

// An in-place post-op (sum or binary_mul_inplace) writes into dep_node's buffer, or into the
// buffer of the first node above it that is not an in-place view. A network input (input_layout)
// or variable state (read_value) has no material buffer at build time, and at runtime
// input_layout::set_data replaces its buffer without rebinding static users (while dynamic
// in-place binding would overwrite caller or state memory). Include is_type<reshape>() alongside
// can_be_optimized() so calls before handle_reshape or prepare_buffer_fusing still walk reshapes.
// Also disallow in-place writes into a runtime contiguous-subbuffer crop (which aliases a slice
// inside its producer's USM buffer at T == 1).
static bool dep_is_network_input_or_state(const program_node& dep_node) {
    const program_node* owner = &dep_node;
    while ((owner->can_be_optimized() || owner->is_runtime_skippable() || owner->is_type<reshape>()) &&
           !owner->is_type<read_value>() && !owner->get_dependencies().empty()) {
        owner = &owner->get_dependency(0);
    }
    return owner->is_type<input_layout>() || owner->is_type<read_value>() ||
           (owner->is_type<crop>() && owner->as<crop>().can_runtime_contiguous_subbuffer());
}

// oneDNN runs fully_connected and gemm as a matmul, which turns a sum post-op into GEMM beta = 1 and
// accumulates the product into the addend's buffer. With an f32 destination the GEMM may then split K
// between work-groups that add their partial sums to dst with float atomics, so the summation order, and
// with it the f32 result, changes from run to run. A binary add is applied once to the finished product,
// which keeps f32 results reproducible and rounded the same way as an unfused Add.
static bool is_f32_matmul_destination(const program_node& p_node, const layout& p_layout) {
    return p_layout.data_type == data_types::f32 && (p_node.is_type<fully_connected>() || p_node.is_type<gemm>());
}

add_fusing_type onednn_eltwise_fusing_helpers::get_add_fusing_type(
    const program_node& p_node, const fused_primitive_desc& desc) {
    if (!desc.is_type<eltwise>()) {
        return add_fusing_type::not_supported;
    }
    if (desc.typed_desc<eltwise>()->mode != eltwise_mode::sum) {
        return add_fusing_type::not_supported;
    }
    if (!desc.has_outer_dep()) {
        return add_fusing_type::not_supported;
    }
    // prepare_primitive_fusing only fuses a two-input eltwise with p_node as one input, so exactly one
    // dependency arrives here and the single index below is enough.
    OPENVINO_ASSERT(desc.deps.size() == 1,
                    "[GPU] A fused eltwise sum must bring exactly one dependency, got ",
                    desc.deps.size(),
                    " on node ",
                    p_node.id());
    const auto [dep_ptr, dep_port] = p_node.get_dependency_with_port(desc.outer_dep_start_idx);
    auto& dep_node = *dep_ptr;
    auto p_layout = p_node.get_output_layout();
    auto d_layout = dep_node.get_output_layout(true, static_cast<size_t>(dep_port));

    if (p_node.is_dynamic() || dep_node.is_dynamic()) {
        return add_fusing_type::not_supported;
    }

    // onednn accumulates a sum post-op into dep_node's buffer, so p_node must not also read it;
    // is_direct_ancestor answers yes for an own input too
    auto p_node_consumes_dep_node = [&]() {
        // has_outer_dep() above rejects a negative index.
        const auto outer_dep_start_idx = static_cast<size_t>(desc.outer_dep_start_idx);
        for (size_t i = 0; i < outer_dep_start_idx; i++) {
            if (&p_node.get_dependency(i) == &dep_node) {
                return true;
            }
        }
        return false;
    };

    if (is_full_tensor(p_layout) && is_full_tensor(d_layout)) {
        if (dep_port == 0 && dep_node.get_outputs_count() == 1 &&
            data_type_traits::size_of(p_layout.data_type) == data_type_traits::size_of(d_layout.data_type) && p_layout.format == d_layout.format &&
            p_layout.get_tensor() == d_layout.get_tensor() && p_layout.data_padding == d_layout.data_padding &&
            (dep_node.get_users().size() == 1 || is_direct_ancestor(p_node, dep_node)) && !dep_node.is_constant() && !p_node.is_type<pooling>() &&
            !p_node.is_output() && !p_node_consumes_dep_node() && !dep_is_network_input_or_state(dep_node) && !is_f32_matmul_destination(p_node, p_layout)) {
            return add_fusing_type::sum;
        }
        if (p_layout.get_tensor() == d_layout.get_tensor()) {
            return add_fusing_type::binary_per_tensor;
        }
    }

    return add_fusing_type::binary_per_oc;
}

// binary_mul_inplace: oneDNN matmul post-op whose src1 may alias dst. Unlike sum the alias is
// optional (plain binary_mul otherwise), so this only checks the buffers are interchangeable:
// FC only, dynamic via ov::Symbol, exact layout match, single user.
bool onednn_eltwise_fusing_helpers::can_use_mul_inplace(const program_node& p_node, const fused_primitive_desc& desc) {
    if (!desc.is_type<eltwise>() || desc.typed_desc<eltwise>()->mode != eltwise_mode::prod || !desc.has_outer_dep()
        || !p_node.is_type<fully_connected>()) {
        return false;
    }

    const auto [dep_ptr, dep_port] = p_node.get_dependency_with_port(desc.outer_dep_start_idx);
    if (dep_port != 0 || dep_ptr->get_outputs_count() != 1) {
        return false;
    }
    auto& dep_node = *dep_ptr;
    auto p_layout = p_node.get_output_layout();
    auto d_layout = dep_node.get_output_layout();

    if (p_layout.is_dynamic() || d_layout.is_dynamic()) {
        if (p_layout.data_type != d_layout.data_type || p_layout.format != d_layout.format
            || p_layout.data_padding != d_layout.data_padding) {
            return false;
        }
        const auto& p_pshape = p_layout.get_partial_shape();
        const auto& d_pshape = d_layout.get_partial_shape();
        if (p_pshape.rank().is_dynamic() || d_pshape.rank().is_dynamic() || p_pshape.size() != d_pshape.size()) {
            return false;
        }
        for (size_t i = 0; i < p_pshape.size(); ++i) {
            if (!ov::symbol::util::dims_are_equal(p_pshape[i], d_pshape[i])) {
                return false;
            }
        }
    } else if (p_layout != d_layout || !is_full_tensor(p_layout)) {
        return false;
    }

    return dep_node.get_users().size() == 1 && !dep_node.is_constant() && !p_node.is_output() && !dep_is_network_input_or_state(dep_node);
}

int32_t onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(const program_node& node) {
    if (node.get_preferred_impl_type() == impl_types::onednn) {
        for (const auto& fused_op : node.get_fused_primitives()) {
            if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1) {
                auto mode = fused_op.typed_desc<eltwise>()->mode;
                bool reuse_eligible = (mode == eltwise_mode::sum && get_add_fusing_type(node, fused_op) == add_fusing_type::sum) ||
                                      (mode == eltwise_mode::prod && can_use_mul_inplace(node, fused_op));
                if (!reuse_eligible) {
                    continue;
                }
                if (!fused_op.has_outer_dep()) {
                    continue;
                }
                return fused_op.outer_dep_start_idx;
            }
        }
    }
    return -1;   // if -1, no reused input memory
}
}  // namespace cldnn
