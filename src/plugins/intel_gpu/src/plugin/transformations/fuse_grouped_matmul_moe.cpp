// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_grouped_matmul_moe.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

#include "intel_gpu/op/moe_expert_sort.hpp"
#include "intel_gpu/op/moe_scatter_reduce.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/grouped_matmul_compressed.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/utils/moe_compressed_utils.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;
using namespace ov::op;
using ov::pass::operator|;

namespace {

using GroupedMatMulCompressed = ov::op::internal::GroupedMatMulCompressed;

struct Projection {
    std::shared_ptr<v0::Constant> weights;
    std::shared_ptr<v0::Constant> scale;
    std::shared_ptr<v0::Constant> zero_point;  // nullptr for symmetric quantization
};

// Slice evaluates byte types only, and the weights are sub-byte (u4, u3), so the packed bytes are copied.
// Returns the first (second == false) or the second half of dimension 1 of `constant` [E, 2 * R, ...] as an [E, R, ...] constant,
// nullptr if a half does not end on a byte boundary.
std::shared_ptr<v0::Constant> slice_half(const v0::Constant& constant, bool second) {
    const auto& shape = constant.get_shape();
    const size_t experts = shape[0];
    const size_t rows = shape[1] / 2;
    const size_t row_elements = ov::shape_size(shape) / (shape[0] * shape[1]);
    const auto type = constant.get_element_type();
    const size_t half_bits = rows * row_elements * type.bitwidth();
    if (half_bits % 8 != 0) {
        return nullptr;
    }
    const size_t half_bytes = half_bits / 8;

    auto half_shape = shape;
    half_shape[1] = rows;
    ov::Tensor tensor(type, half_shape);
    const auto* src = static_cast<const uint8_t*>(constant.get_data_ptr());
    auto* dst = static_cast<uint8_t*>(tensor.data());
    for (size_t expert = 0; expert < experts; ++expert) {
        std::memcpy(dst + expert * half_bytes, src + (2 * expert + (second ? 1 : 0)) * half_bytes, half_bytes);
    }
    return std::make_shared<v0::Constant>(tensor);
}

// moe_3gemm batched GEMV (decode) kernel limits, see check_gemv_shape in moe_3gemm_swiglu_opt.cpp. The 3 bit weights decode on other kernels.
bool is_supported_gemv_shape(size_t hidden_size, size_t inter_size, size_t gate_up_group_size, size_t down_group_size, size_t subgroup_size) {
    constexpr size_t n_align = 4 * 8;  // N_BLOCK * SUBGROUP_NUM
    const size_t chunk = std::min({gate_up_group_size, down_group_size, size_t{128}});
    const size_t lanes = chunk / subgroup_size;
    return chunk % subgroup_size == 0 && (lanes == 2 || lanes == 4 || lanes == 8) && gate_up_group_size % chunk == 0 && down_group_size % chunk == 0 &&
           hidden_size % chunk == 0 && inter_size % chunk == 0 && hidden_size % n_align == 0 && inter_size % n_align == 0;
}

}  // namespace

FuseGroupedMatMulMoE::FuseGroupedMatMulMoE(const std::vector<ov::element::Type>& supported_activation_types, size_t subgroup_size) {
    // The moe_3gemm kernels take 4 and 8 bit weights, and 3 bit ones that run on the oneDNN grouped GEMM
    const auto weights_type = type_matches_any({ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8, ov::element::u3});

    // The names of the dimensions bind across the pattern: T tokens, K top_k, H hidden size, E experts, N gate_up size (2 * I), I intermediate size,
    // G1 and G2 quantization groups of gate_up and down. SymbolicPropagation must run before the pass for dynamic T.
    auto topk_ids_m = any_input(has_static_dim(1) && shape_matches("T, K"));
    auto sort_m = wrap_type_strict_index<ov::intel_gpu::op::MoEExpertSort>({topk_ids_m});
    // Converts that FuseMoEExpertSort leaves between the sort and its users (its i32 outputs replace i64 ones)
    auto converted = [](const Output<Node>& output) {
        return optional<v0::Convert>({optional<v0::Convert>({output})});
    };
    auto token_m = converted(sort_m->output(0));
    auto offsets_m = converted(sort_m->output(1));
    auto row_lut_m = converted(sort_m->output(2));

    // Weights, scales and zero points of a projection with the quantization groups `groups`. A scalar zero point is shared by all the weights (u3).
    auto compressed_gmm =
        [&](const Output<Node>& input, const std::string& out_dim, const std::string& in_dim, const std::string& groups, auto& w_m, auto& scale_m, auto& zp_m) {
            const auto scale_shape = "E, " + out_dim + ", " + groups;
            w_m = wrap_type<v0::Constant>(has_static_shape() && weights_type && shape_matches("E, " + out_dim + ", " + in_dim));
            scale_m = wrap_type<v0::Constant>(has_static_shape() && shape_matches(scale_shape));
            zp_m = wrap_type<v0::Constant>(has_static_shape() && (shape_matches(scale_shape) || shape_matches("1, 1, 1")));
            return wrap_type<GroupedMatMulCompressed>({input, w_m, offsets_m, scale_m, zp_m}) |
                   wrap_type<GroupedMatMulCompressed>({input, w_m, offsets_m, scale_m});
        };

    // gate_up projection of the sorted rows
    auto hidden_m = any_input(has_static_dim(1) && shape_matches("T, H") && type_matches_any(supported_activation_types));
    auto rows_m = wrap_type<v7::Gather, v8::Gather>({hidden_m, token_m, 0}, {{"batch_dims", 0}});
    std::shared_ptr<Node> gate_up_w_m, gate_up_scale_m, gate_up_zp_m;
    auto gate_up_m = compressed_gmm(rows_m, "N", "H", "G1", gate_up_w_m, gate_up_scale_m, gate_up_zp_m);

    // GLU: the activation of the first half multiplies the second half. The split lengths come from a shape subgraph that is not folded yet,
    // so the halves are checked by their shapes in the callback.
    auto split_axis_m = wrap_type<v0::Constant>(value_matches("1") || value_matches("-1"));
    auto split_m = wrap_type_strict_index<v1::VariadicSplit>({gate_up_m, split_axis_m, any_input()});
    auto swish_beta_m = wrap_type<v0::Constant>(rank_equals(0));
    auto activation_m =
        wrap_type<v4::Swish>({split_m->output(0)}) | wrap_type<v4::Swish>({split_m->output(0), swish_beta_m}) | wrap_type<v7::Gelu>({split_m->output(0)});
    auto glu_m = wrap_type<v1::Multiply>({activation_m, split_m->output(1)});

    // down projection and the weighted sum over the top-k rows of a token
    std::shared_ptr<Node> down_w_m, down_scale_m, down_zp_m;
    auto down_m = compressed_gmm(glu_m, "H", "I", "G2", down_w_m, down_scale_m, down_zp_m);
    auto routing_weights_m = any_input(shape_matches("T, K"));
    auto combine_m = wrap_type<ov::intel_gpu::op::MoEScatterReduce>({down_m, routing_weights_m, row_lut_m});

    // There are no consumer count predicates: only the output of the combine is replaced, so another consumer of an intermediate result
    // just keeps that part of the block alive.
    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto combine = pattern_map.at(combine_m).get_node_shared_ptr();
        if (transformation_callback(combine)) {
            return false;
        }
        const auto& symbols = m.get_symbols();
        const auto sort = ov::as_type_ptr<ov::intel_gpu::op::MoEExpertSort>(m.get_pattern_map().at(sort_m));
        const auto split = ov::as_type_ptr<v1::VariadicSplit>(m.get_pattern_map().at(split_m));
        OPENVINO_ASSERT(sort && split, "FuseGroupedMatMulMoE: unexpected node types of the matched MoEExpertSort and VariadicSplit");
        const auto topk_ids = pattern_map.at(topk_ids_m);
        const auto hidden = pattern_map.at(hidden_m);
        const auto routing_weights = pattern_map.at(routing_weights_m);

        auto get_constant = [&pattern_map](const std::shared_ptr<Node>& pattern) {
            return ov::as_type_ptr<v0::Constant>(pattern_map.at(pattern).get_node_shared_ptr());
        };
        auto get_optional_constant = [&](const std::shared_ptr<Node>& pattern) {
            return pattern_map.count(pattern) ? get_constant(pattern) : nullptr;
        };
        const Projection gate_up{get_constant(gate_up_w_m), get_constant(gate_up_scale_m), get_optional_constant(gate_up_zp_m)};
        const Projection down{get_constant(down_w_m), get_constant(down_scale_m), get_optional_constant(down_zp_m)};

        const auto num_experts = static_cast<size_t>(symbols.at("E").i());
        const auto hidden_size = static_cast<size_t>(symbols.at("H").i());
        const auto gate_up_size = static_cast<size_t>(symbols.at("N").i());
        const auto inter_size = static_cast<size_t>(symbols.at("I").i());
        const auto gate_up_groups = static_cast<size_t>(symbols.at("G1").i());
        const auto down_groups = static_cast<size_t>(symbols.at("G2").i());

        // The conditions below relate the matched nodes to each other, which the predicates of a single node cannot express
        if (num_experts != sort->get_num_experts() || gate_up_size != 2 * inter_size) {
            return false;
        }
        // Plain chunk(2) along the last axis: [gate | up] of I columns each
        const auto& gate_shape = split->get_output_partial_shape(0);
        const auto& up_shape = split->get_output_partial_shape(1);
        if (split->get_output_size() != 2 || gate_shape[1] != ov::Dimension(inter_size) || up_shape[1] != ov::Dimension(inter_size)) {
            return false;
        }
        // One type of the weights and a zero point for all of them or for none: MOECompressed takes a single config for the three GEMMs
        const auto type = gate_up.weights->get_element_type();
        if (down.weights->get_element_type() != type) {
            return false;
        }
        // One group size for the three GEMMs, MOECompressed has a single one
        const auto group_size = ov::op::util::get_moe_group_size({{hidden_size, gate_up_groups}, {inter_size, down_groups}});
        if (!group_size) {
            return false;
        }
        const bool per_channel = *group_size == std::numeric_limits<size_t>::max();
        const size_t gate_up_group_size = per_channel ? hidden_size : *group_size;
        const size_t down_group_size = per_channel ? inter_size : *group_size;
        if (type != ov::element::u3 && !is_supported_gemv_shape(hidden_size, inter_size, gate_up_group_size, down_group_size, subgroup_size)) {
            return false;
        }

        const auto activation = ov::op::util::get_moe_gate_activation(pattern_map.at(activation_m).get_node_shared_ptr());
        if (!activation) {
            return false;
        }

        // gate_up -> gate and up
        const auto gate_w = slice_half(*gate_up.weights, false);
        const auto up_w = slice_half(*gate_up.weights, true);
        const auto gate_scale = slice_half(*gate_up.scale, false);
        const auto up_scale = slice_half(*gate_up.scale, true);
        if (!gate_w || !up_w || !gate_scale || !up_scale) {
            return false;
        }
        // The zero point of gate_up is split like the weights, a scalar one (u3) is shared by gate and up
        ov::Output<ov::Node> gate_zp;
        ov::Output<ov::Node> up_zp;
        if (gate_up.zero_point) {
            if (ov::shape_size(gate_up.zero_point->get_shape()) == 1) {
                gate_zp = up_zp = gate_up.zero_point->output(0);
            } else {
                const auto gate_zp_half = slice_half(*gate_up.zero_point, false);
                const auto up_zp_half = slice_half(*gate_up.zero_point, true);
                if (!gate_zp_half || !up_zp_half) {
                    return false;
                }
                gate_zp = gate_zp_half->output(0);
                up_zp = up_zp_half->output(0);
            }
        }
        ov::Output<ov::Node> down_zp;
        if (down.zero_point) {
            down_zp = down.zero_point->output(0);
        }

        auto moe = ov::op::util::make_gemm3_moe_compressed(hidden,
                                                           routing_weights,
                                                           topk_ids,
                                                           {gate_w->output(0), gate_scale->output(0), gate_zp},
                                                           {up_w->output(0), up_scale->output(0), up_zp},
                                                           {down.weights->output(0), down.scale->output(0), down_zp},
                                                           *activation,
                                                           false);
        if (!moe) {
            return false;
        }

        // MOECompressed computes in f16
        std::shared_ptr<ov::Node> replacement = moe;
        if (moe->get_output_element_type(0) != combine->get_output_element_type(0)) {
            moe->set_friendly_name(combine->get_friendly_name() + "/MOECompressed");
            replacement = std::make_shared<v0::Convert>(moe, combine->get_output_element_type(0));
        }
        replacement->set_friendly_name(combine->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), {moe, replacement});
        ov::replace_node(combine, replacement);
        return true;
    };

    auto m = std::make_shared<Matcher>(combine_m, "FuseGroupedMatMulMoE");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
