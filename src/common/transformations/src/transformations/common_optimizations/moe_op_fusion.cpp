// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/moe_op_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::pass {

using ov::op::internal::GatherMatmul;
using ov::op::internal::GatherMatmulCompressed;
using ov::op::internal::MOECompressed;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace v7 = ov::op::v7;
namespace v8 = ov::op::v8;

// Logical K from a weight shape: rank-3 [E, ofm, K] or rank-4 [E, ofm, G, GS].
static size_t weight_logical_K(const ov::Shape& shape) {
    OPENVINO_ASSERT(shape.size() == 3 || shape.size() == 4, "MOE weight must be rank 3 or 4, got rank ", shape.size());
    return shape.size() == 4 ? shape[2] * shape[3] : shape[2];
}

static std::optional<double> get_uniform_finite_constant(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<v0::Constant>(output.get_node_shared_ptr());
    if (!constant) {
        return std::nullopt;
    }
    const auto values = constant->cast_vector<double>();
    if (values.empty() || !std::isfinite(values.front()) ||
        !std::all_of(values.begin(), values.end(), [&](double value) {
            return value == values.front();
        })) {
        return std::nullopt;
    }
    return values.front();
}

static std::optional<size_t> get_interleaved_lane(const std::shared_ptr<ov::Node>& node) {
    auto slice = ov::as_type_ptr<v8::Slice>(node);
    if (slice == nullptr) {
        return std::nullopt;
    }

    auto starts_node = ov::as_type_ptr<v0::Constant>(slice->input_value(1).get_node_shared_ptr());
    auto stops_node = ov::as_type_ptr<v0::Constant>(slice->input_value(2).get_node_shared_ptr());
    auto steps_node = ov::as_type_ptr<v0::Constant>(slice->input_value(3).get_node_shared_ptr());
    auto axes_node = ov::as_type_ptr<v0::Constant>(slice->input_value(4).get_node_shared_ptr());
    if (starts_node == nullptr || stops_node == nullptr || steps_node == nullptr || axes_node == nullptr) {
        return std::nullopt;
    }

    const auto starts = starts_node->cast_vector<int64_t>();
    const auto stops = stops_node->cast_vector<int64_t>();
    const auto steps = steps_node->cast_vector<int64_t>();
    const auto axes = axes_node->cast_vector<int64_t>();
    if (starts.size() != stops.size() || starts.size() != steps.size() || starts.size() != axes.size()) {
        return std::nullopt;
    }

    const auto& input_shape = slice->get_input_partial_shape(0);
    const auto rank = input_shape.rank();
    if (rank.is_dynamic() || rank.get_length() != 3 || input_shape[2].is_dynamic() ||
        input_shape[2].get_length() % 2 != 0) {
        return std::nullopt;
    }

    std::vector<bool> seen_axes(3, false);
    std::optional<size_t> lane;
    for (size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] < -rank.get_length() || axes[i] >= rank.get_length()) {
            return std::nullopt;
        }
        const auto axis = ov::util::normalize_axis(axes[i], rank.get_length());
        if (seen_axes[axis]) {
            return std::nullopt;
        }
        seen_axes[axis] = true;
        const auto max_length = input_shape[axis].get_max_length();
        if (stops[i] < 0 ||
            (max_length < 0 ? stops[i] != std::numeric_limits<int64_t>::max() : stops[i] < max_length)) {
            return std::nullopt;
        }
        if (axis != 2) {
            if (starts[i] != 0 || steps[i] != 1) {
                return std::nullopt;
            }
            continue;
        }
        if (lane.has_value() || steps[i] != 2 || starts[i] < 0 || starts[i] > 1) {
            return std::nullopt;
        }
        lane = static_cast<size_t>(starts[i]);
    }
    return lane;
}

static bool get_interleaved_gate_idx(const std::shared_ptr<ov::Node>& clamped_slice,
                                     const std::shared_ptr<ov::Node>& swish_slice,
                                     size_t& gate_idx) {
    const auto clamped_lane = get_interleaved_lane(clamped_slice);
    const auto swish_lane = get_interleaved_lane(swish_slice);
    if (!clamped_lane.has_value() || !swish_lane.has_value() || *clamped_lane == *swish_lane) {
        return false;
    }
    gate_idx = *swish_lane;
    return true;
}

Convert3GatherMatmulMoeBlockToMoeOp::Convert3GatherMatmulMoeBlockToMoeOp() {
    MATCHER_SCOPE(Convert3GatherMatmulMoeBlockToMoeOp);

    auto hidden_states_m = pattern::any_input(pattern::rank_equals(2) || pattern::rank_equals(3));
    auto hidden_state_reshape = pattern::optional<v1::Reshape>({hidden_states_m, pattern::any_input()});
    auto unsqueeze_m = pattern::wrap_type<v0::Unsqueeze>({hidden_state_reshape, pattern::any_input()});

    auto gate_w_m = pattern::any_input();
    auto topk_indices_m = pattern::any_input();

    // Plain BGM (4 inputs: A, B, indices, bias)
    auto bgm_gate_4_m = pattern::wrap_type<GatherMatmul>({unsqueeze_m, gate_w_m, topk_indices_m, pattern::any_input()});
    // Compressed BGM (6 inputs: A, B, indices, bias, scale, zp)
    auto gate_scale_m = pattern::any_input();
    auto gate_zp_m = pattern::any_input();
    auto bgm_gate_6_m = pattern::wrap_type<GatherMatmulCompressed>(
        {unsqueeze_m, gate_w_m, topk_indices_m, pattern::any_input(), gate_scale_m, gate_zp_m});
    // Or-pattern
    auto bgm_gate_m = bgm_gate_4_m | bgm_gate_6_m;

    // Gate activation: Swish (SwiGLU) or Gelu (GeGLU) with TANH or ERF approximation.
    auto swish_m = pattern::wrap_type<v4::Swish, v7::Gelu>({bgm_gate_m});

    auto up_w_m = pattern::any_input();
    auto bgm_up_4_m = pattern::wrap_type<GatherMatmul>({unsqueeze_m, up_w_m, topk_indices_m, pattern::any_input()});
    auto up_scale_m = pattern::any_input();
    auto up_zp_m = pattern::any_input();
    auto bgm_up_6_m = pattern::wrap_type<GatherMatmulCompressed>(
        {unsqueeze_m, up_w_m, topk_indices_m, pattern::any_input(), up_scale_m, up_zp_m});
    auto bgm_up_m = bgm_up_4_m | bgm_up_6_m;

    auto swiglu_m = pattern::wrap_type<v1::Multiply>({swish_m, bgm_up_m});

    auto down_w_m = pattern::any_input();
    auto bgm_down_4_m = pattern::wrap_type<GatherMatmul>({swiglu_m, down_w_m, topk_indices_m, pattern::any_input()});
    auto down_scale_m = pattern::any_input();
    auto down_zp_m = pattern::any_input();
    auto bgm_down_6_m = pattern::wrap_type<GatherMatmulCompressed>(
        {swiglu_m, down_w_m, topk_indices_m, pattern::any_input(), down_scale_m, down_zp_m});
    auto bgm_down_m = bgm_down_4_m | bgm_down_6_m;

    auto routing_m = pattern::any_input();
    auto routing_slice_m = pattern::optional<v8::Slice>(
        {routing_m, pattern::any_input(), pattern::any_input(), pattern::any_input(), pattern::any_input()});
    auto routing_transpose_m = pattern::wrap_type<v1::Transpose>({routing_slice_m, pattern::any_input()});
    auto routing_unsqueeze_m = pattern::wrap_type<v0::Unsqueeze>({routing_transpose_m, pattern::any_input()});

    auto final_mul_m = pattern::wrap_type<v1::Multiply>({bgm_down_m, routing_unsqueeze_m}, pattern::consumers_count(1));
    auto reduce_sum_m = pattern::wrap_type<v1::ReduceSum>({final_mul_m, pattern::any_input()}, {{"keep_dims", false}});
    auto end_reshape_shape_m = pattern::any_input();
    auto end_reshape_m = pattern::wrap_type<v1::Reshape>({reduce_sum_m, end_reshape_shape_m});

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        auto& pm = m.get_pattern_value_map();

        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        auto hidden_states = pm.at(hidden_states_m);
        const auto& hidden_states_shape = hidden_states.get_partial_shape();
        const bool has_batch_dim = hidden_states_shape.rank().get_length() == 3 &&
                                   !(hidden_states_shape[1].is_static() && hidden_states_shape[1].get_length() == 1);

        auto routing = pm.at(routing_m);
        auto topk_indices = pm.at(topk_indices_m);
        auto gate_w = pm.at(gate_w_m);
        auto up_w = pm.at(up_w_m);
        auto down_w = pm.at(down_w_m);

        // Extract expert_beta and detect activation type from the matched gate activation node.
        float expert_beta = 1.0f;
        ov::op::internal::MOE::Activation_type activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;
        auto activation_node = pm.at(swish_m).get_node_shared_ptr();

        if (auto swish_op = ov::as_type_ptr<v4::Swish>(activation_node)) {
            if (swish_op->get_input_size() > 1) {
                if (auto beta_const = ov::as_type_ptr<v0::Constant>(swish_op->get_input_node_shared_ptr(1))) {
                    expert_beta = beta_const->cast_vector<float>()[0];
                }
            }
        } else if (auto gelu_op = ov::as_type_ptr<v7::Gelu>(activation_node)) {
            if (gelu_op->get_approximation_mode() == ov::op::GeluApproximationMode::TANH) {
                activation_type = ov::op::internal::MOE::Activation_type::GEGLU_TANH;
            } else if (gelu_op->get_approximation_mode() == ov::op::GeluApproximationMode::ERF) {
                activation_type = ov::op::internal::MOE::Activation_type::GEGLU_ERF;
            } else {
                return false;
            }
        } else {
            OPENVINO_THROW("Unexpected node type matched for gate activation: ", activation_node);
        }

        std::shared_ptr<ov::Node> moe_node;
        const bool is_gate_compressed = pm.count(bgm_gate_6_m);
        const bool is_up_compressed = pm.count(bgm_up_6_m);
        const bool is_down_compressed = pm.count(bgm_down_6_m);

        // Bail out if BGMs are mixed (some compressed, some plain). The current
        // MOE/MOECompressed configs assume all-or-nothing compression.
        if ((is_gate_compressed != is_up_compressed) || (is_gate_compressed != is_down_compressed)) {
            return false;
        }

        const bool is_compressed = is_gate_compressed;

        if (is_compressed) {
            const auto is_zp_supported = [](const ov::Output<ov::Node>& zp, const ov::Output<ov::Node>& weights) {
                // Scalar zero point is supported only for u3 weights in MoE (OneDNN grouped GEMM common zero point).
                // Note: other compressed types usually don't have scalar zero points
                return weights.get_element_type() == ov::element::u3 || ov::shape_size(zp.get_shape()) != 1;
            };
            if (!is_zp_supported(pm.at(gate_zp_m), gate_w) || !is_zp_supported(pm.at(up_zp_m), up_w) ||
                !is_zp_supported(pm.at(down_zp_m), down_w)) {
                return false;
            }

            const auto prepare_zero_point = [](const ov::Output<ov::Node>& zp, const ov::Output<ov::Node>& weights) {
                // Note: OneDNN groupedMM has no u3 zero points: convert them to u8 (as for FullyConnectedCompressed)
                if (weights.get_element_type() != ov::element::u3 || zp.get_element_type() != ov::element::u3) {
                    return zp;
                }
                auto result = ov::op::util::make_try_fold<v0::Convert>(zp, ov::element::u8);
                ov::copy_runtime_info(zp.get_node_shared_ptr(), result);
                return result->output(0);
            };

            // Build MOECompressed with 12 inputs: hidden, routing, topk,
            // gate_w, gate_scale, gate_zp, up_w, up_scale, up_zp, down_w, down_scale, down_zp
            ov::OutputVector moe_inputs = {
                hidden_states,
                routing,
                topk_indices,
                gate_w,
                pm.at(gate_scale_m),
                prepare_zero_point(pm.at(gate_zp_m), gate_w),
                up_w,
                pm.at(up_scale_m),
                prepare_zero_point(pm.at(up_zp_m), up_w),
                down_w,
                pm.at(down_scale_m),
                prepare_zero_point(pm.at(down_zp_m), down_w),
            };

            // Populate compressed config from weight shapes
            auto wei_partial_shape = gate_w.get_partial_shape();
            OPENVINO_ASSERT(wei_partial_shape.is_static(), "MOE weight shape should be static.");
            auto weight_shape = wei_partial_shape.to_shape();

            auto topk_shape = topk_indices.get_partial_shape();
            OPENVINO_ASSERT(topk_shape[1].is_static(), "K dimension in moe topk input should be static.");

            // group_size derived from down-scale; weight_logical_K handles rank-3/4.
            const auto gate_K = weight_logical_K(weight_shape);
            const auto down_K = weight_logical_K(pm.at(down_w_m).get_partial_shape().to_shape());
            const auto down_scale_shape = pm.at(down_scale_m).get_partial_shape().to_shape();
            const size_t down_num_groups = (down_scale_shape.size() >= 3) ? down_scale_shape[2] : 1;
            const size_t group_size =
                (down_num_groups <= 1) ? std::numeric_limits<size_t>::max() : (down_K / down_num_groups);
            // dynamic-typed zp = symmetric placeholder.
            const bool has_zp = pm.at(gate_zp_m).get_element_type() != ov::element::dynamic;

            MOECompressed::Config compressed_config{
                {ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU, 0.0f, expert_beta, 0, activation_type},
                gate_K,
                weight_shape[1],
                weight_shape[0],
                0,  // num_shared_expert
                static_cast<size_t>(topk_shape[1].get_length()),
                group_size,
                has_batch_dim,
                has_zp,
                ov::element::f16,
            };

            auto moe_compressed = std::make_shared<MOECompressed>(moe_inputs, compressed_config);

            // Insert Convert if output type was forced and differs from original
            if (moe_compressed->get_output_element_type(0) != hidden_states.get_element_type()) {
                moe_compressed->set_friendly_name(m.get_match_root()->get_friendly_name() + "/MOECompressed");
                auto convert = std::make_shared<v0::Convert>(moe_compressed, hidden_states.get_element_type());
                convert->set_friendly_name(m.get_match_root()->get_friendly_name());
                ov::copy_runtime_info(m.get_matched_nodes(), {moe_compressed, convert});
                moe_node = convert;
            } else {
                moe_node = moe_compressed;
            }
        } else {
            ov::op::internal::MOE::Config config{ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU,
                                                 0.0f,
                                                 expert_beta,
                                                 0,
                                                 activation_type};
            // Plain MOE with 6 inputs
            ov::OutputVector moe_inputs = {hidden_states, routing, topk_indices, gate_w, up_w, down_w};

            moe_node = std::make_shared<ov::op::internal::MOE>(moe_inputs, config);
        }

        auto replacement = moe_node;
        if (!hidden_states.get_partial_shape().same_scheme(pm.at(end_reshape_m).get_partial_shape())) {
            moe_node->set_friendly_name(m.get_match_root()->get_friendly_name() + "/MOE");
            replacement = pm.at(end_reshape_m)
                              .get_node_shared_ptr()
                              ->clone_with_new_inputs({moe_node, pm.at(end_reshape_shape_m)});
            register_new_node(replacement);
        }
        replacement->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), {moe_node, replacement});
        ov::replace_node(m.get_match_root(), replacement);
        register_new_node(moe_node);
        return true;
    };

    auto matcher = std::make_shared<pattern::Matcher>(end_reshape_m, matcher_name);
    this->register_matcher(matcher, callback);
}

Convert2GatherMatmulMoeBlockToMoeOp::Convert2GatherMatmulMoeBlockToMoeOp() {
    MATCHER_SCOPE(Convert2GatherMatmulMoeBlockToMoeOp);

    auto hidden_states_m = pattern::any_input(pattern::rank_equals(2) || pattern::rank_equals(3));
    auto hidden_state_reshape = pattern::optional<v1::Reshape>({hidden_states_m, pattern::any_input()});
    auto unsqueeze_m = pattern::wrap_type<v0::Unsqueeze>({hidden_state_reshape, pattern::any_input()});

    auto gate_up_w_m = pattern::any_input();
    auto topk_indices_m = pattern::any_input();
    auto gate_up_bias_m = pattern::any_input();

    // Plain BGM (4 inputs)
    auto bgm_gate_up_4_m = pattern::wrap_type<GatherMatmul>({unsqueeze_m, gate_up_w_m, topk_indices_m, gate_up_bias_m});
    // Compressed BGM (6 inputs)
    auto gate_up_scale_m = pattern::any_input();
    auto gate_up_zp_m = pattern::any_input();
    auto bgm_gate_up_6_m = pattern::wrap_type<GatherMatmulCompressed>(
        {unsqueeze_m, gate_up_w_m, topk_indices_m, gate_up_bias_m, gate_up_scale_m, gate_up_zp_m});
    auto bgm_gate_up_m = bgm_gate_up_4_m | bgm_gate_up_6_m;

    // Activation subgraph between gate_up and down BGMs
    auto slice1_m = pattern::wrap_type<v8::Slice>(
        {bgm_gate_up_m, pattern::any_input(), pattern::any_input(), pattern::any_input(), pattern::any_input()});
    auto clamp_m = pattern::wrap_type<v0::Clamp>({slice1_m});
    auto add_const_m = pattern::wrap_const();
    auto add1_m = pattern::wrap_type<v1::Add>({clamp_m, add_const_m});

    auto slice2_m = pattern::wrap_type<v8::Slice>(
        {bgm_gate_up_m, pattern::any_input(), pattern::any_input(), pattern::any_input(), pattern::any_input()});
    auto minimum_const_m = pattern::wrap_const();
    auto minimum1_m = pattern::wrap_type<v1::Minimum>({slice2_m, minimum_const_m});
    auto swish_beta_m = pattern::wrap_const();
    auto swish_m = pattern::wrap_type<v4::Swish>({minimum1_m, swish_beta_m});

    auto multiply2_m = pattern::wrap_type<v1::Multiply>({add1_m, swish_m});

    auto down_w_m = pattern::any_input();
    auto down_bias_m = pattern::any_input();
    // Plain BGM (4 inputs)
    auto bgm_down_4_m = pattern::wrap_type<GatherMatmul>({multiply2_m, down_w_m, topk_indices_m, down_bias_m});
    // Compressed BGM (6 inputs)
    auto down_scale_m = pattern::any_input();
    auto down_zp_m = pattern::any_input();
    auto bgm_down_6_m = pattern::wrap_type<GatherMatmulCompressed>(
        {multiply2_m, down_w_m, topk_indices_m, down_bias_m, down_scale_m, down_zp_m});
    auto bgm_down_m = bgm_down_4_m | bgm_down_6_m;

    // No-op Reshape between Transpose and Unsqueeze remains in the graph because
    // CommonOptimizations run after MoE passes in the GPU pipeline; match it as optional here.
    auto routing_transpose_order_m = pattern::wrap_type<v0::Constant>(pattern::value_matches("1, 0"));
    auto routing_transpose_m = pattern::wrap_type<v1::Transpose>({pattern::any_input(), routing_transpose_order_m});
    auto routing_reshape_m = pattern::optional<v1::Reshape>({routing_transpose_m, pattern::any_input()});
    auto routing_unsqueeze_m = pattern::wrap_type<v0::Unsqueeze>({routing_reshape_m, pattern::any_input()});

    auto final_mul_m = pattern::wrap_type<v1::Multiply>({bgm_down_m, routing_unsqueeze_m});
    auto reduce_sum_m = pattern::wrap_type<v1::ReduceSum>({final_mul_m, pattern::any_input()}, {{"keep_dims", false}});
    auto end_reshape_shape_m = pattern::any_input();
    auto end_reshape_m = pattern::wrap_type<v1::Reshape>({reduce_sum_m, end_reshape_shape_m});

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        auto& pm = m.get_pattern_value_map();

        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        auto hidden_states = pm.at(hidden_states_m);
        const auto& hidden_states_shape = hidden_states.get_partial_shape();
        const bool has_batch_dim = hidden_states_shape.rank().get_length() == 3 &&
                                   !(hidden_states_shape[1].is_static() && hidden_states_shape[1].get_length() == 1);

        // Bypass the [1,0] Transpose: moe_scatter_reduction expects tokens-major routing.
        // Order is enforced by the pattern (value_matches("1, 0")).
        auto routing_transpose_node = pm.at(routing_transpose_m).get_node_shared_ptr();
        ov::Output<ov::Node> routing = routing_transpose_node->input_value(0);
        auto topk_indices = pm.at(topk_indices_m);
        auto gate_up_w = pm.at(gate_up_w_m);
        auto gate_up_bias = pm.at(gate_up_bias_m);
        auto down_w = pm.at(down_w_m);
        auto down_bias = pm.at(down_bias_m);

        auto clamp_node = pm.at(clamp_m).get_node_shared_ptr();
        auto clamp_op = ov::as_type_ptr<v0::Clamp>(clamp_node);
        OPENVINO_ASSERT(clamp_op, "Unexpected node type matched for clamp: ", *clamp_node);
        const auto clamp_min = clamp_op->get_min();
        const auto clamp_max = clamp_op->get_max();
        const auto minimum = get_uniform_finite_constant(pm.at(minimum_const_m));
        const auto offset = get_uniform_finite_constant(pm.at(add_const_m));
        const auto beta = get_uniform_finite_constant(pm.at(swish_beta_m));
        const float expert_alpha = static_cast<float>(clamp_max);
        const float expert_beta = beta ? static_cast<float>(*beta) : 0.0f;
        if (!std::isfinite(clamp_min) || !std::isfinite(clamp_max) || clamp_max < 0.0 || clamp_min != -clamp_max ||
            !std::isfinite(expert_alpha) || static_cast<double>(expert_alpha) != clamp_max || !minimum ||
            *minimum != clamp_max || !offset || *offset != 1.0 || !beta || !std::isfinite(expert_beta) ||
            static_cast<double>(expert_beta) != *beta) {
            return false;
        }

        // MOE only represents interleaved gate/up lanes; contiguous halves cannot be encoded by gate_idx.
        size_t gate_idx = 0;
        if (!get_interleaved_gate_idx(pm.at(slice1_m).get_node_shared_ptr(),
                                      pm.at(slice2_m).get_node_shared_ptr(),
                                      gate_idx)) {
            return false;
        }

        std::shared_ptr<ov::Node> moe_node;

        const bool is_gate_up_compressed = pm.count(bgm_gate_up_6_m) > 0;
        const bool is_down_compressed = pm.count(bgm_down_6_m) > 0;

        // Bail out if BGMs are mixed (some compressed, some plain).
        if (is_gate_up_compressed != is_down_compressed) {
            return false;
        }

        const bool is_compressed = is_gate_up_compressed;
        if (is_compressed) {
            // Build MOECompressed inputs
            // GEMM2 compressed layout: hidden, routing, topk,
            // gate_up_w, gate_up_scale, [gate_up_zp,] gate_up_bias,
            // down_w, down_scale, [down_zp,] down_bias
            ov::OutputVector moe_inputs;
            moe_inputs.push_back(hidden_states);
            moe_inputs.push_back(routing);
            moe_inputs.push_back(topk_indices);

            // Absent zp is represented as Constant(element::dynamic, Shape{0})
            bool has_zp = pm.at(gate_up_zp_m).get_element_type() != ov::element::dynamic;

            // gate_up params
            moe_inputs.push_back(gate_up_w);
            moe_inputs.push_back(pm.at(gate_up_scale_m));
            if (has_zp) {
                moe_inputs.push_back(pm.at(gate_up_zp_m));
            }
            moe_inputs.push_back(gate_up_bias);

            // down params
            moe_inputs.push_back(down_w);
            moe_inputs.push_back(pm.at(down_scale_m));
            if (has_zp) {
                moe_inputs.push_back(pm.at(down_zp_m));
            }
            moe_inputs.push_back(down_bias);

            // Populate compressed config from weight shapes
            auto weight_shape = gate_up_w.get_shape();
            auto scale_shape = pm.at(gate_up_scale_m).get_shape();
            const size_t hidden = weight_logical_K(weight_shape);

            auto topk_indices_shape = topk_indices.get_partial_shape();
            auto topk_rank = topk_indices_shape.rank().get_length();
            OPENVINO_ASSERT(topk_indices_shape[topk_rank - 1].is_static(),
                            "K dimension in moe topk_indices input should be static.");

            // group_size derived from down-scale; weight_logical_K handles rank-3/4.
            const auto down_K = weight_logical_K(pm.at(down_w_m).get_partial_shape().to_shape());
            const auto down_scale_shape = pm.at(down_scale_m).get_partial_shape().to_shape();
            const size_t down_num_groups = (down_scale_shape.size() >= 3) ? down_scale_shape[2] : 1;
            const size_t group_size =
                (down_num_groups <= 1) ? std::numeric_limits<size_t>::max() : (down_K / down_num_groups);

            MOECompressed::Config compressed_config{
                {ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP, expert_alpha, expert_beta, gate_idx},
                hidden,
                weight_shape[1],
                weight_shape[0],
                0,  // num_shared_expert
                static_cast<size_t>(topk_indices_shape[topk_rank - 1].get_length()),
                group_size,
                has_batch_dim,
                has_zp,
                ov::element::dynamic,
            };

            moe_node = std::make_shared<MOECompressed>(moe_inputs, compressed_config);
        } else {
            const ov::op::internal::MOE::Config config{ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP,
                                                       expert_alpha,
                                                       expert_beta,
                                                       gate_idx};
            // Plain MOE with 7 inputs
            const ov::OutputVector moe_inputs =
                {hidden_states, routing, topk_indices, gate_up_w, gate_up_bias, down_w, down_bias};

            moe_node = std::make_shared<ov::op::internal::MOE>(moe_inputs, config);
        }

        auto replacement = moe_node;
        if (!hidden_states.get_partial_shape().same_scheme(pm.at(end_reshape_m).get_partial_shape())) {
            moe_node->set_friendly_name(m.get_match_root()->get_friendly_name() + "/MOE");
            replacement = pm.at(end_reshape_m)
                              .get_node_shared_ptr()
                              ->clone_with_new_inputs({moe_node, pm.at(end_reshape_shape_m)});
            register_new_node(replacement);
        }
        replacement->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), {moe_node, replacement});
        ov::replace_node(m.get_match_root(), replacement);
        register_new_node(moe_node);
        return true;
    };

    auto matcher = std::make_shared<pattern::Matcher>(end_reshape_m, matcher_name);
    this->register_matcher(matcher, callback);
}

}  // namespace ov::pass
