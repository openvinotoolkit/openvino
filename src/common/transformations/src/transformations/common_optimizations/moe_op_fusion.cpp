// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/moe_op_fusion.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/element_type.hpp"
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
#include "transformations/utils/moe_compressed_utils.hpp"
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

Convert3GatherMatmulMoeBlockToMoeOp::Convert3GatherMatmulMoeBlockToMoeOp(size_t group_size_alignment) {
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
        const auto activation = ov::op::util::get_moe_gate_activation(pm.at(swish_m).get_node_shared_ptr());
        if (!activation) {
            return false;
        }
        const float expert_beta = activation->beta;
        const auto activation_type = activation->type;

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
            const std::array<ov::Output<ov::Node>, 3> weights{gate_w, up_w, down_w};
            const std::array<ov::Output<ov::Node>, 3> scales{pm.at(gate_scale_m),
                                                             pm.at(up_scale_m),
                                                             pm.at(down_scale_m)};
            const std::array<ov::Output<ov::Node>, 3> zero_points{pm.at(gate_zp_m), pm.at(up_zp_m), pm.at(down_zp_m)};
            const auto symmetric = [](const ov::Output<ov::Node>& zp) {
                return zp.get_element_type() == ov::element::dynamic;
            };
            const auto is_signed = [](const ov::Output<ov::Node>& w) {
                return w.get_element_type() == ov::element::i8 || w.get_element_type() == ov::element::i4;
            };
            const bool any_u3 = std::any_of(weights.begin(), weights.end(), [](const ov::Output<ov::Node>& w) {
                return w.get_element_type() == ov::element::u3;
            });
            const auto group_size =
                ov::op::util::get_moe_group_size({{ov::op::util::get_moe_weight_k(weights[0].get_shape()),
                                                   ov::op::util::get_moe_scale_groups(scales[0].get_shape())},
                                                  {ov::op::util::get_moe_weight_k(weights[1].get_shape()),
                                                   ov::op::util::get_moe_scale_groups(scales[1].get_shape())},
                                                  {ov::op::util::get_moe_weight_k(weights[2].get_shape()),
                                                   ov::op::util::get_moe_scale_groups(scales[2].get_shape())}});
            if (!group_size ||
                (*group_size != std::numeric_limits<size_t>::max() && *group_size % group_size_alignment != 0))
                return false;
            for (size_t i = 1; i < weights.size(); ++i) {
                // Gate and up share a kernel; down may differ in signedness and zero point, except for u3
                const bool must_match = i == 1 || any_u3;
                if (must_match && (is_signed(weights[i]) != is_signed(weights[0]) ||
                                   symmetric(zero_points[i]) != symmetric(zero_points[0])))
                    return false;
            }

            // MOECompressed takes the weights, scales and zero points of the three projections (12 inputs)
            const auto moe_compressed = ov::op::util::make_gemm3_moe_compressed(hidden_states,
                                                                                routing,
                                                                                topk_indices,
                                                                                {gate_w, scales[0], zero_points[0]},
                                                                                {up_w, scales[1], zero_points[1]},
                                                                                {down_w, scales[2], zero_points[2]},
                                                                                *activation,
                                                                                has_batch_dim);
            if (!moe_compressed) {
                return false;
            }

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
    auto add1_m = pattern::wrap_type<v1::Add>({clamp_m, pattern::wrap_const()});

    auto slice2_m = pattern::wrap_type<v8::Slice>(
        {bgm_gate_up_m, pattern::any_input(), pattern::any_input(), pattern::any_input(), pattern::any_input()});
    auto minimum1_m = pattern::wrap_type<v1::Minimum>({slice2_m, pattern::wrap_const()});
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

        // Extract expert_beta from Swish beta
        auto swish_beta_const = ov::as_type_ptr<v0::Constant>(pm.at(swish_beta_m).get_node_shared_ptr());
        float expert_beta = swish_beta_const->cast_vector<float>()[0];

        // Extract expert_alpha from Clamp max
        auto clamp_node = pm.at(clamp_m).get_node_shared_ptr();
        auto clamp_op = ov::as_type_ptr<v0::Clamp>(clamp_node);
        OPENVINO_ASSERT(clamp_op, "Unexpected node type matched for clamp: ", *clamp_node);
        float expert_alpha = static_cast<float>(clamp_op->get_max());

        // gate_idx = start of the swish (slice2) lane on the step-2 axis.
        auto slice2_node = pm.at(slice2_m).get_node_shared_ptr();
        auto slice2_start_c = ov::as_type_ptr<v0::Constant>(slice2_node->input_value(1).get_node_shared_ptr());
        auto slice2_step_c = ov::as_type_ptr<v0::Constant>(slice2_node->input_value(3).get_node_shared_ptr());
        if (!slice2_start_c || !slice2_step_c) {
            return false;
        }
        const auto starts = slice2_start_c->cast_vector<int64_t>();
        const auto steps = slice2_step_c->cast_vector<int64_t>();
        if (starts.size() != steps.size()) {
            return false;
        }
        size_t gate_idx = 0;
        for (size_t i = 0; i < steps.size(); ++i) {
            if (steps[i] == 2) {
                gate_idx = static_cast<size_t>(starts[i]);
                break;
            }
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
            const size_t hidden = ov::op::util::get_moe_weight_k(weight_shape);

            auto topk_indices_shape = topk_indices.get_partial_shape();
            auto topk_rank = topk_indices_shape.rank().get_length();
            OPENVINO_ASSERT(topk_indices_shape[topk_rank - 1].is_static(),
                            "K dimension in moe topk_indices input should be static.");

            const auto group_size_opt = ov::op::util::get_moe_group_size(
                {{ov::op::util::get_moe_weight_k(pm.at(down_w_m).get_shape()),
                  ov::op::util::get_moe_scale_groups(pm.at(down_scale_m).get_shape())}});
            if (!group_size_opt) {
                return false;
            }
            const size_t group_size = *group_size_opt;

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
