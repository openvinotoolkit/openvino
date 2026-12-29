// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "swiglu_fusion_with_clamp.hpp"

#include "intel_gpu/op/swiglu_with_clamp.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/glu.hpp"
#include "transformations/utils/utils.hpp"

namespace ov {
namespace intel_gpu {
    SwiGluFusionWithClamp::SwiGluFusionWithClamp() {
        using namespace ov::pass::pattern;

        // Detect GLU decomposition pattern
        auto gate_up_matmul_m = wrap_type<ov::op::v0::MatMul>({any_input(), any_input()});
        auto gate_up_add_m = wrap_type<ov::op::v1::Add>({gate_up_matmul_m, any_input()});

        // Branch 1: Slice_1 -> Minimum_1 -> Swish
        auto slice1_start_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice1_end_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice1_axis_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice1_step_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice1_m = wrap_type<ov::op::v8::Slice>({gate_up_add_m, slice1_start_const_m, slice1_end_const_m, slice1_step_const_m, slice1_axis_const_m});
        auto minimum_m = wrap_type<ov::op::v1::Minimum>({slice1_m, wrap_const()});
        auto swish_beta_m = wrap_type<ov::op::v0::Constant>();
        auto swish_m = wrap_type<ov::op::v4::Swish>({minimum_m, swish_beta_m});

        // Branch 2: Slice_2 -> Clamp -> Add_1
        auto slice2_start_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice2_end_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice2_step_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice2_axis_const_m = wrap_type<ov::op::v0::Constant>();
        auto slice2_m = wrap_type<ov::op::v8::Slice>({gate_up_add_m, slice2_start_const_m, slice2_end_const_m, slice2_step_const_m, slice2_axis_const_m});
        auto clamp_m = wrap_type<ov::op::v0::Clamp>({slice2_m});
        auto added_const_m = wrap_type<ov::op::v0::Constant>();
        auto add1_m = wrap_type<ov::op::v1::Add>({clamp_m, added_const_m});

        // Join: Multiply_1
        auto multiply1_m = wrap_type<ov::op::v1::Multiply>({swish_m, add1_m});
        // Down projection
        auto down_proj_matmul_m = wrap_type<ov::op::v0::MatMul>({multiply1_m, any_input()});

        ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
            const auto& pattern_map = m.get_pattern_value_map();
            auto swish_node_ptr = ov::as_type_ptr<ov::op::v4::Swish>(pattern_map.at(swish_m).get_node_shared_ptr());
            auto mul_node_ptr = ov::as_type_ptr<ov::op::v1::Multiply>(pattern_map.at(multiply1_m).get_node_shared_ptr());
            if (!mul_node_ptr || transformation_callback(mul_node_ptr)) {
                return false;
            }

            auto clamp_node = ov::as_type_ptr<ov::op::v0::Clamp>(pattern_map.at(clamp_m).get_node_shared_ptr());
            auto clamp_min_value = static_cast<float>(clamp_node->get_min());
            auto clamp_max_value = static_cast<float>(clamp_node->get_max());

            size_t gate_idx = 0;
            if (ov::is_type<ov::op::v4::Swish>(mul_node_ptr->get_input_node_shared_ptr(1))) {
                gate_idx = 1;
            }

            PartialShape slice1_in_ps;
            if (auto slice1_node_ptr = ov::as_type_ptr<ov::op::v8::Slice>(pattern_map.at(slice1_m).get_node_shared_ptr())) {
                slice1_in_ps = slice1_node_ptr->get_input_partial_shape(0);
            }
            auto last_dim = slice1_in_ps.rank().get_length() - 1;

            auto axis_node_ptr = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(slice1_axis_const_m).get_node_shared_ptr());
            bool valid_axis_const_values = ov::op::util::has_constant_value<int64_t>(axis_node_ptr, -1)
                                            || ov::op::util::has_constant_value<int64_t>(axis_node_ptr, last_dim);
            // only innermost axis supported
            if (!valid_axis_const_values) {
                return false;
            }
            auto axis_dim = axis_node_ptr->cast_vector<int64_t>()[0];

            auto slice1_start_node_ptr = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(slice1_start_const_m).get_node_shared_ptr());
            auto slice1_end_node_ptr = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(slice1_end_const_m).get_node_shared_ptr());
            auto slice1_step_node_ptr = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(slice1_step_const_m).get_node_shared_ptr());
            auto slice_1_start_val = slice1_start_node_ptr->cast_vector<int64_t>()[0];
            auto slice_1_end_val = slice1_end_node_ptr->cast_vector<int64_t>()[0];
            auto slice_1_step_val = slice1_step_node_ptr->cast_vector<int64_t>()[0];
            int64_t glu_stride = slice_1_end_val - slice_1_start_val;
            if (slice_1_step_val == 2) {
                // Alternating
                glu_stride = slice_1_step_val;
            } else if (slice_1_step_val == 1) {
                if (glu_stride != slice1_in_ps[axis_dim].get_length() / 2) {
                    // Allow only case that exactly splits in half along the last dimension
                    return false;
                }
            } else {
                return false;
            }
            if (pattern_map.find(swish_beta_m) == pattern_map.end()) {
                return false;
            }
            auto swish_beta_node_ptr = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(swish_beta_m).get_node_shared_ptr());
            auto swish_beta_val = static_cast<float>(swish_beta_node_ptr->cast_vector<double>()[0]);
            auto add_const_node_ptr = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(added_const_m).get_node_shared_ptr());
            auto added_const_val = static_cast<float>(add_const_node_ptr->cast_vector<double>()[0]);

            auto data_node = pattern_map.at(gate_up_matmul_m);
            auto output_type = m.get_match_root()->get_output_element_type(0);

            auto swiglu = std::make_shared<op::SwiGluWithClamp>(data_node,
                    axis_dim,
                    glu_stride,
                    ov::op::internal::GLU::GluType::Swish,
                    gate_idx,
                    clamp_min_value,
                    clamp_max_value,
                    swish_beta_val,
                    added_const_val,
                    output_type);
            swiglu->set_friendly_name(m.get_match_root()->get_friendly_name());
            ov::copy_runtime_info(m.get_matched_nodes(), swiglu);
            ov::replace_node(m.get_match_root(), swiglu);
            return true;
        };

        auto m = std::make_shared<ov::pass::pattern::Matcher>(down_proj_matmul_m, "SWIGLU_FUSION_WITH_CLAMP");
        this->register_matcher(m, callback);
    }

    AWQGLUFusion::AWQGLUFusion() {
        using namespace ov::pass::pattern;

        auto last_dim_static = [](const ov::Output<ov::Node>& output) {
            const auto& out_ps = output.get_partial_shape();
            return out_ps.rank().is_static() && out_ps.rank().get_length() > 0 && out_ps[out_ps.rank().get_length() - 1].is_static() && out_ps.size() <= 5;
        };

        auto data_m = any_input(last_dim_static);
        auto axis_const_m = wrap_type<ov::op::v0::Constant>();
        auto split_lengths_m = any_input();
        auto variadic_split_m = wrap_type<ov::op::v1::VariadicSplit>({data_m, axis_const_m, split_lengths_m});
        variadic_split_m->set_output_size(2);

        auto swish_1_m = wrap_type<ov::op::v4::Swish>({variadic_split_m->output(0)}, consumers_count(1));
        auto swish_beta_m = wrap_type<ov::op::v0::Constant>();
        auto swish_2_m = wrap_type<ov::op::v4::Swish>({variadic_split_m->output(0), swish_beta_m}, consumers_count(1));
        auto gelu_m = wrap_type<ov::op::v7::Gelu>({variadic_split_m->output(0)}, consumers_count(1));
        auto glu_act_m = std::make_shared<ov::pass::pattern::op::Or>(ov::OutputVector{swish_1_m, swish_2_m, gelu_m});

        auto scale_const_m = std::make_shared<ov::pass::pattern::op::Or>(
            ov::OutputVector{wrap_type<ov::op::v0::Constant>(), wrap_type<ov::op::v0::Convert>({wrap_type<ov::op::v0::Constant>()})});
        auto awq_mul_m = wrap_type<ov::op::v1::Multiply>({glu_act_m, scale_const_m}, consumers_count(1));
        auto root_mul_m = wrap_type<ov::op::v1::Multiply>({awq_mul_m, variadic_split_m->output(1)});

        ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
            const auto& pattern_map = m.get_pattern_value_map();
            auto root_mul = ov::as_type_ptr<ov::op::v1::Multiply>(pattern_map.at(root_mul_m).get_node_shared_ptr());
            if (!root_mul || transformation_callback(root_mul)) {
                return false;
            }
            auto awq_mul = ov::as_type_ptr<ov::op::v1::Multiply>(pattern_map.at(awq_mul_m).get_node_shared_ptr());
            auto variadic_split = ov::as_type_ptr<ov::op::v1::VariadicSplit>(pattern_map.at(variadic_split_m).get_node_shared_ptr());
            if (!awq_mul || !variadic_split || variadic_split->get_output_size() != 2) {
                return false;
            }
            if (awq_mul->get_autob() != ov::op::AutoBroadcastType::NUMPY || root_mul->get_autob() != ov::op::AutoBroadcastType::NUMPY ||
                awq_mul->get_output_target_inputs(0).size() != 1) {
                return false;
            }

            std::shared_ptr<ov::Node> glu_act;
            ov::op::internal::GLU::GluType glu_type = ov::op::internal::GLU::GluType::Swish;
            if (pattern_map.count(swish_1_m) > 0 || pattern_map.count(swish_2_m) > 0) {
                const auto& swish_out = pattern_map.count(swish_1_m) ? pattern_map.at(swish_1_m) : pattern_map.at(swish_2_m);
                auto swish = ov::as_type_ptr<ov::op::v4::Swish>(swish_out.get_node_shared_ptr());
                if (!swish) {
                    return false;
                }
                if (swish->get_input_size() == 2 && !ov::op::util::has_constant_value<float>(swish->get_input_node_shared_ptr(1), 1.0f)) {
                    return false;
                }
                glu_act = swish;
                glu_type = ov::op::internal::GLU::GluType::Swish;
            } else if (pattern_map.count(gelu_m) > 0) {
                auto gelu = ov::as_type_ptr<ov::op::v7::Gelu>(pattern_map.at(gelu_m).get_node_shared_ptr());
                if (!gelu) {
                    return false;
                }
                glu_act = gelu;
                glu_type = (gelu->get_approximation_mode() == ov::op::GeluApproximationMode::ERF) ? ov::op::internal::GLU::GluType::Gelu
                                                                                                  : ov::op::internal::GLU::GluType::Gelu_Tanh;
            } else {
                return false;
            }

            if (glu_act->get_output_target_inputs(0).size() != 1 || glu_act->input_value(0).get_node() != variadic_split.get()) {
                return false;
            }
            const auto output_type = root_mul->get_output_element_type(0);
            if (glu_act->get_output_element_type(0) != output_type || awq_mul->get_output_element_type(0) != output_type) {
                return false;
            }

            const size_t split_to_glu_idx = glu_act->input_value(0).get_index();
            const size_t scale_in_idx = (awq_mul->input_value(0).get_node() == glu_act.get()) ? 1 : 0;
            if (awq_mul->input_value(1 - scale_in_idx).get_node() != glu_act.get()) {
                return false;
            }
            const auto scale_input = awq_mul->input_value(scale_in_idx);

            const size_t split_b_in_idx = (root_mul->input_value(0).get_node() == awq_mul.get()) ? 1 : 0;
            if (root_mul->input_value(1 - split_b_in_idx).get_node() != awq_mul.get()) {
                return false;
            }
            const auto split_b = root_mul->input_value(split_b_in_idx);
            if (split_b.get_node() != variadic_split.get() || split_b.get_index() != (1 - split_to_glu_idx)) {
                return false;
            }

            const auto& in_ps = variadic_split->get_input_partial_shape(0);
            if (!in_ps.rank().is_static()) {
                return false;
            }
            const auto last_dim = in_ps.rank().get_length() - 1;
            if (!in_ps[last_dim].is_static()) {
                return false;
            }
            const auto in_last_len = in_ps[last_dim].get_length();
            if (in_last_len <= 0 || in_last_len % 2 != 0) {
                return false;
            }

            auto axis = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(axis_const_m).get_node_shared_ptr());
            if (!ov::op::util::has_constant_value<int64_t>(axis, -1) && !ov::op::util::has_constant_value<int64_t>(axis, last_dim)) {
                return false;
            }
            const auto axis_value = axis->cast_vector<int64_t>()[0];
            const auto split_length = in_last_len / 2;
            // The GPU SwiGLU kernels read a GLU stride of 2 as alternating (gate, up) pairs, not as two halves.
            if (split_length == 2) {
                return false;
            }

            const auto& out0_ps = variadic_split->get_output_partial_shape(0);
            const auto& out1_ps = variadic_split->get_output_partial_shape(1);
            if (!out0_ps.rank().is_static() || !out1_ps.rank().is_static() || out0_ps.rank() != in_ps.rank() || out1_ps.rank() != in_ps.rank()) {
                return false;
            }
            if (!out0_ps[last_dim].is_static() || !out1_ps[last_dim].is_static() || out0_ps[last_dim].get_length() != split_length ||
                out1_ps[last_dim].get_length() != split_length) {
                return false;
            }
            for (int64_t d = 0; d < last_dim; ++d) {
                if (out0_ps[d] != in_ps[d] || out1_ps[d] != in_ps[d]) {
                    return false;
                }
            }
            if (root_mul->get_output_partial_shape(0) != out0_ps) {
                return false;
            }

            const auto& data = pattern_map.at(data_m);
            auto glu = std::make_shared<ov::op::internal::GLU>(data, axis_value, split_length, glu_type, split_to_glu_idx, output_type);
            glu->set_friendly_name(awq_mul->get_friendly_name() + "/glu");

            auto new_mul = std::make_shared<ov::op::v1::Multiply>(glu, scale_input, root_mul->get_autob());
            new_mul->set_friendly_name(root_mul->get_friendly_name());
            ov::copy_runtime_info(m.get_matched_nodes(), ov::NodeVector{glu, new_mul});
            ov::replace_node(root_mul, new_mul);
            return true;
        };

        auto m = std::make_shared<ov::pass::pattern::Matcher>(root_mul_m, "AWQGLUFusion");
        this->register_matcher(m, callback);
    }

}  // namespace intel_gpu
}  // namespace ov
