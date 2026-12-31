// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scaled_glu_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "intel_gpu/op/swiglu_with_clamp.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

ScaledGLUFusion::ScaledGLUFusion() {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;
    using GLU = ov::op::internal::GLU;

    // Only a split of the last axis of an up to 5D tensor into two equal halves, as ov::pass::GLUFusion. A half of 2
    // would select the alternating gate/up layout of the swiglu kernel, so it is left as is.
    auto split_in_halves = [](const ov::Output<ov::Node>& output) {
        auto* const split = output.get_node();
        const auto& in_ps = split->get_input_partial_shape(0);
        const auto split_lengths = ov::as_type_ptr<ov::op::v0::Constant>(split->get_input_node_shared_ptr(2));
        if (split->get_output_size() != 2 || !split_lengths || in_ps.rank().is_dynamic() || in_ps.size() > 5) {
            return false;
        }
        const auto last_dim = static_cast<int64_t>(in_ps.size()) - 1;
        const auto axis = split->get_input_node_shared_ptr(1);
        if ((!ov::op::util::has_constant_value<int64_t>(axis, -1) && !ov::op::util::has_constant_value<int64_t>(axis, last_dim)) ||
            in_ps[last_dim].is_dynamic()) {
            return false;
        }
        const auto half = in_ps[last_dim].get_length() / 2;
        return in_ps[last_dim].get_length() == 2 * half && half != 2 && split_lengths->cast_vector<int64_t>()[0] == half;
    };
    // The swiglu kernel applies SCALE_FACTOR only when it is positive.
    auto positive_scalar = [](const ov::Output<ov::Node>& output) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
        if (!constant || ov::shape_size(constant->get_shape()) != 1) {
            return false;
        }
        const auto value = constant->cast_vector<float>()[0];
        return std::isfinite(value) && value > 0.0F;
    };
    // A scale of a higher rank broadcasts the gate to that rank, so the swiglu would get another shape without it.
    auto keeps_rank = [](const ov::Output<ov::Node>& output) {
        const auto rank = output.get_partial_shape().rank();
        const auto inputs = output.get_node()->input_values();
        return rank.is_static() && std::all_of(inputs.begin(), inputs.end(), [&rank](const ov::Output<ov::Node>& input) {
                   return ov::is_type<ov::op::v0::Constant>(input.get_node()) || input.get_partial_shape().rank() == rank;
               });
    };

    // Only f16 data and an f16 scale, as ActivationsScaling leaves them: the swiglu kernels compute scale * up in FP32,
    // which f16 values and an f16 scale cannot overflow. f32 data, even converted from f16, has an f32 scale, and a
    // TypeRelaxed Multiply can take an f32 scale for f16 data.
    auto data_m = any_input(type_matches(ov::element::f16));
    auto axis_m = wrap_type<ov::op::v0::Constant>();
    auto split_lengths_m = wrap_type<ov::op::v0::Constant>();
    auto split_m = wrap_type<ov::op::v1::VariadicSplit>({data_m, axis_m, split_lengths_m}, split_in_halves);
    split_m->set_output_size(2);

    auto scale_m = wrap_type<ov::op::v0::Constant>(type_matches(ov::element::f16) && positive_scalar);
    auto gate_scale_m = wrap_type<ov::op::v1::Multiply>({split_m->output(0), scale_m}, keeps_rank);
    auto swish_m = wrap_type<ov::op::v4::Swish>({gate_scale_m});
    auto gelu_m = wrap_type<ov::op::v7::Gelu>({gate_scale_m});
    auto mul_m = wrap_type<ov::op::v1::Multiply>({swish_m | gelu_m, split_m->output(1)});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto mul = m.get_match_root();
        if (transformation_callback(mul)) {
            return false;
        }

        const auto split = pattern_map.at(split_m).get_node_shared_ptr();
        // The pattern does not bind the split output indices, so find which output feeds the gate and the up input.
        auto split_output_index = [&split](const std::shared_ptr<ov::Node>& node) -> std::optional<size_t> {
            for (const auto& input : node->input_values()) {
                if (input.get_node() == split.get()) {
                    return input.get_index();
                }
            }
            return std::nullopt;
        };
        const auto gate_idx = split_output_index(pattern_map.at(gate_scale_m).get_node_shared_ptr());
        const auto up_idx = split_output_index(mul);
        if (!gate_idx || !up_idx || *gate_idx == *up_idx) {
            return false;
        }

        GLU::GluType glu_type = GLU::GluType::Swish;
        if (pattern_map.count(gelu_m)) {
            const auto gelu = ov::as_type_ptr<ov::op::v7::Gelu>(pattern_map.at(gelu_m).get_node_shared_ptr());
            glu_type = gelu->get_approximation_mode() == ov::op::GeluApproximationMode::ERF ? GLU::GluType::Gelu : GLU::GluType::Gelu_Tanh;
        }

        const auto& data = pattern_map.at(data_m);
        const auto last_dim = static_cast<int64_t>(data.get_partial_shape().size()) - 1;
        const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(scale_m).get_node_shared_ptr())->cast_vector<float>()[0];
        // The kernel computes act(scale * gate) * (scale * up) / scale = act(scale * gate) * up.
        auto glu = std::make_shared<op::SwiGluWithClamp>(data,
                                                         last_dim,
                                                         data.get_partial_shape()[last_dim].get_length() / 2,
                                                         glu_type,
                                                         *gate_idx,
                                                         std::numeric_limits<float>::lowest(),
                                                         std::numeric_limits<float>::max(),
                                                         1.0F,
                                                         0.0F,
                                                         mul->get_output_element_type(0),
                                                         scale);
        glu->set_friendly_name(mul->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), glu);
        ov::replace_node(mul, glu);
        return true;
    };

    auto m = std::make_shared<Matcher>(mul_m, "ScaledGLUFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
