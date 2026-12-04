// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_power_half_to_sqrt.hpp"

#include <cmath>
#include <memory>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

bool is_standard_float(const ov::element::Type& et) {
    return et.is_real() && !et.is_quantized();
}

template <typename ValuePred>
bool is_single_standard_float_const(const ov::Output<ov::Node>& output, ValuePred&& pred) {
    const auto const_node = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    if (!const_node || !is_standard_float(const_node->get_element_type()) ||
        !ov::op::util::is_scalar_or_single_elem_constant(const_node)) {
        return false;
    }
    return pred(const_node->cast_vector<double>()[0]);
}

}  // namespace

ConvertPowerHalfToSqrt::ConvertPowerHalfToSqrt() {
    using namespace ov::pass::pattern;

    const auto standard_float_pred = [](const ov::Output<ov::Node>& output) {
        return is_standard_float(output.get_element_type());
    };

    // Match only non-negative normalization variance inputs (ReduceMean/ReduceSum of squared values with optional
    // non-negative Add/Maximum eps and optional Reshape) so Power(-0.0, 0.5) == +0.0 and Power(-inf, 0.5) == +inf
    // are never altered on arbitrary tensors.
    auto base = any_input(standard_float_pred);
    auto const_two = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return is_single_standard_float_const(output, [](double val) {
            return val == 2.0;
        });
    });
    auto opt_convert_two = optional<ov::op::v0::Convert>({const_two}, standard_float_pred);
    auto pow_sq = wrap_type<ov::op::v1::Power>({base, opt_convert_two}, standard_float_pred);
    auto mul_sq = wrap_type<ov::op::v1::Multiply>({base, base}, standard_float_pred);
    std::shared_ptr<ov::Node> sq = std::make_shared<ov::pass::pattern::op::Or>(ov::OutputVector{pow_sq, mul_sq});

    auto reduced = wrap_type<ov::op::v1::ReduceMean, ov::op::v1::ReduceSum>({sq, any_input()}, standard_float_pred);

    auto const_eps = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return is_single_standard_float_const(output, [](double val) {
            return std::isfinite(val) && val >= 0.0 && !std::signbit(val);
        });
    });
    auto opt_convert_eps = optional<ov::op::v0::Convert>({const_eps}, standard_float_pred);
    auto add_or_max_eps = optional<ov::op::v1::Add, ov::op::v1::Maximum>({reduced, opt_convert_eps}, standard_float_pred);
    auto variance = optional<ov::op::v1::Reshape>({add_or_max_eps, any_input()}, standard_float_pred);

    auto const_half = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return is_single_standard_float_const(output, [](double val) {
            return val == 0.5;
        });
    });
    auto opt_convert_half = optional<ov::op::v0::Convert>({const_half}, standard_float_pred);
    auto power = wrap_type<ov::op::v1::Power>({variance, opt_convert_half}, [](const ov::Output<ov::Node>& output) {
        const auto* node = output.get_node();
        if (output.get_element_type() != node->get_input_element_type(0)) {
            return false;
        }
        const auto& in0_shape = node->get_input_partial_shape(0);
        const auto& in1_shape = node->get_input_partial_shape(1);
        const auto& out_shape = output.get_partial_shape();
        if (in1_shape.rank().is_dynamic()) {
            return false;
        }
        return in1_shape.rank().get_length() == 0 ||
               (in0_shape.rank().is_static() && out_shape.rank().is_static() && in0_shape == out_shape);
    });

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto power_node = m.get_match_root();
        if (transformation_callback(power_node)) {
            return false;
        }

        const auto& pattern_map = m.get_pattern_value_map();
        ov::NodeVector from_nodes{power_node};
        if (pattern_map.count(opt_convert_half) != 0U) {
            from_nodes.push_back(pattern_map.at(opt_convert_half).get_node_shared_ptr());
        }
        if (pattern_map.count(const_half) != 0U) {
            from_nodes.push_back(pattern_map.at(const_half).get_node_shared_ptr());
        }

        auto sqrt_node = std::make_shared<ov::op::v0::Sqrt>(power_node->input_value(0));
        sqrt_node->set_friendly_name(power_node->get_friendly_name());
        ov::copy_runtime_info(from_nodes, sqrt_node);
        ov::replace_node(power_node, sqrt_node);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(power, "ConvertPowerHalfToSqrt"), callback);
}

}  // namespace ov::intel_gpu
