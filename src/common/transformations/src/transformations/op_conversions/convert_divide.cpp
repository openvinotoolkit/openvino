// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_divide.hpp"

#include <memory>
#include <numeric>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/util/binary_elementwise_comparison.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/log.hpp"
#include "transformations/rt_info/nonconvertible_divide.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v10 = ov::op::v10;

namespace {

std::shared_ptr<v0::Constant> get_constant_reciprocal(const ov::Output<ov::Node>& divisor) {
    auto power =
        std::make_shared<v1::Power>(divisor, v0::Constant::create(divisor.get_element_type(), ov::Shape{}, {-1}));
    return ov::util::get_constant_from_source(power);
}

bool has_overflowing_nonzero_reciprocal(const std::shared_ptr<v0::Constant>& divisor,
                                        const std::shared_ptr<v0::Constant>& reciprocal) {
    auto is_inf = std::make_shared<v10::IsInf>(reciprocal);
    auto zero = v0::Constant::create(divisor->get_element_type(), ov::Shape{}, {0});
    auto not_zero = std::make_shared<v1::NotEqual>(divisor, zero);
    auto overflow = std::make_shared<v1::LogicalAnd>(is_inf, not_zero);

    ov::Output<ov::Node> any_overflow = overflow;
    const auto rank = divisor->get_shape().size();
    if (rank != 0) {
        std::vector<int64_t> axes(rank);
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_constant = v0::Constant::create(ov::element::i64, ov::Shape{rank}, axes);
        any_overflow = std::make_shared<v1::ReduceLogicalOr>(overflow, axes_constant, false);
    }

    const auto folded_overflow = ov::util::get_constant_from_source(any_overflow);
    if (!folded_overflow) {
        return true;
    }
    return folded_overflow->get_data_ptr<bool>()[0];
}

bool can_convert_divide(const ov::Output<ov::Node>& output) {
    const auto div = ov::as_type_ptr<v1::Divide>(output.get_node_shared_ptr());
    OPENVINO_ASSERT(div, "ConvertDivide: matcher must provide a Divide node");
    if (ov::divide_is_nonconvertible(div) || div->get_input_element_type(0).is_integral()) {
        return false;
    }

    for (const auto& target : div->output(0).get_target_inputs()) {
        const auto* consumer = target.get_node();
        if (target.get_index() == 0 &&
            (ov::is_type<v0::Floor>(consumer) || ov::is_type<v0::Ceiling>(consumer) ||
             ov::is_type<ov::op::v5::Round>(consumer) ||
             ((ov::is_type<v0::Convert>(consumer) || ov::is_type<v1::ConvertLike>(consumer)) &&
              !consumer->get_output_element_type(0).is_real()))) {
            return false;
        }
        if (ov::is_type<ov::op::util::BinaryElementwiseComparison>(consumer)) {
            return false;
        }
    }

    const auto divisor = ov::as_type_ptr<v0::Constant>(div->get_input_node_shared_ptr(1));
    if (divisor) {
        const auto reciprocal = get_constant_reciprocal(divisor);
        if (!reciprocal) {
            OPENVINO_DEBUG("ConvertDivide has failed due to unsupported evaluate type in constant divisor");
            return false;
        }
        if (divisor->get_element_type().is_real() && has_overflowing_nonzero_reciprocal(divisor, reciprocal)) {
            return false;
        }
    }
    return true;
}

bool convert_divide(std::shared_ptr<ov::Node> node) {
    const auto div = ov::as_type_ptr<v1::Divide>(node);
    OPENVINO_ASSERT(div, "ConvertDivide: matcher must provide a Divide node");

    std::shared_ptr<ov::Node> pow =
        std::make_shared<v1::Power>(div->input_value(1),
                                    v0::Constant::create(div->get_input_element_type(1), ov::Shape{}, {-1}));

    if (const auto divisor = ov::as_type_ptr<v0::Constant>(div->get_input_node_shared_ptr(1))) {
        auto const_pow = ov::util::get_constant_from_source(pow);
        OPENVINO_ASSERT(const_pow, "ConvertDivide: constant reciprocal must be foldable after pattern matching");
        pow = const_pow;
    } else {
        ov::copy_runtime_info(div, pow);
    }

    auto mul = std::make_shared<v1::Multiply>(div->input(0).get_source_output(), pow);
    // if Divide is an inverse, then we don't need the Multiply
    if (ov::op::util::can_eliminate_eltwise_node(mul, mul->input_value(0), mul->input_value(1))) {
        pow->set_friendly_name(div->get_friendly_name());
        ov::replace_node(div, pow);
    } else {
        mul->set_friendly_name(div->get_friendly_name());
        ov::copy_runtime_info(div, mul);
        ov::replace_node(div, mul);
    }
    return true;
}

}  // namespace

namespace ov::pass {

ConvertDivide::ConvertDivide() {
    MATCHER_SCOPE(ConvertDivide);
    auto div = pattern::wrap_type<v1::Divide>([](const ov::Output<ov::Node>& output) {
        return can_convert_divide(output);
    });

    matcher_pass_callback callback = [](pattern::Matcher& m) {
        return convert_divide(m.get_match_root());
    };

    auto m = std::make_shared<pattern::Matcher>(div, matcher_name);
    this->register_matcher(m, callback);
}

ConvertDivideWithConstant::ConvertDivideWithConstant() {
    MATCHER_SCOPE(ConvertDivideWithConstant);
    auto div = pattern::wrap_type<v1::Divide>({pattern::any_input(), pattern::wrap_type<v0::Constant>()},
                                              [](const ov::Output<ov::Node>& output) {
                                                  return can_convert_divide(output);
                                              });

    matcher_pass_callback callback = [](pattern::Matcher& m) {
        return convert_divide(m.get_match_root());
    };

    auto m = std::make_shared<pattern::Matcher>(div, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::pass
