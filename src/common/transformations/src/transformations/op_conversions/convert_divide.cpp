// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_divide.hpp"

#include <cmath>
#include <memory>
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
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/round.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/log.hpp"
#include "transformations/rt_info/nonconvertible_divide.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

namespace {

bool convert_divide(std::shared_ptr<ov::Node> node) {
    auto div = ov::as_type_ptr<v1::Divide>(node);
    // We can not apply this transformation in case with integer input data type
    if (!div || ov::divide_is_nonconvertible(div) || div->get_input_element_type(0).is_integral()) {
        return false;
    }

    // Rounding a reciprocal can change the result of a subsequent rounding or integral conversion.
    for (const auto& target : div->output(0).get_target_inputs()) {
        const auto* consumer = target.get_node();
        if (target.get_index() == 0 &&
            (ov::is_type<v0::Floor>(consumer) || ov::is_type<v0::Ceiling>(consumer) ||
             ov::is_type<ov::op::v5::Round>(consumer) ||
             ((ov::is_type<v0::Convert>(consumer) || ov::is_type<v1::ConvertLike>(consumer)) &&
              !consumer->get_output_element_type(0).is_real()))) {
            return false;
        }
    }

    std::shared_ptr<ov::Node> pow =
        std::make_shared<v1::Power>(div->input_value(1),
                                    v0::Constant::create(div->get_input_element_type(1), ov::Shape{}, {-1}));

    if (const auto divisor = ov::as_type_ptr<v0::Constant>(div->get_input_node_shared_ptr(1))) {
        if (auto const_pow = ov::util::get_constant_from_source(pow)) {
            // A tiny divisor has a reciprocal that overflows to infinity, so the product is no longer finite.
            if (const_pow->get_element_type().is_real()) {
                const auto reciprocals = const_pow->cast_vector<double>();
                const auto divisors = divisor->cast_vector<double>();
                for (size_t i = 0; i < reciprocals.size(); ++i) {
                    if (std::isinf(reciprocals[i]) && divisors[i] != 0.0) {
                        return false;
                    }
                }
            }
            pow = const_pow;
        } else {
            OPENVINO_DEBUG("ConvertDivide has failed due to unsupported evaluate type in ", pow.get());
            return false;
        }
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
    auto div = pattern::wrap_type<v1::Divide>();

    matcher_pass_callback callback = [](pattern::Matcher& m) {
        return convert_divide(m.get_match_root());
    };

    auto m = std::make_shared<pattern::Matcher>(div, matcher_name);
    this->register_matcher(m, callback);
}

ConvertDivideWithConstant::ConvertDivideWithConstant() {
    MATCHER_SCOPE(ConvertDivideWithConstant);
    auto div = pattern::wrap_type<v1::Divide>({pattern::any_input(), pattern::wrap_type<v0::Constant>()});

    matcher_pass_callback callback = [](pattern::Matcher& m) {
        return convert_divide(m.get_match_root());
    };

    auto m = std::make_shared<pattern::Matcher>(div, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::pass
