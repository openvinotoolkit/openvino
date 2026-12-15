// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/mark_math_before_discontinuous_ops_to_keep_f16_rounding.hpp"

#include <algorithm>

#include "itt.hpp"
#include "openvino/op/acos.hpp"
#include "openvino/op/acosh.hpp"
#include "openvino/op/asin.hpp"
#include "openvino/op/asinh.hpp"
#include "openvino/op/atan.hpp"
#include "openvino/op/atanh.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/cosh.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/hard_sigmoid.hpp"
#include "openvino/op/mod.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/selu.hpp"
#include "openvino/op/sign.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/sinh.hpp"
#include "openvino/op/tan.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/keep_f16_rounding.hpp"

namespace ov::pass {

MarkMathBeforeDiscontinuousOpsToKeepF16Rounding::MarkMathBeforeDiscontinuousOpsToKeepF16Rounding() {
    MATCHER_SCOPE(MarkMathBeforeDiscontinuousOpsToKeepF16Rounding);
    using namespace ov::pass::pattern;

    // Mod and FloorMod are binary, so the Math output may be any of their inputs.
    const auto feeds_discontinuous_op = ov::pass::pattern::op::Predicate(
        [](const Output<Node>& output) {
            const auto inputs = output.get_target_inputs();
            return std::any_of(inputs.begin(), inputs.end(), [](const Input<Node>& input) {
                return ov::is_type_any_of<ov::op::v0::Floor,
                                          ov::op::v0::Ceiling,
                                          ov::op::v5::Round,
                                          ov::op::v0::Sign,
                                          ov::op::v1::Mod,
                                          ov::op::v1::FloorMod>(input.get_node());
            });
        },
        "feeds_discontinuous_op");

    // Ops that the CPU plugin runs in its Math node, which reads the KeepF16Rounding attribute.
    auto math = wrap_type<ov::op::v0::Cos,
                          ov::op::v0::Cosh,
                          ov::op::v0::Sin,
                          ov::op::v0::Sinh,
                          ov::op::v0::Acos,
                          ov::op::v3::Acosh,
                          ov::op::v0::Asin,
                          ov::op::v3::Asinh,
                          ov::op::v0::Atan,
                          ov::op::v3::Atanh,
                          ov::op::v0::Tan,
                          ov::op::v0::Sign,
                          ov::op::v0::Selu,
                          ov::op::v0::HardSigmoid>(type_matches(ov::element::f16) && feeds_discontinuous_op);

    matcher_pass_callback callback = [](Matcher& m) {
        ov::mark_keep_f16_rounding(m.get_match_root());
        // Only rt_info changes, the graph itself is not rewritten.
        return false;
    };

    auto m = std::make_shared<Matcher>(math, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
