// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_ctc_timestamp_head.hpp"

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_gpu {

DisableFP16CompForCTCTimestampHead::DisableFP16CompForCTCTimestampHead() {
    using namespace ov::pass;
    using namespace ov::pass::pattern;

    const auto f32 = type_matches(element::f32);
    const auto in_timestamp_module = [](const Output<Node>& output) {
        const auto& name = output.get_node()->get_friendly_name();
        return name.starts_with("__module.") && name.find(".alignment_head.word_timestamp_head.") < name.find('/');
    };
    const auto weights = wrap_type<ov::op::v0::Constant, ov::op::v0::Convert>(f32 && shape_matches("?, ?, 1"));
    const auto projection = wrap_type<ov::op::v1::Convolution>({any_input(f32 && rank_equals(3)), weights}, f32 && in_timestamp_module);
    const auto bias = wrap_type<ov::op::v0::Constant, ov::op::v0::Convert>(f32 && shape_matches("1, ?, 1"));
    const auto logits = wrap_type<ov::op::v1::Add>({projection, bias}, f32);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = m.get_pattern_value_map().at(projection).get_node_shared_ptr();
        if (!transformation_callback(node)) {
            ov::disable_conversion(node, element::f16);
        }
        return false;
    };
    auto matcher = std::make_shared<Matcher>(logits, "DisableFP16CompForCTCTimestampHead");
    register_matcher(matcher, callback);
}

}  // namespace ov::intel_gpu
