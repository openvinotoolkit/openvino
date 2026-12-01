// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decompose_reduce_l2_f16.hpp"

#include <memory>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

ov::intel_cpu::DecomposeReduceL2F16::DecomposeReduceL2F16() {
    MATCHER_SCOPE(DecomposeReduceL2F16);
    auto reduce_l2 =
        ov::pass::pattern::wrap_type<ov::op::v4::ReduceL2>(ov::pass::pattern::type_matches(ov::element::f16));

    ov::matcher_pass_callback callback = [](ov::pass::pattern::Matcher& m) {
        const auto reduce_l2 = ov::as_type_ptr<ov::op::v4::ReduceL2>(m.get_match_root());
        OPENVINO_ASSERT(reduce_l2, "DecomposeReduceL2F16: the matched node is not a ReduceL2");
        const auto data = reduce_l2->input_value(0);
        const auto square = std::make_shared<ov::op::v1::Power>(
            data,
            ov::op::v0::Constant::create(data.get_element_type(), ov::Shape{}, {2.0F}));
        const auto square_f32 = std::make_shared<ov::op::v0::Convert>(square, ov::element::f32);
        const auto sum =
            std::make_shared<ov::op::v1::ReduceSum>(square_f32, reduce_l2->input_value(1), reduce_l2->get_keep_dims());
        const auto sqrt = std::make_shared<ov::op::v0::Sqrt>(sum);
        const auto result = std::make_shared<ov::op::v0::Convert>(sqrt, ov::element::f16);

        result->set_friendly_name(reduce_l2->get_friendly_name());
        ov::copy_runtime_info(reduce_l2, {square, square_f32, sum, sqrt, result});
        ov::replace_node(reduce_l2, result);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(reduce_l2, matcher_name);
    register_matcher(m, callback);
}
