// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_gated_residual.hpp"

#include <memory>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

DisableFP16CompForQwenImageGatedResidualPattern::DisableFP16CompForQwenImageGatedResidualPattern() {
    using namespace ov::pass;
    using namespace ov::pass::pattern;

    auto outer_split = wrap_type<ov::op::v1::VariadicSplit>();
    auto inner_split = wrap_type_strict_index<ov::op::v1::VariadicSplit>({outer_split, any_input(), any_input()});
    auto gate = wrap_type<ov::op::v0::Unsqueeze>({inner_split->output(2), any_input()}, type_matches(element::f32));

    auto branch_matmul = wrap_type<ov::op::v0::MatMul>({any_input(), any_input()}, type_matches(element::f32));
    auto linear_add = wrap_type<ov::op::v1::Add>({branch_matmul, any_input()}, type_matches(element::f32));
    auto gated_branch = wrap_type<ov::op::v1::Multiply>({gate, linear_add}, type_matches(element::f32));
    auto residual_add = wrap_type<ov::op::v1::Add>({gated_branch, any_input()}, type_matches(element::f32));
    auto mvn = wrap_type<ov::op::v6::MVN>({residual_add, any_input()}, type_matches(element::f32));

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto mvn_node = pattern_map.at(mvn).get_node_shared_ptr();
        if (transformation_callback(mvn_node)) {
            return false;
        }

        const std::vector<std::shared_ptr<ov::Node>> pattern_nodes = {
            linear_add, gate, gated_branch, residual_add, mvn};
        for (const auto& pattern_node : pattern_nodes) {
            ov::disable_conversion(pattern_map.at(pattern_node).get_node_shared_ptr(), element::f16);
        }
        return false;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(mvn, "DisableFP16CompForQwenImageGatedResidualPattern");
    register_matcher(m, callback);
}

DisableFP16CompForFlux2GatedResidualPattern::DisableFP16CompForFlux2GatedResidualPattern() {
    using namespace ov::pass;
    using namespace ov::pass::pattern;

    const auto f32 = type_matches(element::f32);
    const auto silu = wrap_type<ov::op::v4::Swish>(f32);
    const auto modulation = wrap_type<ov::op::v0::MatMul>({silu, any_input()}, f32 && rank_equals(2));
    const auto expanded = wrap_type<ov::op::v0::Unsqueeze>({modulation, wrap_const()}, f32 && shape_matches("?, 1, ?"));
    const auto split = wrap_type_strict_index<ov::op::v1::VariadicSplit>(
        {expanded, wrap_const(), any_input()},
        f32 && [](const Output<Node>& output) {
            const auto count = output.get_node()->get_output_size();
            // FLUX.2 splits one or two (shift, scale, gate) groups.
            return (count == 3 || count == 6) && output.get_index() % 3 == 2;
        });

    const auto gate = split->output(2) | split->output(5);
    const auto branch = wrap_type<ov::op::v0::MatMul>(f32 && rank_equals(3));
    const auto product = wrap_type<ov::op::v1::Multiply>({gate, branch}, f32);
    const auto sum = wrap_type<ov::op::v1::Add>({any_input(f32 && rank_equals(3)), product}, f32);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        ov::disable_conversion(m.get_pattern_value_map().at(product).get_node_shared_ptr(), element::f16);
        ov::disable_conversion(m.get_match_root(), element::f16);
        return false;
    };
    auto matcher = std::make_shared<Matcher>(sum, "DisableFP16CompForFlux2GatedResidualPattern");
    register_matcher(matcher, callback);
}

}  // namespace ov::intel_gpu
