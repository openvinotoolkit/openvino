// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "clamp_fp16_output.hpp"

#include <memory>
#include <string>

#include "openvino/core/node.hpp"
#include "openvino/core/node_input.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/op.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

ClampFP16Output::ClampFP16Output() {
    using namespace ov::op;
    using namespace ov::pass::pattern;
    using namespace ov::pass::pattern::op;

    auto in0 = any_input(class_other_than<v0::Constant>());
    auto in1 = any_input(class_other_than<v0::Constant>());
    auto matmul_m = wrap_type<v0::MatMul>({in0, in1}, type_matches(ov::element::f16) && consumers_count(1));
    auto reshape_m = wrap_type<v1::Reshape>({matmul_m, any_input()}, type_matches(ov::element::f16) && consumers_count(1));
    auto eltwise_m = wrap_type<v1::Divide, v1::Add, v1::Multiply, v1::Subtract>({matmul_m, any_input()},
                                                                                type_matches(ov::element::f16) && consumers_count(1));
    auto input_m = std::make_shared<Or>(ov::OutputVector{matmul_m, eltwise_m, reshape_m});
    auto select_then_m = wrap_type<v1::Select>({any_input(), input_m, any_input()}, type_matches(ov::element::f16) && consumers_count(1));
    auto select_else_m = wrap_type<v1::Select>({any_input(), any_input(), input_m}, type_matches(ov::element::f16) && consumers_count(1));
    auto softmax_input_m = std::make_shared<Or>(ov::OutputVector{select_then_m, select_else_m, input_m});
    auto softmax_m = wrap_type<v8::Softmax>({softmax_input_m}, type_matches(ov::element::f16));

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto softmax = ov::as_type_ptr<v8::Softmax>(pattern_map.at(softmax_m).get_node_shared_ptr());
        if (!softmax || transformation_callback(softmax)) {
            return false;
        }

        auto matmul = pattern_map.at(matmul_m).get_node_shared_ptr();

        auto min = static_cast<double>(std::numeric_limits<ov::float16>::lowest());
        auto max = static_cast<double>(std::numeric_limits<ov::float16>::max());
        auto clamp = std::make_shared<v0::Clamp>(softmax->get_input_source_output(0), min, max);
        clamp->set_friendly_name(matmul->get_friendly_name() + "/ClampFP16Output");
        ov::copy_runtime_info({matmul, softmax}, clamp);

        softmax->input(0).replace_source_output(clamp);

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(softmax_m, "ClampFP16Output");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
