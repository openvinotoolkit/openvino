// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_bf16_comp_sin_cos_embedding.hpp"

#include <memory>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_cpu {

namespace {

struct SinCosEmbeddingPattern {
    std::shared_ptr<ov::Node> x_src;
    std::shared_ptr<ov::Node> x_reshaped;
    std::shared_ptr<ov::Node> x_direct;
    std::shared_ptr<ov::Node> mul;
};

SinCosEmbeddingPattern make_sin_cos_embedding_pattern() {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    auto feeds_sin_and_cos = [](const ov::Output<ov::Node>& output) {
        bool has_sin = false;
        bool has_cos = false;
        for (const auto& input : output.get_target_inputs()) {
            has_sin |= ov::is_type<ov::op::v0::Sin>(input.get_node());
            has_cos |= ov::is_type<ov::op::v0::Cos>(input.get_node());
        }
        return has_sin && has_cos;
    };
    auto x_src_m = any_input();
    auto x_reshaped_m =
        wrap_type<ov::op::v0::Unsqueeze, ov::op::v1::Reshape>({x_src_m, any_input()}, shape_matches("[?, 1]"));
    auto x_direct_m = any_input(shape_matches("[?, 1]"));
    auto x_m = x_reshaped_m | x_direct_m;
    auto freq_m = wrap_type<ov::op::v0::Constant>(shape_matches("[1, ?]"));
    auto mul_m = wrap_type<ov::op::v1::Multiply>({x_m, freq_m}, feeds_sin_and_cos);
    return {x_src_m, x_reshaped_m, x_direct_m, mul_m};
}

class MarkSinCosEmbedding : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkSinCosEmbedding");
    MarkSinCosEmbedding();
};

class MarkSinCosConcat : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkSinCosConcat");
    MarkSinCosConcat();
};

MarkSinCosEmbedding::MarkSinCosEmbedding() {
    MATCHER_SCOPE(MarkSinCosEmbedding);
    using namespace ov::pass::pattern;

    const auto pattern = make_sin_cos_embedding_pattern();
    auto sin_or_cos_m = wrap_type<ov::op::v0::Sin, ov::op::v0::Cos>({pattern.mul});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto sin_or_cos = pattern_map.at(sin_or_cos_m).get_node_shared_ptr();
        if (transformation_callback(sin_or_cos)) {
            return false;
        }

        // Keep exactly these nodes in their original precision, without spreading to the rest of the graph.
        // x must not be rounded to BF16 either, so mark the node computing it, together with the Unsqueeze or
        // Reshape between that node and the Multiply.
        std::shared_ptr<ov::Node> x;
        if (pattern_map.count(pattern.x_reshaped)) {
            ov::disable_conversion(pattern_map.at(pattern.x_reshaped).get_node_shared_ptr(), ov::element::f16);
            x = pattern_map.at(pattern.x_src).get_node_shared_ptr();
        } else {
            x = pattern_map.at(pattern.x_direct).get_node_shared_ptr();
        }
        if (!ov::is_type<ov::op::v0::Parameter>(x) && !ov::is_type<ov::op::v0::Constant>(x)) {
            ov::disable_conversion(x, ov::element::f16);
        }
        ov::disable_conversion(pattern_map.at(pattern.mul).get_node_shared_ptr(), ov::element::f16);
        ov::disable_conversion(sin_or_cos, ov::element::f16);
        return false;
    };

    auto m = std::make_shared<Matcher>(sin_or_cos_m, matcher_name);
    this->register_matcher(m, callback);
}

MarkSinCosConcat::MarkSinCosConcat() {
    MATCHER_SCOPE(MarkSinCosConcat);
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    const auto pattern = make_sin_cos_embedding_pattern();
    auto sin_m = wrap_type<ov::op::v0::Sin>({pattern.mul});
    auto cos_m = wrap_type<ov::op::v0::Cos>({pattern.mul});
    auto concat_m = wrap_type<ov::op::v0::Concat>({sin_m, cos_m}) | wrap_type<ov::op::v0::Concat>({cos_m, sin_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto concat = m.get_pattern_value_map().at(concat_m).get_node_shared_ptr();
        if (transformation_callback(concat)) {
            return false;
        }
        ov::disable_conversion(concat, ov::element::f16);
        return false;
    };

    auto matcher = std::make_shared<Matcher>(concat_m, matcher_name);
    this->register_matcher(matcher, callback);
}

}  // namespace

DisableBF16CompSinCosEmbedding::DisableBF16CompSinCosEmbedding() {
    add_matcher<MarkSinCosEmbedding>();
    add_matcher<MarkSinCosConcat>();
}

}  // namespace ov::intel_cpu
