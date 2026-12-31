// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/pass/defer_softmax_normalization.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>

#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "snippets/itt.hpp"
#include "snippets/lowered/port_descriptor.hpp"
#include "snippets/op/brgemm.hpp"
#include "snippets/op/convert_saturation.hpp"
#include "snippets/op/powerstatic.hpp"
#include "snippets/op/reduce.hpp"
#include "snippets/utils/utils.hpp"

namespace ov::snippets::pass {

namespace {

using ov::pass::pattern::consumers_count;
using ov::pass::pattern::type_matches;
using ov::pass::pattern::wrap_type;

std::shared_ptr<Node> scalar_constant(const std::function<bool(float)>& accepts) {
    return wrap_type<ov::op::v0::Constant>([=](const Output<Node>& output) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
        return shape_size(constant->get_shape()) == 1 && accepts(constant->cast_vector<float>()[0]);
    });
}

bool is_planar(const Input<Node>& port) {
    return utils::is_planar_layout(lowered::PortDescriptorUtils::get_port_descriptor_ptr(port)->get_layout());
}

bool is_planar(const Output<Node>& port) {
    return utils::is_planar_layout(lowered::PortDescriptorUtils::get_port_descriptor_ptr(port)->get_layout());
}

// The row sums can only move past the Brgemm when its rows are the softmax rows, and the i32 accumulator has to hold a
// deferred row: up to 255 per element (the u8 operand) times 128 (an i32 Brgemm has i8 weights) over the reduced
// dimension, which therefore has to be known.
bool accepts_deferred_rows(const Output<Node>& output) {
    const auto& brgemm = output.get_node_shared_ptr();
    const auto& a_shape = brgemm->get_input_partial_shape(0);
    if (a_shape.rank().is_dynamic() || a_shape.rbegin()->is_dynamic() || !is_planar(brgemm->input(0)) ||
        !is_planar(brgemm->output(0))) {
        return false;
    }
    const auto reduced = static_cast<int64_t>(a_shape.rbegin()->get_length());
    return reduced * 255 * 128 <= std::numeric_limits<int32_t>::max();
}

}  // namespace

DeferSoftmaxNormalization::DeferSoftmaxNormalization() {
    MATCHER_SCOPE(DeferSoftmaxNormalization);

    // exp(x - rowmax) along the last axis: at most 1.0, and exactly 1.0 at the row's maximum.
    const auto reduces_last_axis = [](const Output<Node>& output) {
        const auto reduce = ov::as_type_ptr<op::ReduceBase>(output.get_node_shared_ptr());
        return reduce->get_axis() + 1 == output.get_partial_shape().size();
    };
    auto scores_m = ov::pass::pattern::any_input();
    auto reduce_max_m = wrap_type<op::ReduceMax>({scores_m}, reduces_last_axis);
    auto shifted_m = wrap_type<ov::op::v1::Subtract>({scores_m, reduce_max_m});
    auto exp_m = wrap_type<ov::op::v0::Exp>({shifted_m});
    auto reduce_sum_m = wrap_type<op::ReduceSum>({exp_m}, reduces_last_axis);
    auto row_sum_reciprocal_m = wrap_type<op::PowerStatic>(
        {reduce_sum_m},
        type_matches(element::f32) && [](const Output<Node>& output) {
            return ov::as_type_ptr<op::PowerStatic>(output.get_node_shared_ptr())->get_power() == -1.F;
        });
    auto normalized_m = wrap_type<ov::op::v1::Multiply>({exp_m, row_sum_reciprocal_m}, consumers_count(1));

    // The quantizer CommonFakeQuantizeDecomposition emits. exp(x - rowmax) is in (0, 1], so a clamp to a range that
    // contains [0, 1] leaves it untouched, and a scale up to 255 keeps it within u8.
    auto clamp_low_m = wrap_type<ov::op::v1::Maximum>({normalized_m, scalar_constant([](float low) {
                                                           return low <= 0.F;
                                                       })},
                                                      consumers_count(1));
    auto clamp_high_m = wrap_type<ov::op::v1::Minimum>({clamp_low_m, scalar_constant([](float high) {
                                                            return high >= 1.F;
                                                        })},
                                                       consumers_count(1));
    auto scale_m = wrap_type<ov::op::v1::Multiply>({clamp_high_m, scalar_constant([](float scale) {
                                                        return scale > 0.F && scale <= 255.F;
                                                    })},
                                                   consumers_count(1));
    auto round_m = ov::pass::pattern::optional<ov::op::v5::Round>({scale_m}, consumers_count(1));
    auto quantize_m =
        wrap_type<ov::op::v0::Convert, op::ConvertSaturation>({round_m},
                                                              consumers_count(1) && type_matches(element::u8));

    auto brgemm_m = wrap_type<op::Brgemm>({quantize_m, ov::pass::pattern::any_input()},
                                          consumers_count(1) && type_matches(element::i32) && accepts_deferred_rows);
    auto dequantize_m = wrap_type<ov::op::v0::Convert, op::ConvertSaturation>({brgemm_m}, type_matches(element::f32));

    ov::matcher_pass_callback callback = [=](ov::pass::pattern::Matcher& m) {
        OV_ITT_SCOPED_TASK(ov::pass::itt::domains::SnippetsTransform, "Snippets::op::DeferSoftmaxNormalization")
        const auto& pattern_map = m.get_pattern_value_map();
        const auto& normalized = pattern_map.at(normalized_m).get_node_shared_ptr();
        const auto& row_sum_reciprocal = pattern_map.at(row_sum_reciprocal_m);
        auto dequantized = pattern_map.at(dequantize_m);

        const auto consumers = dequantized.get_target_inputs();
        const auto rescaled = std::make_shared<ov::op::v1::Multiply>(dequantized, row_sum_reciprocal);
        for (const auto& consumer : consumers) {
            consumer.replace_source_output(rescaled);
        }
        rescaled->output(0).set_names(dequantized.get_names());
        dequantized.set_names({});
        rescaled->set_friendly_name(normalized->get_friendly_name());
        ov::copy_runtime_info(normalized, rescaled);

        pattern_map.at(clamp_low_m).get_node_shared_ptr()->input(0).replace_source_output(pattern_map.at(exp_m));
        // The Brgemm no longer reads the row sums, so nothing else keeps their reduction ahead of it.
        pattern_map.at(brgemm_m).get_node_shared_ptr()->add_control_dependency(
            row_sum_reciprocal.get_node_shared_ptr());
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(dequantize_m, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::snippets::pass
