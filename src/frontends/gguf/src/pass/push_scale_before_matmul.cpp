// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/gguf/push_scale_before_matmul.hpp"

#include <cmath>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::frontend::gguf::pass {

namespace {
constexpr float min_scale = 1.0f / 64.0f;

// The value of the one-element scale `value`. A translator puts precision conversions in front of the
// constant (SCALE emits Multiply(x, ConvertLike(c, x))) and shape-only ops that give it the rank of the tensor
// it scales (Unsqueeze of a scalar, as the residual multiplier is emitted). The shape-only ops do not change a
// one-element value, but the conversions do (Convert(Convert(0.25f, i32), f32) is 0, and real-to-real
// conversions round), so they are folded in order on the source constant. The conversions are re-created
// rather than folded in place so that a decompression Convert marked to skip constant folding still counts.
// Empty when `value` is anything else or the result is not real.
std::optional<float> scalar_value(ov::Output<ov::Node> value) {
    std::vector<ov::element::Type> conversions;  // outermost first
    for (;;) {
        const auto node = value.get_node();
        if (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v1::ConvertLike>(node)) {
            conversions.push_back(node->get_output_element_type(0));
        } else if (!ov::is_type<ov::op::v0::Unsqueeze>(node) && !ov::is_type<ov::op::v0::Squeeze>(node) &&
                   !ov::is_type<ov::op::v1::Reshape>(node)) {
            break;
        }
        value = node->input_value(0);
    }
    const auto source = ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr());
    if (!source || ov::shape_size(source->get_shape()) != 1) {
        return std::nullopt;
    }
    ov::Output<ov::Node> folded = source;
    for (auto it = conversions.rbegin(); it != conversions.rend(); ++it) {
        if (!it->is_static()) {
            return std::nullopt;
        }
        ov::OutputVector outputs(1);
        if (!std::make_shared<ov::op::v0::Convert>(folded, *it)->constant_fold(outputs, {folded})) {
            return std::nullopt;
        }
        folded = outputs[0];
    }
    const auto result = ov::as_type_ptr<ov::op::v0::Constant>(folded.get_node_shared_ptr());
    if (!result || !result->get_element_type().is_real()) {
        return std::nullopt;
    }
    return result->cast_vector<float>()[0];
}

// DisablePrecisionConversion (GGML_PREC_F32 on a MatMul) is not copyable, so copy_runtime_info drops it;
// a node that replaces a precision-protected one keeps the protection deliberately.
void copy_precision_restriction(const std::shared_ptr<ov::Node>& from, const std::shared_ptr<ov::Node>& to) {
    const auto& key = ov::DisablePrecisionConversion::get_type_info_static();
    const auto& source = from->get_rt_info();
    if (const auto found = source.find(key); found != source.end()) {
        to->get_rt_info()[key] = found->second;
    }
}
}  // namespace

PushScaleBeforeMatMul::PushScaleBeforeMatMul() {
    MATCHER_SCOPE(PushScaleBeforeMatMul);
    using namespace ov::pass::pattern;
    auto matmul_pattern = wrap_type<ov::op::v0::MatMul>();
    auto multiply_pattern = wrap_type<ov::op::v1::Multiply>({matmul_pattern, any_input()});

    const auto callback = [=](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(matmul_pattern).get_node_shared_ptr());
        auto multiply = pattern_map.at(multiply_pattern).get_node_shared_ptr();
        if (!matmul) {
            return false;
        }
        const size_t scale_input = multiply->input_value(0).get_node() == matmul.get() ? 1 : 0;
        // The scale must be a single element that does not broadcast the MatMul result to a higher rank
        // (a [1,1,1,1] scale on a rank-2 MatMul gives a rank-4 product, the rewritten MatMul would be rank 2).
        const auto& scale_shape = multiply->get_input_partial_shape(scale_input);
        const auto matmul_rank = matmul->get_output_partial_shape(0).rank();
        const auto multiply_rank = multiply->get_output_partial_shape(0).rank();
        if (!scale_shape.is_static() || ov::shape_size(scale_shape.to_shape()) != 1 || matmul_rank.is_dynamic() ||
            multiply_rank.is_dynamic() || matmul_rank.get_length() != multiply_rank.get_length()) {
            return false;
        }
        const auto scale_value = scalar_value(multiply->input_value(scale_input));
        if (!scale_value) {
            return false;
        }
        const float scale = *scale_value;
        if (!(std::abs(scale) >= min_scale && std::abs(scale) < 1.0f)) {
            return false;
        }
        // The MatMul result must only be used by this Multiply; the ConvertLike that takes the result's
        // precision as a reference (the scale's own conversion) does not use its values.
        for (const auto& consumer : matmul->output(0).get_target_inputs()) {
            const auto node = consumer.get_node();
            const bool is_scale = node == multiply.get();
            const bool is_type_reference = ov::is_type<ov::op::v1::ConvertLike>(node) && consumer.get_index() == 1;
            if (!is_scale && !is_type_reference) {
                return false;
            }
        }

        const auto activations = matmul->input_value(0);
        // `value` * scale; the scaling nodes take over the runtime info of the Multiply they replace.
        const auto scaled = [&](const ov::Output<ov::Node>& value) -> ov::Output<ov::Node> {
            const auto scale_const = ov::op::v0::Constant::create(value.get_element_type(), ov::Shape{}, {scale});
            const auto scaling = std::make_shared<ov::op::v1::Multiply>(value, scale_const);
            ov::copy_runtime_info(multiply, {scale_const, scaling});
            return scaling;
        };

        ov::Output<ov::Node> new_activations;
        const auto product = ov::as_type_ptr<ov::op::v1::Multiply>(activations.get_node_shared_ptr());
        if (product && activations.get_target_inputs().size() == 1 &&
            !ov::is_type<ov::op::v0::Constant>(product->get_input_node_shared_ptr(0)) &&
            !ov::is_type<ov::op::v0::Constant>(product->get_input_node_shared_ptr(1))) {
            // Gated product: scale the factor that is not the activation function's output.
            const size_t scaled_input = ov::is_type<ov::op::v4::Swish>(product->get_input_node_shared_ptr(0)) ? 1 : 0;
            ov::OutputVector factors{product->input_value(0), product->input_value(1)};
            factors[scaled_input] = scaled(factors[scaled_input]);
            const auto new_product = std::make_shared<ov::op::v1::Multiply>(factors[0], factors[1]);
            ov::copy_runtime_info(product, new_product);
            copy_precision_restriction(product, new_product);
            new_activations = new_product;
        } else {
            new_activations = scaled(activations);
        }

        auto new_matmul = std::make_shared<ov::op::v0::MatMul>(new_activations,
                                                               matmul->input_value(1),
                                                               matmul->get_transpose_a(),
                                                               matmul->get_transpose_b());
        ov::copy_runtime_info({matmul, multiply}, new_matmul);
        copy_precision_restriction(matmul, new_matmul);
        ov::replace_node_update_name(multiply, new_matmul);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(multiply_pattern, matcher_name), callback);
}

}  // namespace ov::frontend::gguf::pass
