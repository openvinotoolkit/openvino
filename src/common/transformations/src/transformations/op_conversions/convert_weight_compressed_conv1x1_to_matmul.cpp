// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_weight_compressed_conv1x1_to_matmul.hpp"

#include <iostream>
#include <ostream>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/pattern/op/any.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov::pass::pattern;
using ov::pass::pattern::op::Or;

ov::pass::ConvertWeightCompressedConv1x1ToMatmul::ConvertWeightCompressedConv1x1ToMatmul() {
    MATCHER_SCOPE(ConvertWeightCompressedConv1x1ToMatmul);

    auto first_input_m = ov::pass::pattern::any_input();
    auto a_order_m = ov::pass::pattern::wrap_type<ov::op::v0::Constant>();
    // MatMul contracts the last dimension of its activation, so an input Transpose must make it the channel one
    auto transpose_order_m = ov::pass::pattern::wrap_type<ov::op::v0::Constant>(pattern::value_matches("[?, 3, ?, ?]"));
    auto transpose_activations_m =
        ov::pass::pattern::wrap_type<ov::op::v1::Transpose>({first_input_m, transpose_order_m});
    auto reshape_activations_m =
        ov::pass::pattern::wrap_type<ov::op::v1::Reshape>({first_input_m, a_order_m},
                                                          pattern::shape_matches("[?, hidden_in, 1, 1]"));
    // A Transpose with a constant order is left to transpose_activations_m, so that an order rejected there does not
    // match here as a plain NCHW activation
    auto direct_activation_m = ov::pass::pattern::any_input(pattern::op::Predicate(
        [](const Output<Node>& output) {
            const auto node = output.get_node_shared_ptr();
            return !ov::is_type<ov::op::v1::Transpose>(node) ||
                   !ov::is_type<ov::op::v0::Constant>(node->get_input_node_shared_ptr(1));
        },
        "no_constant_order_transpose"));
    auto a_m = std::make_shared<ov::pass::pattern::op::Or>(
        OutputVector{transpose_activations_m, reshape_activations_m, direct_activation_m});

    // [O, I, 1, 1] weights, or [O, G, S, 1, 1] group weights
    const auto shape_1x1 = pattern::shape_matches("[?, ?, 1, 1]") || pattern::shape_matches("[?, ?, ?, 1, 1]");
    auto weights_const_m = wrap_type<ov::op::v0::Constant>(shape_1x1);
    auto weights_param_m = wrap_type<ov::op::v0::Parameter>(shape_1x1);
    auto weights_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{weights_const_m, weights_param_m});
    auto weight_convert_m = ov::pass::pattern::wrap_type<ov::op::v0::Convert>({weights_m});
    auto weights_scales_m = ov::pass::pattern::wrap_type<ov::op::v0::Constant>();
    auto weights_zp_m = ov::pass::pattern::wrap_type<ov::op::v0::Constant>();
    auto weights_zp_convert_m = ov::pass::pattern::wrap_type<ov::op::v0::Convert>({weights_zp_m});
    auto weight_subtract_m =
        ov::pass::pattern::wrap_type<ov::op::v1::Subtract>({weight_convert_m, weights_zp_convert_m});
    // Make zp subtraction optional to account for symmetrical quantization cases
    auto weight_dequantized_m =
        std::make_shared<ov::pass::pattern::op::Or>(OutputVector{weight_convert_m, weight_subtract_m});
    auto weight_mult_m =
        ov::pass::pattern::wrap_type<ov::op::v1::Multiply>({weight_dequantized_m, weights_scales_m}, shape_1x1);
    // The weight Reshape may only merge the group dimensions: [O, G, S, 1, 1] -> [O, G * S, 1, 1]
    const auto merges_group_dims = [](const Output<Node>& output) {
        const auto& grouped_shape = output.get_node()->get_input_partial_shape(0);
        return grouped_shape.rank() == 5 && grouped_shape[0] == output.get_partial_shape()[0];
    };
    auto weight_reshape_m = ov::pass::pattern::wrap_type<ov::op::v1::Reshape>(
        {weight_mult_m, ov::pass::pattern::any_input()},
        pattern::shape_matches("[?, ?, 1, 1]") && pattern::op::Predicate(merges_group_dims, "merges_group_dims"));
    auto weight_input_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{weight_mult_m, weight_reshape_m});
    // MatMul keeps the spatial dimensions of the activation, so the Convolution must keep them too: a 1x1 filter (see
    // weight_input_m) with unit strides and no padding (dilations have no effect on a 1x1 kernel)
    auto conv1x1_m = ov::pass::pattern::wrap_type<ov::op::v1::Convolution>({a_m, weight_input_m},
                                                                           ov::pass::pattern::rank_equals(4),
                                                                           {{"strides", std::vector<int64_t>{1, 1}},
                                                                            {"pads_begin", std::vector<int64_t>{0, 0}},
                                                                            {"pads_end", std::vector<int64_t>{0, 0}}});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto conv1x1 = ov::as_type_ptr<ov::op::v1::Convolution>(pattern_map.at(conv1x1_m).get_node_shared_ptr());
        auto weight_convert =
            ov::as_type_ptr<ov::op::v0::Convert>(pattern_map.at(weight_convert_m).get_node_shared_ptr());
        auto weight_sub = (pattern_map.count(weight_subtract_m) > 0)
                              ? pattern_map.at(weight_subtract_m).get_node_shared_ptr()
                              : nullptr;
        auto weight_mult = ov::as_type_ptr<ov::op::v1::Multiply>(pattern_map.at(weight_mult_m).get_node_shared_ptr());
        auto weight_reshape = (pattern_map.count(weight_reshape_m) > 0)
                                  ? pattern_map.at(weight_reshape_m).get_node_shared_ptr()
                                  : nullptr;
        if (!conv1x1 || transformation_callback(conv1x1)) {
            return false;
        }

        // Dynamically detect optional bias, convert, and output transpose/reshape
        // by walking consumers forward from conv1x1.
        auto get_single_consumer = [](const std::shared_ptr<Node>& node) -> std::shared_ptr<Node> {
            auto consumers = node->get_output_target_inputs(0);
            return (consumers.size() == 1) ? consumers.begin()->get_node()->shared_from_this() : nullptr;
        };

        std::shared_ptr<Node> outermost = conv1x1;
        std::shared_ptr<Node> bias_add = nullptr;
        std::shared_ptr<ov::op::v0::Constant> bias_const = nullptr;
        std::shared_ptr<Node> convert_out = nullptr;

        // Walk through optional bias (Add with constant shaped [1, ?, 1, 1])
        if (auto consumer = get_single_consumer(outermost)) {
            if (ov::is_type<ov::op::v1::Add>(consumer)) {
                for (size_t i = 0; i < consumer->get_input_size(); i++) {
                    if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(consumer->get_input_node_shared_ptr(i))) {
                        auto s = c->get_shape();
                        if (s.size() == 4 && s[0] == 1 && s[2] == 1 && s[3] == 1) {
                            bias_add = consumer;
                            bias_const = c;
                            outermost = consumer;
                            break;
                        }
                    }
                }
            }
        }
        // Walk through optional Convert
        if (auto consumer = get_single_consumer(outermost)) {
            if (ov::is_type<ov::op::v0::Convert>(consumer)) {
                convert_out = consumer;
                outermost = consumer;
            }
        }
        // Detect output transpose or reshape consumer
        std::shared_ptr<ov::Node> consumer_transpose = nullptr;
        std::shared_ptr<ov::Node> consumer_reshape = nullptr;
        if (auto consumer = get_single_consumer(outermost)) {
            if (ov::is_type<ov::op::v1::Transpose>(consumer)) {
                consumer_transpose = consumer;
            } else if (ov::is_type<ov::op::v1::Reshape>(consumer)) {
                consumer_reshape = consumer;
            }
        }

        auto weight = pattern_map.at(weights_m).get_node_shared_ptr();
        auto scale = pattern_map.at(weights_scales_m).get_node_shared_ptr();
        auto zp = (pattern_map.count(weights_zp_m) > 0) ? pattern_map.at(weights_zp_m).get_node_shared_ptr() : nullptr;

        // Determine activation source based on which pattern branch matched
        ov::Output<Node> activation;
        bool has_input_transpose = pattern_map.count(transpose_activations_m) > 0;
        bool has_input_reshape = pattern_map.count(reshape_activations_m) > 0;
        if (has_input_transpose || has_input_reshape) {
            activation = pattern_map.at(first_input_m);
        } else {
            // Direct activation (no transpose/reshape) - use the conv's input directly
            activation = pattern_map.at(direct_activation_m);
        }

        // Do not transform free-standing 1x1 convolutions
        if (!has_input_transpose && !has_input_reshape && consumer_transpose == nullptr &&
            consumer_reshape == nullptr) {
            return false;
        }

        // MatMul contracts the last dimension of its activation and keeps the order of the others, so its output is
        // the Convolution output transposed by matmul_order: NCHW->NHWC, or the inverse of the input Transpose.
        const std::vector<int64_t> nchw_to_nhwc{0, 2, 3, 1};
        auto matmul_order = nchw_to_nhwc;
        if (has_input_transpose) {
            auto a_order =
                ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_order_m).get_node_shared_ptr());
            const auto a_order_value = a_order->cast_vector<int64_t>();
            for (size_t i = 0; i < a_order_value.size(); ++i) {
                matmul_order.at(static_cast<size_t>(a_order_value[i])) = static_cast<int64_t>(i);
            }
        }
        if (consumer_transpose != nullptr) {
            // The absorbed consumer Transpose must produce the layout of the MatMul output
            auto c_order = ov::as_type_ptr<ov::op::v0::Constant>(consumer_transpose->get_input_node_shared_ptr(1));
            if (c_order == nullptr || c_order->cast_vector<int64_t>() != matmul_order) {
                return false;
            }
        } else if (matmul_order != nchw_to_nhwc) {
            // The NCHW output is restored below by an NHWC->NCHW Transpose
            return false;
        }

        auto reshape_const_to_2d = [](std::shared_ptr<ov::Node> node) {
            auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
            OPENVINO_ASSERT(constant != nullptr);
            ov::Shape current_shape = constant->get_shape();
            if (current_shape.size() == 2)
                return constant;

            if (current_shape.size() <= 1) {
                auto new_shape = ov::Shape{(current_shape.size() == 1) ? current_shape[0] : 1, 1};

                auto new_constant = std::make_shared<ov::op::v0::Constant>(*constant, new_shape);

                ov::copy_weightless_cache_attr(constant, new_constant);
                return new_constant;
            } else if (current_shape.size() == 4) {
                OPENVINO_ASSERT(current_shape[2] == 1 && current_shape[3] == 1);

                auto new_shape = ov::Shape{current_shape[0], current_shape[1]};

                auto new_constant = std::make_shared<ov::op::v0::Constant>(*constant, new_shape);

                ov::copy_weightless_cache_attr(constant, new_constant);
                return new_constant;
            } else {
                OPENVINO_ASSERT(current_shape.size() == 5);
                OPENVINO_ASSERT(current_shape[3] == 1 && current_shape[4] == 1);

                auto new_shape = ov::Shape{current_shape[0], current_shape[1], current_shape[2]};

                auto new_constant = std::make_shared<ov::op::v0::Constant>(*constant, new_shape);

                ov::copy_weightless_cache_attr(constant, new_constant);
                return new_constant;
            }
        };

        // add reshape after weight
        std::shared_ptr<ov::op::v0::Convert> weight_squeezed_convert;
        if (ov::as_type_ptr<ov::op::v0::Constant>(weight)) {
            auto Reshape_weight = reshape_const_to_2d(weight);
            MatcherPass::register_new_node(Reshape_weight);
            Reshape_weight->set_friendly_name(weight->get_friendly_name() + "_Reshape_weight");
            weight_squeezed_convert =
                ov::as_type_ptr<ov::op::v0::Convert>(weight_convert->clone_with_new_inputs({Reshape_weight}));
            ov::copy_runtime_info(weight_convert, weight_squeezed_convert);
        } else {
            auto param = ov::as_type_ptr<ov::op::v0::Parameter>(weight);
            OPENVINO_ASSERT(param != nullptr);
            std::vector<int> values_reshape_b;
            auto shape_b = param->get_output_partial_shape(0);
            // removed last two dimensions, 1x1
            for (size_t i = 0; i < (shape_b.size() - 2); i++)
                values_reshape_b.push_back(static_cast<int>(shape_b.to_shape()[i]));

            auto reshape_weight_const =
                ov::op::v0::Constant::create(element::i32, Shape{values_reshape_b.size()}, values_reshape_b);
            auto Reshape_weight = std::make_shared<ov::op::v1::Reshape>(param, reshape_weight_const, false);
            MatcherPass::register_new_node(Reshape_weight);
            Reshape_weight->set_friendly_name(param->get_friendly_name() + "_Reshape_weight");
            weight_squeezed_convert =
                ov::as_type_ptr<ov::op::v0::Convert>(weight_convert->clone_with_new_inputs({Reshape_weight}));
            ov::copy_runtime_info(weight_convert, {weight_squeezed_convert, Reshape_weight});
        }
        ov::disable_constant_folding(weight_squeezed_convert);

        // add reshape after scales
        auto Reshape_scale = reshape_const_to_2d(scale);
        MatcherPass::register_new_node(Reshape_scale);
        Reshape_scale->set_friendly_name(scale->get_friendly_name() + "_Reshape_scale");
        ov::copy_runtime_info(scale, Reshape_scale);

        auto scaled_weight = weight_mult->clone_with_new_inputs({weight_squeezed_convert, Reshape_scale});
        if (zp) {
            // add reshape after zero points
            auto Reshape_zp = reshape_const_to_2d(zp);
            MatcherPass::register_new_node(Reshape_zp);
            Reshape_zp->set_friendly_name(zp->get_friendly_name() + "_Reshape_zp");
            auto weights_zp_convert =
                ov::as_type_ptr<ov::op::v0::Convert>(pattern_map.at(weights_zp_convert_m).get_node_shared_ptr());
            auto zp_squeezed_convert = weights_zp_convert->clone_with_new_inputs({Reshape_zp});
            ov::copy_runtime_info(weights_zp_convert, zp_squeezed_convert);
            ov::disable_constant_folding(zp_squeezed_convert);
            auto zero_adjusted_weight =
                weight_sub->clone_with_new_inputs({weight_squeezed_convert, zp_squeezed_convert});
            ov::copy_runtime_info(weight_sub, zero_adjusted_weight);
            scaled_weight = weight_mult->clone_with_new_inputs({zero_adjusted_weight, Reshape_scale});
        }
        ov::copy_runtime_info(weight_mult, scaled_weight);
        ov::disable_constant_folding(scaled_weight);

        if (weight_reshape) {
            const auto& shape = scaled_weight->get_output_partial_shape(0);
            OPENVINO_ASSERT(shape.rank().get_length() == 3, "Expected 3 Dim weights for block decompression case");
            auto shape_const = std::make_shared<ov::op::v0::Constant>(
                ov::element::i32,
                ov::Shape{2},
                std::vector<int64_t>{shape[0].get_length(), shape[1].get_length() * shape[2].get_length()});
            auto final_weight_reshape = std::make_shared<ov::op::v1::Reshape>(scaled_weight, shape_const, false);
            ov::copy_runtime_info(weight_reshape, final_weight_reshape);
            final_weight_reshape->set_friendly_name(weight_reshape->get_friendly_name() + "_reshape_weight");
            scaled_weight = final_weight_reshape;
        }

        // A Reshape activation requires [batch, 1, 1, input_features] for MatMul so that the
        // output transpose restores the Convolution's rank, batch and channel dimension.
        // Reuse an input already in that shape; otherwise reshape it while preserving the
        // original batch specification (-1 or special_zero) and shape Constant element type.
        if (has_input_reshape) {
            auto reshape_activations = pattern_map.at(reshape_activations_m).get_node_shared_ptr();
            auto shape_in = reshape_activations->get_input_partial_shape(0);
            auto shape_out = reshape_activations->get_output_partial_shape(0);
            const auto input_features = scaled_weight->get_output_partial_shape(0)[1].get_length();
            const ov::PartialShape matmul_shape{shape_out[0], 1, 1, input_features};
            if (shape_in != matmul_shape) {
                auto original_shape =
                    ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(a_order_m).get_node_shared_ptr());
                const auto shape_values = original_shape->cast_vector<int64_t>(1);
                auto reshape_const =
                    std::make_shared<ov::op::v0::Constant>(original_shape->get_element_type(),
                                                           ov::Shape{4},
                                                           std::vector<int64_t>{shape_values[0], 1, 1, input_features});
                const auto original_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(reshape_activations);
                auto reshape_activations_new =
                    std::make_shared<ov::op::v1::Reshape>(activation,
                                                          reshape_const,
                                                          original_reshape->get_special_zero());
                ov::copy_runtime_info(original_shape, reshape_const);
                ov::copy_runtime_info(reshape_activations, reshape_activations_new);
                activation = reshape_activations_new->output(0);
            }
        } else if (!has_input_transpose && !has_input_reshape) {
            // No transpose or reshape on activation input - activation is in NCHW [N, C, H, W].
            // Insert NCHW->NHWC transpose [0, 2, 3, 1] so matmul gets [..., C] as last dim.
            auto nchw_to_nhwc_order = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                             ov::Shape{4},
                                                                             std::vector<int64_t>{0, 2, 3, 1});
            auto transpose_input = std::make_shared<ov::op::v1::Transpose>(activation, nchw_to_nhwc_order);
            transpose_input->set_friendly_name(activation.get_node_shared_ptr()->get_friendly_name() + "_nchw_to_nhwc");
            ov::copy_runtime_info(conv1x1, transpose_input);
            activation = transpose_input->output(0);
        }

        auto matmul = std::make_shared<ov::op::v0::MatMul>(activation, scaled_weight, false, true);
        ov::copy_runtime_info(conv1x1, matmul);
        std::shared_ptr<Node> matmul_out;
        if (bias_add) {
            auto bias = bias_const;
            OPENVINO_ASSERT(bias != nullptr);

            ov::Shape bias_shape = bias->get_shape();
            OPENVINO_ASSERT(bias_shape.size() == 4);

            auto new_bias_shape = ov::Shape{bias_shape[0], bias_shape[2], bias_shape[3], bias_shape[1]};

            auto Reshape_bias = std::make_shared<ov::op::v0::Constant>(*bias, new_bias_shape);
            ov::copy_runtime_info(bias, Reshape_bias);

            ov::copy_weightless_cache_attr(bias, Reshape_bias);
            MatcherPass::register_new_node(Reshape_bias);
            Reshape_bias->set_friendly_name(bias->get_friendly_name() + "_Reshape_bias");

            matmul_out = bias_add->clone_with_new_inputs({matmul, Reshape_bias});
            ov::copy_runtime_info(bias_add, matmul_out);
        } else {
            matmul_out = matmul;
        }

        // Build final output, optionally wrapping in Convert
        std::shared_ptr<Node> final_out = matmul_out;
        if (convert_out) {
            auto convert_final = convert_out->clone_with_new_inputs({matmul_out});
            ov::copy_runtime_info(convert_out, convert_final);
            final_out = convert_final;
        }

        if (consumer_transpose) {
            // Transpose consumer found - absorb it, matmul replaces conv+transpose
            final_out->set_friendly_name(consumer_transpose->get_friendly_name());
            ov::copy_runtime_info(m.get_matched_nodes(), final_out);
            ov::replace_node(consumer_transpose, final_out);
        } else if (consumer_reshape) {
            // final_out is NHWC (channel last), but Reshape does not reorder elements, so
            // consumer_reshape (built for the Convolution's NCHW output) needs NCHW input too.
            const auto& conv_out_pshape = conv1x1->get_output_partial_shape(0);
            std::shared_ptr<Node> reshape_input = final_out;
            // Skip the NCHW-restoring Transpose only when the spatial size H*W is statically 1: then
            // the NHWC [N, 1, 1, Cout] and NCHW [N, Cout, 1, 1] layouts have identical element order.
            // Otherwise (H*W > 1) final_out is NHWC [N, H, W, Cout] (the
            // MatMul preserves the activation's spatial dims), so a single Transpose [0, 3, 1, 2]
            // restores the NCHW order the matched Reshape was built for.
            const auto spatial_size = conv_out_pshape[2] * conv_out_pshape[3];
            if (!(spatial_size.is_static() && spatial_size.get_length() == 1)) {
                auto nhwc_to_nchw_order = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                                 ov::Shape{4},
                                                                                 std::vector<int64_t>{0, 3, 1, 2});
                auto final_out_nchw = std::make_shared<ov::op::v1::Transpose>(final_out, nhwc_to_nchw_order);
                ov::copy_runtime_info(conv1x1, final_out_nchw);
                reshape_input = final_out_nchw;
            }

            auto reshape_order = consumer_reshape->get_input_node_shared_ptr(1);
            auto reshape_final = consumer_reshape->clone_with_new_inputs({reshape_input, reshape_order});
            reshape_final->set_friendly_name(consumer_reshape->get_friendly_name());
            ov::copy_runtime_info(m.get_matched_nodes(), reshape_final);
            ov::replace_node(consumer_reshape, reshape_final);
        } else {
            // No transpose or reshape consumer - add NHWC->NCHW transpose
            auto nhwc_to_nchw_order = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                             ov::Shape{4},
                                                                             std::vector<int64_t>{0, 3, 1, 2});
            auto transpose_to_nchw = std::make_shared<ov::op::v1::Transpose>(final_out, nhwc_to_nchw_order);
            transpose_to_nchw->set_friendly_name(outermost->get_friendly_name());
            ov::copy_runtime_info(m.get_matched_nodes(), transpose_to_nchw);
            ov::replace_node(outermost, transpose_to_nchw);
        }

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(conv1x1_m, matcher_name);
    this->register_matcher(m, callback);
}
