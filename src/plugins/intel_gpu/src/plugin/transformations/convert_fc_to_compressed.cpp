// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_fc_to_compressed.hpp"

#include <algorithm>
#include <memory>

#include "compressed_weights_pattern.hpp"
#include "graph/impls/cm/fully_connected_woq_u2_gnk.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;

namespace {

// [G, N, gs] u2 -> Transpose{1, 0, 2} -> Reshape [N, G * gs]
bool is_gnk_u2_pattern(const std::shared_ptr<op::FullyConnected>& fc,
                       const std::shared_ptr<ov::Node>& weights,
                       const std::shared_ptr<ov::Node>& transpose_order,
                       const ov::PartialShape& reshaped) {
    if (weights->get_element_type() != ov::element::u2 || !fc->get_transpose_b()) {
        return false;
    }
    const auto& w_pshape = weights->get_output_partial_shape(0);
    if (!w_pshape.is_static() || w_pshape.size() != 3) {
        return false;
    }
    const auto order = ov::as_type_ptr<ov::op::v0::Constant>(transpose_order);
    const auto w = w_pshape.to_shape();
    return order && order->cast_vector<int64_t>() == std::vector<int64_t>{1, 0, 2} && reshaped.is_static() && reshaped.size() == 2 &&
           reshaped[0].get_length() == static_cast<int64_t>(w[1]) && reshaped[1].get_length() == static_cast<int64_t>(w[0] * w[2]);
}

bool is_one_row_pshape(const ov::PartialShape& ps, int64_t last_dim) {
    if (ps.rank().is_dynamic() || ps.size() == 0 || !ps[ps.size() - 1].is_static() || ps[ps.size() - 1].get_length() != last_dim) {
        return false;
    }
    for (size_t i = 0; i + 1 < ps.size(); ++i) {
        if (!ps[i].is_static() || ps[i].get_length() != 1) {
            return false;
        }
    }
    return true;
}

// Returns nullptr if the CM u2 GNK kernel does not accept this FC. scale / zp may be Constants or runtime nodes; nodes created
// here (besides Constants) are appended to new_nodes.
std::shared_ptr<op::FullyConnectedCompressed> try_create_gnk_u2_fc(const std::shared_ptr<op::FullyConnected>& fc,
                                                                    const std::shared_ptr<ov::Node>& weights,
                                                                    const ov::Output<ov::Node>& bias,
                                                                    const std::shared_ptr<ov::Node>& scale,
                                                                    const std::shared_ptr<ov::Node>& zp,
                                                                    const cldnn::device_info& device_info,
                                                                    bool cm_jit_supported,
                                                                    ov::NodeVector& new_nodes) {
    const auto& w_shape = weights->get_output_shape(0);
    const auto& a_pshape = fc->get_input_partial_shape(0);
    const auto out_et = fc->get_output_element_type(0);
    const auto bias_node = bias.get_node_shared_ptr();
    const bool a_ok = fc->get_input_element_type(0) == ov::element::f16 && a_pshape.rank().is_static() && a_pshape.size() >= 2 &&
                      a_pshape[a_pshape.size() - 1].is_static() &&
                      a_pshape[a_pshape.size() - 1].get_length() == static_cast<int64_t>(w_shape[0] * w_shape[2]);
    const bool out_ok = out_et == ov::element::f16 || out_et == ov::element::f32;
    const bool bias_ok = ov::is_type<op::Placeholder>(bias_node) ||
                         ((bias_node->get_output_element_type(0) == ov::element::f16 || bias_node->get_output_element_type(0) == ov::element::f32) &&
                          is_one_row_pshape(fc->get_output_partial_shape(0), static_cast<int64_t>(w_shape[1])) &&
                          is_one_row_pshape(bias_node->get_output_partial_shape(0), static_cast<int64_t>(w_shape[1])));
    if (!a_ok || !out_ok || !bias_ok ||
        !cm::woq_u2_accepts_gnk(device_info,
                                cm_jit_supported,
                                weights->get_element_type(),
                                weights->get_output_partial_shape(0),
                                scale->get_element_type(),
                                scale->get_output_partial_shape(0),
                                true,
                                zp->get_element_type(),
                                zp->get_output_partial_shape(0))) {
        return nullptr;
    }

    const ov::Shape gn_shape{w_shape[0], w_shape[1]};
    auto to_gn = [&](const std::shared_ptr<ov::Node>& node) -> std::shared_ptr<ov::Node> {
        if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            auto reshaped = std::make_shared<ov::op::v0::Constant>(*constant, gn_shape);
            ov::copy_weightless_cache_attr(constant, reshaped);
            return reshaped;
        }
        if (node->get_output_shape(0) == gn_shape) {
            return node;
        }
        auto shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{gn_shape.size()}, gn_shape);
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(node, shape, false);
        new_nodes.push_back(shape);
        new_nodes.push_back(reshaped);
        return reshaped;
    };

    auto gnk_zp = to_gn(zp);
    if (gnk_zp->get_element_type() != ov::element::u8) {
        auto zp_u8 = std::make_shared<ov::op::v0::Convert>(gnk_zp, ov::element::u8);
        if (auto zp_constant = ov::as_type_ptr<ov::op::v0::Constant>(gnk_zp)) {
            ov::copy_weightless_cache_attr(zp_constant, zp_u8);
        }
        new_nodes.push_back(zp_u8);
        gnk_zp = zp_u8;
    }
    auto gnk_fc = std::make_shared<op::FullyConnectedCompressed>(fc->input_value(0),
                                                                 weights,
                                                                 bias,
                                                                 to_gn(scale),
                                                                 gnk_zp,
                                                                 fc->get_output_type(),
                                                                 true,
                                                                 false,
                                                                 false,
                                                                 op::FcWeightsLayout::GNK);
    new_nodes.push_back(gnk_fc);
    return gnk_fc;
}

}  // namespace

ConvertFullyConnectedToFullyConnectedCompressed::ConvertFullyConnectedToFullyConnectedCompressed(const cldnn::device_info& device_info,
                                                                                                 bool cm_jit_supported)
    : m_device_info(device_info),
      m_cm_jit_supported(cm_jit_supported) {
    auto data_m = any_input();
    auto bias_m = any_input();

    FC_COMPRESSED_WEIGHT_PATTERN

    auto fully_connected_m = wrap_type<op::FullyConnected>({data_m, compressed_weights_input_m, bias_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        OPENVINO_ASSERT(pattern_map.count(fully_connected_m));
        OPENVINO_ASSERT(pattern_map.count(mul_const_m));
        OPENVINO_ASSERT(pattern_map.count(decompressed_weights_m));
        OPENVINO_ASSERT(pattern_map.count(bias_m));
        auto fc = ov::as_type_ptr<op::FullyConnected>(pattern_map.at(fully_connected_m).get_node_shared_ptr());
        if (!fc || transformation_callback(fc)) {
            return false;
        }
        const bool has_transpose_before_reshape = pattern_map.count(transpose_before_reshape_m) != 0U;
        const bool has_transpose = pattern_map.count(transpose_m) != 0U;
        // An optional Convert absorbed by mul_const_convert_m carries the precision the graph used for the
        // scale (e.g. f32 -> f16 inserted by ConvertPrecision). Keep it for runtime scales: stripping it would
        // leak the source precision into the FC scale input. Constants need no Convert because Convert(Constant)
        // is constant-folded long before this pass.
        const bool scale_convert_absorbed =
            pattern_map.count(mul_const_convert_m) > 0 && !ov::is_type<ov::op::v0::Constant>(pattern_map.at(mul_const_m).get_node());
        const ov::Output<Node> scale_output = scale_convert_absorbed ? pattern_map.at(mul_const_convert_m) : pattern_map.at(mul_const_m);
        auto scale_shape = scale_output.get_shape();
        const bool with_zero_point = pattern_map.count(subtract_m) > 0;
        bool sub_with_convert = pattern_map.count(sub_convert_const_m) > 0;

        if (!fc->get_input_partial_shape(1).is_static()) {
            return false;
        }
        auto weight_shape = fc->get_input_shape(1);
        bool is_weight_3d = (std::count_if(weight_shape.begin(), weight_shape.end(), [](size_t d) {
                                 return d > 1;
                             }) == 3);
        bool weight_u8 = false;
        const std::shared_ptr<ov::Node> weights_key = pattern_map.count(weights_m) ? weights_m : std::shared_ptr<ov::Node>(weights_param_m);
        const auto weight_ptr = pattern_map.at(weights_key).get_node_shared_ptr();
        const bool weights_are_constant = ov::is_type<ov::op::v0::Constant>(weight_ptr);
        // A scale/zp rank above the squeezed weights is grouped per the rank convention ([G, N] style) —
        // unless the dequantized output carried an extra leading unit batch dim that the final Reshape
        // squeezed away (weights [1, N, K] or [N, K] broadcast by [1, N, 1] scale, flattened to [N, K]):
        // then the extra parameter dim is a batch, not a group axis. MoveFCReshapeToWeights normalizes such
        // graphs upstream for Constants, but runtime scale/zp Parameters reach this pass with the 3D shapes
        // intact. Read the pre-squeeze Multiply shape (never the weights node: weights_param_m may be dynamic).
        const auto dequantized_pshape = pattern_map.at(mul_m).get_partial_shape();
        const bool weights_batch_squeezed = dequantized_pshape.is_static() && dequantized_pshape.size() == weight_shape.size() + 1 &&
                                            dequantized_pshape[0] == 1 &&
                                            std::equal(weight_shape.begin(), weight_shape.end(), dequantized_pshape.to_shape().begin() + 1);
        bool grouped = scale_shape.size() == weight_shape.size() + 1 && (!weights_batch_squeezed || scale_shape.back() != 1);
        if (has_transpose_before_reshape) {
            if (weight_ptr->get_element_type() != ov::element::u2) {
                return false;
            }
            if (!weights_are_constant) {
                const auto& group_shape =
                    pattern_map.at(transpose_before_reshape_input_m).get_node()->get_input_partial_shape(0);
                if (!group_shape.is_static()) {
                    return false;
                }
                const auto shape = group_shape.to_shape();
                const ov::Shape group_dims(shape.begin() + 2, shape.end());
                // The runtime UINT2 batch/feature swap processes groups of 64 elements.
                if (ov::shape_size(group_dims) % 64 != 0) {
                    return false;
                }
            }
        }
        if (weight_ptr->get_element_type() == ov::element::u8 || weight_ptr->get_element_type() == ov::element::i8) {
            weight_u8 = true;
        }

        std::vector<std::shared_ptr<ov::Node>> result_nodes = {};
        auto reshape_input = [has_transpose, grouped, is_weight_3d, &result_nodes](std::shared_ptr<ov::Node> node) {
            const auto& partial_shape = node->get_output_partial_shape(0);
            OPENVINO_ASSERT(partial_shape.is_static());
            const ov::Shape current_shape = partial_shape.to_shape();
            if (current_shape.size() <= 2) {
                return node;
            }

            ov::Shape new_shape;
            if (current_shape.size() == 3) {
                if (is_weight_3d) {
                    return node;
                }
                new_shape = (has_transpose || !grouped) ? ov::Shape{current_shape[0] * current_shape[1], current_shape[2]}
                                                        : ov::Shape{current_shape[0], current_shape[1] * current_shape[2]};
            } else if (current_shape.size() == 4 && is_weight_3d) {
                new_shape = (has_transpose || !grouped) ? ov::Shape{current_shape[0], current_shape[1] * current_shape[2], current_shape[3]}
                                                        : ov::Shape{current_shape[0], current_shape[1], current_shape[2] * current_shape[3]};
            } else if (current_shape.size() == 4 && !is_weight_3d) {
                new_shape = (has_transpose || !grouped) ? ov::Shape{current_shape[0] * current_shape[1] * current_shape[2], current_shape[3]}
                                                        : ov::Shape{current_shape[0] * current_shape[1], current_shape[2] * current_shape[3]};
            } else {
                OPENVINO_THROW("Unexpected constant shape rank ", current_shape.size(), " with is_weight_3d=", is_weight_3d);
            }
            if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
                auto new_constant = std::make_shared<ov::op::v0::Constant>(*constant, new_shape);
                ov::copy_weightless_cache_attr(constant, new_constant);
                return std::static_pointer_cast<ov::Node>(new_constant);
            }
            auto shape_const =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{new_shape.size()}, std::vector<int64_t>(new_shape.begin(), new_shape.end()));
            auto reshape = std::make_shared<ov::op::v1::Reshape>(node, shape_const, false);
            reshape->set_friendly_name(node->get_friendly_name() + "_reshape");
            ov::copy_runtime_info(node, {shape_const, reshape});
            result_nodes.push_back(shape_const);
            result_nodes.push_back(reshape);
            return std::static_pointer_cast<ov::Node>(reshape);
        };

        auto convert_zp_const = [&](std::shared_ptr<ov::Node> node) {
            auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
            const auto zp_type = node->get_element_type();
            std::shared_ptr<ov::Node> result = node;
            // Convert ZP to u8 (or i8 for a scalar i4 ZP)
            if (zp_type == ov::element::u8) {
                result = node;
            } else if (zp_type == ov::element::u4 || zp_type == ov::element::u3 || zp_type == ov::element::u2) {
                result = std::make_shared<ov::op::v0::Convert>(node, ov::element::u8);
                // Only unsigned ZP types can be converted to u8.
            } else if (weight_u8 && sub_with_convert && !zp_type.is_signed()) {
                result = std::make_shared<ov::op::v0::Convert>(node, ov::element::u8);
            } else if (zp_type == ov::element::i4 && node->get_output_partial_shape(0).is_static() &&
                       ov::shape_size(node->get_output_shape(0)) == 1) {
                // oneDNN doesn't support sub-byte per-tensor (common) zero points, so a scalar i4 ZP is converted to i8.
                result = std::make_shared<ov::op::v0::Convert>(node, ov::element::i8);
            }

            if (result != node) {
                ov::copy_runtime_info(node, result);
                if (constant) {
                    ov::copy_weightless_cache_attr(constant, result);
                }
            }
            return result;
        };

        // u2 GNK weights can be passed to the CM kernel as is (scale / zp [G, N]) instead of being permuted to NK.
        if (has_transpose_before_reshape && pattern_map.count(weights_reshape_m) == 0 && with_zero_point &&
            is_gnk_u2_pattern(fc,
                              weight_ptr,
                              pattern_map.at(transpose_const_m).get_node_shared_ptr(),
                              pattern_map.at(transpose_before_reshape_m).get_node()->get_output_partial_shape(0))) {
            ov::NodeVector gnk_nodes;
            if (auto gnk_fc = try_create_gnk_u2_fc(fc,
                                                   weight_ptr,
                                                   pattern_map.at(bias_m),
                                                   scale_output.get_node_shared_ptr(),
                                                   pattern_map.at(sub_const_m).get_node_shared_ptr(),
                                                   m_device_info,
                                                   m_cm_jit_supported,
                                                   gnk_nodes)) {
                gnk_fc->set_friendly_name(fc->get_friendly_name());
                ov::copy_runtime_info(m.get_matched_nodes(), gnk_nodes);
                ov::replace_node(fc, gnk_fc);
                return true;
            }
        }

        const ov::Output<Node>& fc_input_a = fc->input(0).get_source_output();
        const auto& scale = has_transpose_before_reshape ? scale_output.get_node_shared_ptr() : reshape_input(scale_output.get_node_shared_ptr());
        std::shared_ptr<ov::Node> optional_zero_point = nullptr;

        if (with_zero_point) {
            // A Reshape over a precision-Convert of an integer zero point carries the converted precision
            // (e.g. f16), while FullyConnectedCompressed requires the integer value: rebuild the Reshape
            // directly over the integer source, the way the weights path drops its Convert.
            auto normalize_zp_precision = [&result_nodes, &sub_with_convert](std::shared_ptr<ov::Node> node) -> std::shared_ptr<ov::Node> {
                const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(node);
                if (!reshape) {
                    return node;
                }
                const auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(reshape->get_input_node_shared_ptr(0));
                if (!zp_convert) {
                    return node;
                }
                const auto zp_src = zp_convert->input_value(0);
                if (zp_src.get_element_type().is_real()) {
                    // Nothing to recover: the source precision is already floating point.
                    return node;
                }
                // The graph did carry a precision Convert for this ZP; keep signalling it to convert_zp_const.
                sub_with_convert = true;
                auto reshaped_zp = std::make_shared<ov::op::v1::Reshape>(zp_src, reshape->input_value(1), reshape->get_special_zero());
                reshaped_zp->set_friendly_name(node->get_friendly_name() + "_int_zp");
                ov::copy_runtime_info({node, zp_convert}, reshaped_zp);
                result_nodes.push_back(reshaped_zp);
                return reshaped_zp;
            };
            const auto zp_value = normalize_zp_precision(pattern_map.at(sub_const_m).get_node_shared_ptr());
            const auto zero_point = has_transpose_before_reshape ? zp_value : reshape_input(zp_value);
            optional_zero_point = convert_zp_const(zero_point);
        }

        std::shared_ptr<ov::Node> fc_input_b = weight_ptr;
        if (weights_are_constant && !has_transpose_before_reshape) {
            fc_input_b = reshape_input(weight_ptr);
        } else if (pattern_map.count(weights_reshape_m)) {
            fc_input_b = pattern_map.at(weights_reshape_m).get_node_shared_ptr();
        }
        std::shared_ptr<ov::Node> fc_input_scale = scale;
        std::shared_ptr<ov::Node> fc_input_zp = optional_zero_point;
        // Scale/ZP share the weights layout; transpose_b may be false (e.g. compressed parameter weights from ConvertMatMulToFullyConnected).
        bool transpose_b_scale = fc->get_transpose_b();
        bool transpose_b_zp = fc->get_transpose_b();
        std::shared_ptr<ov::Node> fc_input_bias = pattern_map.at(bias_m).get_node_shared_ptr();
        if (with_zero_point && ov::is_type<ov::op::v0::Convert>(optional_zero_point)) {
            result_nodes.push_back(optional_zero_point);
        }

        if (fc_input_b->get_output_partial_shape(0).size() != fc_input_scale->get_shape().size()) {
            OPENVINO_ASSERT(!weights_are_constant);
            ov::Shape weight_shape_final(fc_input_scale->get_shape().size(), 1);
            for (size_t i = weight_shape.size() - 1, idx = fc_input_scale->get_shape().size() - 1;; --i) {
                if (weight_shape[i] > 1) {
                    weight_shape_final[idx--] = weight_shape[i];
                }
                if (i == 0) {
                    break;
                }
            }
            if (has_transpose) {
                std::swap(weight_shape_final[0], weight_shape_final[1]);
            }
            std::shared_ptr<ov::Node> weight_shape_const =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{weight_shape_final.size()}, weight_shape_final);
            fc_input_b = std::make_shared<ov::op::v1::Reshape>(fc_input_b, weight_shape_const, false);
            result_nodes.push_back(weight_shape_const);
            result_nodes.push_back(fc_input_b);
        }

        if (has_transpose) {
            const auto& transpose = pattern_map
                                        .at(has_transpose_before_reshape ? transpose_before_reshape_input_m : transpose_after_reshape_m)
                                        .get_node_shared_ptr();
            std::shared_ptr<ov::Node> transpose_const = pattern_map.at(transpose_const_m).get_node_shared_ptr();
            if (ov::shape_size(transpose_const->get_shape()) != fc_input_b->get_output_partial_shape(0).size()) {
                std::vector<int32_t> new_order(fc_input_b->get_output_partial_shape(0).size());
                std::iota(new_order.begin(), new_order.end(), 0);
                std::swap(new_order[new_order.size() - 1], new_order[new_order.size() - 2]);
                transpose_const = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{new_order.size()}, new_order);
            }

            fc_input_b = transpose->clone_with_new_inputs({fc_input_b->output(0), transpose_const});
            result_nodes.push_back(fc_input_b);

            // Scale/ZP are taken from before the weights Transpose, so their layout is the opposite of the FC weights.
            transpose_b_scale = !fc->get_transpose_b();
            transpose_b_zp = !fc->get_transpose_b();
        }

        if (has_transpose_before_reshape) {
            const auto& reshape = pattern_map.at(transpose_before_reshape_m).get_node_shared_ptr();
            const auto reshape_const_node = pattern_map.at(transpose_before_reshape_const_m).get_node_shared_ptr();
            fc_input_b = reshape->clone_with_new_inputs({fc_input_b->output(0), reshape_const_node});
            result_nodes.push_back(fc_input_b);

            auto reshape_squeeze = [&](std::shared_ptr<ov::Node> node) {
                const auto& shape = node->get_output_shape(0);
                const auto output_rank = fc_input_b->get_output_shape(0).size();
                if (shape.size() <= output_rank) {
                    return node;
                }

                ov::Shape output_shape(shape.begin(), shape.begin() + output_rank - 1);
                output_shape.push_back(ov::shape_size(ov::Shape(shape.begin() + output_rank - 1, shape.end())));
                auto shape_const = ov::op::v0::Constant::create(ov::element::i32,
                                                                ov::Shape{output_shape.size()},
                                                                output_shape);
                auto reshaped = std::make_shared<ov::op::v1::Reshape>(node, shape_const, false);
                ov::copy_runtime_info(node, {shape_const, reshaped});
                result_nodes.push_back(shape_const);
                result_nodes.push_back(reshaped);
                return std::static_pointer_cast<ov::Node>(reshaped);
            };

            fc_input_scale = reshape_squeeze(fc_input_scale);
            if (with_zero_point) {
                fc_input_zp = reshape_squeeze(fc_input_zp);
            }
        }

        if (pattern_map.count(mul2_m)) {
            auto mul2_op_const = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(mul2_const_m).get_node_shared_ptr());
            fc_input_scale = ov::op::util::make_try_fold<ov::op::v1::Multiply>(fc_input_scale, mul2_op_const);
            // With a Parameter scale this can't fold and stays an executable Multiply, so it needs runtime info.
            result_nodes.push_back(fc_input_scale);
        }

        std::shared_ptr<ov::Node> new_fc = nullptr;
        if (with_zero_point) {
            new_fc = std::make_shared<op::FullyConnectedCompressed>(fc_input_a,
                                                                    fc_input_b,
                                                                    fc_input_bias,
                                                                    fc_input_scale,
                                                                    fc_input_zp,
                                                                    fc->get_output_type(),
                                                                    fc->get_transpose_b(),
                                                                    transpose_b_scale,
                                                                    transpose_b_zp,
                                                                    fc->get_weights_layout());
        } else {
            new_fc = std::make_shared<op::FullyConnectedCompressed>(fc_input_a,
                                                                    fc_input_b,
                                                                    fc_input_bias,
                                                                    fc_input_scale,
                                                                    fc->get_output_type(),
                                                                    fc->get_transpose_b(),
                                                                    transpose_b_scale,
                                                                    transpose_b_zp,
                                                                    fc->get_weights_layout());
        }

        result_nodes.push_back(new_fc);
        new_fc->set_friendly_name(fc->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), result_nodes);
        ov::replace_node(fc, new_fc);

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(fully_connected_m, "ConvertFullyConnectedToFullyConnectedCompressed");
    this->register_matcher(m, callback);
}

ConvertGGUFFullyConnectedCompressed::ConvertGGUFFullyConnectedCompressed() {
    auto fc_m = wrap_type<ov::op::internal::FullyConnectedCompressed>();
    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& matcher) {
        auto fc = ov::as_type_ptr<ov::op::internal::FullyConnectedCompressed>(matcher.get_match_root());
        if (!fc || transformation_callback(fc) || !fc->get_input_element_type(1).is_gguf_block()) {
            return false;
        }

        auto is_empty_optional = [](const ov::Output<ov::Node>& value) {
            auto constant = ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr());
            return constant && (value.get_element_type() == ov::element::dynamic ||
                                (value.get_partial_shape().is_static() && ov::shape_size(value.get_shape()) == 0));
        };

        auto activation = fc->input_value(0);
        const auto& weight = fc->input_value(1);
        std::shared_ptr<ov::Node> restore_shape;
        const auto rank = activation.get_partial_shape().rank();
        if (rank.is_static() && rank.get_length() > 3) {
            const auto weight_shape = weight.get_shape();
            OPENVINO_ASSERT(weight_shape.size() == 2, "GGUF FC requires a 2D weight");
            auto shape = std::make_shared<ov::op::v3::ShapeOf>(activation, ov::element::i64);
            auto scalar = [](int64_t value) {
                return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {value});
            };
            auto prefix = std::make_shared<ov::op::v8::Slice>(shape, scalar(0), scalar(rank.get_length() - 1), scalar(1));
            restore_shape = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{prefix, scalar(static_cast<int64_t>(weight_shape[0]))}, 0);
            const std::vector<int64_t> flat_dims{-1, static_cast<int64_t>(weight_shape[1])};
            std::shared_ptr<ov::op::v1::Reshape> flat;
            for (const auto& target : activation.get_target_inputs()) {
                auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(target.get_node()->shared_from_this());
                if (!reshape || target.get_index() != 0 || reshape->get_special_zero())
                    continue;
                auto dims = ov::as_type_ptr<ov::op::v0::Constant>(reshape->get_input_node_shared_ptr(1));
                if (dims && dims->get_element_type() == ov::element::i64 && dims->get_shape() == ov::Shape{2} &&
                    dims->cast_vector<int64_t>() == flat_dims) {
                    flat = reshape;
                    break;
                }
            }
            if (!flat) {
                auto flat_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, flat_dims);
                flat = std::make_shared<ov::op::v1::Reshape>(activation, flat_shape, false);
                ov::copy_runtime_info(fc, flat);
            }
            activation = flat;
            ov::copy_runtime_info(fc, {shape, prefix, restore_shape});
        }
        ov::Output<ov::Node> bias = fc->input_value(2);
        bool has_bias = !is_empty_optional(bias) && !ov::is_type<ov::intel_gpu::op::Placeholder>(bias.get_node_shared_ptr());
        if (has_bias) {
            if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(bias.get_node_shared_ptr())) {
                const auto values = constant->cast_vector<double>();
                has_bias = !std::all_of(values.begin(), values.end(), [](double value) { return value == 0.; });
            }
        }
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {1.0f});
        auto zero_point = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto gpu_fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(activation,
                                                                                 weight,
                                                                                 no_bias,
                                                                                 scale,
                                                                                 zero_point,
                                                                                 fc->get_output_element_type(0));
        std::shared_ptr<ov::Node> replacement = gpu_fc;
        if (restore_shape) {
            const auto output_shape = fc->get_output_partial_shape(0);
            const auto targets = fc->output(0).get_target_inputs();
            if (!has_bias && targets.size() == 1) {
                const auto swish = ov::as_type_ptr<ov::op::v4::Swish>(targets.begin()->get_node()->shared_from_this());
                if (swish && swish->get_input_size() == 1) {
                    const auto flat_swish = swish->clone_with_new_inputs({gpu_fc});
                    flat_swish->set_friendly_name(swish->get_friendly_name());
                    replacement = std::make_shared<ov::op::v1::Reshape>(flat_swish, restore_shape, false);
                    replacement->set_friendly_name(swish->get_friendly_name() + "/restore_shape");
                    ov::copy_runtime_info(fc, gpu_fc);
                    ov::copy_runtime_info(swish, {flat_swish, replacement});
                    ov::replace_node(swish, replacement);
                    return true;
                }
            }
            const bool singleton_prefix = std::all_of(output_shape.begin(), output_shape.end() - 2,
                                                      [](const ov::Dimension& dimension) { return dimension == 1; });
            if (!has_bias && singleton_prefix && targets.size() == 1) {
                const auto binary = targets.begin()->get_node()->shared_from_this();
                if (ov::is_type<ov::op::v1::Add>(binary) || ov::is_type<ov::op::v1::Multiply>(binary)) {
                    const auto arithmetic = ov::as_type_ptr<ov::op::util::BinaryElementwiseArithmetic>(binary);
                    const auto peer_index = binary->input_value(0) == fc->output(0) ? 1u : 0u;
                    const auto peer = binary->input_value(peer_index);
                    const auto peer_shape = peer.get_partial_shape();
                    if (arithmetic->get_autob().m_type == ov::op::AutoBroadcastType::NUMPY &&
                        peer_shape.rank() == output_shape.rank() &&
                        peer_shape[peer_shape.size() - 1] == output_shape[output_shape.size() - 1] &&
                        std::all_of(peer_shape.begin(), peer_shape.end() - 2,
                                    [](const ov::Dimension& dimension) { return dimension == 1; })) {
                        const auto flat_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2},
                            std::vector<int64_t>{-1, static_cast<int64_t>(weight.get_shape()[0])});
                        const auto flat_peer = std::make_shared<ov::op::v1::Reshape>(peer, flat_shape, false);
                        auto inputs = binary->input_values();
                        inputs[peer_index] = flat_peer;
                        inputs[1 - peer_index] = gpu_fc;
                        const auto flat_binary = binary->clone_with_new_inputs(inputs);
                        flat_binary->set_friendly_name(binary->get_friendly_name());
                        const auto prefix = ov::op::v0::Constant::create(ov::element::i64,
                            ov::Shape{output_shape.size() - 2}, std::vector<int64_t>(output_shape.size() - 2, 1));
                        const auto binary_shape = std::make_shared<ov::op::v3::ShapeOf>(flat_binary, ov::element::i64);
                        const auto restored = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix, binary_shape}, 0);
                        replacement = std::make_shared<ov::op::v1::Reshape>(flat_binary, restored, false);
                        replacement->set_friendly_name(binary->get_friendly_name() + "/restore_shape");
                        ov::copy_runtime_info(fc, gpu_fc);
                        ov::copy_runtime_info(binary, {flat_peer, flat_binary, prefix, binary_shape, restored, replacement});
                        ov::replace_node(binary, replacement);
                        return true;
                    }
                }
            }
            if (!has_bias && singleton_prefix && output_shape.size() == 4 &&
                weight.get_element_type() == ov::element::gguf_q4_k && targets.size() == 1 &&
                ov::is_type<ov::op::v1::Reshape>(targets.begin()->get_node())) {
                auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1});
                replacement = std::make_shared<ov::op::v0::Unsqueeze>(gpu_fc, axes);
            } else {
                replacement = std::make_shared<ov::op::v1::Reshape>(gpu_fc, restore_shape, false);
            }
        }
        if (has_bias) {
            const auto bias_rank = bias.get_partial_shape().rank();
            if (rank.is_static() && bias_rank.is_static() && bias_rank.get_length() < rank.get_length()) {
                const auto prefix_length = static_cast<size_t>(rank.get_length() - bias_rank.get_length());
                const auto prefix = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{prefix_length},
                                                              std::vector<int64_t>(prefix_length, 1));
                const auto bias_shape = std::make_shared<ov::op::v3::ShapeOf>(bias, ov::element::i64);
                const auto aligned_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix, bias_shape}, 0);
                const auto aligned_bias = std::make_shared<ov::op::v1::Reshape>(bias, aligned_shape, false);
                ov::copy_runtime_info(fc, {prefix, bias_shape, aligned_shape, aligned_bias});
                bias = aligned_bias;
            }
            replacement = std::make_shared<ov::op::v1::Add>(replacement, bias);
        }
        replacement->set_friendly_name(fc->get_friendly_name());
        ov::copy_runtime_info(fc, {gpu_fc, replacement});
        ov::replace_node(fc, replacement);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(fc_m, "ConvertGGUFFullyConnectedCompressed");
    register_matcher(matcher, callback);
}

}  // namespace ov::intel_gpu
