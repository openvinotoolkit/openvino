// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/activations_scaling.hpp"

#include <memory>

#include "itt.hpp"
#include "low_precision/convolution.hpp"
#include "low_precision/convolution_backprop_data.hpp"
#include "low_precision/fake_quantize_decomposition.hpp"
#include "low_precision/fold_convert.hpp"
#include "low_precision/fuse_convert.hpp"
#include "low_precision/group_convolution.hpp"
#include "low_precision/low_precision.hpp"
#include "low_precision/mat_mul.hpp"
#include "low_precision/multiply_to_group_convolution.hpp"
#include "low_precision/mvn.hpp"
#include "low_precision/network_helper.hpp"
#include "low_precision/recurrent_cell.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/group_normalization.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/pass/validate.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/common_optimizations/lin_op_sequence_fusion.hpp"
#include "transformations/common_optimizations/move_eltwise_up_data_movement.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/common_optimizations/shared_ops_optimization.hpp"
#include "transformations/rt_info/dequantization_node.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v6 = ov::op::v6;
namespace v12 = ov::op::v12;

namespace ov::pass {

namespace {
const auto is_scalar_node = [](const ov::Output<ov::Node>& output) -> bool {
    const auto shape = output.get_partial_shape();
    if (shape.is_dynamic())
        return false;
    return ov::shape_size(shape.to_shape()) == 1;
};

const auto is_non_const_node = [](const ov::Output<ov::Node>& output) -> bool {
    return !ov::is_type<v0::Constant>(output.get_node());
};
}  // namespace

activations_scaling::ScaleDownSingleLayer::ScaleDownSingleLayer(float scale_factor, ov::element::Type scaled_prec) {
    MATCHER_SCOPE(ScaleDownSingleLayer);

    auto activation_m = pattern::any_input();
    auto weights_m = pattern::any_input();
    // All of these are linear in the data input (input 0): op(x / s) = op(x) / s
    auto convolution_m =
        pattern::wrap_type<v1::Convolution, v1::GroupConvolution>({activation_m, weights_m}) |
        pattern::wrap_type<v1::ConvolutionBackpropData>({activation_m, weights_m}) |
        pattern::wrap_type<v1::ConvolutionBackpropData>({activation_m, weights_m, pattern::any_input()});
    auto matmul_m = pattern::wrap_type<v0::MatMul>({activation_m, weights_m});
    auto moe_m = ov::pass::pattern::wrap_type<ov::op::internal::MOECompressed>();
    auto scaled_op_m = convolution_m | matmul_m | moe_m;

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        OPENVINO_ASSERT(pattern_map.count(convolution_m) || pattern_map.count(matmul_m) || pattern_map.count(moe_m),
                        "Not found any Convolution, GroupConvolution, ConvolutionBackpropData, MatMul or "
                        "MOECompressed layer");

        auto insert_scale_down_layer = [&](std::shared_ptr<ov::Node>& node, const size_t input_idx) {
            const std::vector<float> scale_down_value = {1.f / scale_factor};
            const auto src = node->input(input_idx).get_source_output();

            auto scale_const =
                register_new_node<ov::op::v0::Constant>(src.get_element_type(), ov::Shape(), scale_down_value);
            auto scale_down_layer = register_new_node<v1::Multiply>(src, scale_const);
            scale_down_layer->set_friendly_name(node->get_friendly_name() + "_scale_down_in" +
                                                std::to_string(input_idx));
            ov::copy_runtime_info(node, scale_down_layer);

            if (scale_down_layer->output(0).get_element_type() != scaled_prec) {
                auto convert_prec = register_new_node<v0::Convert>(scale_down_layer->output(0), scaled_prec);
                node->input(input_idx).replace_source_output(convert_prec->output(0));
            } else {
                node->input(input_idx).replace_source_output(scale_down_layer->output(0));
            }
        };

        // scale_down and scale_up layers will be added around scaled_op
        std::shared_ptr<ov::Node> scaled_op = nullptr;

        if (pattern_map.count(convolution_m))
            scaled_op = pattern_map.at(convolution_m).get_node_shared_ptr();

        if (pattern_map.count(matmul_m))
            scaled_op = pattern_map.at(matmul_m).get_node_shared_ptr();

        bool is_moe = false;
        if (pattern_map.count(moe_m)) {
            scaled_op = pattern_map.at(moe_m).get_node_shared_ptr();
            auto moe_op = ov::as_type_ptr<ov::op::internal::MOECompressed>(scaled_op);
            if (!moe_op)
                return false;

            if (moe_op->get_config().expert_type != ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP)
                return false;

            OPENVINO_ASSERT(moe_op->get_input_size() == 9 || moe_op->get_input_size() == 11,
                            "Unexpected input size for MOECompressed: ",
                            moe_op->get_input_size());

            const size_t bias_up_idx = moe_op->get_config().has_zp ? 6u : 5u;
            const size_t bias_down_idx = moe_op->get_input_size() - 1u;
            insert_scale_down_layer(scaled_op, bias_up_idx);
            insert_scale_down_layer(scaled_op, bias_down_idx);
            moe_op->set_scale_factor(scale_factor);
            is_moe = true;
        }

        if (transformation_callback(scaled_op))
            return false;

        // If a decompressed_to_f32 Convert node is present, we need to add scale_up layer after it.
        std::shared_ptr<ov::Node> output_of_scaled_op = scaled_op;
        auto child_node = scaled_op->get_output_target_inputs(0).begin()->get_node();
        if (scaled_op->get_output_target_inputs(0).size() == 1 && ov::is_type<v0::Convert>(child_node) &&
            ov::is_conversion_disabled(child_node->shared_from_this(), element::f16) &&
            constant_folding_is_disabled(child_node->shared_from_this())) {
            output_of_scaled_op = child_node->shared_from_this();
        }

        const std::vector<float> scale_up_value = {scale_factor};
        auto output_prec = output_of_scaled_op->output(0).get_element_type();

        // adding a scale_down layer before the target node
        insert_scale_down_layer(scaled_op, 0);
        if (!is_moe && scaled_op->input(1).get_element_type() != scaled_prec) {
            auto convert_prec1 = std::make_shared<v0::Convert>(scaled_op->input(1).get_source_output(), scaled_prec);
            scaled_op->input(1).replace_source_output(convert_prec1->output(0));
        }

        scaled_op->revalidate_and_infer_types();

        std::set<ov::Input<ov::Node>> target_inputs;

        // If the target node has a bias layer, scale_up layer will be added after the bias layer.
        // So, we need to scale_down the bias layer too.
        bool has_bias = false;
        size_t bias_index = 1;
        if (!is_moe) {
            if (scaled_op->get_output_target_inputs(0).size() == 1 && ov::is_type<v1::Add>(child_node)) {
                bias_index = (child_node->get_input_node_shared_ptr(0) == scaled_op) ? 1 : 0;
                const auto& bias_pshape = child_node->get_input_partial_shape(bias_index);
                if (bias_pshape.is_static()) {
                    const auto& bias_shape = bias_pshape.get_shape();
                    const bool per_channel = std::count_if(bias_shape.begin(), bias_shape.end(), [](size_t x) {
                                                 return x > 1;
                                             }) == 1;
                    if (ov::shape_size(bias_shape) == 1 || per_channel) {
                        has_bias = true;
                    }
                }
            }
        }

        auto original_output = has_bias ? child_node->output(0) : output_of_scaled_op->output(0);
        if (has_bias) {
            auto add = child_node->shared_from_this();
            output_prec = add->get_output_element_type(0);
            target_inputs = add->get_output_target_inputs(0);
            insert_scale_down_layer(add, bias_index);
            add->revalidate_and_infer_types();
            if (add->output(0).get_element_type() != output_prec) {
                output_of_scaled_op = std::make_shared<v0::Convert>(add->output(0), output_prec);
            } else {
                output_of_scaled_op = add;
            }
        } else {
            target_inputs = output_of_scaled_op->get_output_target_inputs(0);
            if (output_of_scaled_op->output(0).get_element_type() != output_prec) {
                output_of_scaled_op = std::make_shared<v0::Convert>(output_of_scaled_op->output(0), output_prec);
            }
        }

        auto scale_up = register_new_node<v1::Multiply>(
            output_of_scaled_op->output(0),
            std::make_shared<v0::Constant>(output_of_scaled_op->output(0).get_element_type(),
                                           ov::Shape(),
                                           scale_up_value));
        scale_up->set_friendly_name(scaled_op->get_friendly_name() + "_scale_up");
        ov::copy_runtime_info(scaled_op, scale_up);
        scale_up->output(0).set_names(original_output.get_names());
        original_output.set_names({});
        for (const auto& in : target_inputs) {
            if (ov::is_type<v0::Result>(in.get_node())) {
                auto original_node = original_output.get_node_shared_ptr();
                if (original_node->get_output_size() == 1) {
                    const auto original_name = original_node->get_friendly_name();
                    original_node->set_friendly_name(scale_up->get_friendly_name());
                    scale_up->set_friendly_name(original_name);
                } else {
                    scale_up->set_friendly_name(original_node->get_friendly_name() + ".0");
                }
                break;
            }
        }
        for (auto& in : target_inputs) {
            in.replace_source_output(scale_up);
        }

        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(scaled_op_m, "ScaleDownSingleLayer");
    this->register_matcher(m, callback);
}

activations_scaling::EliminateScalarMul::EliminateScalarMul() {
    MATCHER_SCOPE(EliminateScalarMul);

    auto activation_m = pattern::any_input(is_non_const_node);
    auto convert_m = pattern::optional<v0::Convert>(activation_m);
    auto scale_const_m = pattern::wrap_type<v0::Constant>(is_scalar_node);
    auto mul_m = pattern::wrap_type<v1::Multiply>({convert_m, scale_const_m});
    // the normalization may be kept in f32
    auto post_convert_m = pattern::optional<v0::Convert>(mul_m);
    auto mvn_m = pattern::wrap_type<v6::MVN>({post_convert_m, pattern::any_input()});
    auto rms_m = pattern::wrap_type<ov::op::internal::RMS>({post_convert_m, pattern::any_input()}) |
                 pattern::wrap_type<ov::op::internal::RMS>({post_convert_m});
    auto group_norm_m =
        pattern::wrap_type<v12::GroupNormalization>({post_convert_m, pattern::any_input(), pattern::any_input()});
    auto shape_of_m = pattern::wrap_type<ov::op::util::ShapeOfBase>({post_convert_m});
    auto norm_m = mvn_m | rms_m | group_norm_m | shape_of_m;

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        const auto scale_const = ov::as_type_ptr<v0::Constant>(pattern_map.at(scale_const_m).get_node_shared_ptr());
        OPENVINO_ASSERT(scale_const && ov::shape_size(scale_const->get_shape()) == 1,
                        "EliminateScalarMul: the scale is expected to be a scalar Constant");
        const double scale = scale_const->cast_vector<double>()[0];

        if (pattern_map.count(shape_of_m) == 0 && scale < 1.0)
            return false;

        auto activation = pattern_map.at(activation_m);
        auto norm = pattern_map.at(norm_m).get_node_shared_ptr();

        if (pattern_map.count(post_convert_m)) {
            // the Convert may have other consumers
            auto convert = pattern_map.at(post_convert_m).get_node_shared_ptr();
            // clone_with_new_inputs() doesn't copy rt_info
            auto new_convert = convert->clone_with_new_inputs({activation});
            ov::copy_runtime_info(convert, new_convert);
            activation = new_convert->output(0);
        }

        norm->input(0).replace_source_output(activation);

        if (pattern_map.count(rms_m)) {
            auto rms = ov::as_type_ptr<ov::op::internal::RMS>(pattern_map.at(rms_m).get_node_shared_ptr());
            rms->set_epsilon(rms->get_epsilon() / scale / scale);
        } else if (pattern_map.count(group_norm_m)) {
            auto group_norm =
                ov::as_type_ptr<v12::GroupNormalization>(pattern_map.at(group_norm_m).get_node_shared_ptr());
            group_norm->set_epsilon(group_norm->get_epsilon() / scale / scale);
        } else if (pattern_map.count(mvn_m)) {
            auto mvn = ov::as_type_ptr<v6::MVN>(pattern_map.at(mvn_m).get_node_shared_ptr());
            auto eps_mode = mvn->get_eps_mode();
            auto eps = mvn->get_eps();
            const auto scale_f = static_cast<float>(scale);
            if (eps_mode == ov::op::MVNEpsMode::INSIDE_SQRT) {
                mvn->set_eps(eps / scale_f / scale_f);
            } else {
                mvn->set_eps(eps / scale_f);
            }
        }

        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(norm_m, "EliminateScalarMul");
    this->register_matcher(m, callback);
}

activations_scaling::MulShareTransformation::MulShareTransformation() {
    MATCHER_SCOPE(MulShareTransformation);

    auto mvn_m = pattern::wrap_type<v6::MVN>({pattern::any_input(), pattern::any_input()});
    auto rms_m = pattern::wrap_type<ov::op::internal::RMS>({pattern::any_input(), pattern::any_input()}) |
                 pattern::wrap_type<ov::op::internal::RMS>({pattern::any_input()});
    auto group_norm_m =
        pattern::wrap_type<v12::GroupNormalization>({pattern::any_input(), pattern::any_input(), pattern::any_input()});
    auto shape_of_m = pattern::wrap_type<v3::ShapeOf>({pattern::any_input()});
    auto norm_m = mvn_m | rms_m | group_norm_m | shape_of_m;

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        auto norm = pattern_map.at(norm_m).get_node_shared_ptr();

        auto parent_output = norm->get_input_source_output(0);
        if (parent_output.get_target_inputs().size() == 1)
            return false;

        for (auto& child : parent_output.get_target_inputs()) {
            if (child == norm->input(0))
                continue;

            if (ov::is_type<v1::Multiply>(child.get_node())) {
                ov::Output<ov::Node> const_input;
                for (auto input : child.get_node()->input_values()) {
                    if (input == parent_output)
                        continue;
                    const_input = input;
                }

                if (is_scalar_node(const_input) && !is_non_const_node(const_input)) {
                    norm->input(0).replace_source_output(child.get_node()->output(0));

                    auto scale_const = ov::as_type_ptr<v0::Constant>(const_input.get_node_shared_ptr());

                    if (pattern_map.count(rms_m)) {
                        auto rms = ov::as_type_ptr<ov::op::internal::RMS>(pattern_map.at(rms_m).get_node_shared_ptr());
                        auto eps = rms->get_epsilon();
                        double scale_const_val = scale_const->cast_vector<double>()[0];
                        rms->set_epsilon(eps * scale_const_val * scale_const_val);
                    } else if (pattern_map.count(group_norm_m)) {
                        auto group_norm = ov::as_type_ptr<v12::GroupNormalization>(
                            pattern_map.at(group_norm_m).get_node_shared_ptr());
                        auto eps = group_norm->get_epsilon();
                        double scale_const_val = scale_const->cast_vector<double>()[0];
                        group_norm->set_epsilon(eps * scale_const_val * scale_const_val);
                    } else if (pattern_map.count(mvn_m)) {
                        auto mvn = ov::as_type_ptr<v6::MVN>(pattern_map.at(mvn_m).get_node_shared_ptr());
                        auto eps_mode = mvn->get_eps_mode();
                        auto eps = mvn->get_eps();
                        float scale_const_val = scale_const->cast_vector<float>()[0];
                        if (eps_mode == ov::op::MVNEpsMode::INSIDE_SQRT) {
                            mvn->set_eps(eps * scale_const_val * scale_const_val);
                        } else {
                            mvn->set_eps(eps * scale_const_val);
                        }
                    }

                    return true;
                }
            }
        }

        return false;
    };

    auto m = std::make_shared<pattern::Matcher>(norm_m, "ScalarMulShareTransformation");
    this->register_matcher(m, callback);
}

activations_scaling::MoveDownScalarMul::MoveDownScalarMul() {
    MATCHER_SCOPE(MoveDownScalarMul);

    auto activation_b_m = pattern::any_input(is_non_const_node);
    auto mul_const_m = pattern::wrap_type<v0::Constant>(is_scalar_node);
    auto mul_b_m = pattern::wrap_type<v1::Multiply>({activation_b_m, mul_const_m});
    auto activation_a_m = pattern::any_input(is_non_const_node);
    auto mul_a_m = pattern::wrap_type<v1::Multiply>({activation_a_m, mul_b_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        auto mul_a = pattern_map.at(mul_a_m).get_node_shared_ptr();
        auto mul_b = pattern_map.at(mul_b_m).get_node_shared_ptr();
        auto output_type = mul_a->get_output_element_type(0);

        auto new_mul_a = std::make_shared<ov::op::TypeRelaxed<v1::Multiply>>(
            std::vector<element::Type>{output_type, output_type},
            std::vector<element::Type>{output_type},
            ov::op::TemporaryReplaceOutputType(pattern_map.at(activation_a_m), output_type).get(),
            ov::op::TemporaryReplaceOutputType(pattern_map.at(activation_b_m), output_type).get());
        new_mul_a->set_friendly_name(mul_a->get_friendly_name() + "_mm");
        ov::copy_runtime_info(mul_a, new_mul_a);

        auto new_mul_b = std::make_shared<ov::op::TypeRelaxed<v1::Multiply>>(
            std::vector<element::Type>{output_type, output_type},
            std::vector<element::Type>{output_type},
            ov::op::TemporaryReplaceOutputType(new_mul_a->output(0), output_type).get(),
            ov::op::TemporaryReplaceOutputType(pattern_map.at(mul_const_m), output_type).get());
        new_mul_b->set_friendly_name(mul_b->get_friendly_name() + "_mm");
        ov::copy_runtime_info(mul_b, new_mul_b);

        ov::replace_node(mul_a, new_mul_b);

        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(mul_a_m, "MoveDownScalarMul");
    this->register_matcher(m, callback);
}

ActivationsScaling::ActivationsScaling(float scale_factor, ov::element::Type scaled_prec)
    : m_scale_factor(scale_factor),
      m_scaled_prec(scaled_prec) {}

bool ActivationsScaling::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(ActivationsScaling);
    if (m_scale_factor <= 0.f)
        return false;

    using namespace ov::pass::low_precision;

    // a copy keeps the caller's callbacks (e.g. plugin restrictions on MoveEltwiseUpThroughDataMovScalar),
    // while the disables below don't leak to the caller
    Manager manager(*get_pass_config(), "ActivationsScaling");
    manager.set_per_pass_validation(false);
    auto pass_config = manager.get_pass_config();

    manager.register_pass<activations_scaling::ScaleDownSingleLayer>(m_scale_factor, m_scaled_prec);
    manager.register_pass<SharedOpOptimization>();

    pass_config->set_callback<activations_scaling::ScaleDownSingleLayer>(
        [scaled_prec = m_scaled_prec](const std::shared_ptr<const Node>& node) -> bool {
            return node->input(0).get_element_type() != scaled_prec;
        });

    // Move down scalar-multiply layers as much as possible
    auto params = LayerTransformation::Params(false, m_scaled_prec, {m_scaled_prec}, true, true);
    auto lpt_pass = manager.register_pass<LowPrecision>(std::vector<PrecisionsRestriction>{},
                                                        std::vector<QuantizationGranularityRestriction>{},
                                                        params);
    lpt_pass->add_main<activations_scaling::EliminateScalarMul>();
    lpt_pass->add_main<activations_scaling::MoveDownScalarMul>();

    // keeps LPT's LinOpSequenceFusion prerequisite from fusing scale Multiplies into bias Adds
    pass_config->disable<AddMultiplyFusion>();
    pass_config->disable<RecurrentCellTransformation>();
    pass_config->disable<MultiplyToGroupConvolutionTransformation>();
    pass_config->disable<ConvolutionTransformation>();
    pass_config->disable<ConvolutionBackpropDataTransformation>();
    pass_config->disable<GroupConvolutionTransformation>();
    pass_config->disable<MatMulTransformation>();
    pass_config->disable<MVNTransformation>();
    // This LPT run only moves scalar Multiply layers. FakeQuantize layers left by the INT8 LPT run (e.g. Q/K
    // quantization before SDPA) must not be decomposed again: the f16 DataPrecision interval (+/-1e15)
    // overflows f16 and turns the quantized activations into inf/NaN.
    pass_config->disable<FakeQuantizeDecompositionTransformation>();

    pass_config->set_callback<FoldConvertTransformation>([](const std::shared_ptr<const Node>& node) -> bool {
        return ov::is_dequantization_node(node);
    });
    pass_config->set_callback<FuseConvertTransformation>([](const std::shared_ptr<const Node>& node) -> bool {
        return ov::is_dequantization_node(node) || ov::is_type<v0::FakeQuantize>(node);
    });

    // Move up remained scalar-multiply layers
    manager.register_pass<EliminateEltwise>();
    manager.register_pass<activations_scaling::MulShareTransformation>();

    const std::vector<DiscreteTypeInfo> allowed_data_movement_ops = {
        v1::Reshape::get_type_info_static(),
        v1::Transpose::get_type_info_static(),
    };
    manager.register_pass<MoveEltwiseUpThroughDataMovScalar>(allowed_data_movement_ops);
    manager.register_pass<SharedOpOptimization>();
    manager.register_pass<Validate>();

    return manager.run_passes(model);
}

}  // namespace ov::pass
