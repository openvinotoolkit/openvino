// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "low_precision/common/precisions_restriction.hpp"
#include "low_precision/common/quantization_granularity_restriction.hpp"
#include "low_precision/layer_transformation.hpp"
#include "low_precision/low_precision.hpp"
#include "low_precision/network_helper.hpp"
#include "low_precision/rt_info/precisions_attribute.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/cpu_opset/arm/pass/align_unsupported_lp_conv_fq_precision.hpp"

using namespace ov::intel_cpu;

namespace {

// Create FQ with ranges that naturally resolve to the desired precision:
// u8: output range [0, 255] → unsigned
// i8: output range [-128, 127] → signed
std::shared_ptr<ov::op::v0::FakeQuantize> create_fq_with_natural_precision(
    const ov::Output<ov::Node>& input,
    ov::element::Type natural_precision,
    const std::vector<ov::element::Type>& precisions_attr) {
    float il, ih, ol, oh;
    if (natural_precision == ov::element::u8) {
        il = 0.0f; ih = 255.0f; ol = 0.0f; oh = 255.0f;
    } else {
        il = -128.0f; ih = 127.0f; ol = -128.0f; oh = 127.0f;
    }
    auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(
        ov::test::utils::make_fake_quantize(input, ov::element::f32, 256, {}, {il}, {ih}, {ol}, {oh}));
    fq->output(0).get_rt_info()[ov::PrecisionsAttribute::get_type_info_static()] =
        ov::PrecisionsAttribute(precisions_attr);
    return fq;
}

std::shared_ptr<ov::Model> create_model(ov::element::Type conv_input_precision,
                                        ov::element::Type output_fq_natural_precision,
                                        const std::vector<ov::element::Type>& output_fq_precisions_attr) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    auto input_fq = create_fq_with_natural_precision(input, conv_input_precision, {conv_input_precision});

    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 3, 3, 3}, {1});
    ov::Strides strides(2, 1);
    ov::CoordinateDiff pads(2, 0);
    auto conv = std::make_shared<ov::op::v1::Convolution>(input_fq, weights, strides, pads, pads, strides);

    // Simulate post-MarkupOptimizations state: conv input(0) has a resolved single precision
    // attribute propagated from the input FQ. The pass reads this via getAttribute<PrecisionsAttribute>.
    conv->input(0).get_rt_info()[ov::PrecisionsAttribute::get_type_info_static()] =
        ov::PrecisionsAttribute({conv_input_precision});

    auto bias = ov::op::v0::Constant::create(ov::element::f32, {1, 16, 1, 1}, {1.5f});
    auto add = std::make_shared<ov::op::v1::Add>(conv, bias);

    auto output_fq = create_fq_with_natural_precision(add, output_fq_natural_precision, output_fq_precisions_attr);

    return std::make_shared<ov::Model>(ov::OutputVector{output_fq}, ov::ParameterVector{input});
}

std::shared_ptr<ov::op::v1::Convolution> make_conv(
    const ov::Output<ov::Node>& activation,
    const ov::Shape& weights_shape) {
    auto weights = ov::op::v0::Constant::create(ov::element::f32, weights_shape, {1});
    ov::Strides strides(2, 1);
    ov::CoordinateDiff pads(2, 0);
    return std::make_shared<ov::op::v1::Convolution>(activation, weights, strides, pads, pads, strides);
}

void set_unresolved_conv_precisions(const std::shared_ptr<ov::op::v1::Convolution>& conv) {
    // MarkupPrecisions can leave the original {u8, i8} set on conv input(0) when the
    // activation arrives through a dequantization chain instead of a FakeQuantize.
    conv->input(0).get_rt_info()[ov::PrecisionsAttribute::get_type_info_static()] =
        ov::PrecisionsAttribute({ov::element::u8, ov::element::i8});
}

std::shared_ptr<ov::Model> create_conv_bias_fq_model(
    const ov::Output<ov::Node>& activation,
    const std::shared_ptr<ov::op::v0::Parameter>& input,
    ov::element::Type output_fq_natural_precision,
    const std::vector<ov::element::Type>& output_fq_precisions_attr) {
    auto conv = make_conv(activation, ov::Shape{16, 3, 3, 3});
    set_unresolved_conv_precisions(conv);

    auto bias = ov::op::v0::Constant::create(ov::element::f32, {1, 16, 1, 1}, {1.5f});
    auto add = std::make_shared<ov::op::v1::Add>(conv, bias);
    auto output_fq = create_fq_with_natural_precision(add, output_fq_natural_precision, output_fq_precisions_attr);

    return std::make_shared<ov::Model>(ov::OutputVector{output_fq}, ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> create_dequantized_model(
    ov::element::Type activation_precision,
    ov::element::Type output_fq_natural_precision,
    const std::vector<ov::element::Type>& output_fq_precisions_attr) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    auto convert_quant = std::make_shared<ov::op::v0::Convert>(input, activation_precision);
    auto max_pool = std::make_shared<ov::op::v1::MaxPool>(
        convert_quant,
        ov::Strides{1, 1},
        ov::Shape{0, 0},
        ov::Shape{0, 0},
        ov::Shape{2, 2});
    auto convert_f32 = std::make_shared<ov::op::v0::Convert>(max_pool, ov::element::f32);
    ov::Output<ov::Node> dequant_input = convert_f32;
    if (activation_precision == ov::element::u8) {
        auto zero_point = ov::op::v0::Constant::create(ov::element::f32, {}, {0.f});
        dequant_input = std::make_shared<ov::op::v1::Subtract>(convert_f32, zero_point);
    }
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {}, {0.1f});
    auto multiply = std::make_shared<ov::op::v1::Multiply>(dequant_input, scale);

    return create_conv_bias_fq_model(multiply, input, output_fq_natural_precision, output_fq_precisions_attr);
}

std::shared_ptr<ov::Model> create_f32_multiply_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {}, {0.1f});
    auto multiply = std::make_shared<ov::op::v1::Multiply>(input, scale);
    return create_conv_bias_fq_model(
        multiply,
        input,
        ov::element::i8,
        {ov::element::u8, ov::element::i8});
}

std::shared_ptr<ov::Model> create_unquantized_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    return create_conv_bias_fq_model(input, input, ov::element::i8, {ov::element::u8, ov::element::i8});
}

std::shared_ptr<ov::Model> create_qdq_conv_maxpool_conv_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    auto input_fq = ov::test::utils::make_fake_quantize(
        input,
        ov::element::f32,
        256,
        {},
        {0.f},
        {255.f},
        {0.f},
        {255.f});
    auto make_quantized_conv = [](const ov::Output<ov::Node>& data, const ov::Shape& weight_shape) {
        auto weights = ov::op::v0::Constant::create(ov::element::i8, weight_shape, {1});
        auto weights_f32 = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
        auto weights_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{weight_shape[0], 1, 1, 1}, {0.01f});
        auto weights_mul = std::make_shared<ov::op::v1::Multiply>(weights_f32, weights_scale);
        ov::Strides strides(2, 1);
        ov::CoordinateDiff pads(2, 0);
        return std::make_shared<ov::op::v1::Convolution>(data, weights_mul, strides, pads, pads, strides);
    };
    auto conv1 = make_quantized_conv(input_fq, ov::Shape{16, 3, 3, 3});
    auto bias1 = ov::op::v0::Constant::create(ov::element::f32, {1, 16, 1, 1}, {1.5f});
    auto add1 = std::make_shared<ov::op::v1::Add>(conv1, bias1);
    auto fq1 = create_fq_with_natural_precision(add1, ov::element::u8, {ov::element::u8, ov::element::i8});
    auto convert_u8 = std::make_shared<ov::op::v0::Convert>(fq1, ov::element::u8);
    auto max_pool = std::make_shared<ov::op::v1::MaxPool>(
        convert_u8,
        ov::Strides{1, 1},
        ov::Shape{0, 0},
        ov::Shape{0, 0},
        ov::Shape{2, 2});
    auto convert_f32 = std::make_shared<ov::op::v0::Convert>(max_pool, ov::element::f32);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {}, {0.1f});
    auto multiply = std::make_shared<ov::op::v1::Multiply>(convert_f32, scale);

    auto conv2 = make_quantized_conv(multiply, ov::Shape{16, 16, 3, 3});
    auto bias2 = ov::op::v0::Constant::create(ov::element::f32, {1, 16, 1, 1}, {1.5f});
    auto add2 = std::make_shared<ov::op::v1::Add>(conv2, bias2);
    auto fq2 = create_fq_with_natural_precision(add2, ov::element::i8, {ov::element::u8, ov::element::i8});
    auto output = std::make_shared<ov::op::v0::Convert>(fq2, ov::element::u8);

    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
}

std::vector<ov::element::Type> run_align_and_get_output_fq_precisions(const std::shared_ptr<ov::Model>& model) {
    ov::pass::Manager pass_manager;
    pass_manager.register_pass<AlignUnsupportedLPConvFQPrecision>();
    EXPECT_NO_THROW(pass_manager.run_passes(model));

    const auto precisions = ov::pass::low_precision::getOutputPrecisionAttribute(model->output(0));
    EXPECT_TRUE(precisions.has_value());
    return precisions.value_or(std::vector<ov::element::Type>{});
}

}  // namespace

// Conv input u8, output FQ naturally i8 → output FQ should be forced to {u8}
TEST_F(TransformationTestsF, ConvAndFQ_U8ActivationI8Output_Applied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    model = create_model(ov::element::u8, ov::element::i8, default_precisions);
    manager.register_pass<AlignUnsupportedLPConvFQPrecision>();
    model_ref = create_model(ov::element::u8, ov::element::i8, {ov::element::u8});
}

// Conv input i8, output FQ naturally u8 → output FQ should be forced to {i8}
TEST_F(TransformationTestsF, ConvAndFQ_I8ActivationU8Output_Applied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    model = create_model(ov::element::i8, ov::element::u8, default_precisions);
    manager.register_pass<AlignUnsupportedLPConvFQPrecision>();
    model_ref = create_model(ov::element::i8, ov::element::u8, {ov::element::i8});
}

// Both u8 → output FQ not changed by the pass
TEST_F(TransformationTestsF, ConvAndFQ_BothU8_NotApplied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    model = create_model(ov::element::u8, ov::element::u8, default_precisions);
    manager.register_pass<AlignUnsupportedLPConvFQPrecision>();
}

// Both i8 → output FQ not changed by the pass
TEST_F(TransformationTestsF, ConvAndFQ_BothI8_NotApplied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    model = create_model(ov::element::i8, ov::element::i8, default_precisions);
    manager.register_pass<AlignUnsupportedLPConvFQPrecision>();
}

// Conv input u8, output FQ has only i16 precision → conv_precision not in FQ set → not applied
TEST_F(TransformationTestsF, ConvAndFQ_PrecisionNotInFQSet_NotApplied) {
    const std::vector<ov::element::Type> fq_precisions = {ov::element::i16};
    model = create_model(ov::element::u8, ov::element::i8, fq_precisions);
    manager.register_pass<AlignUnsupportedLPConvFQPrecision>();
}

// Dequantized u8 activation with unresolved {u8, i8}, output FQ naturally i8.
// Output FQ PrecisionsAttribute is aligned to {u8}.
TEST(AlignUnsupportedLPConvFQPrecision, ConvAndFQ_DequantizedU8ActivationI8Output_Applied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    auto model = create_dequantized_model(ov::element::u8, ov::element::i8, default_precisions);
    EXPECT_EQ(run_align_and_get_output_fq_precisions(model), std::vector<ov::element::Type>{ov::element::u8});
}

// Dequantized i8 activation with unresolved {u8, i8}, output FQ naturally u8.
// Output FQ PrecisionsAttribute is aligned to {i8}.
TEST(AlignUnsupportedLPConvFQPrecision, ConvAndFQ_DequantizedI8ActivationU8Output_Applied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    auto model = create_dequantized_model(ov::element::i8, ov::element::u8, default_precisions);
    EXPECT_EQ(run_align_and_get_output_fq_precisions(model), std::vector<ov::element::Type>{ov::element::i8});
}

// Same dequantized u8 activation with unresolved {u8, i8}, output FQ naturally u8.
// The pass does not throw and narrows the output FQ PrecisionsAttribute to its natural {u8}.
TEST(AlignUnsupportedLPConvFQPrecision, ConvAndFQ_DequantizedU8ActivationU8Output_NotApplied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    auto model = create_dequantized_model(ov::element::u8, ov::element::u8, default_precisions);
    EXPECT_EQ(run_align_and_get_output_fq_precisions(model), std::vector<ov::element::Type>{ov::element::u8});
}

// Multiply of an f32 input by a scale, without a quantized Convert.
// The pass does not throw and leaves the output FQ PrecisionsAttribute as {u8, i8}.
TEST(AlignUnsupportedLPConvFQPrecision, ConvAndFQ_F32MultiplyWithoutConvert_NotApplied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    auto model = create_f32_multiply_model();
    EXPECT_EQ(run_align_and_get_output_fq_precisions(model), default_precisions);
}

// Unquantized f32 Parameter to Conv with unresolved {u8, i8}.
// The pass does not throw and leaves the output FQ PrecisionsAttribute as {u8, i8}.
TEST(AlignUnsupportedLPConvFQPrecision, ConvAndFQ_UnresolvedPrecisionWithoutDequantization_NotApplied) {
    const std::vector<ov::element::Type> default_precisions = {ov::element::u8, ov::element::i8};
    auto model = create_unquantized_model();
    EXPECT_EQ(run_align_and_get_output_fq_precisions(model), default_precisions);
}

// End to end ARM LowPrecision on a QDQ Conv MaxPool Conv graph must not throw.
// Input FakeQuantize lets conv1 resolve to a single precision, so conv2 after MaxPool
// is the node that reproduces issue #41666.
TEST(AlignUnsupportedLPConvFQPrecision, ConvAndFQ_QDQConvMaxPoolConv_ArmLowPrecision) {
    using namespace ov::pass::low_precision;

    auto model = create_qdq_conv_maxpool_conv_model();

    auto quantizationRestrictions = std::vector<QuantizationGranularityRestriction>(
        {QuantizationGranularityRestriction::create<ov::op::v1::Convolution>({0})});
    auto supportedPrecisions = std::vector<PrecisionsRestriction>({
        PrecisionsRestriction::create<ov::op::v1::Convolution>(
            {{{0}, {ov::element::u8, ov::element::i8}}, {{1}, {ov::element::u8, ov::element::i8}}}),
    });

    ov::pass::Manager lpt_manager;
    auto lowPrecPass = lpt_manager.register_pass<LowPrecision>(
        supportedPrecisions,
        quantizationRestrictions,
        LayerTransformation::Params(
            true,
            ov::element::f32,
            std::vector<ov::element::Type>{ov::element::u8, ov::element::i8}));
    lowPrecPass->add_markup<AlignUnsupportedLPConvFQPrecision>();
    OV_ASSERT_NO_THROW(lpt_manager.run_passes(model));
}
