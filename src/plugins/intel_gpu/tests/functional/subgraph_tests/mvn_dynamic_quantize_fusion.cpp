// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <tuple>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/split.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

// MVN over the innermost row fuses with the int8 DynamicQuantize that follows it at any rank.
// The fused kernel emits payload + scales (amax / 127); precomputed_reduction adds the block sums.
using MVNDynamicQuantizeFusionParams = std::tuple<ov::Shape,          // input shape
                                                  int64_t,            // reduction axis
                                                  ov::element::Type,  // input / staging type
                                                  size_t,             // quantization group size
                                                  bool,               // precomputed reduction
                                                  bool,               // affine post-ops
                                                  bool,               // mvn normalize_variance
                                                  bool>;              // fusion expected

using MVNDynamicQuantizeFusionMxfp8Params = std::tuple<ov::Shape,           // input shape
                                                       ov::element::Type>;  // payload type of the MXFP8 quantize

class MVNDynamicQuantizeFusion : public testing::WithParamInterface<MVNDynamicQuantizeFusionParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MVNDynamicQuantizeFusionParams>& info) {
        const auto& [shape, axis, input_type, group_size, precomputed_reduction, affine, normalize_variance, fusion_expected] = info.param;
        std::string res = "shape=" + ov::test::utils::partialShape2str({ov::PartialShape{shape}}) + "_axis=" + std::to_string(axis) +
                          "_dt=" + input_type.get_type_name() + "_gs=" + std::to_string(group_size) + (fusion_expected ? "_fused" : "_unfused") +
                          (precomputed_reduction ? "_precomputed_reduction" : "") + (affine ? "_affine" : "") + (normalize_variance ? "" : "_no_variance");
        return res;
    }

protected:
    void validate() override {
        const auto outputs = get_plugin_outputs();
        const bool precomputed_reduction = std::get<4>(GetParam());
        ASSERT_EQ(outputs.size(), precomputed_reduction ? 3u : 2u);

        // A quantize the fused kernel cannot serve must keep the standalone node.
        const auto fusion_expected = std::get<7>(GetParam());
        EXPECT_EQ(count_dynamic_quantize(), fusion_expected ? 0u : 1u);

        if (std::get<2>(GetParam()) == ov::element::bf16) {
            // The bf16 hint needs the device capability; assert the mvn node ran bf16.
            std::string mvn_precision = "not found";
            for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
                const auto& rt_info = node->get_rt_info();
                const auto layer_type = rt_info.find("layerType");
                if (layer_type != rt_info.end() && layer_type->second.as<std::string>() == "MVN") {
                    const auto precision = rt_info.find("runtimePrecision");
                    mvn_precision = precision != rt_info.end() ? precision->second.as<std::string>() : "unset";
                }
            }
            EXPECT_EQ(mvn_precision, "bf16") << "the mvn node did not run in bf16";
        }

        const auto& shape = std::get<0>(GetParam());
        const auto group = std::get<3>(GetParam());
        // The reference reduces the innermost axis; other axes are graph-only cases.
        const auto rank = static_cast<int64_t>(shape.size());
        const auto axis = std::get<1>(GetParam());
        if ((axis < 0 ? axis + rank : axis) != rank - 1) {
            return;
        }
        const size_t row = shape.back();
        const size_t rows = ov::shape_size(shape) / row;
        const size_t groups = row / group;

        const auto input = inputs.at(function->get_parameters().at(0));
        const auto input_type = input.get_element_type();
        const auto value_at = [&input, input_type](size_t i) -> double {
            if (input_type == ov::element::bf16)
                return static_cast<double>(input.data<const ov::bfloat16>()[i]);
            if (input_type == ov::element::f16)
                return static_cast<double>(input.data<const ov::float16>()[i]);
            return static_cast<double>(input.data<const float>()[i]);
        };
        const auto* payload = outputs[0].data<const int8_t>();
        const auto* scale = outputs[1].data<const ov::float16>();

        // One bf16 ulp of the normalized values moves the scale by up to ~0.8%.
        const double scale_slack = input_type == ov::element::bf16 ? 1e-2 : 2e-3;
        size_t mismatched = 0;
        for (size_t r = 0; r < rows; ++r) {
            std::vector<double> values(row);
            double sum = 0.0;
            for (size_t i = 0; i < row; ++i) {
                values[i] = value_at(r * row + i);
                sum += values[i];
            }
            const double mean = sum / static_cast<double>(row);
            double variance = 0.0;
            for (double& v : values) {
                v -= mean;
                variance += v * v;
            }
            variance /= static_cast<double>(row);
            // normalize_variance=false: mean only, no eps and no scaling.
            if (std::get<6>(GetParam())) {
                const double inverse = 1.0 / std::sqrt(variance + 1e-6);
                for (double& v : values)
                    v *= inverse;
            }

            if (std::get<5>(GetParam())) {
                const auto mul = affine_mul(row);
                const auto add = affine_add(row);
                for (size_t i = 0; i < row; ++i)
                    values[i] = values[i] * static_cast<double>(mul[i]) + static_cast<double>(add[i]);
            }

            if (input_type == ov::element::bf16) {
                // The fused kernel keeps the normalized row in bf16, so the reference must round it too.
                for (size_t i = 0; i < row; ++i)
                    values[i] = static_cast<double>(ov::bfloat16(static_cast<float>(values[i])));
            }

            for (size_t g = 0; g < groups; ++g) {
                double amax = 0.003;  // floor amax like the standalone quantize does
                for (size_t i = g * group; i < (g + 1) * group; ++i)
                    amax = std::max(amax, std::fabs(values[i]));
                const double expected_scale = amax / 127.0;
                const double actual_scale = static_cast<double>(scale[r * groups + g]);
                EXPECT_NEAR(actual_scale, expected_scale, expected_scale * scale_slack) << "row " << r << " group " << g;

                for (size_t i = g * group; i < (g + 1) * group; ++i) {
                    int64_t expected = std::lround(values[i] / expected_scale);
                    expected = std::min<int64_t>(127, std::max<int64_t>(-127, expected));
                    // 1 step of slack: the fused kernel's own reductions can flip a tie.
                    if (std::abs(expected - static_cast<int64_t>(payload[r * row + i])) > 1)
                        mismatched++;
                }
            }
        }
        EXPECT_EQ(mismatched, 0u) << "payload differs from the standalone quantization";

        if (!precomputed_reduction)
            return;
        // precomputed reduction: sum of the block's quantized values.
        const auto* reduction = outputs[2].data<const int32_t>();
        for (size_t r = 0; r < rows; ++r) {
            for (size_t g = 0; g < groups; ++g) {
                int32_t expected = 0;
                for (size_t i = g * group; i < (g + 1) * group; ++i)
                    expected += static_cast<int32_t>(payload[r * row + i]);
                EXPECT_EQ(expected, reduction[r * groups + g]) << "row " << r << " group " << g;
            }
        }
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        if (std::get<2>(GetParam()) == ov::element::bf16) {
            // Without the hint the plugin converts bf16 to f16, so no bf16 kernel runs.
            const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
            if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) == capabilities.end()) {
                GTEST_SKIP() << "Device does not support BF16";
            }
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
        }
        const auto& shape = std::get<0>(GetParam());
        init_input_shapes({ov::test::InputShape{ov::PartialShape{shape}, {shape}}});
        function = create_model();
    }

private:
    size_t count_dynamic_quantize() const {
        size_t count = 0;
        for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto& layer_type = rt_info.find("layerType");
            if (layer_type != rt_info.end() && layer_type->second.as<std::string>() == "DynamicQuantize")
                count++;
        }
        return count;
    }

    // Affine constants are one value per channel of the last axis.
    static std::vector<float> affine_mul(size_t row) {
        std::vector<float> res(row);
        for (size_t i = 0; i < row; ++i)
            res[i] = 1.0f + 0.25f * static_cast<float>(i % 7);
        return res;
    }

    static std::vector<float> affine_add(size_t row) {
        std::vector<float> res(row);
        for (size_t i = 0; i < row; ++i)
            res[i] = 0.125f * static_cast<float>(i % 5);
        return res;
    }

    std::shared_ptr<ov::Model> create_model() const {
        const auto& shape = std::get<0>(GetParam());
        auto input = std::make_shared<ov::op::v0::Parameter>(std::get<2>(GetParam()), inputDynamicShapes[0]);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {std::get<1>(GetParam())});
        auto mvn = std::make_shared<ov::op::v6::MVN>(input, axes, std::get<6>(GetParam()), 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);
        ov::Output<ov::Node> activation{mvn};

        if (std::get<5>(GetParam())) {
            const auto row = shape.back();
            const auto type = std::get<2>(GetParam());
            activation =
                ov::Output<ov::Node>{std::make_shared<ov::op::v1::Multiply>(activation, ov::op::v0::Constant::create(type, ov::Shape{row}, affine_mul(row)))};
            activation =
                ov::Output<ov::Node>{std::make_shared<ov::op::v1::Add>(activation, ov::op::v0::Constant::create(type, ov::Shape{row}, affine_add(row)))};
        }

        ov::op::internal::DynamicQuantize::Attributes attributes;
        attributes.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attributes.quantization_dt = ov::element::i8;
        attributes.scale_dt = ov::element::f16;
        attributes.group_sizes.assign(shape.size(), 1);
        attributes.group_sizes.back() = std::get<3>(GetParam());
        attributes.scales_zp_output_order.resize(shape.size());
        for (size_t i = 0; i < attributes.scales_zp_output_order.size(); ++i)
            attributes.scales_zp_output_order[i] = static_cast<int64_t>(i);
        attributes.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
        attributes.precomputed_reduction = std::get<4>(GetParam());
        if (attributes.precomputed_reduction)
            attributes.precomputed_reduction_dt = ov::element::i32;

        auto dynamic_quantize = std::make_shared<ov::op::internal::DynamicQuantize>(activation, attributes);
        ov::OutputVector results{dynamic_quantize->output(0), dynamic_quantize->output(1)};
        if (attributes.precomputed_reduction)
            results.push_back(dynamic_quantize->output(2));
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
};

TEST_P(MVNDynamicQuantizeFusion, Inference) {
    run();
}

// A non-innermost axis decomposes the MVN, so the no-fuse cases need one representative shape only.
const std::vector<MVNDynamicQuantizeFusionParams> fusion_cases = {
    {{8, 1024}, -1, ov::element::f16, 128, false, false, true, true},         // rank 2
    {{1, 32, 1024}, -1, ov::element::f16, 128, false, false, true, true},     // rank 3
    {{1, 64, 4, 1024}, -1, ov::element::f16, 128, false, false, true, true},  // rank 4 canonicalized
    {{1, 32, 1024}, 1, ov::element::f16, 128, false, false, true, false},     // non-innermost axis: no fuse
    {{8, 1024}, -1, ov::element::bf16, 128, false, false, true, true},        // bf16
    {{1, 32, 1024}, -1, ov::element::bf16, 128, false, false, true, true},
    {{8, 1024}, -1, ov::element::f16, 128, true, false, true, true},  // precomputed reduction
    {{1, 32, 1024}, -1, ov::element::bf16, 128, true, false, true, true},
    {{8, 1024}, -1, ov::element::f16, 64, false, false, true, true},     // gs 64
    {{8, 1024}, -1, ov::element::f16, 32, false, false, true, true},     // gs 32, two elements per lane
    {{1, 4, 8192}, -1, ov::element::f16, 32, false, false, true, true},  // 8192 row: 256 blocks per row
    {{8, 1024}, -1, ov::element::f16, 128, false, true, true, true},      // affine post-ops in the chain
    {{8, 1024}, -1, ov::element::bf16, 128, false, true, true, true},     // bf16 affine post-ops in the chain
    {{1, 32, 1024}, -1, ov::element::bf16, 128, true, true, true, true},  // bf16 affine + precomputed reduction
    {{8, 1024}, -1, ov::element::f16, 128, false, false, false, false},  // normalize_variance=false: no fuse
    {{8, 2048}, -1, ov::element::f16, 2048, false, false, true, false},  // gs 2048: 128 cached values per item
    {{8, 1536}, -1, ov::element::f16, 48, false, false, true, true},     // gs 48 fuses
};

INSTANTIATE_TEST_SUITE_P(smoke_MVNDynamicQuantizeFusion,
                         MVNDynamicQuantizeFusion,
                         ::testing::ValuesIn(fusion_cases),
                         MVNDynamicQuantizeFusion::getTestCaseName);

// The fused MVN kernel serves symmetric int8 only, so an MXFP8 quantize stays standalone.
class MVNDynamicQuantizeFusionMxfp8 : public testing::WithParamInterface<MVNDynamicQuantizeFusionMxfp8Params>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MVNDynamicQuantizeFusionMxfp8Params>& info) {
        const auto& [shape, quantization_type] = info.param;
        return "shape=" + ov::test::utils::partialShape2str({ov::PartialShape{shape}}) + "_dt=" + quantization_type.get_type_name();
    }

protected:
    void validate() override {
        // The standalone DynamicQuantize must remain and must run.
        EXPECT_EQ(count_dynamic_quantize(), 1U);

        const auto outputs = get_plugin_outputs();
        ASSERT_EQ(outputs.size(), 2U);
        const auto& shape = std::get<0>(GetParam());
        auto expected_scale_shape = shape;
        expected_scale_shape.back() /= 32U;
        EXPECT_EQ(outputs[0].get_shape(), shape);
        EXPECT_EQ(outputs[1].get_shape(), expected_scale_shape);
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& shape = std::get<0>(GetParam());
        init_input_shapes({ov::test::InputShape{ov::PartialShape{shape}, {shape}}});
        function = create_model();
    }

private:
    size_t count_dynamic_quantize() const {
        size_t count = 0;
        for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto& layer_type = rt_info.find("layerType");
            if (layer_type != rt_info.end() && layer_type->second.as<std::string>() == "DynamicQuantize") {
                count++;
            }
        }
        return count;
    }

    std::shared_ptr<ov::Model> create_model() const {
        const auto& shape = std::get<0>(GetParam());
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputDynamicShapes[0]);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mvn = std::make_shared<ov::op::v6::MVN>(input, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

        ov::op::internal::DynamicQuantize::Attributes attributes;
        attributes.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attributes.quantization_dt = std::get<1>(GetParam());
        attributes.scale_dt = ov::element::f8e8m0;
        attributes.group_sizes.assign(shape.size(), 1);
        attributes.group_sizes.back() = 32;
        attributes.scales_zp_output_order.resize(shape.size());
        for (size_t i = 0; i < attributes.scales_zp_output_order.size(); ++i) {
            attributes.scales_zp_output_order[i] = static_cast<int64_t>(i);
        }
        attributes.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        auto dynamic_quantize = std::make_shared<ov::op::internal::DynamicQuantize>(mvn, attributes);
        return std::make_shared<ov::Model>(ov::OutputVector{dynamic_quantize->output(0), dynamic_quantize->output(1)}, ov::ParameterVector{input});
    }
};

TEST_P(MVNDynamicQuantizeFusionMxfp8, Inference) {
    run();
}

const std::vector<MVNDynamicQuantizeFusionMxfp8Params> mxfp8_cases = {
    {{8, 1024}, ov::element::f8e4m3},      // rank 2
    {{1, 32, 1024}, ov::element::f8e5m2},  // rank 3
};

INSTANTIATE_TEST_SUITE_P(smoke_MVNDynamicQuantizeFusionMxfp8,
                         MVNDynamicQuantizeFusionMxfp8,
                         ::testing::ValuesIn(mxfp8_cases),
                         MVNDynamicQuantizeFusionMxfp8::getTestCaseName);

// Regression: an f32 MVN followed by an f16-output post-op must stay unfused from DynamicQuantize
// so quantization runs in half arithmetic (payload 32, block sum 4191) rather than float (33 / 4318).
TEST(smoke_MVNDynamicQuantizeFusion, MixedPrecisionF32MvnF16PostOpStaysUnfused) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    constexpr size_t rows = 2;
    constexpr size_t row = 128;
    const ov::Shape shape{rows, row};

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape(shape));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(input, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);
    auto to_f16 = std::make_shared<ov::op::v0::Convert>(mvn, ov::element::f16);

    // Input is alternating +1 / -1 (mean 0, std 1), so multiplying by alternating signs yields
    // exact [1.009765625, 0.258544921875, 0.258544921875, ...] in f16.
    std::vector<float> scale_vals(row);
    for (size_t i = 0; i < row; ++i) {
        scale_vals[i] = (i % 2 == 0) ? 0.258544921875f : -0.258544921875f;
    }
    scale_vals[0] = 1.009765625f;
    auto scaled = std::make_shared<ov::op::v1::Multiply>(to_f16, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, row}, scale_vals));

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, row};
    attrs.scales_zp_output_order = {0, 1};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    attrs.precomputed_reduction = true;
    attrs.precomputed_reduction_dt = ov::element::i32;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(scaled, attrs);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1), dq->output(2)}, ov::ParameterVector{input});

    auto compiled = core.compile_model(model, device, {ov::hint::inference_precision(ov::element::dynamic)});

    size_t dq_count = 0;
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
            dq_count++;
        }
    }
    EXPECT_EQ(dq_count, 1u);

    ov::Tensor input_tensor(ov::element::f32, shape);
    auto* input_data = input_tensor.data<float>();
    for (size_t r = 0; r < rows; ++r) {
        for (size_t i = 0; i < row; ++i) {
            input_data[r * row + i] = (i % 2 == 0) ? 1.0f : -1.0f;
        }
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(input_tensor);
    req.infer();

    const auto* payload = req.get_output_tensor(0).data<const int8_t>();
    const auto* reduction = req.get_output_tensor(2).data<const int32_t>();
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_EQ(payload[r * row], 127) << "expected lane 0 payload 127 at row " << r;
        for (size_t i = 1; i < row; ++i) {
            EXPECT_EQ(payload[r * row + i], 32) << "expected half-rounded payload 32 at row " << r << " idx " << i;
        }
        EXPECT_EQ(reduction[r], 4191) << "expected half-arithmetic block sum 4191 at row " << r;
    }
}

// Regression: when MVN absorbs int8 DynamicQuantize and its scales are unused, a subsequent
// ReLU with a downstream consumer must not fuse after DynamicQuantize.
TEST(smoke_MVNDynamicQuantizeFusion, PostDqActivationNotFused) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    constexpr size_t rows = 2;
    constexpr size_t row = 128;
    const ov::Shape shape{rows, row};

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(shape));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(input, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, row};
    attrs.scales_zp_output_order = {0, 1};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(mvn, attrs);
    auto relu = std::make_shared<ov::op::v0::Relu>(dq->output(0));
    // Downstream consumer ensures ReLU is not an output node and would otherwise be eligible for fusion.
    auto out = std::make_shared<ov::op::v1::Add>(relu, ov::op::v0::Constant::create(ov::element::i8, ov::Shape{1, 1}, {0}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{input});

    auto compiled = core.compile_model(model, device);

    size_t dq_count = 0;
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
            dq_count++;
        }
    }
    EXPECT_EQ(dq_count, 0u);

    ov::Tensor input_tensor(ov::element::f16, shape);
    auto* input_data = input_tensor.data<ov::float16>();
    for (size_t r = 0; r < rows; ++r) {
        for (size_t i = 0; i < row; ++i) {
            input_data[r * row + i] = ov::float16((i % 2 == 0) ? 1.0f : -1.0f);
        }
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(input_tensor);
    req.infer();

    const auto* result = req.get_output_tensor(0).data<const int8_t>();
    for (size_t r = 0; r < rows; ++r) {
        for (size_t i = 0; i < row; ++i) {
            EXPECT_EQ(result[r * row + i], (i % 2 == 0) ? 127 : 0) << "mismatch at row " << r << " idx " << i;
        }
    }
}

// Regression: a feature split/crop ([2, 32, 1024] -> [2, 16, 1024]) feeding fused MVN+DynamicQuantize
// must not be turned into a padded in-place view by prepare_buffer_fusing.
TEST(smoke_MVNDynamicQuantizeFusion, FeatureSplitFeedsFusedMvnDq) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    constexpr size_t batch = 2;
    constexpr size_t full_features = 32;
    constexpr size_t half_features = 16;
    constexpr size_t row = 1024;
    constexpr size_t group_size = 128;
    const ov::Shape in_shape{batch, full_features, row};

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(in_shape));
    auto split_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto split = std::make_shared<ov::op::v1::Split>(input, split_axis, 2);

    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(split->output(1), axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, 1, group_size};
    attrs.scales_zp_output_order = {0, 1, 2};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    attrs.precomputed_reduction = true;
    attrs.precomputed_reduction_dt = ov::element::i32;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(mvn, attrs);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1), dq->output(2), split->output(0)}, ov::ParameterVector{input});

    auto compiled = core.compile_model(model, device);

    size_t dq_count = 0;
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
            dq_count++;
        }
    }
    EXPECT_EQ(dq_count, 0u);

    ov::Tensor input_tensor(ov::element::f16, in_shape);
    auto* input_data = input_tensor.data<ov::float16>();
    for (size_t b = 0; b < batch; ++b) {
        for (size_t f = 0; f < full_features; ++f) {
            for (size_t i = 0; i < row; ++i) {
                const float v = (f < half_features) ? ((i % 2 == 0) ? -3.0f : 3.0f) : ((i % 2 == 0) ? 1.0f : -1.0f);
                input_data[(b * full_features + f) * row + i] = ov::float16(v);
            }
        }
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(input_tensor);
    req.infer();

    const auto* payload = req.get_output_tensor(0).data<const int8_t>();
    const auto* reduction = req.get_output_tensor(2).data<const int32_t>();
    const size_t total_rows = batch * half_features;
    const size_t groups = row / group_size;
    for (size_t r = 0; r < total_rows; ++r) {
        for (size_t g = 0; g < groups; ++g) {
            for (size_t i = 0; i < group_size; ++i) {
                const int8_t got = payload[r * row + g * group_size + i];
                const int8_t expected = (i % 2 == 0) ? 127 : -127;
                EXPECT_EQ(got, expected) << "row " << r << " group " << g << " idx " << i;
            }
            EXPECT_EQ(reduction[r * groups + g], 0) << "reduction mismatch at row " << r << " group " << g;
        }
    }
}

// Regression: when a Convolution consumes the f16 scales output (port 1) of fused MVN+DynamicQuantize,
// prepare_padding must preserve the output port and scale layout rather than routing the i8 payload (port 0).
TEST(smoke_MVNDynamicQuantizeFusion, ConvConsumesFusedMvnDqScales) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    const ov::Shape in_shape{1, 4, 4, 128};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(in_shape));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(input, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, 1, 1, 128};
    attrs.scales_zp_output_order = {0, 1, 2, 3};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(mvn, attrs);
    // scales shape is {1, 4, 4, 1} in f16; 1x1 conv with identity weights should reproduce scales exactly.
    std::vector<float> weights_data(4 * 4, 0.0f);
    for (size_t c = 0; c < 4; ++c) {
        weights_data[c * 4 + c] = 1.0f;
    }
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 4, 1, 1}, weights_data);
    auto conv = std::make_shared<ov::op::v1::Convolution>(dq->output(1),
                                                          weights,
                                                          ov::Strides{1, 1},
                                                          ov::CoordinateDiff{0, 0},
                                                          ov::CoordinateDiff{0, 0},
                                                          ov::Strides{1, 1});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), conv->output(0)}, ov::ParameterVector{input});

    auto compiled = core.compile_model(model, device);

    size_t dq_count = 0;
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
            dq_count++;
        }
    }
    EXPECT_EQ(dq_count, 0u);

    ov::Tensor input_tensor(ov::element::f16, in_shape);
    auto* input_data = input_tensor.data<ov::float16>();
    for (size_t i = 0; i < input_tensor.get_size(); ++i) {
        input_data[i] = ov::float16((i % 2 == 0) ? 1.0f : -1.0f);
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(input_tensor);
    req.infer();

    const auto conv_out = req.get_output_tensor(1);
    ASSERT_EQ(conv_out.get_element_type(), ov::element::f16);
    ASSERT_EQ(conv_out.get_shape(), (ov::Shape{1, 4, 4, 1}));
    const auto* out_data = conv_out.data<const ov::float16>();
    const float expected_scale = 1.0f / 127.0f;
    for (size_t i = 0; i < conv_out.get_size(); ++i) {
        EXPECT_NEAR(static_cast<float>(out_data[i]), expected_scale, 1e-4f) << "scale conv mismatch at index " << i;
    }
}

// Regression: when a Convolution prefers a blocked layout (e.g., b_fs_yx_fsv16 for {1, 32, 4, 1024})
// and feeds a fused MVN+DynamicQuantize, MvnImplementationManager must restrict fused MVN to bfyx
// so format propagation inserts a reorder instead of assigning a blocked layout with no eligible kernel.
TEST(smoke_MVNDynamicQuantizeFusion, ConvFeedsFusedMvnDqBlockedFormatNotPropagated) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    constexpr size_t channels = 32;
    constexpr size_t height = 4;
    constexpr size_t row = 1024;
    constexpr size_t group_size = 128;
    const ov::Shape in_shape{1, channels, height, row};

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(in_shape));
    // 3x3 identity convolution (center tap = 1 per channel) triggers blocked format preference while
    // leaving the tensor values unchanged.
    std::vector<float> weights_data(channels * channels * 3 * 3, 0.0f);
    for (size_t c = 0; c < channels; ++c) {
        weights_data[(c * channels + c) * 9 + 4] = 1.0f;
    }
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{channels, channels, 3, 3}, weights_data);
    auto conv =
        std::make_shared<ov::op::v1::Convolution>(input, weights, ov::Strides{1, 1}, ov::CoordinateDiff{1, 1}, ov::CoordinateDiff{1, 1}, ov::Strides{1, 1});
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
    auto mvn = std::make_shared<ov::op::v6::MVN>(conv, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, 1, 1, group_size};
    attrs.scales_zp_output_order = {0, 1, 2, 3};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    attrs.precomputed_reduction = true;
    attrs.precomputed_reduction_dt = ov::element::i32;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(mvn, attrs);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1), dq->output(2)}, ov::ParameterVector{input});

    auto compiled = core.compile_model(model, device);

    size_t dq_count = 0;
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
            dq_count++;
        }
    }
    EXPECT_EQ(dq_count, 0u);

    ov::Tensor input_tensor(ov::element::f16, in_shape);
    auto* input_data = input_tensor.data<ov::float16>();
    for (size_t i = 0; i < input_tensor.get_size(); ++i) {
        input_data[i] = ov::float16((i % 2 == 0) ? 1.0f : -1.0f);
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(input_tensor);
    req.infer();

    const auto* payload = req.get_output_tensor(0).data<const int8_t>();
    const auto* reduction = req.get_output_tensor(2).data<const int32_t>();
    const size_t total_rows = channels * height;
    const size_t groups = row / group_size;
    for (size_t r = 0; r < total_rows; ++r) {
        for (size_t g = 0; g < groups; ++g) {
            for (size_t i = 0; i < group_size; ++i) {
                const int8_t expected = (i % 2 == 0) ? 127 : -127;
                EXPECT_EQ(payload[r * row + g * group_size + i], expected) << "row " << r << " group " << g << " idx " << i;
            }
            EXPECT_EQ(reduction[r * groups + g], 0) << "reduction mismatch at row " << r << " group " << g;
        }
    }
}

}  // namespace
