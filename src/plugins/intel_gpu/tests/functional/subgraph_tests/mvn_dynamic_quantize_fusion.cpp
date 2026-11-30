// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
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
                    if (std::labs(expected - static_cast<int64_t>(payload[r * row + i])) > 1)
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
    {{8, 1024}, -1, ov::element::f16, 128, false, true, true, true},     // affine post-ops in the chain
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

}  // namespace
