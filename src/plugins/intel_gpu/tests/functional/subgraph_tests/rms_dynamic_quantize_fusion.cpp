// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "common_test_utils/ov_tensor_utils.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sqrt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <vector>

namespace {

using RMSDynamicQuantizeFusionParams = std::tuple<ov::element::Type, bool>;

class RMSDynamicQuantizeFusion : public testing::WithParamInterface<RMSDynamicQuantizeFusionParams>,
                                 virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RMSDynamicQuantizeFusionParams>& info) {
        const auto& [quantization_type, dynamic_shapes] = info.param;
        return quantization_type.get_type_name() + (dynamic_shapes ? "_dynamic" : "_static");
    }

protected:
    void validate() override {
        const auto fused_outputs = get_plugin_outputs();

        auto unfused_function = create_model(false);
        auto unfused_model = core->compile_model(unfused_function, targetDevice);
        auto unfused_request = unfused_model.create_infer_request();
        const auto& parameters = function->get_parameters();
        for (size_t i = 0; i < parameters.size(); ++i) {
            unfused_request.set_input_tensor(i, inputs.at(parameters[i]));
        }
        unfused_request.infer();

        std::vector<ov::Tensor> unfused_outputs;
        for (size_t i = 0; i < unfused_function->get_output_size(); ++i) {
            unfused_outputs.push_back(unfused_request.get_output_tensor(i));
        }

        const auto count_dynamic_quantize = [](const ov::CompiledModel& compiled_model) {
            size_t count = 0;
            for (const auto& node : compiled_model.get_runtime_model()->get_ordered_ops()) {
                const auto& rt_info = node->get_rt_info();
                const auto layer_type = rt_info.find("layerType");
                if (layer_type != rt_info.end() && layer_type->second.as<std::string>() == "DynamicQuantize") {
                    count++;
                }
            }
            return count;
        };

        EXPECT_EQ(count_dynamic_quantize(compiledModel), 0);
        EXPECT_EQ(count_dynamic_quantize(unfused_model), 1);

        const auto input_shape = inputs.at(parameters[0]).get_shape();
        auto expected_scale_shape = input_shape;
        expected_scale_shape.back() = 1;

        EXPECT_EQ(fused_outputs.size(), 2);
        EXPECT_EQ(unfused_outputs.size(), fused_outputs.size());
        EXPECT_EQ(fused_outputs[0].get_shape(), input_shape);
        EXPECT_EQ(fused_outputs[1].get_shape(), expected_scale_shape);
        for (size_t i = 0; i < fused_outputs.size(); ++i) {
            ov::test::utils::compare(unfused_outputs[i], fused_outputs[i]);
        }
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;

        const auto dynamic_shapes = std::get<1>(GetParam());
        if (dynamic_shapes) {
            init_input_shapes({{ov::PartialShape{-1, -1, 32}, {{1, 1, 32}, {2, 3, 32}, {1, 5, 32}}}});
        } else {
            init_input_shapes({{ov::PartialShape{1, 1, 32}, {{1, 1, 32}}}});
        }
        function = create_model(true);
    }

private:
    std::shared_ptr<ov::Model> create_model(bool use_reduce_mean) const {
        const auto input_type = ov::element::f16;
        auto input = std::make_shared<ov::op::v0::Parameter>(input_type, inputDynamicShapes[0]);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto squared = std::make_shared<ov::op::v1::Power>(
            input,
            ov::op::v0::Constant::create(input_type, ov::Shape{}, {2.0f}));

        ov::Output<ov::Node> mean;
        if (use_reduce_mean) { // Matches RMSFusion
            mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
        } else {
            auto sum = std::make_shared<ov::op::v1::ReduceSum>(squared, axes, true);
            mean = std::make_shared<ov::op::v1::Multiply>(
                sum,
                ov::op::v0::Constant::create(input_type, ov::Shape{}, {1.0f / 32.0f}));
        }
        auto mean_with_epsilon = std::make_shared<ov::op::v1::Add>(
            mean,
            ov::op::v0::Constant::create(input_type, ov::Shape{}, {1e-6f}));
        auto inverse_rms = std::make_shared<ov::op::v1::Divide>(
            ov::op::v0::Constant::create(input_type, ov::Shape{}, {1.0f}),
            std::make_shared<ov::op::v0::Sqrt>(mean_with_epsilon));
        auto normalized = std::make_shared<ov::op::v1::Multiply>(input, inverse_rms);
        auto gamma = ov::op::v0::Constant::create(input_type, ov::Shape{32}, std::vector<float>(32, 1.0f));
        auto rms = std::make_shared<ov::op::v1::Multiply>(normalized, gamma);

        ov::op::internal::DynamicQuantize::Attributes attributes;
        attributes.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attributes.quantization_dt = std::get<0>(GetParam());
        attributes.scale_dt = ov::element::f8e8m0;
        attributes.group_sizes = {1, 1, 32};
        attributes.scales_zp_output_order = {0, 1, 2};
        attributes.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        auto dynamic_quantize = std::make_shared<ov::op::internal::DynamicQuantize>(rms, attributes);
        return std::make_shared<ov::Model>(ov::OutputVector{dynamic_quantize->output(0),
                                                            dynamic_quantize->output(1)},
                                            ov::ParameterVector{input});
    }

    ov::Shape input_shape;
};

TEST_P(RMSDynamicQuantizeFusion, Inference) {
    run();
}

// Fused RMS kernel emits payload, scales (amax/127, |v| floor 0.003) and i32 block sums.
// A configuration it cannot serve keeps the standalone node, which must give the same values.
using RMSDynamicQuantizeFusionSymI8Params = std::tuple<ov::Shape,           // input shape (a target shape when dynamic)
                                                       size_t,              // group size of the last axis
                                                       bool,                // gamma along the normalized axis
                                                       bool,                // precomputed reduction
                                                       bool,                // fusion expected
                                                       bool,                // dynamic shapes
                                                       ov::element::Type>;  // input type

class RMSDynamicQuantizeFusionSymI8 : public testing::WithParamInterface<RMSDynamicQuantizeFusionSymI8Params>,
                                      virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RMSDynamicQuantizeFusionSymI8Params>& info) {
        const auto& [shape, group_size, gamma, precomputed_reduction, fusion_expected, dynamic, input_type] = info.param;
        std::string res = "shape=" + ov::test::utils::partialShape2str({ov::PartialShape{shape}}) +
                          "_gs=" + std::to_string(group_size) +
                          "_dt=" + input_type.get_type_name() +
                          (gamma ? "_gamma" : "") +
                          (precomputed_reduction ? "_precomputed_reduction" : "") +
                          (fusion_expected ? "_fused" : "_unfused") +
                          (dynamic ? "_dynamic" : "");
        return res;
    }

protected:
    void validate() override {
        // Rank 4 does not fuse; unfused rank 4 crashes on device, so graph-only.
        if (std::get<0>(GetParam()).size() == 4) {
            EXPECT_EQ(count_dynamic_quantize(), 1u);
            return;
        }

        const auto group_size = std::get<1>(GetParam());
        const auto gamma = std::get<2>(GetParam());
        const auto precomputed_reduction = std::get<3>(GetParam());
        const auto fusion_expected = std::get<4>(GetParam());

        const auto outputs = get_plugin_outputs();
        ASSERT_EQ(outputs.size(), precomputed_reduction ? 3u : 2u);

        // A quantize the fused kernel cannot serve must keep the standalone node.
        EXPECT_EQ(count_dynamic_quantize(), fusion_expected ? 0u : 1u);

        const auto& input_tensor = inputs.at(function->get_parameters().at(0));
        const auto& shape = input_tensor.get_shape();
        const auto row = shape.back();
        const size_t rows = input_tensor.get_size() / row;
        const size_t groups = row / group_size;
        const auto input_type = std::get<6>(GetParam());
        const auto value_at = [&input_tensor, input_type](size_t i) -> double {
            if (input_type == ov::element::bf16) {
                return static_cast<double>(input_tensor.data<const ov::bfloat16>()[i]);
            }
            return static_cast<double>(input_tensor.data<const ov::float16>()[i]);
        };

        const auto* payload = outputs[0].data<const int8_t>();
        const auto* scale = outputs[1].data<const ov::float16>();
        auto expected_scale_shape = shape;
        expected_scale_shape.back() /= group_size;
        EXPECT_EQ(outputs[0].get_shape(), shape);
        EXPECT_EQ(outputs[1].get_shape(), expected_scale_shape);

        const auto mul = gamma ? gamma_values(row) : std::vector<float>(row, 1.0f);
        const double scale_slack = (input_type == ov::element::bf16) ? 1e-2 : 2e-3;
        size_t mismatched = 0;
        for (size_t r = 0; r < rows; ++r) {
            std::vector<double> values(row);
            double sum_squared = 0.0;
            for (size_t i = 0; i < row; ++i) {
                values[i] = value_at(r * row + i);
                sum_squared += values[i] * values[i];
            }
            const auto inverse_rms = 1.0 / std::sqrt(sum_squared / static_cast<double>(row) + 1e-6);
            for (size_t i = 0; i < row; ++i) {
                values[i] = values[i] * inverse_rms * static_cast<double>(mul[i]);
                if (input_type == ov::element::bf16) {
                    values[i] = static_cast<double>(ov::bfloat16(static_cast<float>(values[i])));
                }
            }

            for (size_t g = 0; g < groups; ++g) {
                double amax = 0.003;
                for (size_t i = g * group_size; i < (g + 1) * group_size; ++i)
                    amax = std::max(amax, std::fabs(values[i]));
                const auto reference_scale = amax / 127.0;
                EXPECT_NEAR(static_cast<double>(scale[r * groups + g]), reference_scale, reference_scale * scale_slack)
                    << "row " << r << " group " << g;
                for (size_t i = g * group_size; i < (g + 1) * group_size; ++i) {
                    int64_t expected = std::lround(values[i] / reference_scale);
                    expected = std::min<int64_t>(127, std::max<int64_t>(-127, expected));
                    // 1 step of slack: the fused path quantizes its own values, ties can flip.
                    if (std::labs(expected - static_cast<int64_t>(payload[r * row + i])) > 1)
                        mismatched++;
                }
            }
        }
        EXPECT_EQ(mismatched, 0u) << "payload differs from the standalone quantization of the same row";

        if (!precomputed_reduction)
            return;
        // precomputed reduction: sum of the block's quantized values.
        const auto* reduction = outputs[2].data<const int32_t>();
        EXPECT_EQ(outputs[2].get_shape(), expected_scale_shape);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t g = 0; g < groups; ++g) {
                int32_t expected = 0;
                for (size_t i = g * group_size; i < (g + 1) * group_size; ++i)
                    expected += static_cast<int32_t>(payload[r * row + i]);
                EXPECT_EQ(expected, reduction[r * groups + g]) << "row " << r << " group " << g;
            }
        }
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& shape = std::get<0>(GetParam());
        const bool dynamic = std::get<5>(GetParam());
        if (std::get<6>(GetParam()) == ov::element::bf16) {
            const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
            if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) == capabilities.end()) {
                GTEST_SKIP() << "Device does not support BF16";
            }
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
        }
        if (dynamic) {
            std::vector<ov::Dimension> dims(shape.size(), ov::Dimension(-1));
            dims.back() = ov::Dimension(static_cast<int64_t>(shape.back()));
            const ov::PartialShape partial(dims);
            const std::vector<ov::Shape> targets{ov::Shape{1, 1, static_cast<size_t>(shape.back())}, shape};
            init_input_shapes({{partial, targets}});
        } else {
            init_input_shapes({ov::test::InputShape{ov::PartialShape(shape), {shape}}});
        }
        function = create_model(true);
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

    // Gamma is one value per element of the normalized axis.
    static std::vector<float> gamma_values(size_t row) {
        std::vector<float> res(row);
        for (size_t i = 0; i < row; ++i)
            res[i] = 1.0f + 0.125f * static_cast<float>(i % 5);
        return res;
    }

    std::shared_ptr<ov::Model> create_model(bool use_reduce_mean) const {
        const auto& shape = std::get<0>(GetParam());
        const auto row = static_cast<int64_t>(shape.back());
        const auto input_type = std::get<6>(GetParam());
        auto input = std::make_shared<ov::op::v0::Parameter>(input_type, inputDynamicShapes[0]);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto squared = std::make_shared<ov::op::v1::Power>(
            input,
            ov::op::v0::Constant::create(input_type, ov::Shape{}, {2.0f}));

        ov::Output<ov::Node> mean;
        if (use_reduce_mean) { // Matches RMSFusion
            mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
        } else {
            auto sum = std::make_shared<ov::op::v1::ReduceSum>(squared, axes, true);
            mean = std::make_shared<ov::op::v1::Multiply>(
                sum,
                ov::op::v0::Constant::create(input_type, ov::Shape{}, {1.0f / static_cast<float>(row)}));
        }
        auto mean_with_epsilon = std::make_shared<ov::op::v1::Add>(
            mean,
            ov::op::v0::Constant::create(input_type, ov::Shape{}, {1e-6f}));
        auto inverse_rms = std::make_shared<ov::op::v1::Divide>(
            ov::op::v0::Constant::create(input_type, ov::Shape{}, {1.0f}),
            std::make_shared<ov::op::v0::Sqrt>(mean_with_epsilon));
        ov::Output<ov::Node> activation{std::make_shared<ov::op::v1::Multiply>(input, inverse_rms)};
        if (std::get<2>(GetParam())) {
            const auto values = gamma_values(row);
            activation = ov::Output<ov::Node>{std::make_shared<ov::op::v1::Multiply>(
                activation,
                ov::op::v0::Constant::create(input_type, ov::Shape{static_cast<size_t>(row)},
                                             std::vector<float>(values.begin(), values.end())))};
        }

        ov::op::internal::DynamicQuantize::Attributes attributes;
        attributes.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attributes.quantization_dt = ov::element::i8;
        attributes.scale_dt = ov::element::f16;
        attributes.group_sizes.assign(shape.size(), 1);
        attributes.group_sizes.back() = std::get<1>(GetParam());
        attributes.scales_zp_output_order.resize(shape.size());
        for (size_t i = 0; i < attributes.scales_zp_output_order.size(); ++i)
            attributes.scales_zp_output_order[i] = static_cast<int64_t>(i);
        attributes.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
        attributes.precomputed_reduction = std::get<3>(GetParam());
        if (attributes.precomputed_reduction)
            attributes.precomputed_reduction_dt = ov::element::i32;

        auto dynamic_quantize = std::make_shared<ov::op::internal::DynamicQuantize>(activation, attributes);
        ov::OutputVector results{dynamic_quantize->output(0), dynamic_quantize->output(1)};
        if (attributes.precomputed_reduction)
            results.push_back(dynamic_quantize->output(2));
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
};

TEST_P(RMSDynamicQuantizeFusionSymI8, Inference) {
    run();
}

// Rank 2 (F) and rank 3 (Y) are the only ranks whose row the fused kernel can address.
// A row block of 32768 items exceeds every max work group size, so no fuse anywhere.
const std::vector<RMSDynamicQuantizeFusionSymI8Params> sym_i8_cases = {
    {{1, 32, 1024}, 128, true, false, true, false, ov::element::f16},       // rank 3, gamma
    {{8, 1024}, 128, false, false, true, false, ov::element::f16},          // rank 2
    {{1, 32, 1024}, 64, false, false, true, false, ov::element::f16},       // group 64
    {{1, 32, 1024}, 32, false, false, true, false, ov::element::f16},       // gs 32, two elements per work item
    {{1, 32, 1024}, 128, false, true, true, false, ov::element::f16},       // precomputed reduction
    {{8, 3072}, 128, false, false, true, false, ov::element::f16},          // 24 sub groups, non power of two
    {{1, 16, 1536}, 128, true, false, true, false, ov::element::f16},       // rank 3, gamma, 12 sub groups
    {{2, 7, 1024}, 128, false, false, false, true, ov::element::f16},       // dynamic shapes: no fuse
    {{1, 2, 65536}, 32, false, false, false, false, ov::element::f16},      // unfused: exceeds any max WG size
    {{1, 2, 16, 1024}, 128, false, false, false, false, ov::element::f16},  // rank 4, graph only
    {{1, 32, 1024}, 128, true, false, true, false, ov::element::bf16},      // bf16: row is stored bf16
    {{8, 1024}, 128, false, false, true, false, ov::element::bf16},         // bf16 rank 2
    {{1, 32, 1024}, 128, false, true, true, false, ov::element::bf16},      // bf16, precomputed reduction
};

INSTANTIATE_TEST_SUITE_P(smoke_RMSDynamicQuantizeFusionSymI8,
                         RMSDynamicQuantizeFusionSymI8,
                         ::testing::ValuesIn(sym_i8_cases),
                         RMSDynamicQuantizeFusionSymI8::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RMSDynamicQuantizeFusion,
                         RMSDynamicQuantizeFusion,
                         ::testing::Combine(::testing::Values(ov::element::f8e4m3, ov::element::f8e5m2),
                                            ::testing::Bool()),
                         RMSDynamicQuantizeFusion::getTestCaseName);

}  // namespace
