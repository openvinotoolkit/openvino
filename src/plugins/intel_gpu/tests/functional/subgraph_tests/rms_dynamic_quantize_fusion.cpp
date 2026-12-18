// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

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

// Regression: rank-5 RMS -> MXFP8 DynamicQuantize uses bfzyx and must remain fusible
// (the bfyx-only restriction in RMSImplementationManager applies only to int8 DQ fusion).
TEST(smoke_RMSDynamicQuantizeFusion, Rank5Mxfp8BfzyxFuses) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    const ov::Shape in_shape{1, 2, 3, 4, 128};
    const auto row = in_shape.back();
    const size_t total_rows = ov::shape_size(in_shape) / row;
    const ov::Shape ref_shape{1, total_rows, row};

    auto build_model = [&](const ov::Shape& shape, bool use_reduce_mean) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(shape));
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto squared = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0F}));
        ov::Output<ov::Node> mean;
        if (use_reduce_mean) {
            mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
        } else {
            auto sum = std::make_shared<ov::op::v1::ReduceSum>(squared, axes, true);
            mean = std::make_shared<ov::op::v1::Multiply>(sum, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0F / static_cast<float>(row)}));
        }
        auto mean_with_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1e-6F}));
        auto inv_rms = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0F}),
                                                            std::make_shared<ov::op::v0::Sqrt>(mean_with_eps));
        auto normalized = std::make_shared<ov::op::v1::Multiply>(input, inv_rms);
        auto gamma = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{row}, std::vector<float>(row, 1.0F));
        auto rms = std::make_shared<ov::op::v1::Multiply>(normalized, gamma);

        ov::op::internal::DynamicQuantize::Attributes attrs;
        attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attrs.quantization_dt = ov::element::f8e4m3;
        attrs.scale_dt = ov::element::f8e8m0;
        attrs.group_sizes = std::vector<uint64_t>(shape.size(), 1);
        attrs.group_sizes.back() = 32;
        attrs.scales_zp_output_order.resize(shape.size());
        std::iota(attrs.scales_zp_output_order.begin(), attrs.scales_zp_output_order.end(), 0);
        attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(rms, attrs);
        return std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1)}, ov::ParameterVector{input});
    };

    auto fused_compiled = core.compile_model(build_model(in_shape, true), device);
    // Standalone DynamicQuantize only supports <= 4D bfyx; flatten leading dims for the unfused reference.
    auto unfused_compiled = core.compile_model(build_model(ref_shape, false), device);

    auto count_dq = [](const ov::CompiledModel& cm) {
        size_t count = 0;
        for (const auto& node : cm.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto it = rt_info.find("layerType");
            if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
                count++;
            }
        }
        return count;
    };
    EXPECT_EQ(count_dq(fused_compiled), 0U);
    EXPECT_EQ(count_dq(unfused_compiled), 1U);

    ov::Tensor input_tensor(ov::element::f16, in_shape);
    auto* input_data = input_tensor.data<ov::float16>();
    for (size_t i = 0; i < input_tensor.get_size(); ++i) {
        input_data[i] = ov::float16(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5F);
    }
    ov::Tensor ref_input_tensor(ov::element::f16, ref_shape, input_data);

    auto fused_req = fused_compiled.create_infer_request();
    fused_req.set_input_tensor(input_tensor);
    fused_req.infer();

    auto unfused_req = unfused_compiled.create_infer_request();
    unfused_req.set_input_tensor(ref_input_tensor);
    unfused_req.infer();

    const ov::Shape expected_scale_shape{1, 2, 3, 4, 4};
    EXPECT_EQ(fused_req.get_output_tensor(0).get_shape(), in_shape);
    EXPECT_EQ(fused_req.get_output_tensor(1).get_shape(), expected_scale_shape);
    const std::array<ov::Shape, 2> expected_shapes{in_shape, expected_scale_shape};
    for (size_t i = 0; i < 2; ++i) {
        const auto unfused_out = unfused_req.get_output_tensor(i);
        ov::Tensor unfused_view(unfused_out.get_element_type(), expected_shapes[i], unfused_out.data());
        ov::test::utils::compare(unfused_view, fused_req.get_output_tensor(i));
    }
}

// Fused RMS kernel emits payload, scales (amax/127, |v| floor 0.003) and i32 block sums.
// A configuration it cannot serve keeps the standalone node, which must give the same values.
using RMSDynamicQuantizeFusionSymI8Params = std::tuple<ov::Shape,           // input shape (a target shape when dynamic)
                                                       size_t,              // group size of the last axis
                                                       bool,                // gamma along the normalized axis
                                                       bool,                // precomputed reduction
                                                       bool,                // fusion expected
                                                       bool,                // dynamic shapes
                                                       ov::element::Type,   // input type
                                                       bool>;               // bias post-op before DynamicQuantize

class RMSDynamicQuantizeFusionSymI8 : public testing::WithParamInterface<RMSDynamicQuantizeFusionSymI8Params>,
                                      virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RMSDynamicQuantizeFusionSymI8Params>& info) {
        const auto& [shape, group_size, gamma, precomputed_reduction, fusion_expected, dynamic, input_type, post_op] = info.param;
        std::string res = "shape=" + ov::test::utils::partialShape2str({ov::PartialShape{shape}}) +
                          "_gs=" + std::to_string(group_size) +
                          "_dt=" + input_type.get_type_name() +
                          (gamma ? "_gamma" : "") +
                          (post_op ? "_post_op" : "") +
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

        const auto input_type = std::get<6>(GetParam());
        const bool post_op = std::get<7>(GetParam());
        if (input_type == ov::element::bf16) {
            std::string rms_precision = "not found";
            for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
                const auto& rt_info = node->get_rt_info();
                const auto layer_type = rt_info.find("layerType");
                if (layer_type != rt_info.end() &&
                    (layer_type->second.as<std::string>() == "rms" || layer_type->second.as<std::string>() == "RMS")) {
                    const auto precision = rt_info.find("runtimePrecision");
                    rms_precision = precision != rt_info.end() ? precision->second.as<std::string>() : "unset";
                }
            }
            EXPECT_EQ(rms_precision, "bf16") << "the rms node did not run in bf16";
        }

        const auto& input_tensor = inputs.at(function->get_parameters().at(0));
        const auto& shape = input_tensor.get_shape();
        const auto row = shape.back();
        const size_t rows = input_tensor.get_size() / row;
        const size_t groups = row / group_size;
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
        const auto bias = post_op ? post_op_bias_values(row) : std::vector<float>(row, 0.0f);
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
                if (post_op) {
                    values[i] += static_cast<double>(bias[i]);
                    if (input_type == ov::element::bf16) {
                        values[i] = static_cast<double>(ov::bfloat16(static_cast<float>(values[i])));
                    }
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
                    if (std::abs(expected - static_cast<int64_t>(payload[r * row + i])) > 1)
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

    // Signed bias exercises both positive and negative post-op values (including negative BF16 encodings).
    static std::vector<float> post_op_bias_values(size_t row) {
        std::vector<float> res(row);
        for (size_t i = 0; i < row; ++i)
            res[i] = -1.0f + 0.25f * static_cast<float>(i % 5);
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
        if (std::get<7>(GetParam())) {
            const auto bias = post_op_bias_values(row);
            activation = ov::Output<ov::Node>{std::make_shared<ov::op::v1::Add>(
                activation,
                ov::op::v0::Constant::create(input_type, ov::Shape{static_cast<size_t>(row)}, bias))};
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
// Positive cases keep required LWS <= 256 so they fuse on every supported GPU.
// A row block of 32768 items exceeds every max work group size, so no fuse anywhere.
const std::vector<RMSDynamicQuantizeFusionSymI8Params> sym_i8_cases = {
    {{1, 32, 1024}, 128, true, false, true, false, ov::element::f16, false},       // rank 3, gamma
    {{8, 1024}, 128, false, false, true, false, ov::element::f16, false},          // rank 2
    {{1, 32, 1024}, 64, false, false, true, false, ov::element::f16, false},       // group 64
    {{1, 32, 512}, 32, false, false, true, false, ov::element::f16, false},        // gs 32, two elements per work item (lws 256)
    {{1, 32, 1024}, 128, false, true, true, false, ov::element::f16, false},       // precomputed reduction
    {{8, 1536}, 128, false, false, true, false, ov::element::f16, false},          // 12 sub groups, non power of two (lws 192)
    {{1, 16, 1536}, 128, true, false, true, false, ov::element::f16, false},       // rank 3, gamma, 12 sub groups
    {{8, 1024}, 1024, false, false, true, false, ov::element::f16, false},         // gs 1024: exact 64-item per-lane cache cap
    {{2, 7, 1024}, 128, false, false, false, true, ov::element::f16, false},       // dynamic shapes: no fuse
    {{1, 2, 65536}, 32, false, false, false, false, ov::element::f16, false},      // unfused: exceeds any max WG size
    {{1, 2, 2048}, 2048, false, false, false, false, ov::element::f16, false},     // unfused: 128 cached values per item exceeds cap
    {{1, 2, 16, 1024}, 128, false, false, false, false, ov::element::f16, false},  // rank 4, graph only
    {{1, 32, 1024}, 128, true, false, true, false, ov::element::bf16, false},      // bf16: row is stored bf16
    {{8, 1024}, 128, false, false, true, false, ov::element::bf16, false},         // bf16 rank 2
    {{1, 32, 1024}, 128, false, true, true, false, ov::element::bf16, false},      // bf16, precomputed reduction
    {{8, 1024}, 128, true, false, true, false, ov::element::f16, true},            // f16 + fused bias post-op
    {{8, 1024}, 128, true, false, true, false, ov::element::bf16, true},           // bf16 + fused bias post-op
    {{1, 32, 1024}, 128, true, true, true, false, ov::element::bf16, true},        // bf16 + fused bias + precomputed reduction
};

// Regression: BF16 RMS rounds the normalized value to BF16 before adding a fused bias.
// When the bias nearly cancels the BF16-rounded value, passing an unrounded float into the
// post-op chain changes the quantized payload, scales, and precomputed block reductions.
TEST(smoke_RMSDynamicQuantizeFusionSymI8, BF16PrePostOpRoundingCancellation) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;
    const auto capabilities = core.get_property(device, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) == capabilities.end()) {
        GTEST_SKIP() << "Device does not support BF16";
    }

    constexpr size_t rows = 2;
    constexpr size_t row = 128;
    const ov::Shape shape{rows, row};

    // Alternating 1.0 / 2.0 gives inv_rms = 1/sqrt(2.5 + 1e-6) ~= 0.6324554.
    // With gamma = 128.0: unrounded normalized values are ~80.954 and ~161.909,
    // which round in BF16 to exact 81.0 and 162.0 (rounding deltas -0.046 and -0.091).
    std::vector<float> gamma(row, 128.0f);
    std::vector<float> bias(row);
    for (size_t i = 0; i < row; ++i) {
        bias[i] = (i % 2 == 0) ? -81.0f : -162.0f;
    }
    // Leave an exact +0.5 residual on lane 0 after BF16 rounding (81.0 - 80.5 = 0.5).
    bias[0] = -80.5f;

    auto build_model = [&](bool expose_activation) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::bf16, ov::PartialShape(shape));
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto squared = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{}, {2.0f}));
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
        auto mean_with_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{}, {1e-6f}));
        auto inv_rms = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{}, {1.0f}),
                                                            std::make_shared<ov::op::v0::Sqrt>(mean_with_eps));
        ov::Output<ov::Node> activation{std::make_shared<ov::op::v1::Multiply>(input, inv_rms)};
        activation =
            ov::Output<ov::Node>{std::make_shared<ov::op::v1::Multiply>(activation, ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{row}, gamma))};
        activation = ov::Output<ov::Node>{std::make_shared<ov::op::v1::Add>(activation, ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{row}, bias))};

        ov::op::internal::DynamicQuantize::Attributes attrs;
        attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attrs.quantization_dt = ov::element::i8;
        attrs.scale_dt = ov::element::f16;
        attrs.group_sizes = {1, row};
        attrs.scales_zp_output_order = {0, 1};
        attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
        attrs.precomputed_reduction = true;
        attrs.precomputed_reduction_dt = ov::element::i32;

        auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(activation, attrs);
        ov::OutputVector results{dq->output(0), dq->output(1), dq->output(2)};
        // Adding a second user on the post-op output keeps RMS+Add unfused from DynamicQuantize.
        if (expose_activation) {
            results.push_back(activation);
        }
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    };

    const ov::AnyMap config{ov::hint::inference_precision(ov::element::bf16)};
    auto fused_compiled = core.compile_model(build_model(false), device, config);
    auto unfused_compiled = core.compile_model(build_model(true), device, config);

    auto count_dq = [](const ov::CompiledModel& cm) {
        size_t count = 0;
        for (const auto& node : cm.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto it = rt_info.find("layerType");
            if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
                count++;
            }
        }
        return count;
    };
    auto rms_precision = [](const ov::CompiledModel& cm) {
        std::string prec = "not found";
        for (const auto& node : cm.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto it = rt_info.find("layerType");
            if (it != rt_info.end() && (it->second.as<std::string>() == "rms" || it->second.as<std::string>() == "RMS")) {
                const auto p = rt_info.find("runtimePrecision");
                prec = p != rt_info.end() ? p->second.as<std::string>() : "unset";
            }
        }
        return prec;
    };
    EXPECT_EQ(count_dq(fused_compiled), 0u);
    EXPECT_EQ(count_dq(unfused_compiled), 1u);
    EXPECT_EQ(rms_precision(fused_compiled), "bf16");
    EXPECT_EQ(rms_precision(unfused_compiled), "bf16");

    ov::Tensor input_tensor(ov::element::bf16, shape);
    auto* input_data = input_tensor.data<ov::bfloat16>();
    for (size_t r = 0; r < rows; ++r) {
        for (size_t i = 0; i < row; ++i) {
            input_data[r * row + i] = ov::bfloat16((i % 2 == 0) ? 1.0f : 2.0f);
        }
    }

    auto fused_req = fused_compiled.create_infer_request();
    fused_req.set_input_tensor(input_tensor);
    fused_req.infer();

    auto unfused_req = unfused_compiled.create_infer_request();
    unfused_req.set_input_tensor(input_tensor);
    unfused_req.infer();

    const auto* fused_payload = fused_req.get_output_tensor(0).data<const int8_t>();
    const auto* unfused_payload = unfused_req.get_output_tensor(0).data<const int8_t>();
    const auto* fused_scale = fused_req.get_output_tensor(1).data<const ov::float16>();
    const auto* unfused_scale = unfused_req.get_output_tensor(1).data<const ov::float16>();
    const auto* fused_red = fused_req.get_output_tensor(2).data<const int32_t>();
    const auto* unfused_red = unfused_req.get_output_tensor(2).data<const int32_t>();

    for (size_t i = 0; i < rows * row; ++i) {
        EXPECT_EQ(fused_payload[i], unfused_payload[i]) << "payload mismatch at index " << i;
    }
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(static_cast<float>(fused_scale[r]), static_cast<float>(unfused_scale[r]), 1e-4f) << "scale mismatch at row " << r;
        EXPECT_EQ(fused_red[r], unfused_red[r]) << "precomputed reduction mismatch at row " << r;
        // Sanity check that cancellation actually occurred (only lane 0 is +127, rest are 0).
        EXPECT_EQ(fused_red[r], 127) << "expected exact cancellation residual at row " << r;
    }
}

// Regression: for f16 rows, fused RMS/DynamicQuantize must preserve f16 storage rounding even when
// DynamicQuantize is the only post-op and compute scale/product arithmetic in half, matching
// standalone DynamicQuantize (e.g., half 127/1.009765625 = 125.75, 0.258544921875*125.75 = 32.5 -> 32,
// block sum 4191 vs float 33 / 4318).
TEST(smoke_RMSDynamicQuantizeFusionSymI8, F16QuantizeArithmeticMatchesUnfused) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    constexpr size_t rows = 2;
    constexpr size_t row = 128;
    const ov::Shape shape{rows, row};

    std::vector<float> gamma(row, 0.258544921875f);
    gamma[0] = 1.009765625f;

    auto build_model = [&](bool expose_activation) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(shape));
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto squared = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0f}));
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
        auto mean_with_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1e-6f}));
        auto inv_rms = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f}),
                                                            std::make_shared<ov::op::v0::Sqrt>(mean_with_eps));
        ov::Output<ov::Node> activation{std::make_shared<ov::op::v1::Multiply>(input, inv_rms)};
        activation =
            ov::Output<ov::Node>{std::make_shared<ov::op::v1::Multiply>(activation, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{row}, gamma))};

        ov::op::internal::DynamicQuantize::Attributes attrs;
        attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        attrs.quantization_dt = ov::element::i8;
        attrs.scale_dt = ov::element::f16;
        attrs.group_sizes = {1, row};
        attrs.scales_zp_output_order = {0, 1};
        attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
        attrs.precomputed_reduction = true;
        attrs.precomputed_reduction_dt = ov::element::i32;

        auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(activation, attrs);
        ov::OutputVector results{dq->output(0), dq->output(1), dq->output(2)};
        if (expose_activation) {
            results.push_back(activation);
        }
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    };

    auto fused_compiled = core.compile_model(build_model(false), device);
    auto unfused_compiled = core.compile_model(build_model(true), device);

    auto count_dq = [](const ov::CompiledModel& cm) {
        size_t count = 0;
        for (const auto& node : cm.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto it = rt_info.find("layerType");
            if (it != rt_info.end() && it->second.as<std::string>() == "DynamicQuantize") {
                count++;
            }
        }
        return count;
    };
    EXPECT_EQ(count_dq(fused_compiled), 0u);
    EXPECT_EQ(count_dq(unfused_compiled), 1u);

    ov::Tensor input_tensor(ov::element::f16, shape);
    auto* input_data = input_tensor.data<ov::float16>();
    std::fill(input_data, input_data + rows * row, ov::float16(1.0f));

    auto fused_req = fused_compiled.create_infer_request();
    fused_req.set_input_tensor(input_tensor);
    fused_req.infer();

    auto unfused_req = unfused_compiled.create_infer_request();
    unfused_req.set_input_tensor(input_tensor);
    unfused_req.infer();

    const auto* fused_payload = fused_req.get_output_tensor(0).data<const int8_t>();
    const auto* unfused_payload = unfused_req.get_output_tensor(0).data<const int8_t>();
    const auto* fused_scale = fused_req.get_output_tensor(1).data<const ov::float16>();
    const auto* unfused_scale = unfused_req.get_output_tensor(1).data<const ov::float16>();
    const auto* fused_red = fused_req.get_output_tensor(2).data<const int32_t>();
    const auto* unfused_red = unfused_req.get_output_tensor(2).data<const int32_t>();

    for (size_t i = 0; i < rows * row; ++i) {
        EXPECT_EQ(fused_payload[i], unfused_payload[i]) << "payload mismatch at index " << i;
    }
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_EQ(fused_payload[r * row], 127) << "expected lane 0 payload 127 at row " << r;
        EXPECT_EQ(fused_payload[r * row + 1], 32) << "expected half-rounded payload 32 at row " << r;
        EXPECT_EQ(static_cast<float>(fused_scale[r]), static_cast<float>(unfused_scale[r])) << "scale mismatch at row " << r;
        EXPECT_EQ(fused_red[r], unfused_red[r]) << "precomputed reduction mismatch at row " << r;
        EXPECT_EQ(fused_red[r], 4191) << "expected exact half-arithmetic block sum 4191 at row " << r;
    }
}

// Regression: an f32-input / f16-output RMS must stay unfused from DynamicQuantize so its
// declared f16 output rounding and half quantization arithmetic are preserved.
TEST(smoke_RMSDynamicQuantizeFusionSymI8, MixedPrecisionF32InF16OutStaysUnfused) {
    const std::string device = ov::test::utils::DEVICE_GPU;
    ov::Core core;

    constexpr size_t rows = 2;
    constexpr size_t row = 128;
    const ov::Shape shape{rows, row};

    std::vector<float> gamma(row, 0.258544921875f);
    gamma[0] = 1.009765625f;

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape(shape));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto squared = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f}));
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
    auto mean_with_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f}));
    auto inv_rms = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f}),
                                                        std::make_shared<ov::op::v0::Sqrt>(mean_with_eps));
    ov::Output<ov::Node> activation{std::make_shared<ov::op::v1::Multiply>(input, inv_rms)};
    activation =
        ov::Output<ov::Node>{std::make_shared<ov::op::v1::Multiply>(activation, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{row}, gamma))};
    auto rms_f16 = std::make_shared<ov::op::v0::Convert>(activation, ov::element::f16);

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, row};
    attrs.scales_zp_output_order = {0, 1};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    attrs.precomputed_reduction = true;
    attrs.precomputed_reduction_dt = ov::element::i32;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(rms_f16, attrs);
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
    std::fill(input_data, input_data + rows * row, 1.0f);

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

// Regression: a feature split/crop ([2, 32, 1024] -> [2, 16, 1024]) feeding fused RMS+DynamicQuantize
// must not be turned into a padded in-place view by prepare_buffer_fusing (which would cause
// RMSKernelBfyxOpt::Validate to reject the fused node and fail compilation).
TEST(smoke_RMSDynamicQuantizeFusionSymI8, FeatureSplitFeedsFusedRmsDq) {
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
    auto squared = std::make_shared<ov::op::v1::Power>(split->output(1), ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0f}));
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(squared, axes, true);
    auto mean_with_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1e-6f}));
    auto inv_rms = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f}),
                                                        std::make_shared<ov::op::v0::Sqrt>(mean_with_eps));
    ov::Output<ov::Node> activation{std::make_shared<ov::op::v1::Multiply>(split->output(1), inv_rms)};

    ov::op::internal::DynamicQuantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.group_sizes = {1, 1, group_size};
    attrs.scales_zp_output_order = {0, 1, 2};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    attrs.precomputed_reduction = true;
    attrs.precomputed_reduction_dt = ov::element::i32;

    auto dq = std::make_shared<ov::op::internal::DynamicQuantize>(activation, attrs);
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
                // Distinct values in first half (-1) vs second half (+1 / +2) verify crop offset & stride.
                const float v = (f < half_features) ? -1.0f : ((i % 2 == 0) ? 1.0f : 2.0f);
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
    // Second half has alternating 1.0 and 2.0 -> normalized ratio 1:2 -> quantized +64 / +127.
    for (size_t r = 0; r < total_rows; ++r) {
        for (size_t g = 0; g < groups; ++g) {
            int32_t sum = 0;
            for (size_t i = 0; i < group_size; ++i) {
                const int8_t got = payload[r * row + g * group_size + i];
                const int8_t expected = (i % 2 == 0) ? 64 : 127;
                EXPECT_NEAR(got, expected, 1) << "row " << r << " group " << g << " idx " << i;
                sum += got;
            }
            EXPECT_EQ(reduction[r * groups + g], sum) << "reduction mismatch at row " << r << " group " << g;
        }
    }
}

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
