// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <memory>
#include <optional>
#include <utility>

#include "openvino/core/model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_ops/glu.hpp"

#include <transformations/utils/utils.hpp>
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/transformations_pipeline.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "plugin/transformations/fc_horizontal_fusion.hpp"
#include "plugin/transformations/scale_down_gated_mlp_input.hpp"
#include "test_utils.h"
#include "transformations/common_optimizations/glu_fusion.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_different_output_ports_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto lengths = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{3});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis, lengths);
    ov::OutputVector outputs;
    for (size_t expert = 0; expert < 3; ++expert) {
        auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{8, 256}, {1});
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 2}, {0.125f});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(split->output(expert), weights, bias, scales));
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input, lengths});
    model_ref = model->clone();
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_same_nonzero_output_port) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto lengths = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis, lengths);
    auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, -1});
    ov::OutputVector outputs;
    for (size_t width : {8, 16, 24}) {
        auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{width, 256}, {1});
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{width, 2}, {0.125f});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(split->output(1), weights, bias, scales);
        outputs.push_back(std::make_shared<ov::op::v1::Reshape>(fc, pattern, true));
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input, lengths});
    auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{48, 256}, {1});
    auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 2}, {0.125f});
    auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(split->output(1), weights, bias, scales);
    auto output_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto output_lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {8, 16, 24});
    auto output_split = std::make_shared<ov::op::v1::VariadicSplit>(fused, output_axis, output_lengths);
    ov::OutputVector reference_outputs;
    for (const auto& output : output_split->outputs()) {
        reference_outputs.push_back(std::make_shared<ov::op::v1::Reshape>(output, pattern, true));
    }
    model_ref = std::make_shared<ov::Model>(reference_outputs, ov::ParameterVector{input, lengths})->clone();
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

namespace {
// `widths.size()` u8 per-channel FCs with zero points (e.g. a linear-attention qkv/z/a/b projection) on one input. FC i has
// weights i + 1, scales 0.125 * (i + 1) and zero points 128 + i, so that the fused constants show the concatenation order.
std::shared_ptr<ov::Model> make_u8_fc_group(const std::vector<size_t>& widths) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
    ov::OutputVector outputs;
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto value = static_cast<float>(i + 1);
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{widths[i], 256}, {value});
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{widths[i], 1}, {0.125F * value});
        auto zps = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{widths[i], 1}, {127.0F + value});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, bias, scales, zps);
        outputs.push_back(std::make_shared<ov::op::v0::Convert>(fc, ov::element::f32));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
}
}  // namespace

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_four_fcs) {
    const std::vector<size_t> widths = {64, 32, 16, 16};
    model = make_u8_fc_group(widths);
    {
        // The fused constants: the rows of each FC in order
        std::vector<float> weights_values;
        std::vector<float> scale_values;
        std::vector<float> zp_values;
        for (size_t i = 0; i < widths.size(); ++i) {
            const auto value = static_cast<float>(i + 1);
            weights_values.insert(weights_values.end(), widths[i] * 256, value);
            scale_values.insert(scale_values.end(), widths[i], 0.125F * value);
            zp_values.insert(zp_values.end(), widths[i], 127.0F + value);
        }
        const size_t rows = scale_values.size();
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{rows, 256}, weights_values);
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{rows, 1}, scale_values);
        auto zps = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{rows, 1}, zp_values);
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, bias, scales, zps);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{widths.size()}, widths);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fused, axis, lengths);
        ov::OutputVector outputs;
        for (const auto& output : split->outputs()) {
            outputs.push_back(std::make_shared<ov::op::v0::Convert>(output, ov::element::f32));
        }
        model_ref = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    }
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_five_fcs_no_fusion) {
    model = make_u8_fc_group({64, 32, 16, 16, 16});
    manager.register_pass<FullyConnectedHorizontalFusion>();
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_no_bias_no_zp) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias1, scale_fused);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_parameter_weights_no_fusion) {
    // Weights-as-inputs / share_weights rewrites weight Constants into Parameters. The fused-weight
    // Concat would be unfoldable and reach GPU program build (no i4/u4 concat kernel). Horizontal
    // fusion must NOT fire in this case, so model_ref is identical to model (3 separate FCs).
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1, weight2, weight3});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1, weight2, weight3});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_convert_parameter_weights_no_fusion) {
    // Convert(Parameter) weight form must also block horizontal fusion (is_constant returns false
    // because the Convert input is a Parameter, not a Constant).
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        auto weight3_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Convert>(weight1_p, ov::element::f16);
        auto weight2 = std::make_shared<ov::op::v0::Convert>(weight2_p, ov::element::f16);
        auto weight3 = std::make_shared<ov::op::v0::Convert>(weight3_p, ov::element::f16);
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1_p, weight2_p, weight3_p});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        auto weight3_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Convert>(weight1_p, ov::element::f16);
        auto weight2 = std::make_shared<ov::op::v0::Convert>(weight2_p, ov::element::f16);
        auto weight3 = std::make_shared<ov::op::v0::Convert>(weight3_p, ov::element::f16);
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1_p, weight2_p, weight3_p});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_bias_no_zp) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");

        auto bias1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1024});
        auto bias2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 512});
        auto bias3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 128});
 
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1664});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias_fused, scale_fused);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_eltwise_bias_zp) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
 
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);

        auto add_input1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1024});
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, add_input1);

        auto add_input2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 512});
        auto add2 = std::make_shared<ov::op::v1::Add>(fc2, add_input2);

        auto add_input3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 128});
        auto add3 = std::make_shared<ov::op::v1::Add>(fc3, add_input3);

        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(add1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(add2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(add3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1664});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias_fused, scale_fused);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_eltwise_bias_zp_scaling) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);

        auto add_input1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1024});
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, add_input1);

        auto add_input2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 512});
        auto add2 = std::make_shared<ov::op::v1::Add>(fc2, add_input2);

        auto add_input3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 128});
        auto add3 = std::make_shared<ov::op::v1::Add>(fc3, add_input3);

        const std::vector<float> scale_factor = {8.f};
        auto mul_input1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(add1, mul_input1);

        auto mul_input2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(add2, mul_input2);

        auto mul_input3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul3 = std::make_shared<ov::op::v1::Multiply>(add3, mul_input3);

        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(mul1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(mul2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(mul3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1664});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias_fused, scale_fused);
        const std::vector<float> scale_factor = {8.f};
        auto mul_input = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul = std::make_shared<ov::op::v1::Multiply>(fc_fused, mul_input);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(mul, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}
TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_transpose_b_false) {
    // transpose_b=false => weights are in [K, N] layout (opposite of the default [N, K]).
    // Horizontal fusion must concat along the N axis (1) and use the N dims as split sizes,
    // otherwise the fused FC shape-inference throws (contraction dim mismatch).
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        // [K, N] weights: K=4096, N=1024 / 512 / 128
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 1024});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 512});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 128});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1, ov::element::dynamic, false);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2, ov::element::dynamic, false);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3, ov::element::dynamic, false);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        // [K, N] weights
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 1664});
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias1, scale_fused, ov::element::dynamic, false);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_u3_weights_byte_packed) {
    // u3 weights are byte-packed, so the fused weight must preserve the original packed data
    const std::vector<int64_t> pattern = {7, -1};
    auto make_weight = [](const ov::Shape& shape, const std::vector<uint8_t>& bytes) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::u3, shape, bytes.data());
    };
    auto make_scale = [](size_t output_channels) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{output_channels, 1});
    };
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 8});
        auto weight1 = make_weight(ov::Shape{2, 8}, {0x11, 0x22, 0x33, 0x44, 0x55, 0x66});
        auto weight2 = make_weight(ov::Shape{3, 8}, {0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF});
        auto weight3 = make_weight(ov::Shape{1, 8}, {0x01, 0x02, 0x03});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                 weight1,
                                                                                 std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                 make_scale(2));
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                 weight2,
                                                                                 std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                 make_scale(3));
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                 weight3,
                                                                                 std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                 make_scale(1));
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 8});
        auto fused_weight = make_weight(ov::Shape{6, 8},
                                        {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                                         0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, 0x02, 0x03});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                      fused_weight,
                                                                                      std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                      make_scale(6));
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {2, 3, 1});
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_u3_misaligned_no_fusion) {
    // With K=4 each u3 row occupies 12 bits, so Concat along N (or along the zp's first axis) is not byte aligned and
    // Concat::evaluate fails. The fused constant can't be folded, hence the transformation must bail out and leave
    // the FCs untouched. Two independent groups of 3 FCs cover different failure points:
    //  1. u3 weights: the weights folding fails.
    //  2. u4 weights with u3 zero points and bias Adds: the zero points folding fails after the biases are collected.
    //     The bias Adds must not be bypassed, as the pass has to leave the model intact when it returns false.
    auto make_model = []() {
        ov::ResultVector results;
        ov::ParameterVector params;
        {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4});
            params.push_back(input);
            for (size_t n : {2, 3, 1}) {
                auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u3, ov::Shape{n, 4});
                auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{n, 1});
                auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                        weight,
                                                                                        std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                        scale);
                results.push_back(std::make_shared<ov::op::v0::Result>(fc));
            }
        }
        {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
            params.push_back(input);
            for (size_t n : {1024, 512, 128}) {
                auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{n, 4096});
                auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{n, 32});
                auto zp = std::make_shared<ov::op::v0::Constant>(ov::element::u3, ov::Shape{1, 1, 4});
                auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                        weight,
                                                                                        std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                        scale,
                                                                                        zp);
                auto add_input = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, n});
                auto add = std::make_shared<ov::op::v1::Add>(fc, add_input);
                results.push_back(std::make_shared<ov::op::v0::Result>(add));
            }
        }
        return std::make_shared<ov::Model>(results, params);
    };
    model = make_model();
    model_ref = make_model();
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Non-transposed scale/ZP are [groups, N], so they must be concatenated on the last axis.
TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_non_transposed_scale_zp) {
    std::vector<int64_t> pattern = {7, -1};
    const std::vector<size_t> n_sizes = {1024, 512, 128};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        ov::ResultVector results;
        for (size_t i = 0; i < n_sizes.size(); ++i) {
            auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{n_sizes[i], 4096});
            auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
            auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, n_sizes[i]});
            auto zp = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32, n_sizes[i]});
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
                input, weight, bias, scale, zp, ov::element::dynamic, true, false, false);
            auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc, reshape_pattern, true)));
        }
        model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        // Fused params are folded to Constants; scale/ZP grow along the last (N) axis.
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, 1664});
        auto zp_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32, 1664});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight_fused, bias, scale_fused, zp_fused, ov::element::dynamic, true, false, false);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1024, 512, 128});
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        ov::ResultVector results;
        for (size_t i = 0; i < n_sizes.size(); ++i) {
            auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(split->output(i), reshape_pattern, true)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// FCs with different scale orientations must not be fused.
TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_scale_orientation_no_fusion) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, 512});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight1, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale1, ov::element::dynamic, true, true, true);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight2, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale2, ov::element::dynamic, true, false, true);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight3, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale3, ov::element::dynamic, true, true, true);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto result1 = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true));
        auto result2 = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true));
        auto result3 = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true));
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    model_ref = model->clone();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
namespace {

std::shared_ptr<ov::Model> make_i8_fc_model(const std::vector<ov::Shape>& scale_shapes, bool transpose_b = true) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 256});
    ov::ResultVector results;
    const std::vector<size_t> rows{4, 2, 2};
    for (size_t i = 0; i < rows.size(); ++i) {
        const ov::Shape weight_shape = transpose_b ? ov::Shape{rows[i], 256} : ov::Shape{256, rows[i]};
        auto weight = ov::op::v0::Constant::create(ov::element::i8, weight_shape, {static_cast<int8_t>(i + 1)});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale = ov::op::v0::Constant::create(ov::element::f16, scale_shapes[i], {0.25f * (i + 1)});
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight, bias, scale, ov::element::dynamic, transpose_b);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            fc, ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}), true);
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

}  // namespace

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_q5_q6_groups) {
    model = make_i8_fc_model({{4, 8}, {2, 8}, {2, 16}});
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

class FullyConnectedHorizontalFusionMatchingI8Group32 : public testing::WithParamInterface<bool>, public TransformationTestsF {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<bool>& info) {
        return info.param ? "evict_folded_weights" : "keep_folded_weights";
    }
};

TEST_P(FullyConnectedHorizontalFusionMatchingI8Group32, Fuse) {
    model = make_i8_fc_model({{4, 8}, {2, 8}, {2, 8}});
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false, /*evict_folded_weights=*/GetParam());
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 256});
    std::vector<int8_t> codes(8 * 256, 1);
    std::fill(codes.begin() + 4 * 256, codes.begin() + 6 * 256, 2);
    std::fill(codes.begin() + 6 * 256, codes.end(), 3);
    auto weight = ov::op::v0::Constant::create(ov::element::i8, {8, 256}, codes);
    std::vector<float> scales(8 * 8, 0.25f);
    std::fill(scales.begin() + 4 * 8, scales.begin() + 6 * 8, 0.5f);
    std::fill(scales.begin() + 6 * 8, scales.end(), 0.75f);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, {8, 8}, scales);
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale);
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc,
                                                             ov::op::v0::Constant::create(ov::element::i64, {1}, {2}),
                                                             ov::op::v0::Constant::create(ov::element::i64, {3}, {4, 2, 2}));
    ov::ResultVector results;
    for (size_t i = 0; i < 3; ++i) {
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            split->output(i), ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}), true);
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape));
    }
    model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         FullyConnectedHorizontalFusionMatchingI8Group32,
                         ::testing::Bool(),
                         FullyConnectedHorizontalFusionMatchingI8Group32::get_test_case_name);

namespace ov::test::intel_gpu {

namespace {

std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed> make_compressed_fc(
    const ov::Output<ov::Node>& input,
    size_t n,
    size_t k,
    ov::element::Type weight_dt,
    size_t groups,
    int8_t weight_val,
    float scale_val,
    std::optional<int32_t> scalar_zp = std::nullopt,
    std::optional<float> bias_val = std::nullopt,
    ov::element::Type output_type = ov::element::dynamic) {
    auto weight = ov::op::v0::Constant::create(weight_dt, ov::Shape{n, k}, {weight_val});
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{n, groups}, {scale_val});
    std::shared_ptr<ov::Node> bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    if (bias_val.has_value()) {
        bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, n}, {*bias_val});
    }
    if (scalar_zp.has_value()) {
        auto zp = ov::op::v0::Constant::create(weight_dt, ov::Shape{1}, {*scalar_zp});
        return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight, bias, scale, zp, output_type);
    }
    return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight, bias, scale, output_type);
}

std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed> make_fused_2fc_ref(
    const ov::Output<ov::Node>& input,
    size_t n0,
    size_t n1,
    size_t k,
    ov::element::Type weight_dt,
    size_t groups,
    int8_t w0_val,
    int8_t w1_val,
    float s0_val,
    float s1_val,
    std::optional<int32_t> scalar_zp = std::nullopt,
    std::optional<std::pair<float, float>> bias_vals = std::nullopt) {
    const size_t total_n = n0 + n1;
    std::shared_ptr<ov::op::v0::Constant> fused_weight;
    if (weight_dt.is_signed()) {
        std::vector<int8_t> weights_vals(total_n * k, w0_val);
        std::fill(weights_vals.begin() + n0 * k, weights_vals.end(), w1_val);
        fused_weight = ov::op::v0::Constant::create(weight_dt, ov::Shape{total_n, k}, weights_vals);
    } else {
        std::vector<uint8_t> weights_vals(total_n * k, static_cast<uint8_t>(w0_val));
        std::fill(weights_vals.begin() + n0 * k, weights_vals.end(), static_cast<uint8_t>(w1_val));
        fused_weight = ov::op::v0::Constant::create(weight_dt, ov::Shape{total_n, k}, weights_vals);
    }
    std::vector<float> scale_vals(total_n * groups, s0_val);
    std::fill(scale_vals.begin() + n0 * groups, scale_vals.end(), s1_val);
    auto fused_scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{total_n, groups}, scale_vals);

    std::shared_ptr<ov::Node> fused_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    if (bias_vals.has_value()) {
        std::vector<float> b_vals(total_n, bias_vals->first);
        std::fill(b_vals.begin() + n0, b_vals.end(), bias_vals->second);
        fused_bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, total_n}, b_vals);
    }
    if (scalar_zp.has_value()) {
        auto zp = ov::op::v0::Constant::create(weight_dt, ov::Shape{1}, {*scalar_zp});
        return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, fused_weight, fused_bias, fused_scale, zp);
    }
    return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, fused_weight, fused_bias, fused_scale);
}

std::shared_ptr<ov::Node> make_decompressed_weights(size_t n,
                                                   size_t k,
                                                   size_t group_size,
                                                   uint8_t weight_val,
                                                   float scale_val,
                                                   std::optional<std::pair<uint8_t, float>> second_half = std::nullopt) {
    const size_t groups = k / group_size;
    std::vector<uint8_t> weights(n * k, weight_val);
    std::vector<float> scales(n * groups, scale_val);
    if (second_half) {
        std::fill(weights.begin() + weights.size() / 2, weights.end(), second_half->first);
        std::fill(scales.begin() + scales.size() / 2, scales.end(), second_half->second);
    }
    auto weight = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{n, groups, group_size}, weights);
    auto weight_f16 = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f16);
    auto zp = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{n, groups, 1}, {uint8_t{1}});
    auto zp_f16 = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
    auto sub = std::make_shared<ov::op::v1::Subtract>(weight_f16, zp_f16);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{n, groups, 1}, scales);
    auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
    auto reshape_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {static_cast<int64_t>(n), static_cast<int64_t>(k)});
    return std::make_shared<ov::op::v1::Reshape>(mul, reshape_shape, false);
}

std::shared_ptr<ov::Model> make_i8_fc_model_ref() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 256});
    std::vector<int8_t> codes(8 * 256, 1);
    std::fill(codes.begin() + 4 * 256, codes.begin() + 6 * 256, 2);
    std::fill(codes.begin() + 6 * 256, codes.end(), 3);
    auto weight = ov::op::v0::Constant::create(ov::element::i8, {8, 256}, codes);
    std::vector<float> scales(8 * 8, 0.25f);
    std::fill(scales.begin() + 4 * 8, scales.begin() + 6 * 8, 0.5f);
    std::fill(scales.begin() + 6 * 8, scales.end(), 0.75f);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, {8, 8}, scales);
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
        input, weight, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale);
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(
        fc,
        ov::op::v0::Constant::create(ov::element::i64, {1}, {2}),
        ov::op::v0::Constant::create(ov::element::i64, {3}, {4, 2, 2}));
    ov::ResultVector results;
    for (size_t i = 0; i < 3; ++i) {
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            split->output(i), ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}), true);
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

}  // namespace

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_swiglu) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto swish = std::make_shared<ov::op::v4::Swish>(fc_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, fc_up);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc_fused,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {64, 64}));
        auto swish = std::make_shared<ov::op::v4::Swish>(split->output(0));
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, split->output(1));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_swiglu_up_first) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::i8, 2, 3, 0.5f);
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::i8, 2, 1, 0.25f);
        auto swish = std::make_shared<ov::op::v4::Swish>(fc_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(fc_up, swish);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::i8, 2, 3, 1, 0.5f, 0.25f);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc_fused,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {64, 64}));
        auto swish = std::make_shared<ov::op::v4::Swish>(split->output(1));
        auto mul = std::make_shared<ov::op::v1::Multiply>(split->output(0), swish);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_geglu_and_glu_fusion) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto gelu = std::make_shared<ov::op::v7::Gelu>(fc_gate, ov::op::GeluApproximationMode::TANH);
        auto mul = std::make_shared<ov::op::v1::Multiply>(gelu, fc_up);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
        manager.register_pass<ov::pass::GLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f);
        auto glu = std::make_shared<ov::op::internal::GLU>(
            fc_fused, 2, 64, ov::op::internal::GLU::GluType::Gelu_Tanh, 0, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{glu}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_builtin_bias_and_glu_fusion) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f, std::nullopt, 0.125f);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f, std::nullopt, 0.25f);
        auto swish = std::make_shared<ov::op::v4::Swish>(fc_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, fc_up);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
        manager.register_pass<ov::pass::GLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f, std::nullopt, std::pair{0.125f, 0.25f});
        auto glu = std::make_shared<ov::op::internal::GLU>(
            fc_fused, 1, 64, ov::op::internal::GLU::GluType::Swish, 0, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{glu}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_bias_add_and_glu_fusion) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto bias_gate = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 64}, {0.125f});
        auto bias_up = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 64}, {0.25f});
        auto add_gate = std::make_shared<ov::op::v1::Add>(fc_gate, bias_gate);
        auto add_up = std::make_shared<ov::op::v1::Add>(fc_up, bias_up);
        auto swish = std::make_shared<ov::op::v4::Swish>(add_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, add_up);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
        manager.register_pass<ov::pass::GLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f, std::nullopt, std::pair{0.125f, 0.25f});
        auto glu = std::make_shared<ov::op::internal::GLU>(
            fc_fused, 1, 64, ov::op::internal::GLU::GluType::Swish, 0, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{glu}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_scalar_mul_and_glu_fusion) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto scale_gate = std::make_shared<ov::op::v1::Multiply>(fc_gate, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
        auto scale_up = std::make_shared<ov::op::v1::Multiply>(fc_up, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
        auto swish = std::make_shared<ov::op::v4::Swish>(scale_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, scale_up);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
        manager.register_pass<ov::pass::GLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f);
        auto hoisted_mul = std::make_shared<ov::op::v1::Multiply>(fc_fused, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
        auto glu = std::make_shared<ov::op::internal::GLU>(
            hoisted_mul, 1, 64, ov::op::internal::GLU::GluType::Swish, 0, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{glu}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_idempotent) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto swish = std::make_shared<ov::op::v4::Swish>(fc_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, fc_up);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc_fused,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {64, 64}));
        auto swish = std::make_shared<ov::op::v4::Swish>(split->output(0));
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, split->output(1));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

class FullyConnectedHorizontalFusionGatedMLPMiniPipeline : public testing::WithParamInterface<bool>, public TransformationTestsF {
public:
    FullyConnectedHorizontalFusionGatedMLPMiniPipeline() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string get_test_case_name(const testing::TestParamInfo<bool>& info) {
        return info.param ? "evict_folded_weights" : "keep_folded_weights";
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                              /*evict_folded_weights=*/GetParam(),
                                                              /*fuse_2fc_gated_mlp=*/true);
        manager.register_pass<ScaleDownGatedMLPInput>();
        manager.register_pass<ov::pass::GLUFusion>();
    }

    // Retains references to original FCs across TearDown/run_passes to verify dead-FC double-fusion prevention.
    ov::NodeVector retained_nodes;
};

TEST_P(FullyConnectedHorizontalFusionGatedMLPMiniPipeline, HorizontalFusion_ScaleDown_GLUFusion) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u8, 1, 1, 1.0f, /*scalar_zp=*/1);
        auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u8, 1, 2, 1.0f, /*scalar_zp=*/1);
        retained_nodes = {fc_gate, fc_up};
        auto swish = std::make_shared<ov::op::v4::Swish>(fc_gate);
        auto product = std::make_shared<ov::op::v1::Multiply>(swish, fc_up);
        auto fc_down = make_compressed_fc(product, 256, 64, ov::element::u8, 1, 1, 2.0f, /*scalar_zp=*/1);
        model = std::make_shared<ov::Model>(ov::OutputVector{fc_down}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        // ScaleDownGatedMLPInput scales only the up channels [64..128) by 1/8 and multiplies down scales by 8.
        auto fc_fused = make_fused_2fc_ref(input, 64, 64, 256, ov::element::u8, 1, 1, 2, 1.0f, 0.125f, /*scalar_zp=*/1);
        auto glu = std::make_shared<ov::op::internal::GLU>(
            fc_fused, 1, 64, ov::op::internal::GLU::GluType::Swish, 0, ov::element::f16);
        auto fc_down = make_compressed_fc(glu, 256, 64, ov::element::u8, 1, 1, 16.0f, /*scalar_zp=*/1);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_down}, ov::ParameterVector{input});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         FullyConnectedHorizontalFusionGatedMLPMiniPipeline,
                         ::testing::Bool(),
                         FullyConnectedHorizontalFusionGatedMLPMiniPipeline::get_test_case_name);

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_non_gated_no_fusion) {
    ov::ParameterVector params;
    ov::ResultVector results;
    auto reshape_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 64});

    // (a) Arbitrary 2-FC pair with equal N not feeding SwiGLU/GeGLU (e.g., PLE key/value or GDN a/b).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc0 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc1 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc0, reshape_pat, false)));
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pat, false)));
    }
    // (b) Plain Multiply(fc0, fc1) without Swish/Gelu activation.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc0 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc1 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Multiply>(fc0, fc1)));
    }
    // (c) Both branches activated: Multiply(Swish(fc0), Swish(fc1)).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc0 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc1 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc0),
                                                   std::make_shared<ov::op::v4::Swish>(fc1))));
    }
    // (d) Non-constant Add (e.g., residual/LoRA) between FC and Swish.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto residual = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        params.push_back(in);
        params.push_back(residual);
        auto fc0 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc1 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto add = std::make_shared<ov::op::v1::Add>(fc0, residual);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(add), fc1)));
    }
    // (e) Multi-consumer gate FC.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc0 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc1 = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(fc0));
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc0), fc1)));
    }

    model = std::make_shared<ov::Model>(results, params);
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                          /*evict_folded_weights=*/false,
                                                          /*fuse_2fc_gated_mlp=*/true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_non_glu_fusable_no_fusion) {
    ov::ParameterVector params;
    ov::ResultVector results;

    // (a) Reshape/Convert between FC and Swish/Multiply blocks GLUFusion.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto reshape_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 64});
        auto gate_reshape = std::make_shared<ov::op::v1::Reshape>(fc_gate, reshape_pat, false);
        auto up_reshape = std::make_shared<ov::op::v1::Reshape>(fc_up, reshape_pat, false);
        auto gate_f32 = std::make_shared<ov::op::v0::Convert>(gate_reshape, ov::element::f32);
        auto swish = std::make_shared<ov::op::v4::Swish>(gate_f32);
        auto gate_f16 = std::make_shared<ov::op::v0::Convert>(swish, ov::element::f16);
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Multiply>(gate_f16, up_reshape)));
    }
    // (b) 2-input Swish(x, beta) is not matched by GLUFusion.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto beta = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.702f});
        auto swish = std::make_shared<ov::op::v4::Swish>(fc_gate, beta);
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Multiply>(swish, fc_up)));
    }
    // (c) One-sided bias Add cannot be absorbed into the fused FC.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto add_gate = std::make_shared<ov::op::v1::Add>(fc_gate, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 64}, {0.125f}));
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(add_gate), fc_up)));
    }
    // (d) 0D scalar bias Add cannot be concatenated along N.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto add_gate = std::make_shared<ov::op::v1::Add>(fc_gate, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.125f}));
        auto add_up = std::make_shared<ov::op::v1::Add>(fc_up, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.25f}));
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(add_gate), add_up)));
    }
    // (e) Broadcast [1, 1] bias Add (last dim 1 != N=64) cannot be concatenated to [1, 2N].
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto add_gate = std::make_shared<ov::op::v1::Add>(fc_gate, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {0.125f}));
        auto add_up = std::make_shared<ov::op::v1::Add>(fc_up, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {0.25f}));
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(add_gate), add_up)));
    }
    // (f) Mismatched scalar Multiply values cannot be hoisted above VariadicSplit.
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        auto scale_gate = std::make_shared<ov::op::v1::Multiply>(fc_gate, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
        auto scale_up = std::make_shared<ov::op::v1::Multiply>(fc_up, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0f}));
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(scale_gate), scale_up)));
    }

    model = std::make_shared<ov::Model>(results, params);
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                          /*evict_folded_weights=*/false,
                                                          /*fuse_2fc_gated_mlp=*/true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_mismatched_attributes_no_fusion) {
    ov::ParameterVector params;
    ov::ResultVector results;

    // (a) Unequal N (N_gate = 1 broadcast, N_up = 64).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 1, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up)));
    }
    // (b) Mismatched weight dtype (u4 vs i8).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::i8, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up)));
    }
    // (c) Mismatched group size (2 groups vs 4 groups).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 4, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up)));
    }
    // (d) Mismatched zero-point presence (one with ZP, one without).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f, /*scalar_zp=*/8);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up)));
    }
    // (e) Mismatched scalar zero-point values (8 vs 7).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f, /*scalar_zp=*/8);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f, /*scalar_zp=*/7);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up)));
    }
    // (f) Mismatched output_type attribute (f16 vs dynamic).
    {
        auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        params.push_back(in);
        auto fc_gate = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 1, 0.25f, std::nullopt, std::nullopt, ov::element::f16);
        auto fc_up = make_compressed_fc(in, 64, 256, ov::element::u4, 2, 2, 0.5f, std::nullopt, std::nullopt, ov::element::dynamic);
        results.push_back(std::make_shared<ov::op::v0::Result>(
            std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up)));
    }

    model = std::make_shared<ov::Model>(results, params);
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                          /*evict_folded_weights=*/false,
                                                          /*fuse_2fc_gated_mlp=*/true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_disabled_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
    auto fc_gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
    auto fc_up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
    auto mul = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(fc_gate), fc_up);
    model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                          /*evict_folded_weights=*/false,
                                                          /*fuse_2fc_gated_mlp=*/false);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_pdpd_bias_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{64, -1, 256});
    auto gate = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
    auto up = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 2, 0.5f);
    std::vector<float> bias_values(64, 1.f);
    bias_values.back() = 2.f;
    auto bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{64}, bias_values);
    const ov::op::AutoBroadcastSpec broadcast{ov::op::AutoBroadcastType::PDPD, 0};
    auto gate_add = std::make_shared<ov::op::v1::Add>(gate, bias, broadcast);
    auto up_add = std::make_shared<ov::op::v1::Add>(up, bias, broadcast);
    auto product = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate_add), up_add);
    model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input});
    manager.register_pass<FullyConnectedHorizontalFusion>(false, false, true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_gated_mlp_two_channels_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
    auto gate = make_compressed_fc(input, 2, 256, ov::element::u4, 2, 1, 0.25f);
    auto up = make_compressed_fc(input, 2, 256, ov::element::u4, 2, 2, 0.5f);
    auto product = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
    model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input});
    manager.register_pass<FullyConnectedHorizontalFusion>(false, false, true);
    manager.register_pass<ov::pass::GLUFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_2fc_non_gated_preserved_when_fuse_mlp_swiglu_true) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc0 = make_compressed_fc(input, 64, 256, ov::element::u4, 2, 1, 0.25f);
        auto fc1 = make_compressed_fc(input, 32, 256, ov::element::u4, 2, 2, 0.5f);
        auto reshape0 = std::make_shared<ov::op::v1::Reshape>(
            fc0, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 64}), false);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(
            fc1, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 32}), false);
        model = std::make_shared<ov::Model>(ov::OutputVector{reshape0, reshape1}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/true,
                                                              /*evict_folded_weights=*/false,
                                                              /*fuse_2fc_gated_mlp=*/false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256});
        auto fc_fused = make_fused_2fc_ref(input, 64, 32, 256, ov::element::u4, 2, 1, 2, 0.25f, 0.5f);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc_fused,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {64, 32}));
        auto reshape0 = std::make_shared<ov::op::v1::Reshape>(
            split->output(0), ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 64}), false);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(
            split->output(1), ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 32}), false);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{reshape0, reshape1}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_3fc_still_fuses_with_gated_mlp_mode) {
    model = make_i8_fc_model({{4, 8}, {2, 8}, {2, 8}});
    model_ref = make_i8_fc_model_ref();
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false,
                                                          /*evict_folded_weights=*/false,
                                                          /*fuse_2fc_gated_mlp=*/true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

namespace {

std::shared_ptr<ov::Model> make_gated_mlp_model(bool fused_mlp,
                                              bool fused_pair,
                                              bool separate_up_input = false,
                                              bool separate_pair_inputs = false) {
    const ov::PartialShape shape{-1, -1, 128};
    auto in_mlp = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
    auto in_pair = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
    ov::ParameterVector params{in_mlp, in_pair};
    auto up_input = in_mlp;
    if (separate_up_input) {
        up_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
        params.push_back(up_input);
    }

    using ov::op::v0::MatMul;
    ov::Output<ov::Node> product;
    if (fused_mlp) {
        auto weights = make_decompressed_weights(128, 128, 64, 2, 0.25f, std::pair<uint8_t, float>{3, 0.03125f});
        auto gate_up = std::make_shared<MatMul>(in_mlp, weights, false, true);
        product = std::make_shared<ov::op::internal::GLU>(gate_up, 2, 64, ov::op::internal::GLU::GluType::Swish, 0, ov::element::f16);
    } else {
        auto gate = std::make_shared<MatMul>(in_mlp, make_decompressed_weights(64, 128, 64, 2, 0.25f), false, true);
        auto up = std::make_shared<MatMul>(up_input, make_decompressed_weights(64, 128, 64, 3, 0.25f), false, true);
        product = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
    }
    auto down = std::make_shared<MatMul>(product, make_decompressed_weights(128, 64, 64, 2, fused_mlp ? 4.f : 0.5f), false, true);

    ov::OutputVector outputs{down};
    if (fused_pair) {
        auto weights = make_decompressed_weights(128, 128, 64, 3, 0.25f, std::pair<uint8_t, float>{2, 0.25f});
        auto pair = std::make_shared<MatMul>(in_pair, weights, false, true);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
        auto lengths = ov::op::v0::Constant::create(ov::element::i64, {2}, {64, 64});
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(pair, axis, lengths);
        outputs.push_back(split->output(1));
        outputs.push_back(split->output(0));
    } else {
        auto pair1_input = in_pair;
        if (separate_pair_inputs) {
            pair1_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
            params.push_back(pair1_input);
        }
        outputs.push_back(std::make_shared<MatMul>(in_pair, make_decompressed_weights(64, 128, 64, 2, 0.25f), false, true));
        outputs.push_back(std::make_shared<MatMul>(pair1_input, make_decompressed_weights(64, 128, 64, 3, 0.25f), false, true));
    }
    return std::make_shared<ov::Model>(outputs, params);
}

class ApplyGatedMLPTransformationsPipeline : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ApplyGatedMLPTransformationsPipeline");

    ApplyGatedMLPTransformationsPipeline(ov::intel_gpu::ExecutionConfig config,
                                         std::shared_ptr<ov::intel_gpu::RemoteContextImpl> context)
        : m_config(std::move(config)), m_context(std::move(context)) {}

    bool run_on_model(const std::shared_ptr<ov::Model>& model) override {
        ov::intel_gpu::TransformationsPipeline(m_config, m_context).apply(model);
        return true;
    }

private:
    ov::intel_gpu::ExecutionConfig m_config;
    std::shared_ptr<ov::intel_gpu::RemoteContextImpl> m_context;
};

}  // namespace

class FullyConnectedHorizontalFusionGatedMLPPipeline : public testing::WithParamInterface<bool>, public TransformationTestsF {};

TEST_P(FullyConnectedHorizontalFusionGatedMLPPipeline, GatingAndDisableKnob) {
    const bool disabled = GetParam();
    auto& engine = tests::get_test_engine();
    const auto& dev_info = engine.get_device_info();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    model = make_gated_mlp_model(false, false);
    auto config = tests::get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(ov::element::f16));
#ifdef GPU_DEBUG_CONFIG
    if (disabled) {
        config.set_property(ov::intel_gpu::disable_fc_swiglu_fusion(true));
    }
#endif
    config.finalize(context.get(), model.get());
    const bool xmx = dev_info.supports_immad && config.get_use_onednn();
    const bool legacy = !dev_info.supports_immad && !config.get_use_onednn() && dev_info.execution_units_count >= 128;
    const bool fused_mlp = !disabled && (xmx || legacy);
    const bool fused_pair = !disabled && legacy;
    model_ref = make_gated_mlp_model(fused_mlp, fused_pair, !fused_mlp, !fused_pair);
    ov::intel_gpu::TransformationsPipeline(config, context).apply(model_ref);
    const auto params = model_ref->get_parameters();
    size_t separate_input = 2;
    for (const size_t shared_input : {0, 1}) {
        if ((shared_input == 0 && !fused_mlp) || (shared_input == 1 && !fused_pair)) {
            params[separate_input]->output(0).replace(params[shared_input]->output(0));
            model_ref->remove_parameter(params[separate_input++]);
        }
    }
    model_ref->validate_nodes_and_infer_types();
    manager.register_pass<ApplyGatedMLPTransformationsPipeline>(config, context);
    comparator.disable(FunctionsComparator::RUNTIME_KEYS);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

#ifdef GPU_DEBUG_CONFIG
INSTANTIATE_TEST_SUITE_P(TransformationTests, FullyConnectedHorizontalFusionGatedMLPPipeline, ::testing::Bool());
#else
INSTANTIATE_TEST_SUITE_P(TransformationTests, FullyConnectedHorizontalFusionGatedMLPPipeline, ::testing::Values(false));
#endif

TEST(FullyConnectedHorizontalFusionGatedMLPTest, XmxPrefillDecodeAndCacheImport) {
    auto& engine = tests::get_test_engine();
    auto config = tests::get_test_default_config(engine);
    config.finalize(engine);
    if (!engine.get_device_info().supports_immad || !config.get_use_onednn()) {
        GTEST_SKIP() << "Requires an XMX device with oneDNN enabled";
    }

    const auto device_id = cldnn::device_query::device_id;
    const auto device = device_id >= 0 ? "GPU." + std::to_string(device_id) : "GPU";
    ov::Core core;
    auto compiled = core.compile_model(make_gated_mlp_model(false, false), device, ov::hint::inference_precision(ov::element::f16));
    auto reference = core.compile_model(make_gated_mlp_model(false, false, true), device, ov::hint::inference_precision(ov::element::f16));

    auto compare = [&](ov::CompiledModel& candidate) {
        auto actual_request = candidate.create_infer_request();
        auto reference_request = reference.create_infer_request();
        for (const size_t tokens : {16, 1, 7, 1}) {
            SCOPED_TRACE(tokens);
            ov::Tensor input(ov::element::f16, {1, tokens, 128});
            auto* values = input.data<ov::float16>();
            for (size_t idx = 0; idx < input.get_size(); ++idx) {
                values[idx] = ov::float16((static_cast<int>(idx / 128 % 7) - 3 + static_cast<int>(idx % 13) * 0.125f) / 64.f);
            }
            actual_request.set_input_tensor(0, input);
            actual_request.set_input_tensor(1, input);
            reference_request.set_input_tensor(0, input);
            reference_request.set_input_tensor(1, input);
            reference_request.set_input_tensor(2, input);
            actual_request.infer();
            reference_request.infer();
            for (size_t output = 0; output < candidate.outputs().size(); ++output) {
                const auto actual = actual_request.get_output_tensor(output);
                const auto expected = reference_request.get_output_tensor(output);
                ASSERT_EQ(actual.get_shape(), expected.get_shape());
                for (size_t idx = 0; idx < actual.get_size(); ++idx) {
                    const float value = expected.data<const ov::float16>()[idx];
                    EXPECT_NEAR(static_cast<float>(actual.data<const ov::float16>()[idx]), value, 0.005f + 0.02f * std::abs(value));
                }
            }
        }
    };

    compare(compiled);
    const auto runtime_model = compiled.get_runtime_model();
    const auto runtime_ops = runtime_model->get_ordered_ops();
    EXPECT_TRUE(std::any_of(runtime_ops.begin(), runtime_ops.end(), [](const auto& op) {
        const auto type = op->get_rt_info().find("layerType");
        return type != op->get_rt_info().end() && type->second.template as<std::string>() == "swiglu";
    }));
    const auto capabilities = core.get_property(device, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::EXPORT_IMPORT) != capabilities.end()) {
        std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
        compiled.export_model(blob);
        blob.seekg(0);
        auto imported = core.import_model(blob, device);
        compare(imported);
    }
}

}  // namespace ov::test::intel_gpu
