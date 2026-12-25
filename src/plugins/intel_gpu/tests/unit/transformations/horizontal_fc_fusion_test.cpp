// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/op/segmented_gguf_weight.hpp"

#include <string>
#include <memory>
#include <numeric>

#include "openvino/core/model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type_info.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/pass/manager.hpp"

#include <transformations/utils/utils.hpp>
#include "plugin/transformations/fc_horizontal_fusion.hpp"
#include "plugin/transformations/prepare_gguf_weights.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

TEST(FullyConnectedHorizontalFusionGGUF, PreservesRawQ4KProjectionRows) {
    using Constant = ov::op::v0::Constant;
    using FullyConnected = ov::intel_gpu::op::FullyConnectedCompressed;
    const auto type = element::ggufq4k;
    constexpr size_t width = 512;
    const auto row_bytes = width / element::gguf_block_elem_count(type) * element::gguf_block_byte_size(type);
    for (const auto& [shuffled, segmented] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
        SCOPED_TRACE(segmented);
        SCOPED_TRACE(shuffled);
        const auto input = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{Dimension(1, 8), width});
        const auto absent = std::make_shared<ov::intel_gpu::op::Placeholder>();
        const auto scale = Constant::create(element::f16, Shape{}, {1.f});
        OutputVector outputs;
        std::vector<std::vector<uint8_t>> expected;
        for (const size_t channels : {7, 16, 25}) {
            auto& bytes = expected.emplace_back(channels * row_bytes);
            for (size_t index = 0; index < bytes.size(); ++index)
                bytes[index] = static_cast<uint8_t>(channels + index * 7);
            const auto weight = std::make_shared<Constant>(type, Shape{channels, width}, bytes.data());
            if (shuffled && channels == 16)
                weight->get_rt_info()[gguf_shuffle_pending] = true;
            outputs.push_back(std::make_shared<FullyConnected>(input, weight, absent, scale, absent, element::f16));
        }
        const auto model = std::make_shared<Model>(outputs, ParameterVector{input});
        ov::pass::Manager manager;
        manager.register_pass<FullyConnectedHorizontalFusion>(false, true, segmented);
        manager.run_passes(model);
        for (size_t index = 0; index < expected.size(); ++index) {
            const auto output = model->get_results()[index]->input_value(0);
            if (shuffled) {
                EXPECT_EQ(output, outputs[index]);
                continue;
            }
            const auto split = as_type_ptr<ov::op::v1::VariadicSplit>(output.get_node_shared_ptr());
            ASSERT_TRUE(split);
            const auto fused = as_type_ptr<FullyConnected>(split->get_input_node_shared_ptr(0));
            ASSERT_TRUE(fused);
            const auto port = output.get_index();
            if (segmented) {
                const auto weight = as_type_ptr<ov::intel_gpu::op::SegmentedGGUFWeight>(fused->get_input_node_shared_ptr(1));
                ASSERT_TRUE(weight);
                EXPECT_EQ(weight->get_output_shape(0), (Shape{48, width}));
                EXPECT_EQ(weight->get_rt_info().count(gguf_shuffle_pending), 1);
                EXPECT_EQ(weight->input_value(port), outputs[index].get_node()->input_value(1));
                const auto segment = as_type_ptr<Constant>(weight->get_input_node_shared_ptr(port));
                ASSERT_EQ(segment->get_byte_size(), expected[index].size());
                EXPECT_TRUE(std::equal(expected[index].begin(), expected[index].end(), segment->get_data_ptr<uint8_t>()));
                continue;
            }
            const auto weight = as_type_ptr<Constant>(fused->get_input_node_shared_ptr(1));
            ASSERT_TRUE(weight);
            ASSERT_EQ(weight->get_shape(), (Shape{48, width}));
            const auto sizes = as_type_ptr<Constant>(split->get_input_node_shared_ptr(2))->cast_vector<int64_t>();
            const size_t offset = std::accumulate(sizes.begin(), sizes.begin() + port, size_t{0}) * row_bytes;
            ASSERT_EQ(static_cast<size_t>(sizes[port]) * row_bytes, expected[index].size());
            EXPECT_TRUE(std::equal(expected[index].begin(), expected[index].end(), weight->get_data_ptr<uint8_t>() + offset));
        }
    }
}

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
