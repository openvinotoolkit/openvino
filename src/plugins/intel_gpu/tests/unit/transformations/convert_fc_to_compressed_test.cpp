// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_test_utils.hpp"

#include "openvino/core/model.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/add.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"

#include "plugin/transformations/convert_fc_to_compressed.hpp"
#include "plugin/transformations/repack_gguf_weights.hpp"
#include "ov_ops/fully_connected_compressed.hpp"

#include <array>
#include <cstring>
#include <memory>
#include <sstream>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

namespace {
std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed> make_gguf_repack_fc(
    const std::shared_ptr<ov::op::v0::Constant>& weight) {
    auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                            ov::PartialShape{-1, weight->get_shape()[1]});
    auto absent = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {1.0f});
    return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(activation,
                                                                       weight,
                                                                       absent,
                                                                       scale,
                                                                       absent,
                                                                       ov::element::f32);
}
}

class GGUFRepackMode : public ::testing::TestWithParam<bool> {};

TEST_P(GGUFRepackMode, PreservesSharedRawAndIsIdempotent) {
    const std::array<ov::element::Type, 6> formats = {ov::element::gguf_q4_k,
                                                   ov::element::gguf_q5_k,
                                                   ov::element::gguf_q6_k,
                                                   ov::element::gguf_q4_0,
                                                   ov::element::gguf_q4_1,
                                                   ov::element::gguf_q8_0};
    for (const auto& type : formats) {
        SCOPED_TRACE(type.get_type_name());
        const ov::Shape shape{32, 512};
        std::vector<uint8_t> payload(32 * (512 / type.block_elem_count()) * type.block_byte_size());
        for (size_t index = 0; index < payload.size(); ++index) {
            payload[index] = static_cast<uint8_t>((index * 37 + index / 97 + 19) % 256);
        }
        auto raw = std::make_shared<ov::op::v0::Constant>(type, shape, payload.data());
        raw->get_rt_info()["gguf_ext_source"] = std::string("fixture.gguf");
        raw->get_rt_info()["gguf_ext_source_path"] = std::string("fixture.gguf");
        raw->get_rt_info()["gguf_ext_offset"] = uint64_t{32};
        raw->get_rt_info()["gguf_ext_size"] = static_cast<uint64_t>(payload.size());
        auto fc = make_gguf_repack_fc(raw);
        auto second_fc = make_gguf_repack_fc(raw);
        auto activation = ov::as_type_ptr<ov::op::v0::Parameter>(fc->get_input_node_shared_ptr(0));
        auto second_activation = ov::as_type_ptr<ov::op::v0::Parameter>(second_fc->get_input_node_shared_ptr(0));
        auto graph = std::make_shared<ov::Model>(ov::OutputVector{fc, raw, second_fc},
                            ov::ParameterVector{activation, second_activation});
        ov::pass::Manager repack;
        repack.register_pass<RepackGGUFWeightsShuffle>(GetParam());
        repack.run_passes(graph);
        auto packed = ov::as_type_ptr<ov::op::v0::Constant>(fc->get_input_node_shared_ptr(1));
        ASSERT_NE(packed, nullptr);
        if (type == ov::element::gguf_q4_0 || type == ov::element::gguf_q4_1) {
            EXPECT_EQ(packed, raw);
            EXPECT_EQ(second_fc->get_input_node_shared_ptr(1), raw);
            EXPECT_EQ(std::memcmp(raw->get_data_ptr(), payload.data(), payload.size()), 0);
            continue;
        }
        EXPECT_NE(packed, raw);
        EXPECT_EQ(packed->get_element_type(), type);
        EXPECT_EQ(packed->get_shape(), shape);
        EXPECT_EQ(packed->get_byte_size(), payload.size());
        EXPECT_EQ(packed->get_data_ptr() == raw->get_data_ptr(), GetParam());
        EXPECT_EQ(packed->get_rt_info().count("intel_gpu_gguf_shuffle_pending"), GetParam() ? 1u : 0u);
        EXPECT_EQ(std::memcmp(raw->get_data_ptr(), payload.data(), payload.size()), 0);
        EXPECT_EQ(graph->get_results()[1]->get_input_node_shared_ptr(0), raw);
        auto second_packed = ov::as_type_ptr<ov::op::v0::Constant>(second_fc->get_input_node_shared_ptr(1));
        ASSERT_NE(second_packed, nullptr);
        EXPECT_NE(second_packed, raw);
        EXPECT_EQ(second_packed->get_data_ptr() == raw->get_data_ptr(), GetParam());
        for (const auto* key : {"gguf_ext_source", "gguf_ext_offset", "gguf_ext_size", "gguf_ext_source_path"}) {
            EXPECT_EQ(packed->get_rt_info().count(key), 0);
            EXPECT_EQ(second_packed->get_rt_info().count(key), 0);
            EXPECT_EQ(raw->get_rt_info().count(key), 1);
        }
        EXPECT_EQ(std::memcmp(packed->get_data_ptr(), second_packed->get_data_ptr(), payload.size()), 0);
        std::vector<uint8_t> once(payload.size());
        std::memcpy(once.data(), packed->get_data_ptr(), once.size());
        repack.run_passes(graph);
        auto twice = ov::as_type_ptr<ov::op::v0::Constant>(fc->get_input_node_shared_ptr(1));
        ASSERT_NE(twice, nullptr);
        EXPECT_EQ(twice, packed);
        EXPECT_EQ(std::memcmp(twice->get_data_ptr(), once.data(), once.size()), 0);
        EXPECT_EQ(second_fc->get_input_node_shared_ptr(1), second_packed);
        auto cloned_graph = graph->clone();
        auto cloned_fc = cloned_graph->get_results()[0]->get_input_node_shared_ptr(0);
        auto cloned_weight = cloned_fc->get_input_node_shared_ptr(1);
        repack.run_passes(cloned_graph);
        EXPECT_EQ(cloned_fc->get_input_node_shared_ptr(1), cloned_weight);
        auto cloned_packed = ov::as_type_ptr<ov::op::v0::Constant>(cloned_weight);
        ASSERT_NE(cloned_packed, nullptr);
        if (GetParam()) {
            EXPECT_EQ(cloned_packed->get_data_ptr(), raw->get_data_ptr());
            EXPECT_EQ(cloned_packed->get_rt_info().count("intel_gpu_gguf_shuffle_pending"), 1u);
        }
        EXPECT_EQ(std::memcmp(cloned_packed->get_data_ptr(), once.data(), once.size()), 0);
    }
}

INSTANTIATE_TEST_SUITE_P(GGUFRepack, GGUFRepackMode, ::testing::Bool());

TEST(GGUFRepack, LeavesIneligibleWeightsUnchanged) {
    const std::vector<std::pair<ov::element::Type, ov::Shape>> cases = {
        {ov::element::gguf_q4_k, {17, 256}},
        {ov::element::gguf_q4_0, {16, 32}},
        {ov::element::gguf_q3_k, {16, 256}},
        {ov::element::f32, {16, 256}},
    };
    for (const auto& test_case : cases) {
        auto raw = std::make_shared<ov::op::v0::Constant>(test_case.first, test_case.second);
        auto fc = make_gguf_repack_fc(raw);
        auto activation = ov::as_type_ptr<ov::op::v0::Parameter>(fc->get_input_node_shared_ptr(0));
        auto graph = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{activation});
        ov::pass::Manager repack;
        repack.register_pass<RepackGGUFWeightsShuffle>();
        repack.run_passes(graph);
        EXPECT_EQ(fc->get_input_node_shared_ptr(1), raw);
    }
}

TEST_F(TransformationTestsF, ConvertGGUFFCToCompressed) {
    auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q4_k, ov::Shape{32, 256});
    auto absent = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
    auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(activation,
                                                                        weight,
                                                                        absent,
                                                                        absent,
                                                                        absent,
                                                                        ov::element::f32);
    model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{activation});
    manager.register_pass<ConvertGGUFFullyConnectedCompressed>();

    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {1.0f});
    auto no_zero_point = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto gpu_fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(activation,
                                                                             weight,
                                                                             no_bias,
                                                                             scale,
                                                                             no_zero_point,
                                                                             ov::element::f32);
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{gpu_fc}, ov::ParameterVector{activation});
}

TEST_F(TransformationTestsF, ConvertGGUFFCToCompressedPreservesBiasAndPrecision) {
    auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 256});
    auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q4_k, ov::Shape{32, 256});
    auto bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32}, {0.5f});
    auto absent = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
    auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(activation,
                                                                        weight,
                                                                        bias,
                                                                        absent,
                                                                        absent,
                                                                        ov::element::f16);
    model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{activation});
    manager.register_pass<ConvertGGUFFullyConnectedCompressed>();

    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {1.0f});
    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto no_zero_point = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto gpu_fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(activation,
                                                                             weight,
                                                                             no_bias,
                                                                             scale,
                                                                             no_zero_point,
                                                                             ov::element::f16);
    auto prefix = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1});
    auto bias_shape = std::make_shared<ov::op::v3::ShapeOf>(bias, ov::element::i64);
    auto aligned_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix, bias_shape}, 0);
    auto aligned_bias = std::make_shared<ov::op::v1::Reshape>(bias, aligned_shape, false);
    auto biased = std::make_shared<ov::op::v1::Add>(gpu_fc, aligned_bias);
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{biased}, ov::ParameterVector{activation});
}

TEST(GGUFConversion, BiasIsAnAddOutsideShapeRestoreAndZeroBiasIsRemoved) {
    for (const auto& precision : {ov::element::f16, ov::element::f32}) {
        for (const size_t rank : {2, 3, 4}) {
            for (const bool parameter_bias : {false, true}) {
                for (const bool zero : {false, true}) {
                    if (parameter_bias && zero)
                        continue;
                    SCOPED_TRACE(precision.to_string() + ":" + std::to_string(rank) + ":" +
                                 std::to_string(parameter_bias) + ":" + std::to_string(zero));
                    auto shape = ov::PartialShape::dynamic(rank);
                    shape[rank - 1] = 256;
                    auto activation = std::make_shared<ov::op::v0::Parameter>(precision, shape);
                    auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q4_k, ov::Shape{32, 256});
                    ov::ParameterVector parameters{activation};
                    ov::Output<ov::Node> bias;
                    if (parameter_bias) {
                        auto parameter = std::make_shared<ov::op::v0::Parameter>(precision, ov::Shape{32});
                        bias = parameter;
                        parameters.push_back(parameter);
                    } else {
                        bias = ov::op::v0::Constant::create(precision, ov::Shape{32}, {zero ? 0.f : 0.5f});
                    }
                    auto absent = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
                    auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(activation, weight, bias,
                                                                                        absent, absent, precision);
                    auto graph = std::make_shared<ov::Model>(ov::OutputVector{fc}, parameters);
                    const auto output_shape = graph->get_output_partial_shape(0);
                    ov::pass::Manager conversion;
                    conversion.register_pass<ConvertGGUFFullyConnectedCompressed>();
                    conversion.run_passes(graph);
                    EXPECT_EQ(graph->get_output_partial_shape(0), output_shape);
                    EXPECT_EQ(graph->get_output_element_type(0), precision);
                    const auto result = graph->get_results()[0]->input_value(0).get_node_shared_ptr();
                    EXPECT_EQ(ov::is_type<ov::op::v1::Add>(result), !zero);
                    if (!zero) {
                        const auto aligned_bias = result->get_input_node_shared_ptr(1);
                        ASSERT_TRUE(ov::is_type<ov::op::v1::Reshape>(aligned_bias));
                        EXPECT_EQ(aligned_bias->input_value(0), bias);
                        auto bias_shape = ov::Shape(rank, 1);
                        bias_shape.back() = 32;
                        EXPECT_EQ(aligned_bias->get_output_shape(0), bias_shape);
                        if (rank == 4)
                            EXPECT_TRUE(ov::is_type<ov::op::v1::Reshape>(result->get_input_node_shared_ptr(0)));
                    }
                    size_t gpu_count = 0;
                    for (const auto& node : graph->get_ordered_ops()) {
                        if (const auto gpu_fc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(node)) {
                            ++gpu_count;
                            EXPECT_TRUE(ov::is_type<ov::intel_gpu::op::Placeholder>(gpu_fc->get_input_node_shared_ptr(2)));
                        }
                    }
                    EXPECT_EQ(gpu_count, 1u);
                }
            }
        }
    }
}

TEST(GGUFConversion, RankFourSwishMovesBeforeRestoreWithDynamicBatch) {
    for (const auto& precision : {ov::element::f16, ov::element::f32}) {
        for (size_t scenario = 0; scenario < 5; ++scenario) {
            SCOPED_TRACE(precision.to_string() + ":" + std::to_string(scenario));
            auto input = std::make_shared<ov::op::v0::Parameter>(precision, ov::PartialShape{-1, 1, -1, 256});
            auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q4_k, ov::Shape{64, 256});
            auto absent = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
            const auto bias = scenario == 1 ? ov::op::v0::Constant::create(precision, ov::Shape{64}, {0.5f}) : absent;
            auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(
                input, weight, bias, absent, absent, precision);
            ov::ParameterVector parameters{input};
            auto swish = std::make_shared<ov::op::v4::Swish>(fc);
            if (scenario == 3) {
                swish = std::make_shared<ov::op::v4::Swish>(
                    fc, ov::op::v0::Constant::create(precision, ov::Shape{}, {2.f}));
            } else if (scenario == 4) {
                auto beta = std::make_shared<ov::op::v0::Parameter>(precision, ov::Shape{});
                parameters.push_back(beta);
                swish = std::make_shared<ov::op::v4::Swish>(fc, beta);
            }
            swish->set_friendly_name("rank_four_swish");
            ov::OutputVector outputs{swish};
            if (scenario == 2)
                outputs.push_back(fc);
            auto graph = std::make_shared<ov::Model>(outputs, parameters);
            const auto expected_shape = graph->get_output_partial_shape(0);
            ov::pass::Manager conversion;
            conversion.register_pass<ConvertGGUFFullyConnectedCompressed>();
            conversion.run_passes(graph);
            const auto restored = graph->get_results()[0]->get_input_node_shared_ptr(0);
            EXPECT_EQ(restored->get_output_partial_shape(0), expected_shape);
            EXPECT_EQ(restored->get_output_element_type(0), precision);
            if (scenario != 0) {
                EXPECT_EQ(restored, swish);
                EXPECT_EQ(swish->get_input_partial_shape(0).rank(), ov::Rank(4));
                continue;
            }
            ASSERT_TRUE(ov::is_type<ov::op::v1::Reshape>(restored));
            const auto flat_swish = restored->get_input_node_shared_ptr(0);
            ASSERT_TRUE(ov::is_type<ov::op::v4::Swish>(flat_swish));
            EXPECT_EQ(flat_swish->get_friendly_name(), "rank_four_swish");
            const auto gpu_fc = flat_swish->get_input_node_shared_ptr(0);
            ASSERT_TRUE(ov::is_type<ov::intel_gpu::op::FullyConnectedCompressed>(gpu_fc));
            EXPECT_EQ(gpu_fc->get_output_partial_shape(0).rank(), ov::Rank(2));
        }
    }
}

TEST(GGUFConversion, RankFourBinaryPreservesBroadcastAndRejectsUnsafeShapes) {
    struct Scenario {
        ov::PartialShape activation;
        ov::PartialShape peer;
        bool move_binary;
        bool shared_fc = false;
        ov::op::AutoBroadcastType broadcast = ov::op::AutoBroadcastType::NUMPY;
    };
    const std::vector<Scenario> scenarios{
        {{1, 1, -1, 256}, {1, 1, -1, 32}, true},
        {{1, 1, 1, 256}, {1, 1, 7, 32}, true},
        {{1, 1, 7, 256}, {1, 1, 1, 32}, true},
        {{2, 1, -1, 256}, {2, 1, -1, 32}, false},
        {{1, 1, -1, 256}, {1, 2, -1, 32}, false},
        {{1, 1, -1, 256}, {32}, false},
        {{1, 1, -1, 256}, {1, 1, -1, 1}, false},
        {{1, 1, -1, 256}, ov::PartialShape::dynamic(), false},
        {{1, 1, -1, 256}, {1, 1, -1, 32}, false, true},
        {{1, 1, 7, 256}, {1, 1, 7, 32}, false, false, ov::op::AutoBroadcastType::NONE},
    };
    for (size_t scenario = 0; scenario < scenarios.size(); ++scenario) {
        SCOPED_TRACE(scenario);
        const auto& spec = scenarios[scenario];
        for (const bool product : {false, true}) {
            for (const bool reverse : {false, true}) {
                SCOPED_TRACE(product);
                SCOPED_TRACE(reverse);
                auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, spec.activation);
                auto peer = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, spec.peer);
                auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q4_k, ov::Shape{32, 256});
                auto absent = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
                auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(
                    input, weight, absent, absent, absent, ov::element::f32);
                const ov::Output<ov::Node> left = reverse ? peer->output(0) : fc->output(0);
                const ov::Output<ov::Node> right = reverse ? fc->output(0) : peer->output(0);
                std::shared_ptr<ov::Node> binary;
                if (product)
                    binary = std::make_shared<ov::op::v1::Multiply>(left, right, spec.broadcast);
                else
                    binary = std::make_shared<ov::op::v1::Add>(left, right, spec.broadcast);
                binary->set_friendly_name("rank_four_binary");
                ov::OutputVector outputs{binary};
                if (spec.shared_fc)
                    outputs.push_back(fc);
                auto graph = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input, peer});
                const auto expected_shape = binary->get_output_partial_shape(0);
                ov::pass::Manager conversion;
                conversion.register_pass<ConvertGGUFFullyConnectedCompressed>();
                conversion.run_passes(graph);
                auto result = graph->get_results().at(0)->get_input_node_shared_ptr(0);
                EXPECT_EQ(result->get_output_partial_shape(0), expected_shape);
                if (spec.move_binary) {
                    ASSERT_TRUE(ov::is_type<ov::op::v1::Reshape>(result));
                    auto flat_binary = result->get_input_node_shared_ptr(0);
                    EXPECT_EQ(flat_binary->get_type_info(), binary->get_type_info());
                    EXPECT_EQ(flat_binary->get_friendly_name(), "rank_four_binary");
                    auto gpu_fc = flat_binary->get_input_node_shared_ptr(reverse ? 1 : 0);
                    ASSERT_TRUE(ov::is_type<ov::intel_gpu::op::FullyConnectedCompressed>(gpu_fc));
                    EXPECT_EQ(gpu_fc->get_input_partial_shape(0).rank(), ov::Rank(2));
                    EXPECT_EQ(gpu_fc->get_input_node_shared_ptr(1), weight);
                } else {
                    EXPECT_EQ(result, binary);
                    EXPECT_TRUE(ov::is_type<ov::op::v1::Reshape>(binary->get_input_node_shared_ptr(reverse ? 1 : 0)));
                }
            }
        }
    }
}

TEST_F(TransformationTestsF, ConvertGGUFFCLeavesOtherCompressedWeightsUnchanged) {
    auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto weight = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{32, 256}, {1});
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32, 1}, {1.0f});
    auto absent = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
    auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(activation,
                                                                        weight,
                                                                        absent,
                                                                        scale,
                                                                        absent,
                                                                        ov::element::f32);
    model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{activation});
    model_ref = model->clone();
    manager.register_pass<ConvertGGUFFullyConnectedCompressed>();
}

TEST_F(TransformationTestsF, ConvertFCToCompressed1) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(convert, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 1 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed2) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 1 }, { 1 });
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_const);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 1 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 1 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

enum class ScaleZpTopology { ReshapeOfConvert, ConvertOfReshape, ConvertOnly };

struct ParameterScaleZpParams {
    ScaleZpTopology topology;
    bool with_zp;
};

class ConvertFCToCompressedParameterScaleZpTest : public testing::WithParamInterface<ParameterScaleZpParams>,
                                                  public TransformationTestsF {
public:
    ConvertFCToCompressedParameterScaleZpTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<ParameterScaleZpParams>& info) {
        const auto& [topology, with_zp] = info.param;
        std::string name;
        switch (topology) {
        case ScaleZpTopology::ReshapeOfConvert:
            name = "ReshapeOfConvert";
            break;
        case ScaleZpTopology::ConvertOfReshape:
            name = "ConvertOfReshape";
            break;
        default:
            name = "ConvertOnly";
            break;
        }
        return name + (with_zp ? "_WithZp" : "_NoZp");
    }
};

// Scale and zero point are model Parameters [32, 1, 1] with a Convert to f16, optionally reshaped to [32, 1].
// The pass must create FullyConnectedCompressed whose scale keeps the Convert(f32 -> f16), so the FC input
// precision matches the graph, and whose zero point keeps the integer value (Convert dropped, Reshape kept).
TEST_P(ConvertFCToCompressedParameterScaleZpTest, ConvertsParameterScaleAndZeroPoint) {
    const auto topology = GetParam().topology;
    const auto with_zp = GetParam().with_zp;

    auto to_f16 = [](const ov::Output<ov::Node>& node) -> std::shared_ptr<ov::Node> {
        return std::make_shared<ov::op::v0::Convert>(node, ov::element::f16);
    };
    auto reshape_to_2d = [](const ov::Output<ov::Node>& node) -> std::shared_ptr<ov::Node> {
        auto shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {32, 1});
        return std::make_shared<ov::op::v1::Reshape>(node, shape, false);
    };
    auto build = [&](const ov::Output<ov::Node>& param) -> std::shared_ptr<ov::Node> {
        switch (topology) {
        case ScaleZpTopology::ReshapeOfConvert:
            return reshape_to_2d(to_f16(param));
        case ScaleZpTopology::ConvertOfReshape:
            return to_f16(reshape_to_2d(param));
        default:
            return to_f16(param);
        }
    };
    // ConvertOnly supplies 2D parameters directly (no Reshape anywhere in the graph).
    const ov::Shape param_shape = topology == ScaleZpTopology::ConvertOnly ? ov::Shape{32, 1} : ov::Shape{32, 1, 1};

    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, param_shape);
        ov::ParameterVector params{input, scale};
        std::shared_ptr<ov::Node> dequantized = to_f16(weights);
        if (with_zp) {
            auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, param_shape);
            params.push_back(zp);
            dequantized = std::make_shared<ov::op::v1::Subtract>(dequantized, build(zp));
        }
        dequantized = std::make_shared<ov::op::v1::Multiply>(dequantized, build(scale));
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, dequantized, no_bias, ov::element::f16, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, params);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, param_shape);
        ov::ParameterVector params{input, scale};
        // The Convert(f32 -> f16) of a runtime scale must survive the rewrite in all topologies: either it is
        // part of the matched mul_const_m node, or the Convert absorbed by mul_const_convert_m is re-used as is.
        auto expected_scale = build(scale);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        std::shared_ptr<ov::Node> fc_compressed;
        if (with_zp) {
            auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, param_shape);
            params.push_back(zp);
            // The zero point reaches the FC as an integer value: its Convert is dropped and any Reshape over it
            // is rebuilt over the Parameter, since FullyConnectedCompressed requires an integer zero point.
            const auto expected_zp = topology == ScaleZpTopology::ConvertOnly ? std::static_pointer_cast<ov::Node>(zp) : reshape_to_2d(zp);
            fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                          weights,
                                                                                          no_bias,
                                                                                          expected_scale,
                                                                                          expected_zp,
                                                                                          ov::element::f16,
                                                                                          true,
                                                                                          true,
                                                                                          true);
        } else {
            fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                          weights,
                                                                                          no_bias,
                                                                                          expected_scale,
                                                                                          ov::element::f16,
                                                                                          true,
                                                                                          true,
                                                                                          true);
        }

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, params);
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertFCToCompressedParameterScaleZpTest,
                         testing::Values(ParameterScaleZpParams{ScaleZpTopology::ReshapeOfConvert, true},
                                         ParameterScaleZpParams{ScaleZpTopology::ReshapeOfConvert, false},
                                         ParameterScaleZpParams{ScaleZpTopology::ConvertOfReshape, true},
                                         ParameterScaleZpParams{ScaleZpTopology::ConvertOfReshape, false},
                                         ParameterScaleZpParams{ScaleZpTopology::ConvertOnly, true},
                                         ParameterScaleZpParams{ScaleZpTopology::ConvertOnly, false}),
                         ConvertFCToCompressedParameterScaleZpTest::getTestCaseName);

// f32 Parameter scale with a Convert, no zero point, followed by the post-reshape Multiply (mul2_m tail) whose
// Constant is f16 after ConvertPrecision. The folded scale must keep the f16 precision of the graph: stripping
// the Convert here used to throw NodeValidationFailure on the f32 x f16 Multiply.
TEST_F(TransformationTestsF, ConvertFCToCompressedParameterScaleF32WithExtraMultiply) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{8, 4, 16}, {1});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f16);
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8, 4, 1});
        auto scale_16 = std::make_shared<ov::op::v0::Convert>(scale, ov::element::f16);
        auto mul = std::make_shared<ov::op::v1::Multiply>(convert, scale_16);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {8, 64});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(mul, reshape_const, false);
        auto mul2_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 1}, {2});
        auto extra_mul = std::make_shared<ov::op::v1::Multiply>(reshape, mul2_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, extra_mul, no_bias, ov::element::f16, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input, scale});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        // The rank-3 Constant weights are folded to the FC weights shape by the pass.
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{8, 64}, {1});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8, 4, 1});
        auto scale_16 = std::make_shared<ov::op::v0::Convert>(scale, ov::element::f16);
        auto scale_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {8, 4});
        auto scale_reshaped = std::make_shared<ov::op::v1::Reshape>(scale_16, scale_shape, false);
        auto mul2_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 1}, {2});
        auto scaled = std::make_shared<ov::op::v1::Multiply>(scale_reshaped, mul2_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, no_bias, scaled, ov::element::f16, true, true, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input, scale});
    }
}

// Per-tensor (1-element) runtime scale/zp Parameters are not supported, so the pass must not fire.
TEST_P(ConvertFCToCompressedParameterScaleZpTest, SkipsPerTensorParameterScaleAndZeroPoint) {
    const auto& [topology, with_zp] = GetParam();
    const bool reshape_of_convert = topology == ScaleZpTopology::ReshapeOfConvert;

    auto to_f16 = [](const ov::Output<ov::Node>& node) -> std::shared_ptr<ov::Node> {
        return std::make_shared<ov::op::v0::Convert>(node, ov::element::f16);
    };
    auto reshape_to_2d = [](const ov::Output<ov::Node>& node) -> std::shared_ptr<ov::Node> {
        auto shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 1});
        return std::make_shared<ov::op::v1::Reshape>(node, shape, false);
    };
    auto build = [&](const ov::Output<ov::Node>& param) {
        return reshape_of_convert ? reshape_to_2d(to_f16(param)) : to_f16(reshape_to_2d(param));
    };

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
    auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
    auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1});
    ov::ParameterVector params{input, scale};
    std::shared_ptr<ov::Node> dequantized = to_f16(weights);
    if (with_zp) {
        auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 1});
        params.push_back(zp);
        dequantized = std::make_shared<ov::op::v1::Subtract>(dequantized, build(zp));
    }
    dequantized = std::make_shared<ov::op::v1::Multiply>(dequantized, build(scale));
    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, dequantized, no_bias, ov::element::f16, true);

    model = std::make_shared<ov::Model>(ov::OutputVector{fc}, params);
    model_ref = model->clone();
    manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
}

// Batch-1 weights [1, 32, 16] squeezed to [32, 16] by a Reshape, with ungrouped Parameter scale/zp [1, 32, 1].
// MoveFCReshapeToWeights normalizes Constant forms only, so the pass must not read the leading unit batch
// dimension of the runtime parameters as a group axis: scale/zp are flattened to [32, 1], weights to [32, 16].
TEST_F(TransformationTestsF, ConvertFCToCompressedParameterScaleZpWithLeadingBatchDim) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 32, 16});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f16);
        auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 32, 1});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 32, 1});
        auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {32, 16});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(mul, reshape_const, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, reshape, no_bias, ov::element::f16, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input, weights, zp, scale});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 32, 16});
        auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 32, 1});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 32, 1});
        auto squeeze = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {32, 1});
        auto zp_reshaped = std::make_shared<ov::op::v1::Reshape>(zp, squeeze, false);
        auto scale_reshaped = std::make_shared<ov::op::v1::Reshape>(scale, squeeze, false);
        auto weights_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {32, 16});
        auto weights_reshaped = std::make_shared<ov::op::v1::Reshape>(weights, weights_shape, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                           weights_reshaped,
                                                                                           no_bias,
                                                                                           scale_reshaped,
                                                                                           zp_reshaped,
                                                                                           ov::element::f16,
                                                                                           true,
                                                                                           true,
                                                                                           true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input, weights, zp, scale});
    }
}

// ONNX-style Reshape(Convert(zp), [0, 1], special_zero = true): rebuilding the Reshape over the integer ZP
// must preserve the special_zero flag, otherwise the rebuilt op interprets 0 as a literal zero dimension
// and validation throws.
TEST_F(TransformationTestsF, ConvertFCToCompressedParameterZpSpecialZeroReshape) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
        auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{32, 1, 1});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
        auto zp_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 1});
        auto zp_reshape = std::make_shared<ov::op::v1::Reshape>(zp_convert, zp_shape, true);
        auto sub = std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Convert>(weights, ov::element::f16), zp_reshape);
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 1});
        auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, mul, no_bias, ov::element::f16, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input, zp, scale});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
        auto zp = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{32, 1, 1});
        auto zp_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 1});
        // The integer-source Reshape keeps the original special_zero = true.
        auto zp_reshaped = std::make_shared<ov::op::v1::Reshape>(zp, zp_shape, true);
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed =
            std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, no_bias, scale, zp_reshaped, ov::element::f16, true, true, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input, zp, scale});
    }
}

// Grouped weights with a Parameter scale followed by the extra post-reshape Multiply (mul2_m tail).
// w: Parameter u8 [8,4,16] → Convert f16 ─┐
// scale: Parameter f16 [8,4,1] ──────────┴→ Multiply → Reshape [8,64] → Multiply(·, Constant [8,1]) → FullyConnected
TEST_F(TransformationTestsF, ConvertFCToCompressedParameterWeightsAndScaleWithExtraMultiply) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{8, 4, 16});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f16);
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{8, 4, 1});
        auto mul = std::make_shared<ov::op::v1::Multiply>(convert, scale);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {8, 64});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(mul, reshape_const, false);
        auto extra_mul_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 1}, {2});
        auto extra_mul = std::make_shared<ov::op::v1::Multiply>(reshape, extra_mul_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, extra_mul, no_bias, ov::element::f16, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input, weights, scale});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{8, 4, 16});
        // Non-constant weights can't be folded; the [8,4,16] Parameter is reshaped to the FC weights shape [8,64].
        auto weights_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {8, 64});
        auto weights_reshape = std::make_shared<ov::op::v1::Reshape>(weights, weights_shape, false);
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{8, 4, 1});
        auto scale_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {8, 4});
        auto scale_reshape = std::make_shared<ov::op::v1::Reshape>(scale, scale_shape, false);
        auto extra_mul_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 1}, {2});
        auto scaled = std::make_shared<ov::op::v1::Multiply>(scale_reshape, extra_mul_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                           weights_reshape,
                                                                                           no_bias,
                                                                                           scaled,
                                                                                           ov::element::f16,
                                                                                           true,
                                                                                           true,
                                                                                           true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input, weights, scale});
    }
}

class ConvertFCToCompressedGroupedWeightsTest : public TransformationTestsF, public testing::WithParamInterface<ov::element::Type> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::element::Type>& info) {
        return info.param.get_type_name();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
};

TEST_P(ConvertFCToCompressedGroupedWeightsTest, ConvertsGroupedWeights) {
    const auto weights_type = GetParam();
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(weights_type, ov::Shape{32, 4, 4}, {1});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 4, 1 }, { 1 });
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_const);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 4, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { -1, 16 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, reshape, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(weights_type, ov::Shape{32, 16}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 4 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 4 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertFCToCompressedGroupedWeightsTest,
                         testing::Values(ov::element::u8, ov::element::u3),
                         ConvertFCToCompressedGroupedWeightsTest::getTestCaseName);

TEST_F(TransformationTestsF, ConvertFCToCompressed4) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 4, 4 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 1, 4, 1 }, { 1 });
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_const);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 1, 4, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { -1, 16 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, reshape, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 16 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 1, 4 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 1, 4 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed5) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 32, 4, 4 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 1, 1 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f32);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 4, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { -1, 16 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, reshape, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 32, 16 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 32, 4 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 1 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed6) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 4, 4, 32 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 1, 1 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f32);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 4, 1, 32 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 16, -1 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 16, 32 }, { 1 });
        auto transpose_weights_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(weights_const, transpose_weights_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 4, 32 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 1 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input1, transpose_weights, no_bias, scale_const, zp_const, ov::element::dynamic, true, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed7) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 4, 4, 32 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 4, 1, 32 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f32);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 4, 1, 32 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 16, -1 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 16, 32 }, { 1 });
        auto transpose_weights_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(weights_const, transpose_weights_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{ 4, 32 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 4, 32 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input1, transpose_weights, no_bias, scale_const, zp_const, ov::element::dynamic, true, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed8) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 4, 4, 32 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 4, 1, 32 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 4, 1, 32 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 16, -1 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 16, 32 }, { 1 });
        auto transpose_weights_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(weights_const, transpose_weights_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 4, 32 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 4, 32 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input1, transpose_weights, no_bias, scale_const, zp_const, ov::element::dynamic, true, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

class TestSubgraph : public ov::op::util::SubGraphOp {
public:
    OPENVINO_OP("TestSubgraph", "Test", ov::op::util::SubGraphOp);

    TestSubgraph() = default;

    TestSubgraph(const OutputVector& args, const std::shared_ptr<ov::Model>& body);

    TestSubgraph(const NodeVector& args, const std::shared_ptr<ov::Model>& body);

    bool visit_attributes(AttributeVisitor& visitor) override;

    void validate_and_infer_types() override;

    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& inputs) const override;

private:
    const ov::Model& body() const {
        return *m_bodies[0];
    }
    ov::Model& body() {
        return *m_bodies[0];
    }
    const std::shared_ptr<ov::Model>& body_ptr() const {
        return m_bodies[0];
    }
    std::shared_ptr<ov::Model>& body_ptr() {
        return m_bodies[0];
    }

};

TestSubgraph::TestSubgraph(const ov::OutputVector& args, const std::shared_ptr<ov::Model>& body)
    : SubGraphOp(args) {
    SubGraphOp::set_function(body);
    constructor_validate_and_infer_types();
    for (size_t i = 0; i < body->get_parameters().size(); ++i)
        m_input_descriptions[0].push_back(std::make_shared<InvariantInputDescription>(i, i));
    for (size_t i = 0; i < body->get_output_size(); ++i)
        m_output_descriptions[0].push_back(std::make_shared<BodyOutputDescription>(i, i));
}

TestSubgraph::TestSubgraph(const ov::NodeVector& args, const std::shared_ptr<ov::Model>& body)
    : TestSubgraph(as_output_vector(args), body) {}

std::shared_ptr<ov::Node> TestSubgraph::clone_with_new_inputs(const ov::OutputVector& inputs) const {
    return std::make_shared<TestSubgraph>(inputs, body().clone());
}

void TestSubgraph::validate_and_infer_types() {
    ov::ParameterVector old_parameters;
    for (auto op : body_ptr()->get_parameters()) {
        old_parameters.push_back(op);
    }

    for (size_t i = 0; i < get_input_size(); ++i) {
        body_ptr()->replace_parameter(
            i,
            std::make_shared<ov::op::v0::Parameter>(get_input_element_type(i), get_input_partial_shape(i)));
    }

    body_ptr()->validate_nodes_and_infer_types();

    for (size_t i = 0; i < body_ptr()->get_parameters().size(); i++) {
        body_ptr()->get_parameters()[i]->set_friendly_name(old_parameters[i]->get_friendly_name());
    }

    set_output_size(body_ptr()->get_output_size());
    for (size_t i = 0; i < get_output_size(); ++i) {
        set_output_type(i, body_ptr()->get_output_element_type(i), body_ptr()->get_output_partial_shape(i));
    }
}

bool TestSubgraph::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("body", body_ptr());
    visitor.on_attribute("input_descriptions", m_input_descriptions[0]);
    visitor.on_attribute("output_descriptions", m_output_descriptions[0]);
    return true;
}

TEST_F(TransformationTestsF, ConvertFCToCompressed9) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 4, 4, 32 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 4, 1, 32 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 4, 1, 32 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 16, -1 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 15});
        auto const_value1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {1});
        auto param2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto const_value2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {1});
        auto add1 = std::make_shared<ov::op::v1::Add>(param1, const_value1);
        auto add2 = std::make_shared<ov::op::v1::Add>(param2, const_value2);
        auto result1 = std::make_shared<ov::op::v0::Result>(add1);
        auto result2 = std::make_shared<ov::op::v0::Result>(add2);
        auto submodel = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{param1, param2});
        ParameterVector subgraph_parameters{submodel->inputs().size()};
        OutputVector args{submodel->inputs().size()};
        for (size_t i = 0; i < submodel->inputs().size(); i++) {
            auto const& input = submodel->input(i);
            subgraph_parameters[i] =
                std::make_shared<ov::op::v0::Parameter>(input.get_element_type(), input.get_partial_shape());
            args[i] = subgraph_parameters[i]->output(0);
        }
        auto subgraph_op = std::make_shared<TestSubgraph>(args, submodel);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(subgraph_op->output(1), transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Result>(subgraph_op->output(0)), fc}, subgraph_parameters);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 16, 32 }, { 1 });
        auto transpose_weights_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 2 }, { 1, 0 });
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(weights_const, transpose_weights_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 4, 32 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 4, 32 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);

        auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 15});
        auto const_value1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {1});
        auto param2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto const_value2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {1});
        auto add1 = std::make_shared<ov::op::v1::Add>(param1, const_value1);
        auto add2 = std::make_shared<ov::op::v1::Add>(param2, const_value2);
        auto result1 = std::make_shared<ov::op::v0::Result>(add1);
        auto result2 = std::make_shared<ov::op::v0::Result>(add2);
        auto submodel = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{param1, param2});
        ParameterVector subgraph_parameters{submodel->inputs().size()};
        OutputVector args{submodel->inputs().size()};
        for (size_t i = 0; i < submodel->inputs().size(); i++) {
            auto const& input = submodel->input(i);
            subgraph_parameters[i] =
                std::make_shared<ov::op::v0::Parameter>(input.get_element_type(), input.get_partial_shape());
            args[i] = subgraph_parameters[i]->output(0);
        }
        auto subgraph_op = std::make_shared<TestSubgraph>(args, submodel);
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            subgraph_op->output(1), transpose_weights, no_bias, scale_const, zp_const, ov::element::dynamic, true, false, false);

        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Result>(subgraph_op->output(0)), fc_compressed}, subgraph_parameters);
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed10) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_const);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed11) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 1 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed12) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{32, 16});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_param, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 1}, {1});
        auto scale = std::make_shared<ov::op::v1::Multiply>(convert, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1, weights_param});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{32, 16});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 1}, {1});

        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_param, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1, weights_param});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed13) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{4, 4, 32});
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(weights_param, reshape_const, false);
        auto convert = std::make_shared<ov::op::v0::Convert>(reshape, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32}, {1});
        auto scale = std::make_shared<ov::op::v1::Multiply>(convert, scale_const);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(scale, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1, weights_param});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{4, 4, 32});
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(weights_param, reshape_const, false);
        auto transpose_weights_param = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_weights_param);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32}, {1});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input1, transpose_weights, no_bias, scale_const, ov::element::dynamic, true, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1, weights_param});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed14) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{4, 4, 32});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_param, ov::element::f16);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(convert, reshape_const, false);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32}, {1});
        auto scale = std::make_shared<ov::op::v1::Multiply>(reshape, scale_const);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(scale, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1, weights_param});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{4, 4, 32});
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(weights_param, reshape_const, false);
        auto transpose_weights_param = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_weights_param);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32}, {1});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input1, transpose_weights, no_bias, scale_const, ov::element::dynamic, true, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1, weights_param});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed15) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{4, 4, 32});
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_param, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{4, 1, 32}, {1});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 1, 32}, {1});
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, transpose, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1, weights_param});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights_param = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{4, 4, 32});
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(weights_param, reshape_const, false);
        auto transpose_weights_param = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(reshape, transpose_weights_param);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 32}, {1});
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{4, 32}, {1});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);

        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input1, transpose_weights, no_bias, scale_const, zp_const, ov::element::dynamic, true, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1, weights_param});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed16_i8ZpNotConvertedToU8) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{ 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{ 32, 1 }, { -128 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        // The i8 ZP constant must be preserved as i8, NOT recast to u8.
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{ 32, 16 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{ 32, 1 }, { -128 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed16_i4ScalarZpConvertedToI8) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::i4, ov::Shape{ 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::i4, ov::Shape{ 1 }, { -3 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        // oneDNN rejects sub-byte per-tensor zero points, so the scalar i4 ZP must be widened to i8.
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::i4, ov::Shape{ 32, 16 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::i4, ov::Shape{ 1 }, { -3 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::i8);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_convert);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

// 4D non-grouped weight constant: leading dims are unit, only last two are
// real (K, N). is_weight_3d is false, so the reshape branch must collapse
// dims [d0, d1, d2, d3] -> [d0*d1*d2, d3] for weight/scale/zp.
TEST_F(TransformationTestsF, ConvertFCToCompressed17_4dNonGrouped) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 1, 32, 16 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 1, 1, 32, 1 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 1, 1, 32, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 16 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 32, 1 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

// 4D grouped weight/scale/zp constants with is_weight_3d=true: the FC sees
// a 3D weight (after 4D->3D reshape), so the reshape_const lambda must
// collapse 4D constants [d0, d1, d2, d3] -> [d0, d1, d2*d3] (grouped path).
TEST_F(TransformationTestsF, ConvertFCToCompressed18_4dGroupedWith3dWeight) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 8 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 2, 4, 2, 4 }, { 1 });
        auto convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 2, 4, 2, 1 }, { 1 });
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(convert, zp_convert);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 2, 4, 2, 1 }, { 1 });
        auto scale = std::make_shared<ov::op::v1::Multiply>(sub, scale_const);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ 3 }, { 2, 4, -1 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(scale, reshape_const, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, reshape, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 8 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{ 2, 4, 8 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 2, 4, 2 }, { 1 });
        auto zp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{ 2, 4, 2 }, { 1 });
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const, zp_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}
  
TEST_F(TransformationTestsF, ConvertFCToCompressed19_mxfp8e4m3) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e4m3, ov::Shape{ 32, 32 }, { 1 });
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f8e8m0, ov::Shape{ 32, 1 }, { 1 });
        auto scale_convert = std::make_shared<ov::op::v0::Convert>(scale_const, ov::element::f16);
        auto deq_mul = std::make_shared<ov::op::v1::Multiply>(weights_convert, scale_convert);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, deq_mul, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e4m3, ov::Shape{ 32, 32 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f8e8m0, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed20_mxfp8_e5m2) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e5m2, ov::Shape{ 32, 32 }, { 1 });
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f8e8m0, ov::Shape{ 32, 1 }, { 1 });
        auto scale_convert = std::make_shared<ov::op::v0::Convert>(scale_const, ov::element::f16);
        auto deq_mul = std::make_shared<ov::op::v1::Multiply>(weights_convert, scale_convert);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, deq_mul, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e5m2, ov::Shape{ 32, 32 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f8e8m0, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed21_fp8e4m3) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e4m3, ov::Shape{ 32, 32 }, { 1 });
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto deq_mul = std::make_shared<ov::op::v1::Multiply>(weights_convert, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, deq_mul, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e4m3, ov::Shape{ 32, 32 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed22_fp8_e5m2) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e5m2, ov::Shape{ 32, 32 }, { 1 });
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto deq_mul = std::make_shared<ov::op::v1::Multiply>(weights_convert, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, deq_mul, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f8e5m2, ov::Shape{ 32, 32 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}
TEST_F(TransformationTestsF, ConvertFCToCompressed23_fp4e2m1) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f4e2m1, ov::Shape{ 32, 32 }, { 1 });
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto deq_mul = std::make_shared<ov::op::v1::Multiply>(weights_convert, scale_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, deq_mul, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 32 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f4e2m1, ov::Shape{ 32, 32 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed24_mxfp4e2m1) {
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f4e2m1, ov::Shape{ 32, 16 }, { 1 });
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f16);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f8e8m0, ov::Shape{ 32, 1 }, { 1 });
        auto scale_convert = std::make_shared<ov::op::v0::Convert>(scale_const, ov::element::f16);
        auto scale = std::make_shared<ov::op::v1::Multiply>(weights_convert, scale_convert);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input1, scale, no_bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{ -1, 16 });
        auto weights_const = ov::op::v0::Constant::create(ov::element::f4e2m1, ov::Shape{ 32, 16 }, { 1 });
        auto scale_const = ov::op::v0::Constant::create(ov::element::f8e8m0, ov::Shape{ 32, 1 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input1, weights_const, no_bias, scale_const);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input1});
    }
}

namespace {
cldnn::device_info cm_u2_capable_device() {
    cldnn::device_info info{};
    info.arch = cldnn::gpu_arch::xe2;
    info.max_local_mem_size = 128 * 1024;
    return info;
}

// u2 [G, N, 64] -> Convert -> Subtract(zp) -> Multiply(scale) -> Transpose{1, 0, 2} -> Reshape [N, G * 64] -> FC
// scale / zero_point default to Constants.
std::shared_ptr<ov::Node> make_gnk_u2_chain(const ov::Output<ov::Node>& weights,
                                            std::shared_ptr<ov::Node> scale = nullptr,
                                            std::shared_ptr<ov::Node> zero_point = nullptr) {
    auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f16);
    if (!zero_point) {
        zero_point = ov::op::v0::Constant::create(ov::element::u2, ov::Shape{2, 32, 1}, {1});
    }
    auto zero_point_convert = std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::f16);
    auto subtract = std::make_shared<ov::op::v1::Subtract>(weights_convert, zero_point_convert);
    if (!scale) {
        scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{2, 32, 1}, {1});
    }
    auto multiply = std::make_shared<ov::op::v1::Multiply>(subtract, scale);
    auto transpose_order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 0, 2});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(multiply, transpose_order);
    auto reshape_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {32, 128});
    return std::make_shared<ov::op::v1::Reshape>(transpose, reshape_shape, false);
}

std::shared_ptr<ov::Model> make_gnk_u2_model(const std::shared_ptr<ov::op::v0::Parameter>& input,
                                             const std::shared_ptr<ov::Node>& weights,
                                             const ov::ParameterVector& parameters,
                                             const std::shared_ptr<ov::Node>& scale = nullptr,
                                             const std::shared_ptr<ov::Node>& zero_point = nullptr) {
    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, make_gnk_u2_chain(weights, scale, zero_point), no_bias);
    return std::make_shared<ov::Model>(ov::OutputVector{fc}, parameters);
}

// Runtime scale [2, 32, 1] / zero point [2, 32, 1] are reshaped to [G, N]; the u2 zero point is widened to u8.
std::shared_ptr<ov::Node> make_gnk_u2_runtime_params_fc_ref(const ov::Output<ov::Node>& input,
                                                            const ov::Output<ov::Node>& weights,
                                                            const ov::Output<ov::Node>& scale,
                                                            const ov::Output<ov::Node>& zero_point) {
    auto gn_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {2, 32});
    auto gnk_scale = std::make_shared<ov::op::v1::Reshape>(scale, gn_shape, false);
    auto gnk_zp = std::make_shared<ov::op::v1::Reshape>(zero_point, gn_shape, false);
    auto zero_point_u8 = std::make_shared<ov::op::v0::Convert>(gnk_zp, ov::element::u8);
    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                         weights,
                                                                         no_bias,
                                                                         gnk_scale,
                                                                         zero_point_u8,
                                                                         ov::element::dynamic,
                                                                         true,
                                                                         false,
                                                                         false,
                                                                         ov::intel_gpu::op::FcWeightsLayout::GNK);
}

std::shared_ptr<ov::Node> make_gnk_u2_fc_ref(const ov::Output<ov::Node>& input, const ov::Output<ov::Node>& weights) {
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{2, 32}, {1});
    auto zero_point = ov::op::v0::Constant::create(ov::element::u2, ov::Shape{2, 32}, {1});
    auto zero_point_u8 = std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::u8);
    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                         weights,
                                                                         no_bias,
                                                                         scale,
                                                                         zero_point_u8,
                                                                         ov::element::dynamic,
                                                                         true,
                                                                         false,
                                                                         false,
                                                                         ov::intel_gpu::op::FcWeightsLayout::GNK);
}
}  // namespace

TEST_F(TransformationTestsF, ConvertFCToCompressed25_GnkU2ConstantWeightsOnCmDevice) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = ov::op::v0::Constant::create(ov::element::u2, ov::Shape{2, 32, 64}, {1});
        model = make_gnk_u2_model(input, weights, ov::ParameterVector{input});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>(cm_u2_capable_device(), true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = ov::op::v0::Constant::create(ov::element::u2, ov::Shape{2, 32, 64}, {1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_gnk_u2_fc_ref(input, weights)}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed26_GnkU2ParameterWeightsOnCmDevice) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        model = make_gnk_u2_model(input, weights, ov::ParameterVector{input, weights});
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>(cm_u2_capable_device(), true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_gnk_u2_fc_ref(input, weights)}, ov::ParameterVector{input, weights});
    }
}

TEST_F(TransformationTestsF, ConvertFCToCompressed_GnkU2ParameterScaleAndZeroPointOnCmDevice) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 32, 1});
        auto zero_point = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 1});
        model = make_gnk_u2_model(input, weights, ov::ParameterVector{input, weights, scale, zero_point}, scale, zero_point);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>(cm_u2_capable_device(), true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 32, 1});
        auto zero_point = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_gnk_u2_runtime_params_fc_ref(input, weights, scale, zero_point)},
                                                ov::ParameterVector{input, weights, scale, zero_point});
    }
}

// A runtime f32 scale reaches the pass behind a Convert to f16 and keeps it.
TEST_F(TransformationTestsF, ConvertFCToCompressed_GnkU2F32ParameterScaleKeepsConvert) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 32, 1});
        auto zero_point = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 1});
        auto scale_f16 = std::make_shared<ov::op::v0::Convert>(scale, ov::element::f16);
        model = make_gnk_u2_model(input, weights, ov::ParameterVector{input, weights, scale, zero_point}, scale_f16, zero_point);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>(cm_u2_capable_device(), true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 32, 1});
        auto zero_point = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 1});
        auto scale_f16 = std::make_shared<ov::op::v0::Convert>(scale, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_gnk_u2_runtime_params_fc_ref(input, weights, scale_f16, zero_point)},
                                                ov::ParameterVector{input, weights, scale, zero_point});
    }
}

TEST(TransformationTests, ConvertFCToCompressed27_GnkU2ParameterWeightsFallBackToNkWithoutCm) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
    auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
    auto model = make_gnk_u2_model(input, weights, ov::ParameterVector{input, weights});
    ov::pass::Manager manager;
    manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    manager.run_passes(model);

    size_t compressed_fc_count = 0;
    for (const auto& node : model->get_ops()) {
        if (auto fc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(node)) {
            ++compressed_fc_count;
            EXPECT_EQ(fc->get_weights_layout(), ov::intel_gpu::op::FcWeightsLayout::NK);
        }
    }
    EXPECT_EQ(compressed_fc_count, 1u);
}

TEST(TransformationTests, ConvertFCToCompressed28_GnkU2FallBackToNkWhenCmRejectsDevice) {
    auto low_slm_device = cm_u2_capable_device();
    low_slm_device.max_local_mem_size = 32 * 1024;

    struct Case {
        cldnn::device_info info;
        bool cm_jit_supported;
    };
    for (const auto& c : {Case{low_slm_device, true}, Case{cm_u2_capable_device(), false}}) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 128});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{2, 32, 64});
        auto model = make_gnk_u2_model(input, weights, ov::ParameterVector{input, weights});
        ov::pass::Manager manager;
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>(c.info, c.cm_jit_supported);
        manager.run_passes(model);

        size_t compressed_fc_count = 0;
        for (const auto& node : model->get_ops()) {
            if (auto fc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(node)) {
                ++compressed_fc_count;
                EXPECT_EQ(fc->get_weights_layout(), ov::intel_gpu::op::FcWeightsLayout::NK);
            }
        }
        EXPECT_EQ(compressed_fc_count, 1u);
    }
}

enum class TransposeBeforeReshapePattern {
    ScaleOnly,
    ScaleAndZeroPoint,
    Rank4ScaleAndZeroPoint,
};

struct TransposeBeforeReshapeParams {
    ov::element::Type weights_type;
    bool parameter_weights;
    size_t group_size;
    TransposeBeforeReshapePattern pattern;
};

class ConvertFCToCompressedTransposeBeforeReshapeTest
    : public TransformationTestsF,
      public testing::WithParamInterface<TransposeBeforeReshapeParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<TransposeBeforeReshapeParams>& info) {
        const auto& [weights_type, parameter_weights, group_size, pattern] = info.param;
        std::ostringstream name;
        name << weights_type << (parameter_weights ? "_Parameter" : "_Constant") << "_GroupSize" << group_size;
        switch (pattern) {
        case TransposeBeforeReshapePattern::ScaleOnly:
            name << "_ScaleOnly";
            break;
        case TransposeBeforeReshapePattern::ScaleAndZeroPoint:
            name << "_ScaleAndZeroPoint";
            break;
        case TransposeBeforeReshapePattern::Rank4ScaleAndZeroPoint:
            name << "_Rank4ScaleAndZeroPoint";
            break;
        }
        return name.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& params = GetParam();
        model = getModel(params);
        if (isConverted(params)) {
            model_ref = getCompressedModel(params);
        }
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }

    static bool isRank4(const TransposeBeforeReshapeParams& params) {
        return params.pattern == TransposeBeforeReshapePattern::Rank4ScaleAndZeroPoint;
    }

    static bool hasZeroPoint(const TransposeBeforeReshapeParams& params) {
        return params.pattern != TransposeBeforeReshapePattern::ScaleOnly;
    }

    static bool isConverted(const TransposeBeforeReshapeParams& params) {
        return params.weights_type == ov::element::u2 &&
               (!params.parameter_weights || params.group_size % 64 == 0);
    }

    static ov::Shape getWeightsShape(const TransposeBeforeReshapeParams& params) {
        if (isRank4(params)) {
            return {2, 3, 2, params.group_size};
        }
        return {2, 3, params.group_size};
    }

    static ov::Shape getScaleShape(const TransposeBeforeReshapeParams& params) {
        if (isRank4(params)) {
            return {2, 3, 1, 1};
        }
        return {2, 3, 1};
    }

    static ov::Shape getCompressedWeightShape(const TransposeBeforeReshapeParams& params) {
        if (isRank4(params)) {
            return {3, 2, 2 * params.group_size};
        }
        return {3, 2 * params.group_size};
    }

    static ov::Shape getCompressedMetadataShape(const TransposeBeforeReshapeParams& params) {
        if (isRank4(params)) {
            return {2, 3, 1};
        }
        return {2, 3};
    }

    static std::shared_ptr<ov::op::v0::Parameter> makeInput(const TransposeBeforeReshapeParams& params) {
        return std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                       ov::PartialShape{-1,
                                                                        2 * static_cast<ov::Dimension::value_type>(
                                                                                params.group_size)});
    }

    static std::shared_ptr<ov::Node> makeWeights(const TransposeBeforeReshapeParams& params,
                                                 ov::ParameterVector& parameters) {
        const auto shape = getWeightsShape(params);
        if (params.parameter_weights) {
            auto weights = std::make_shared<ov::op::v0::Parameter>(params.weights_type, shape);
            parameters.push_back(weights);
            return weights;
        }
        return ov::op::v0::Constant::create(params.weights_type, shape, {1});
    }

    static std::shared_ptr<ov::Model> getModel(const TransposeBeforeReshapeParams& params) {
        auto input = makeInput(params);
        ov::ParameterVector parameters{input};
        auto weights = makeWeights(params, parameters);
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f16);
        ov::Output<ov::Node> dequantized_weights = weights_convert;
        const auto scale_shape = getScaleShape(params);
        if (hasZeroPoint(params)) {
            auto zero_point = ov::op::v0::Constant::create(ov::element::u2, scale_shape, {1});
            auto zero_point_convert = std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::f16);
            dequantized_weights = std::make_shared<ov::op::v1::Subtract>(weights_convert, zero_point_convert);
        }
        auto scale = ov::op::v0::Constant::create(ov::element::f16, scale_shape, {1});
        auto multiply = std::make_shared<ov::op::v1::Multiply>(dequantized_weights, scale);
        const auto transpose_order = isRank4(params) ? ov::Shape{1, 0, 2, 3} : ov::Shape{1, 0, 2};
        auto transpose_order_const = ov::op::v0::Constant::create(ov::element::i32,
                                                                  ov::Shape{transpose_order.size()},
                                                                  transpose_order);
        auto transpose = std::make_shared<ov::op::v1::Transpose>(multiply, transpose_order_const);
        const auto compressed_weight_shape = getCompressedWeightShape(params);
        auto reshape_shape = ov::op::v0::Constant::create(ov::element::i32,
                                                          ov::Shape{compressed_weight_shape.size()},
                                                          compressed_weight_shape);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(transpose, reshape_shape, false);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, reshape, no_bias);
        return std::make_shared<ov::Model>(ov::OutputVector{fc}, parameters);
    }

    static std::shared_ptr<ov::Model> getCompressedModel(const TransposeBeforeReshapeParams& params) {
        auto input = makeInput(params);
        ov::ParameterVector parameters{input};
        auto weights = makeWeights(params, parameters);
        const auto transpose_order = isRank4(params) ? ov::Shape{1, 0, 2, 3} : ov::Shape{1, 0, 2};
        auto transpose_order_const = ov::op::v0::Constant::create(ov::element::i32,
                                                                  ov::Shape{transpose_order.size()},
                                                                  transpose_order);
        auto transpose_weights = std::make_shared<ov::op::v1::Transpose>(weights, transpose_order_const);
        const auto compressed_weight_shape = getCompressedWeightShape(params);
        auto reshape_shape = ov::op::v0::Constant::create(ov::element::i32,
                                                          ov::Shape{compressed_weight_shape.size()},
                                                          compressed_weight_shape);
        auto reshape_weights = std::make_shared<ov::op::v1::Reshape>(transpose_weights, reshape_shape, false);

        const auto scale_shape = getScaleShape(params);
        auto scale = ov::op::v0::Constant::create(ov::element::f16, scale_shape, {1});
        const auto compressed_metadata_shape = getCompressedMetadataShape(params);
        auto scale_shape_const = ov::op::v0::Constant::create(ov::element::i32,
                                                              ov::Shape{compressed_metadata_shape.size()},
                                                              compressed_metadata_shape);
        auto reshape_scale = std::make_shared<ov::op::v1::Reshape>(scale, scale_shape_const, false);

        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed> fc_compressed;
        if (hasZeroPoint(params)) {
            auto zero_point = ov::op::v0::Constant::create(ov::element::u2, scale_shape, {1});
            auto zero_point_convert = std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::u8);
            auto zero_point_shape_const = ov::op::v0::Constant::create(ov::element::i32,
                                                                       ov::Shape{compressed_metadata_shape.size()},
                                                                       compressed_metadata_shape);
            auto reshape_zero_point = std::make_shared<ov::op::v1::Reshape>(zero_point_convert,
                                                                             zero_point_shape_const,
                                                                             false);
            fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                          reshape_weights,
                                                                                          no_bias,
                                                                                          reshape_scale,
                                                                                          reshape_zero_point,
                                                                                          ov::element::dynamic,
                                                                                          true,
                                                                                          false,
                                                                                          false);
        } else {
            fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                          reshape_weights,
                                                                                          no_bias,
                                                                                          reshape_scale,
                                                                                          ov::element::dynamic,
                                                                                          true,
                                                                                          false,
                                                                                          false);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, parameters);
    }
};

TEST_P(ConvertFCToCompressedTransposeBeforeReshapeTest, ConvertsOnlySupportedWeightPatterns) {}

static std::vector<TransposeBeforeReshapeParams> getTransposeBeforeReshapeTestParams() {
    const std::vector<ov::element::Type> weights_types{ov::element::u2,
                                                       ov::element::u4,
                                                       ov::element::i4,
                                                       ov::element::u8,
                                                       ov::element::i8,
                                                       ov::element::f8e4m3,
                                                       ov::element::f8e5m2,
                                                       ov::element::f4e2m1};
    const std::vector<size_t> group_sizes{4, 63, 64, 128};
    std::vector<TransposeBeforeReshapeParams> params;
    for (const auto& weights_type : weights_types) {
        for (const auto parameter_weights : {false, true}) {
            for (const auto group_size : group_sizes) {
                params.push_back({weights_type,
                                  parameter_weights,
                                  group_size,
                                  TransposeBeforeReshapePattern::ScaleOnly});
            }
        }
    }
    params.push_back({ov::element::u2, false, 4, TransposeBeforeReshapePattern::ScaleAndZeroPoint});
    params.push_back({ov::element::u2, false, 2, TransposeBeforeReshapePattern::Rank4ScaleAndZeroPoint});
    return params;
}

INSTANTIATE_TEST_SUITE_P(
    WeightsTypeAndGroupAlignment,
    ConvertFCToCompressedTransposeBeforeReshapeTest,
    testing::ValuesIn(getTransposeBeforeReshapeTestParams()),
    ConvertFCToCompressedTransposeBeforeReshapeTest::getTestCaseName);

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
