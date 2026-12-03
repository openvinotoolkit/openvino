// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/activations_scaling.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>

#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/group_normalization.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/common_optimizations/lin_op_sequence_fusion.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v6 = ov::op::v6;
namespace v12 = ov::op::v12;
TEST_F(TransformationTestsF, ScaleDownSingleLayerTest) {
    float scale_factor = 128.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 16, 16});
        auto weights_const = v0::Constant::create(ov::element::f16, ov::Shape{3, 3, 3, 3}, {1});
        auto conv = std::make_shared<v1::Convolution>(input,
                                                      weights_const,
                                                      Strides{},
                                                      CoordinateDiff{},
                                                      CoordinateDiff{},
                                                      Strides{});
        auto bias_const = v0::Constant::create(ov::element::f16, ov::Shape{1, 3, 1, 1}, {2.3f});
        auto add = std::make_shared<v1::Add>(conv, bias_const);
        auto convert = std::make_shared<v0::Convert>(add, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 16, 16});
        auto weights_const = v0::Constant::create(ov::element::f16, ov::Shape{3, 3, 3, 3}, {1});
        auto scale_down_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.f / scale_factor});
        auto scale_down = std::make_shared<v1::Multiply>(input, scale_down_const);
        auto conv = std::make_shared<v1::Convolution>(scale_down,
                                                      weights_const,
                                                      Strides{},
                                                      CoordinateDiff{},
                                                      CoordinateDiff{},
                                                      Strides{});
        auto bias_const = v0::Constant::create(ov::element::f16, ov::Shape{1, 3, 1, 1}, {2.3f});
        auto scale_down_bias = std::make_shared<v1::Multiply>(bias_const, scale_down_const);
        auto add = std::make_shared<v1::Add>(conv, scale_down_bias);
        auto scale_up_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_factor});
        auto scale_up = std::make_shared<v1::Multiply>(add, scale_up_const);
        auto convert = std::make_shared<v0::Convert>(scale_up, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, ScaleDownSingleLayerTest_f32) {
    float scale_factor = 128.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 16});
        auto weights_const0 = v0::Constant::create(ov::element::f16, ov::Shape{16, 8}, {1});
        auto matmul0 = std::make_shared<v0::MatMul>(input, weights_const0);
        auto weights_const1 = v0::Constant::create(ov::element::f16, ov::Shape{8, 16}, {1});
        auto matmul1 = std::make_shared<v0::MatMul>(matmul0, weights_const1);
        auto convert = std::make_shared<v0::Convert>(matmul1, ov::element::f32);
        disable_conversion(convert, ov::element::f16);
        disable_constant_folding(convert);
        auto convert_f16 = std::make_shared<v0::Convert>(convert, ov::element::f16);
        auto result = std::make_shared<v0::Result>(convert_f16);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
        manager.register_pass<ov::pass::MultiplyMultiplyFusion>();
        manager.register_pass<ov::pass::EliminateEltwise>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 16});
        auto weights_const0 = v0::Constant::create(ov::element::f16, ov::Shape{16, 8}, {1});
        auto scale_down_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.f / scale_factor});
        auto scale_down = std::make_shared<v1::Multiply>(input, scale_down_const);
        auto matmul0 = std::make_shared<v0::MatMul>(scale_down, weights_const0);
        auto weights_const1 = v0::Constant::create(ov::element::f16, ov::Shape{8, 16}, {1});
        auto matmul1 = std::make_shared<v0::MatMul>(matmul0, weights_const1);
        auto convert = std::make_shared<v0::Convert>(matmul1, ov::element::f32);
        auto scale_up_const = v0::Constant::create(ov::element::f32, ov::Shape{}, {scale_factor});
        auto scale_up = std::make_shared<v1::Multiply>(convert, scale_up_const);
        auto convert_f16 = std::make_shared<v0::Convert>(scale_up, ov::element::f16);
        auto result = std::make_shared<v0::Result>(convert_f16);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, ScaleDownSingleLayer_GroupConvolutionWithBias) {
    float scale_factor = 16.f;
    auto make_group_conv = [](const ov::Output<ov::Node>& data) {
        auto weights_const = v0::Constant::create(ov::element::f16, ov::Shape{4, 1, 1, 3, 3}, {1});
        return std::make_shared<v1::GroupConvolution>(data,
                                                      weights_const,
                                                      Strides{1, 1},
                                                      CoordinateDiff{1, 1},
                                                      CoordinateDiff{1, 1},
                                                      Strides{1, 1});
    };
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 4, 16, 16});
        auto group_conv = make_group_conv(input);
        auto bias_const = v0::Constant::create(ov::element::f16, ov::Shape{1, 4, 1, 1}, {2.3f});
        auto add = std::make_shared<v1::Add>(group_conv, bias_const);
        auto convert = std::make_shared<v0::Convert>(add, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 4, 16, 16});
        auto scale_down_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.f / scale_factor});
        auto scale_down = std::make_shared<v1::Multiply>(input, scale_down_const);
        auto group_conv = make_group_conv(scale_down);
        auto bias_const = v0::Constant::create(ov::element::f16, ov::Shape{1, 4, 1, 1}, {2.3f});
        auto scale_down_bias = std::make_shared<v1::Multiply>(bias_const, scale_down_const);
        auto add = std::make_shared<v1::Add>(group_conv, scale_down_bias);
        auto scale_up_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_factor});
        auto scale_up = std::make_shared<v1::Multiply>(add, scale_up_const);
        auto convert = std::make_shared<v0::Convert>(scale_up, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, ScaleDownSingleLayer_ConvolutionBackpropDataWithOutputShape) {
    float scale_factor = 16.f;
    auto make_deconv = [](const ov::Output<ov::Node>& data) {
        auto weights_const = v0::Constant::create(ov::element::f16, ov::Shape{4, 2, 3, 3}, {1});
        auto output_shape = v0::Constant::create(ov::element::i64, ov::Shape{2}, {16, 16});
        return std::make_shared<v1::ConvolutionBackpropData>(data,
                                                             weights_const,
                                                             output_shape,
                                                             Strides{2, 2},
                                                             CoordinateDiff{},
                                                             CoordinateDiff{},
                                                             Strides{1, 1},
                                                             ov::op::PadType::SAME_UPPER);
    };
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 4, 8, 8});
        auto deconv = make_deconv(input);
        auto convert = std::make_shared<v0::Convert>(deconv, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 4, 8, 8});
        auto scale_down_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.f / scale_factor});
        auto scale_down = std::make_shared<v1::Multiply>(input, scale_down_const);
        auto deconv = make_deconv(scale_down);
        auto scale_up_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_factor});
        auto scale_up = std::make_shared<v1::Multiply>(deconv, scale_up_const);
        auto convert = std::make_shared<v0::Convert>(scale_up, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

namespace {

DisabledPrecisionMap disabled_conversions_of(const std::shared_ptr<ov::Node>& node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? DisabledPrecisionMap{}
                               : it->second.as<DisablePrecisionConversion>().m_disabled_precisions;
}

// The comparator checks the presence of the rt_info keys of the reference only (DisablePrecisionConversion and
// DisableConstantFolding have no equality): the disabled conversions and constant folding are compared both ways, node
// by node.
class ActivationsScalingDisabledConversionsTest : public TransformationTestsF {
public:
    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto ops = model->get_ordered_ops();
        const auto ref_ops = model_ref->get_ordered_ops();
        ASSERT_EQ(ops.size(), ref_ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            EXPECT_EQ(disabled_conversions_of(ops[i]), disabled_conversions_of(ref_ops[i])) << *ops[i];
            EXPECT_EQ(pass::constant_folding_is_disabled(ops[i]), pass::constant_folding_is_disabled(ref_ops[i]))
                << *ops[i];
        }
    }
};

}  // namespace

// The Convert to f32 of the scaled MatMul inserted by AlignMixedFP32FP16Types in front of a node kept in f32 with the
// node-local disable_conversion(node, f32, f16) mark (e.g. by DisableFP16CompForRopeAngles): the scale-up is placed
// after it, in f32, as for the disable_conversion(node, f16) mark.
TEST_F(ActivationsScalingDisabledConversionsTest, ScaleDownSingleLayerTest_f32_NodeLocalKeptConvert) {
    float scale_factor = 128.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 16});
        auto weights_const0 = v0::Constant::create(ov::element::f16, ov::Shape{16, 8}, {1});
        auto matmul0 = std::make_shared<v0::MatMul>(input, weights_const0);
        auto weights_const1 = v0::Constant::create(ov::element::f16, ov::Shape{8, 16}, {1});
        auto matmul1 = std::make_shared<v0::MatMul>(matmul0, weights_const1);
        auto convert = std::make_shared<v0::Convert>(matmul1, ov::element::f32);
        disable_conversion(convert, ov::element::f32, ov::element::f16);
        disable_constant_folding(convert);
        auto convert_f16 = std::make_shared<v0::Convert>(convert, ov::element::f16);
        auto result = std::make_shared<v0::Result>(convert_f16);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
        manager.register_pass<ov::pass::MultiplyMultiplyFusion>();
        manager.register_pass<ov::pass::EliminateEltwise>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 16});
        auto weights_const0 = v0::Constant::create(ov::element::f16, ov::Shape{16, 8}, {1});
        auto scale_down_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.f / scale_factor});
        auto scale_down = std::make_shared<v1::Multiply>(input, scale_down_const);
        auto matmul0 = std::make_shared<v0::MatMul>(scale_down, weights_const0);
        auto weights_const1 = v0::Constant::create(ov::element::f16, ov::Shape{8, 16}, {1});
        auto matmul1 = std::make_shared<v0::MatMul>(matmul0, weights_const1);
        auto convert = std::make_shared<v0::Convert>(matmul1, ov::element::f32);
        disable_conversion(convert, ov::element::f32, ov::element::f16);
        disable_constant_folding(convert);
        auto scale_up_const = v0::Constant::create(ov::element::f32, ov::Shape{}, {scale_factor});
        auto scale_up = std::make_shared<v1::Multiply>(convert, scale_up_const);
        auto convert_f16 = std::make_shared<v0::Convert>(scale_up, ov::element::f16);
        auto result = std::make_shared<v0::Result>(convert_f16);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
}

TEST(ScaleDownSingleLayerRegression, PreserveF32OutputOfTypeRelaxedBiasAdd) {
    constexpr float scale_factor = 8.f;

    auto input = std::make_shared<v0::Parameter>(element::f16, PartialShape{1, 4});
    auto weights0 = v0::Constant::create(element::f16, Shape{8, 4}, {1.f});
    auto matmul0 = std::make_shared<v0::MatMul>(input, weights0, false, true);
    auto bias = v0::Constant::create(element::f32, Shape{8}, {1.f});
    auto add =
        std::make_shared<ov::op::TypeRelaxed<v1::Add>>(element::TypeVector{element::f32, element::f32},
                                                       element::TypeVector{element::f32},
                                                       ov::op::TemporaryReplaceOutputType(matmul0, element::f32).get(),
                                                       bias);
    auto gelu = std::make_shared<ov::op::v7::Gelu>(add);
    auto weights1 = v0::Constant::create(element::f32, Shape{4, 8}, {1.f});
    auto matmul1 = std::make_shared<v0::MatMul>(gelu, weights1, false, true);
    auto model = std::make_shared<Model>(OutputVector{matmul1}, ParameterVector{input});

    pass::Manager manager;
    manager.set_per_pass_validation(false);
    manager.register_pass<pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, element::f16);
    manager.get_pass_config()->set_callback<pass::activations_scaling::ScaleDownSingleLayer>(
        [](const std::shared_ptr<const Node>& node) {
            return node->input(0).get_element_type() != element::f16;
        });
    manager.register_pass<pass::Validate>();

    EXPECT_NO_THROW(manager.run_passes(model));
    EXPECT_EQ(gelu->get_output_element_type(0), element::f32);
    EXPECT_EQ(matmul1->get_input_element_type(0), element::f32);
    EXPECT_EQ(matmul1->get_input_element_type(1), element::f32);
}

namespace {
// Shapes used for all GEMM2_BIAS_SWIGLU_CLAMP tests.
// Matches the layout expected by CreateMOECompressedOp in src/plugin/ops/moe.cpp.
constexpr size_t kTokens = 4;
constexpr size_t kHiddenSize = 16;
constexpr size_t kInterSize = 32;  // ofm for up projection (2 * swiglu half)
constexpr size_t kNumExperts = 2;
constexpr size_t kTopK = 2;
constexpr size_t kGroupSize = 8;
constexpr size_t kNumGroups = kHiddenSize / kGroupSize;

// Build a GEMM2_BIAS_SWIGLU_CLAMP MOECompressed node with the given has_zp layout.
// Input order (see scale_down_moe_compressed.cpp):
//   0: hidden_states, 1: routing_weights, 2: topk_idx,
//   3: w_up, 4: scale_up, [5: zp_up,] <bias_up>,
//   <w_down>, <scale_down>, [<zp_down>,] <bias_down>
std::shared_ptr<ov::op::internal::MOECompressed> make_moe_compressed_gemm2(const ov::Output<ov::Node>& hidden_states,
                                                                           const ov::Output<ov::Node>& routing_weights,
                                                                           const ov::Output<ov::Node>& topk_idx,
                                                                           const ov::Output<ov::Node>& bias_up,
                                                                           const ov::Output<ov::Node>& bias_down,
                                                                           bool has_zp,
                                                                           float scale_factor = -1.0f) {
    auto w_up = ov::op::v0::Constant::create(element::u4, Shape{kNumExperts, kInterSize, kNumGroups, kGroupSize}, {1});
    auto scale_up = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, kInterSize, kNumGroups, 1}, {0.01f});
    auto w_down =
        ov::op::v0::Constant::create(element::u4, Shape{kNumExperts, kHiddenSize, kNumGroups, kGroupSize}, {1});
    auto scale_down =
        ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, kHiddenSize, kNumGroups, 1}, {0.01f});

    ov::OutputVector args;
    args.push_back(hidden_states);
    args.push_back(routing_weights);
    args.push_back(topk_idx);
    args.push_back(w_up);
    args.push_back(scale_up);
    if (has_zp) {
        auto zp_up = ov::op::v0::Constant::create(element::u4, Shape{kNumExperts, kInterSize, kNumGroups, 1}, {0});
        args.push_back(zp_up);
    }
    args.push_back(bias_up);
    args.push_back(w_down);
    args.push_back(scale_down);
    if (has_zp) {
        auto zp_down = ov::op::v0::Constant::create(element::u4, Shape{kNumExperts, kHiddenSize, kNumGroups, 1}, {0});
        args.push_back(zp_down);
    }
    args.push_back(bias_down);

    ov::op::internal::MOECompressed::Config config;
    config.expert_type = ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP;
    config.hidden_size = kHiddenSize;
    config.inter_size = kInterSize;
    config.num_expert = kNumExperts;
    config.top_k = kTopK;
    config.group_size = kGroupSize;
    config.has_zp = has_zp;
    config.out_type = ov::element::dynamic;
    config.scale_factor = scale_factor;
    return std::make_shared<ov::op::internal::MOECompressed>(args, config);
}

}  // namespace

TEST_F(TransformationTestsF, ScaleDownSingleLayerTest_MOE_NoZp) {
    const float scale_factor = 8.f;
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kHiddenSize});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kTopK});
        auto topk_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{kTokens, kTopK});
        auto bias_up = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kInterSize}, {0.5f});
        auto bias_down = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kHiddenSize}, {0.25f});

        auto moe =
            make_moe_compressed_gemm2(hidden_states, routing_weights, topk_idx, bias_up, bias_down, /*has_zp=*/false);
        auto convert = std::make_shared<ov::op::v0::Convert>(moe, element::f32);
        auto result = std::make_shared<ov::op::v0::Result>(convert);
        model = std::make_shared<ov::Model>(ov::ResultVector{result},
                                            ov::ParameterVector{hidden_states, routing_weights, topk_idx});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
    }
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kHiddenSize});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kTopK});
        auto topk_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{kTokens, kTopK});
        auto bias_up = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kInterSize}, {0.5f});
        auto bias_down = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kHiddenSize}, {0.25f});

        auto scale_down_const = ov::op::v0::Constant::create(element::f16, Shape{}, {1.f / scale_factor});
        auto hidden_scaled = std::make_shared<ov::op::v1::Multiply>(hidden_states, scale_down_const);
        auto bias_up_scaled = std::make_shared<ov::op::v1::Multiply>(bias_up, scale_down_const);
        auto bias_down_scaled = std::make_shared<ov::op::v1::Multiply>(bias_down, scale_down_const);

        auto moe = make_moe_compressed_gemm2(hidden_scaled,
                                             routing_weights,
                                             topk_idx,
                                             bias_up_scaled,
                                             bias_down_scaled,
                                             /*has_zp=*/false,
                                             /*scale_factor=*/scale_factor);

        auto scale_up_const = ov::op::v0::Constant::create(element::f16, Shape{}, {scale_factor});
        auto scale_up = std::make_shared<ov::op::v1::Multiply>(moe, scale_up_const);
        auto convert = std::make_shared<ov::op::v0::Convert>(scale_up, element::f32);
        auto result = std::make_shared<ov::op::v0::Result>(convert);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result},
                                                ov::ParameterVector{hidden_states, routing_weights, topk_idx});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ScaleDownSingleLayerTest_MOE_WithZp) {
    const float scale_factor = 8.f;
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kHiddenSize});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kTopK});
        auto topk_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{kTokens, kTopK});
        auto bias_up = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kInterSize}, {0.5f});
        auto bias_down = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kHiddenSize}, {0.25f});

        auto moe =
            make_moe_compressed_gemm2(hidden_states, routing_weights, topk_idx, bias_up, bias_down, /*has_zp=*/true);
        auto convert = std::make_shared<ov::op::v0::Convert>(moe, element::f32);
        auto result = std::make_shared<ov::op::v0::Result>(convert);
        model = std::make_shared<ov::Model>(ov::ResultVector{result},
                                            ov::ParameterVector{hidden_states, routing_weights, topk_idx});
        manager.register_pass<ov::pass::activations_scaling::ScaleDownSingleLayer>(scale_factor, ov::element::f16);
    }
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kHiddenSize});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{kTokens, kTopK});
        auto topk_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{kTokens, kTopK});
        auto bias_up = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kInterSize}, {0.5f});
        auto bias_down = ov::op::v0::Constant::create(element::f16, Shape{kNumExperts, 1, kHiddenSize}, {0.25f});

        auto scale_down_const = ov::op::v0::Constant::create(element::f16, Shape{}, {1.f / scale_factor});
        auto hidden_scaled = std::make_shared<ov::op::v1::Multiply>(hidden_states, scale_down_const);
        auto bias_up_scaled = std::make_shared<ov::op::v1::Multiply>(bias_up, scale_down_const);
        auto bias_down_scaled = std::make_shared<ov::op::v1::Multiply>(bias_down, scale_down_const);

        auto moe = make_moe_compressed_gemm2(hidden_scaled,
                                             routing_weights,
                                             topk_idx,
                                             bias_up_scaled,
                                             bias_down_scaled,
                                             /*has_zp=*/true,
                                             /*scale_factor=*/scale_factor);

        auto scale_up_const = ov::op::v0::Constant::create(element::f16, Shape{}, {scale_factor});
        auto scale_up = std::make_shared<ov::op::v1::Multiply>(moe, scale_up_const);
        auto convert = std::make_shared<ov::op::v0::Convert>(scale_up, element::f32);
        auto result = std::make_shared<ov::op::v0::Result>(convert);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result},
                                                ov::ParameterVector{hidden_states, routing_weights, topk_idx});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, EliminateScalarMulTest) {
    double epsilon = 1.f;
    float scale_factor = 8.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto scale_const = v0::Constant::create(ov::element::f16, ov::Shape{1}, {scale_factor});
        auto mul = std::make_shared<v1::Multiply>(input, scale_const);
        auto norm_scale_const = v0::Constant::create(ov::element::f16, ov::Shape{3}, {10});
        auto norm_bias_const = v0::Constant::create(ov::element::f16, ov::Shape{3}, {10});
        auto group_norm = std::make_shared<v12::GroupNormalization>(mul, norm_scale_const, norm_bias_const, 1, epsilon);
        auto convert = std::make_shared<v0::Convert>(group_norm, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::EliminateScalarMul>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto norm_scale_const = v0::Constant::create(ov::element::f16, ov::Shape{3}, {10});
        auto norm_bias_const = v0::Constant::create(ov::element::f16, ov::Shape{3}, {10});
        epsilon /= scale_factor;
        auto group_norm =
            std::make_shared<v12::GroupNormalization>(input, norm_scale_const, norm_bias_const, 1, epsilon);
        auto convert = std::make_shared<v0::Convert>(group_norm, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

namespace {
enum class NormType { RMS, RMSWithoutGamma, MVN, GroupNorm };

std::ostream& operator<<(std::ostream& os, NormType type) {
    switch (type) {
    case NormType::RMS:
        return os << "RMS";
    case NormType::RMSWithoutGamma:
        return os << "RMSWithoutGamma";
    case NormType::MVN:
        return os << "MVN";
    case NormType::GroupNorm:
        return os << "GroupNorm";
    default:
        OPENVINO_THROW("Unknown NormType");
    }
}

// f32 normalization over [1, 3, 4, 4], as kept by ConvertPrecision in an f16 model
std::shared_ptr<ov::Node> make_f32_norm(NormType type, const ov::Output<ov::Node>& input, double epsilon) {
    switch (type) {
    case NormType::RMS: {
        auto gamma = v0::Constant::create(ov::element::f32, ov::Shape{4}, {10});
        return std::make_shared<ov::op::internal::RMS>(input, gamma, epsilon, ov::element::f32);
    }
    case NormType::RMSWithoutGamma:
        return std::make_shared<ov::op::internal::RMS>(input, epsilon, ov::element::f32);
    case NormType::MVN: {
        auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 3});
        return std::make_shared<ov::op::v6::MVN>(input,
                                                 axes,
                                                 true,
                                                 static_cast<float>(epsilon),
                                                 ov::op::MVNEpsMode::INSIDE_SQRT);
    }
    case NormType::GroupNorm: {
        auto scale = v0::Constant::create(ov::element::f32, ov::Shape{3}, {10});
        auto bias = v0::Constant::create(ov::element::f32, ov::Shape{3}, {10});
        return std::make_shared<v12::GroupNormalization>(input, scale, bias, 1, epsilon);
    }
    default:
        OPENVINO_THROW("Unknown NormType");
    }
}

class EliminateScalarMulF32NormTest : public TransformationTestsF, public WithParamInterface<NormType> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<NormType>& info) {
        std::ostringstream ss;
        ss << info.param;
        return ss.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        manager.register_pass<ov::pass::activations_scaling::EliminateScalarMul>();
    }
};

constexpr float kScale = 8.f;
constexpr double kEpsilon = 1.0;
}  // namespace

TEST_P(EliminateScalarMulF32NormTest, ConvertBeforeNorm) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto mul = std::make_shared<v1::Multiply>(input, v0::Constant::create(ov::element::f16, ov::Shape{}, {kScale}));
        auto convert = std::make_shared<v0::Convert>(mul, ov::element::f32);
        auto norm = make_f32_norm(GetParam(), convert, kEpsilon);
        model = std::make_shared<ov::Model>(ov::OutputVector{norm}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto convert = std::make_shared<v0::Convert>(input, ov::element::f32);
        auto norm = make_f32_norm(GetParam(), convert, kEpsilon / kScale / kScale);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{norm}, ov::ParameterVector{input});
    }
}

TEST_P(EliminateScalarMulF32NormTest, SharedConvertBeforeNorm) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto mul = std::make_shared<v1::Multiply>(input, v0::Constant::create(ov::element::f16, ov::Shape{}, {kScale}));
        auto convert = std::make_shared<v0::Convert>(mul, ov::element::f32);
        auto norm = make_f32_norm(GetParam(), convert, kEpsilon);
        model = std::make_shared<ov::Model>(ov::OutputVector{norm, convert}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto norm_convert = std::make_shared<v0::Convert>(input, ov::element::f32);
        auto norm = make_f32_norm(GetParam(), norm_convert, kEpsilon / kScale / kScale);
        auto mul = std::make_shared<v1::Multiply>(input, v0::Constant::create(ov::element::f16, ov::Shape{}, {kScale}));
        auto convert = std::make_shared<v0::Convert>(mul, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{norm, convert}, ov::ParameterVector{input});
    }
}

TEST_P(EliminateScalarMulF32NormTest, ScaleBelowOneIsKept) {
    auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
    auto mul = std::make_shared<v1::Multiply>(input, v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
    auto convert = std::make_shared<v0::Convert>(mul, ov::element::f32);
    auto norm = make_f32_norm(GetParam(), convert, kEpsilon);
    model = std::make_shared<ov::Model>(ov::OutputVector{norm}, ov::ParameterVector{input});
}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    EliminateScalarMulF32NormTest,
    ::testing::Values(NormType::RMS, NormType::RMSWithoutGamma, NormType::MVN, NormType::GroupNorm),
    EliminateScalarMulF32NormTest::getTestCaseName);

namespace {
constexpr size_t kBlockHidden = 16;

// Convert as inserted by ConvertPrecision in front of a subgraph kept in f32
ov::Output<ov::Node> make_f32_convert(const ov::Output<ov::Node>& x) {
    auto convert = std::make_shared<v0::Convert>(x, ov::element::f32);
    disable_conversion(convert, ov::element::f16);
    disable_constant_folding(convert);
    return convert;
}

ov::Output<ov::Node> make_rms(const ov::Output<ov::Node>& x) {
    const auto& prec = x.get_element_type();
    auto gamma = v0::Constant::create(prec, ov::Shape{kBlockHidden}, {1.5f});
    return std::make_shared<ov::op::internal::RMS>(x, gamma, 1e-5, prec);
}

// RMS -> MatMul -> MatMul -> Add(residual) -> RMS; mixed: norms and residual Add kept in f32
std::shared_ptr<ov::Model> make_residual_block(bool mixed) {
    auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 4, kBlockHidden});
    ov::Output<ov::Node> norm0 = make_rms(mixed ? make_f32_convert(input) : input);
    if (mixed)
        norm0 = std::make_shared<v0::Convert>(norm0, ov::element::f16);
    auto weights0 = v0::Constant::create(ov::element::f16, ov::Shape{kBlockHidden, kBlockHidden}, {0.1f});
    auto matmul0 = std::make_shared<v0::MatMul>(norm0, weights0);
    auto weights1 = v0::Constant::create(ov::element::f16, ov::Shape{kBlockHidden, kBlockHidden}, {0.1f});
    ov::Output<ov::Node> matmul1 = std::make_shared<v0::MatMul>(matmul0, weights1);
    ov::Output<ov::Node> residual = input;
    if (mixed) {
        matmul1 = make_f32_convert(matmul1);
        residual = make_f32_convert(residual);
    }
    auto add = std::make_shared<v1::Add>(residual, matmul1);
    ov::Output<ov::Node> norm1 = make_rms(add);
    if (mixed)
        norm1 = std::make_shared<v0::Convert>(norm1, ov::element::f16);
    return std::make_shared<ov::Model>(ov::OutputVector{norm1}, ov::ParameterVector{input});
}

class ActivationsScalingDisabledTest : public TransformationTestsF, public WithParamInterface<float> {};
}  // namespace

TEST_P(ActivationsScalingDisabledTest, ModelIsUnchanged) {
    model = make_residual_block(true);
    manager.register_pass<ov::pass::ActivationsScaling>(GetParam(), ov::element::f16);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests, ActivationsScalingDisabledTest, ::testing::Values(0.f, -1.f));

namespace {
// scale = 1 / 8: every scale-up Multiply is gone, the residual stream runs scaled and both norms get eps / 64
std::shared_ptr<ov::Model> make_scaled_residual_block(bool mixed) {
    using ov::op::TemporaryReplaceOutputType;
    using ov::op::TypeRelaxed;
    const auto f16 = ov::element::f16;
    const auto f32 = ov::element::f32;
    auto scale_down = [&]() {
        return v0::Constant::create(f16, ov::Shape{}, {0.125f});
    };

    auto input = std::make_shared<v0::Parameter>(f16, ov::PartialShape{1, 4, kBlockHidden});
    auto scaled_input = std::make_shared<v1::Multiply>(input, scale_down());
    ov::Output<ov::Node> norm0;
    if (mixed) {
        auto rms = make_rms(make_f32_convert(input));
        norm0 = std::make_shared<TypeRelaxed<v1::Multiply>>(ov::element::TypeVector{f32, f32},
                                                            ov::element::TypeVector{f16},
                                                            TemporaryReplaceOutputType(rms, f32).get(),
                                                            TemporaryReplaceOutputType(scale_down(), f32).get());
    } else {
        auto gamma = v0::Constant::create(f16, ov::Shape{kBlockHidden}, {1.5f});
        auto rms = std::make_shared<ov::op::internal::RMS>(scaled_input, gamma, 1e-5 / 64, f16);
        norm0 = std::make_shared<v1::Multiply>(rms, scale_down());
    }
    auto weights0 = v0::Constant::create(f16, ov::Shape{kBlockHidden, kBlockHidden}, {0.1f});
    auto matmul0 = std::make_shared<v0::MatMul>(norm0, weights0);
    auto weights1 = v0::Constant::create(f16, ov::Shape{kBlockHidden, kBlockHidden}, {0.1f});
    auto matmul1 = std::make_shared<v0::MatMul>(matmul0, weights1);
    // with f32 norms the f16 Add inputs are converted inside a TypeRelaxed Add
    const auto add_prec = mixed ? f32 : f16;
    std::shared_ptr<ov::Node> add;
    if (mixed) {
        add = std::make_shared<TypeRelaxed<v1::Add>>(ov::element::TypeVector{f32, f32},
                                                     ov::element::TypeVector{f32},
                                                     TemporaryReplaceOutputType(scaled_input, f32).get(),
                                                     TemporaryReplaceOutputType(matmul1, f32).get());
    } else {
        add = std::make_shared<v1::Add>(scaled_input, matmul1);
    }
    auto gamma1 = v0::Constant::create(add_prec, ov::Shape{kBlockHidden}, {1.5f});
    ov::Output<ov::Node> norm1 = std::make_shared<ov::op::internal::RMS>(add, gamma1, 1e-5 / 64, add_prec);
    if (mixed)
        norm1 = std::make_shared<v0::Convert>(norm1, f16);
    return std::make_shared<ov::Model>(ov::OutputVector{norm1}, ov::ParameterVector{input});
}

class ActivationsScalingResidualStreamTest : public TransformationTestsF, public WithParamInterface<bool> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& info) {
        return info.param ? "f32_norms" : "f16";
    }
};
}  // namespace

TEST_P(ActivationsScalingResidualStreamTest, ScaleUpIsRemovedAtNorms) {
    model = make_residual_block(GetParam());
    model_ref = make_scaled_residual_block(GetParam());
    manager.register_pass<ov::pass::ActivationsScaling>(8.f, ov::element::f16);
    // LPT AddTransformation creates the residual-branch Multiply without copying rt_info
    disable_rt_info_check();
    // the pass must keep the model output; norm epsilons are checked exactly by EliminateScalarMulF32NormTest
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ACCURACY);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ActivationsScalingResidualStreamTest,
                         ::testing::Values(false, true),
                         ActivationsScalingResidualStreamTest::getTestCaseName);

TEST_F(TransformationTestsF, EliminateScalarMulRMSWithoutGammaTest) {
    constexpr double epsilon = 1.f;
    constexpr float scale_factor = 8.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto scale_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_factor});
        auto mul = std::make_shared<v1::Multiply>(input, scale_const);
        auto rms = std::make_shared<ov::op::internal::RMS>(mul, epsilon, ov::element::f16, 1);

        model = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::EliminateScalarMul>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto rms =
            std::make_shared<ov::op::internal::RMS>(input, epsilon / scale_factor / scale_factor, ov::element::f16, 1);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, MoveDownScalarMulTest) {
    {
        auto input0 = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{6, 12, 10, 24});
        auto scale_const0 = v0::Constant::create(ov::element::f16, ov::Shape{1}, {10});
        auto mul0 = std::make_shared<v1::Multiply>(input0, scale_const0);
        auto input1 = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{6, 12, 10, 24});
        auto mul1 = std::make_shared<v1::Multiply>(input1, mul0);
        auto convert = std::make_shared<v0::Convert>(mul1, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input0, input1});
        manager.register_pass<ov::pass::activations_scaling::MoveDownScalarMul>();
    }
    {
        auto input0 = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{6, 12, 10, 24});
        auto input1 = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{6, 12, 10, 24});
        auto mul0 = std::make_shared<v1::Multiply>(input0, input1);
        auto scale_const0 = v0::Constant::create(ov::element::f16, ov::Shape{1}, {10});
        auto mul1 = std::make_shared<v1::Multiply>(mul0, scale_const0);
        auto convert = std::make_shared<v0::Convert>(mul1, ov::element::f32);
        auto result = std::make_shared<v0::Result>(convert);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input0, input1});
    }
}

TEST_F(TransformationTestsF, MulShareTransformationTest) {
    float epsilon = 1.f;
    float scale_factor = 8.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto mvn_axes = v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 3});
        auto mvn = std::make_shared<v6::MVN>(input, mvn_axes, true, epsilon, ov::op::MVNEpsMode::INSIDE_SQRT);
        auto convert0 = std::make_shared<v0::Convert>(mvn, ov::element::f32);
        auto result0 = std::make_shared<v0::Result>(convert0);
        auto scale_const = v0::Constant::create(ov::element::f16, ov::Shape{1}, {scale_factor});
        auto mul = std::make_shared<v1::Multiply>(input, scale_const);
        auto convert1 = std::make_shared<v0::Convert>(mul, ov::element::f32);
        auto result1 = std::make_shared<v0::Result>(convert1);

        model = std::make_shared<ov::Model>(ov::ResultVector{result0, result1}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::MulShareTransformation>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto scale_const = v0::Constant::create(ov::element::f16, ov::Shape{1}, {scale_factor});
        auto mul = std::make_shared<v1::Multiply>(input, scale_const);
        auto mvn_axes = v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 3});
        epsilon *= scale_factor * scale_factor;
        auto mvn = std::make_shared<v6::MVN>(mul, mvn_axes, true, epsilon, ov::op::MVNEpsMode::INSIDE_SQRT);
        auto convert0 = std::make_shared<v0::Convert>(mvn, ov::element::f32);
        auto result0 = std::make_shared<v0::Result>(convert0);
        auto convert1 = std::make_shared<v0::Convert>(mul, ov::element::f32);
        auto result1 = std::make_shared<v0::Result>(convert1);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result0, result1}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, MulShareTransformationRMSWithoutGammaTest) {
    constexpr double epsilon = 1.f;
    constexpr float scale_factor = 8.f;
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, epsilon, ov::element::f16, 1);
        auto scale_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_factor});
        auto mul = std::make_shared<v1::Multiply>(input, scale_const);

        model = std::make_shared<ov::Model>(ov::OutputVector{rms, mul}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::activations_scaling::MulShareTransformation>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 4, 4});
        auto scale_const = v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_factor});
        auto mul = std::make_shared<v1::Multiply>(input, scale_const);
        auto rms =
            std::make_shared<ov::op::internal::RMS>(mul, epsilon * scale_factor * scale_factor, ov::element::f16, 1);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms, mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}
