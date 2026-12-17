// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/scaled_glu_fusion.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/swiglu_with_clamp.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"

using namespace ov;
using namespace testing;
using namespace ov::intel_gpu;
using GluType = ov::op::internal::GLU::GluType;

namespace {

enum class Act { Swish, GeluErf, GeluTanh };

// data -> VariadicSplit -> Multiply(split[gate_idx], scale) -> act -> Multiply(act, split[1 - gate_idx])
std::shared_ptr<ov::Model> make_scaled_glu(const PartialShape& shape,
                                           size_t gate_idx,
                                           const std::shared_ptr<ov::Node>& scale,
                                           Act act = Act::Swish,
                                           bool scale_up_branch = false) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, shape);
    const auto last = shape[shape.size() - 1].get_length();
    auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
    auto lengths = ov::op::v0::Constant::create(element::i64, Shape{2}, {last / 2, last / 2});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(data, axis, lengths);
    auto gate = std::make_shared<ov::op::v1::Multiply>(split->output(gate_idx), scale);
    std::shared_ptr<ov::Node> activation;
    if (act == Act::Swish) {
        activation = std::make_shared<ov::op::v4::Swish>(gate);
    } else {
        activation = std::make_shared<ov::op::v7::Gelu>(gate, act == Act::GeluErf ? ov::op::GeluApproximationMode::ERF : ov::op::GeluApproximationMode::TANH);
    }
    ov::Output<ov::Node> up = split->output(1 - gate_idx);
    if (scale_up_branch) {
        up = std::make_shared<ov::op::v1::Multiply>(up, scale);
    }
    auto mul = std::make_shared<ov::op::v1::Multiply>(activation, up);
    return std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(mul)}, ParameterVector{data});
}

// data -> VariadicSplit(lengths) -> Multiply(split[gate_out], 4) -> Swish -> Multiply(act, split[up_out]); the other
// split outputs are model outputs.
std::shared_ptr<ov::Model> make_scaled_glu_split(const PartialShape& shape, const std::vector<int64_t>& lengths, size_t gate_out, size_t up_out) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, shape);
    auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
    auto split_lengths = ov::op::v0::Constant::create(element::i64, Shape{lengths.size()}, lengths);
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(data, axis, split_lengths);
    auto gate = std::make_shared<ov::op::v1::Multiply>(split->output(gate_out), ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}));
    auto mul = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), split->output(up_out));
    ResultVector results{std::make_shared<ov::op::v0::Result>(mul)};
    for (size_t i = 0; i < split->get_output_size(); ++i) {
        if (i != gate_out && i != up_out) {
            results.push_back(std::make_shared<ov::op::v0::Result>(split->output(i)));
        }
    }
    return std::make_shared<ov::Model>(results, ParameterVector{data});
}

std::shared_ptr<ov::Model> make_ref(const PartialShape& shape, size_t gate_idx, float scale, GluType glu_type = GluType::Swish) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, shape);
    const auto last = shape[shape.size() - 1].get_length();
    auto glu = std::make_shared<ov::intel_gpu::op::SwiGluWithClamp>(data,
                                                                    static_cast<int64_t>(shape.size()) - 1,
                                                                    last / 2,
                                                                    glu_type,
                                                                    gate_idx,
                                                                    std::numeric_limits<float>::lowest(),
                                                                    std::numeric_limits<float>::max(),
                                                                    1.0F,
                                                                    0.0F,
                                                                    element::f16,
                                                                    scale);
    return std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(glu)}, ParameterVector{data});
}

std::shared_ptr<ov::intel_gpu::op::SwiGluWithClamp> find_glu(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ops()) {
        if (auto glu = ov::as_type_ptr<ov::intel_gpu::op::SwiGluWithClamp>(op)) {
            return glu;
        }
    }
    return nullptr;
}

}  // namespace

TEST_F(TransformationTestsF, ScaledGLUFusion_GateFirst) {
    const PartialShape shape{-1, -1, 8192};
    model = make_scaled_glu(shape, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}));
    manager.register_pass<ScaledGLUFusion>();
    model_ref = make_ref(shape, 0, 4.0F);
}

TEST_F(TransformationTestsF, ScaledGLUFusion_GateSecond) {
    const PartialShape shape{1, -1, 512};
    model = make_scaled_glu(shape, 1, ov::op::v0::Constant::create(element::f16, Shape{1, 1, 1}, {8.0F}));
    manager.register_pass<ScaledGLUFusion>();
    model_ref = make_ref(shape, 1, 8.0F);
}

TEST_F(TransformationTestsF, ScaledGLUFusion_Gelu) {
    const PartialShape shape{-1, 256};
    model = make_scaled_glu(shape, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}), Act::GeluTanh);
    manager.register_pass<ScaledGLUFusion>();
    model_ref = make_ref(shape, 0, 4.0F, GluType::Gelu_Tanh);
}

// The comparator does not check SwiGluWithClamp attributes, so check the fused op directly.
TEST(ScaledGLUFusionTest, SetsScaleFactorAndGateIndex) {
    auto model = make_scaled_glu(PartialShape{-1, -1, 8192}, 1, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}));
    ov::pass::Manager manager;
    manager.register_pass<ScaledGLUFusion>();
    manager.run_passes(model);

    const auto glu = find_glu(model);
    ASSERT_NE(glu, nullptr);
    EXPECT_FLOAT_EQ(glu->get_scale_factor(), 4.0F);
    EXPECT_EQ(glu->get_gate_idx(), 1u);
    EXPECT_EQ(glu->get_glu_stride(), 4096);
    EXPECT_EQ(glu->get_glu_type(), GluType::Swish);
    EXPECT_FLOAT_EQ(glu->get_swiglu_beta(), 1.0F);
    EXPECT_FLOAT_EQ(glu->get_up_add_val(), 0.0F);
    EXPECT_EQ(glu->get_output_partial_shape(0), (PartialShape{-1, -1, 4096}));
}

// The swiglu kernel applies only a positive scalar scale.
TEST_F(TransformationTestsF, ScaledGLUFusion_NegativeScale) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {-4.0F}));
    manager.register_pass<ScaledGLUFusion>();
}

TEST_F(TransformationTestsF, ScaledGLUFusion_PerChannelScale) {
    model = make_scaled_glu(PartialShape{-1, -1, 8}, 0, ov::op::v0::Constant::create(element::f16, Shape{4}, {1.0F, 2.0F, 3.0F, 4.0F}));
    manager.register_pass<ScaledGLUFusion>();
}

// A single-element scale of rank 4 broadcasts the rank-3 result to rank 4, so the swiglu would get another output shape.
TEST_F(TransformationTestsF, ScaledGLUFusion_ScaleOfHigherRank) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f16, Shape{1, 1, 1, 1}, {4.0F}));
    manager.register_pass<ScaledGLUFusion>();
}

// act(s * gate) * (s * up) is the kernel result times s, so it is not fused.
TEST_F(TransformationTestsF, ScaledGLUFusion_ScaledUpBranch) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}), Act::Swish, true);
    manager.register_pass<ScaledGLUFusion>();
}

// A half of 2 would select the alternating layout of the swiglu kernel.
TEST_F(TransformationTestsF, ScaledGLUFusion_HalfOfTwo) {
    model = make_scaled_glu(PartialShape{-1, -1, 4}, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}));
    manager.register_pass<ScaledGLUFusion>();
}

// The first split length is half of the last dimension, but gate and up are the two quarters of a 3-output split, not
// the two halves that the swiglu kernel reads.
TEST_F(TransformationTestsF, ScaledGLUFusion_ThreeOutputSplit) {
    model = make_scaled_glu_split(PartialShape{-1, -1, 16}, {8, 4, 4}, 1, 2);
    manager.register_pass<ScaledGLUFusion>();
}

// An odd last dimension has no two equal halves: here the 1-wide gate is broadcast against the 2-wide up.
TEST_F(TransformationTestsF, ScaledGLUFusion_OddLastDimension) {
    model = make_scaled_glu_split(PartialShape{-1, -1, 3}, {1, 2}, 0, 1);
    manager.register_pass<ScaledGLUFusion>();
}
