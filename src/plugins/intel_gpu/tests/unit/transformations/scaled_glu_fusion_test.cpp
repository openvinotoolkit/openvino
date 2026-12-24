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
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/common_optimizations/shared_ops_optimization.hpp"

using namespace ov;
using namespace testing;
using namespace ov::intel_gpu;
using GluType = ov::op::internal::GLU::GluType;

namespace {

enum class Act { Swish, GeluErf, GeluTanh };

// data -> VariadicSplit -> Multiply(split[gate_idx], scale) -> act -> Multiply(act, split[1 - gate_idx]). The data has
// the element type of the scale.
std::shared_ptr<ov::Model> make_scaled_glu(const PartialShape& shape,
                                           size_t gate_idx,
                                           const std::shared_ptr<ov::Node>& scale,
                                           Act act = Act::Swish,
                                           bool scale_up_branch = false) {
    auto data = std::make_shared<ov::op::v0::Parameter>(scale->get_output_element_type(0), shape);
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

// The SwiGluWithClamp that ScaledGLUFusion makes of the last axis of the data.
std::shared_ptr<ov::Node> make_glu(const ov::Output<ov::Node>& data, size_t gate_idx, float scale, GluType glu_type = GluType::Swish) {
    const auto& shape = data.get_partial_shape();
    const auto last = shape[shape.size() - 1].get_length();
    return std::make_shared<ov::intel_gpu::op::SwiGluWithClamp>(data,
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
}

std::shared_ptr<ov::Model> make_ref(const PartialShape& shape, size_t gate_idx, float scale, GluType glu_type = GluType::Swish) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, shape);
    auto glu = make_glu(data, gate_idx, scale, glu_type);
    return std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(glu)}, ParameterVector{data});
}

}  // namespace

// Compares the attributes of the fused SwiGluWithClamp (gate_idx, glu_stride, scale_factor, ...) with model_ref.
class ScaledGLUFusionTest : public TransformationTestsF {
public:
    ScaledGLUFusionTest() {
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ScaledGLUFusion>();
    }
};

TEST_F(ScaledGLUFusionTest, GateFirst) {
    const PartialShape shape{-1, -1, 8192};
    model = make_scaled_glu(shape, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}));
    model_ref = make_ref(shape, 0, 4.0F);
}

TEST_F(ScaledGLUFusionTest, GateSecond) {
    const PartialShape shape{1, -1, 512};
    model = make_scaled_glu(shape, 1, ov::op::v0::Constant::create(element::f16, Shape{1, 1, 1}, {8.0F}));
    model_ref = make_ref(shape, 1, 8.0F);
}

// GluType::Gelu is the erf form of Gelu, as in ov::pass::GLUFusion.
TEST_F(ScaledGLUFusionTest, GeluErf) {
    const PartialShape shape{-1, 256};
    model = make_scaled_glu(shape, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}), Act::GeluErf);
    model_ref = make_ref(shape, 0, 4.0F, GluType::Gelu);
}

TEST_F(ScaledGLUFusionTest, GeluTanh) {
    const PartialShape shape{-1, 256};
    model = make_scaled_glu(shape, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}), Act::GeluTanh);
    model_ref = make_ref(shape, 0, 4.0F, GluType::Gelu_Tanh);
}

// The swiglu kernels compute scale * up in FP32, which f32 data kept in an f16 model may overflow, e.g. 4 * 1e38.
TEST_F(ScaledGLUFusionTest, F32Data) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f32, Shape{}, {4.0F}));
}

// A TypeRelaxed Multiply can scale f16 data by an f32 scale, e.g. 1e38, whose FP32 product with up in the swiglu kernels
// overflows.
TEST_F(ScaledGLUFusionTest, F32ScaleTypeRelaxed) {
    // The attributes comparator reports the TypeVector attributes of TypeRelaxed nodes as an error even for equal nodes.
    comparator.disable(FunctionsComparator::CmpValues::ATTRIBUTES);
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 8192});
    auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
    auto lengths = ov::op::v0::Constant::create(element::i64, Shape{2}, {4096, 4096});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(data, axis, lengths);
    auto scale = ov::op::v0::Constant::create(element::f32, Shape{}, {1e38F});
    auto gate = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(std::vector<element::Type>{element::f16, element::f16},
                                                                            std::vector<element::Type>{element::f16},
                                                                            split->output(0),
                                                                            ov::op::TemporaryReplaceOutputType(scale, element::f16).get());
    auto mul = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), split->output(1));
    model = std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(mul)}, ParameterVector{data});
}

// The swiglu kernel applies only a positive scalar scale.
TEST_F(ScaledGLUFusionTest, NegativeScale) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {-4.0F}));
}

TEST_F(ScaledGLUFusionTest, PerChannelScale) {
    model = make_scaled_glu(PartialShape{-1, -1, 8}, 0, ov::op::v0::Constant::create(element::f16, Shape{4}, {1.0F, 2.0F, 3.0F, 4.0F}));
}

// A single-element scale of rank 4 broadcasts the rank-3 result to rank 4, so the swiglu would get another output shape.
TEST_F(ScaledGLUFusionTest, ScaleOfHigherRank) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f16, Shape{1, 1, 1, 1}, {4.0F}));
}

// act(s * gate) * (s * up) is the kernel result times s, so it is not fused.
TEST_F(ScaledGLUFusionTest, ScaledUpBranch) {
    model = make_scaled_glu(PartialShape{-1, -1, 8192}, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}), Act::Swish, true);
}

// A half of 2 would select the alternating layout of the swiglu kernel.
TEST_F(ScaledGLUFusionTest, HalfOfTwo) {
    model = make_scaled_glu(PartialShape{-1, -1, 4}, 0, ov::op::v0::Constant::create(element::f16, Shape{}, {4.0F}));
}

// The first split length is half of the last dimension, but gate and up are the two quarters of a 3-output split, not
// the two halves that the swiglu kernel reads.
TEST_F(ScaledGLUFusionTest, ThreeOutputSplit) {
    model = make_scaled_glu_split(PartialShape{-1, -1, 16}, {8, 4, 4}, 1, 2);
}

// An odd last dimension has no two equal halves: here the 1-wide gate is broadcast against the 2-wide up.
TEST_F(ScaledGLUFusionTest, OddLastDimension) {
    model = make_scaled_glu_split(PartialShape{-1, -1, 3}, {1, 2}, 0, 1);
}

// SharedOpOptimization, which runs after ScaledGLUFusion, merges the equal consumers of one output unless they feed a
// Result. Two SwiGluWithClamp that differ only in scale_factor compute different results, so both stay. A merge keeps
// the node types and shapes, so the consumer counts show it.
TEST_F(TransformationTestsF, SharedOpOptimization_SwiGluWithClampDifferentScaleFactor_NoMerge) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 8192});
    auto add = std::make_shared<ov::op::v1::Add>(make_glu(data, 0, 4.0F), make_glu(data, 0, 8.0F));
    model = std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(add)}, ParameterVector{data});
    manager.register_pass<ov::pass::SharedOpOptimization>();
    comparator.enable(FunctionsComparator::CmpValues::CONSUMERS_COUNT);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}
