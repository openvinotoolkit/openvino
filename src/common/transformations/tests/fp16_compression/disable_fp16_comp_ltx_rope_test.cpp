// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_ltx_rope.hpp"

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

namespace {

void mark(const ov::NodeVector& nodes) {
    for (const auto& node : nodes) {
        ov::disable_conversion(node, ov::element::f16);
    }
}

// coordinates -> Convert -> Divide -> Unsqueeze -> Multiply(freqs) -> Add -> Transpose -> Reshape -> Sin/Cos, as in
// LTX-Video. The grid path is marked too, the integer coordinates and shape inputs are not.
std::shared_ptr<ov::Model> make_ltx_video_angles(bool with_marks) {
    auto coordinates = std::make_shared<v0::Parameter>(ov::element::i64, ov::Shape{1, 8, 3});
    auto positions = std::make_shared<v0::Convert>(coordinates, ov::element::f32);
    auto divisor = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 3}, {20.f, 32.f, 32.f});
    auto grid = std::make_shared<v1::Divide>(positions, divisor);
    auto unsqueeze = std::make_shared<v0::Unsqueeze>(grid, v0::Constant::create(ov::element::i64, ov::Shape{}, {-1}));
    auto freqs = v0::Constant::create(ov::element::f32, ov::Shape{4}, {3.f, 100.f, 3000.f, 31415.9f});
    auto mul = std::make_shared<v1::Multiply>(unsqueeze, freqs);
    auto offset = v0::Constant::create(ov::element::f32, ov::Shape{4}, {-1.5f, -50.f, -1500.f, -15708.f});
    auto add = std::make_shared<v1::Add>(mul, offset);
    auto transpose = std::make_shared<v1::Transpose>(add, v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2}));
    auto reshape =
        std::make_shared<v1::Reshape>(transpose, v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}), true);
    auto sin = std::make_shared<v0::Sin>(reshape);
    auto cos = std::make_shared<v0::Cos>(reshape);
    if (with_marks) {
        mark({positions, divisor, grid, unsqueeze, freqs, mul, offset, add, transpose, reshape, sin, cos});
    }
    return std::make_shared<ov::Model>(ov::OutputVector{sin, cos}, ov::ParameterVector{coordinates});
}

// (grid * 2 - 1) * freqs -> Reshape -> Sin/Cos, as in LTX-2
std::shared_ptr<ov::Model> make_ltx2_angles(bool with_marks) {
    auto grid = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 1});
    auto two = v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    auto scaled = std::make_shared<v1::Multiply>(grid, two);
    auto minus_one = v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.f});
    auto centered = std::make_shared<v1::Add>(scaled, minus_one);
    auto freqs = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 4}, {3.f, 100.f, 3000.f, 15708.f});
    auto mul = std::make_shared<v1::Multiply>(centered, freqs);
    auto reshape = std::make_shared<v1::Reshape>(mul, v0::Constant::create(ov::element::i64, {2}, {1, 32}), false);
    auto sin = std::make_shared<v0::Sin>(reshape);
    auto cos = std::make_shared<v0::Cos>(reshape);
    if (with_marks) {
        mark({two, scaled, minus_one, centered, freqs, mul, reshape, sin, cos});
    }
    return std::make_shared<ov::Model>(ov::OutputVector{sin, cos}, ov::ParameterVector{grid});
}

}  // namespace

TEST_F(TransformationTestsF, DisableFP16CompForLtxVideoRopeMarksAnglesAndGrid) {
    model = make_ltx_video_angles(false);
    manager.register_pass<ov::pass::DisableFP16CompForLtxVideoRopePattern>();
    model_ref = make_ltx_video_angles(true);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
}

TEST_F(TransformationTestsF, DisableFP16CompForLtxVideoRopeMarksLtx2Angles) {
    model = make_ltx2_angles(false);
    manager.register_pass<ov::pass::DisableFP16CompForLtxVideoRopePattern>();
    model_ref = make_ltx2_angles(true);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
}

// angles computed from activations are left to the other precision rules
TEST_F(TransformationTestsF, DisableFP16CompForLtxVideoRopeSkipsActivations) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 4});
    auto weights = v0::Constant::create(ov::element::f32, ov::Shape{4, 4}, std::vector<float>(16, 1.f));
    auto matmul = std::make_shared<v0::MatMul>(x, weights);
    auto mul = std::make_shared<v1::Multiply>(matmul, v0::Constant::create(ov::element::f32, ov::Shape{}, {1000.f}));
    auto sin = std::make_shared<v0::Sin>(mul);
    model = std::make_shared<ov::Model>(ov::OutputVector{sin}, ov::ParameterVector{x});
    manager.register_pass<ov::pass::DisableFP16CompForLtxVideoRopePattern>();
    comparator.enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
}

TEST_F(TransformationTestsF, DisableFP16CompForLtxVideoRopeSkipsUnrelatedSinCos) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 8});
    model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v0::Sin>(x)}, ov::ParameterVector{x});
    manager.register_pass<ov::pass::DisableFP16CompForLtxVideoRopePattern>();
    comparator.enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
}
