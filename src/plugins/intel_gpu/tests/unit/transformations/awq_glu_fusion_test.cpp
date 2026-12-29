// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/glu.hpp"
#include "plugin/transformations/swiglu_fusion_with_clamp.hpp"

using namespace ov;
using namespace ov::intel_gpu;

namespace {

// swish(first half) * scale * (second half) of the last dimension
std::shared_ptr<ov::Model> make_awq_glu(int64_t last_dim) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, -1, last_dim});
    auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
    auto lengths = ov::op::v0::Constant::create(element::i64, Shape{2}, {last_dim / 2, last_dim / 2});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(data, axis, lengths);
    auto swish = std::make_shared<ov::op::v4::Swish>(split->output(0));
    auto scale = ov::op::v0::Constant::create(element::f32, Shape{}, {0.5f});
    auto scaled = std::make_shared<ov::op::v1::Multiply>(swish, scale);
    auto result = std::make_shared<ov::op::v1::Multiply>(scaled, split->output(1));
    return std::make_shared<ov::Model>(OutputVector{result}, ParameterVector{data});
}

}  // namespace

TEST_F(TransformationTestsF, AWQGLUFusionHalvesOfFourElements) {
    {
        model = make_awq_glu(8);
        manager.register_pass<AWQGLUFusion>();
    }
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, -1, 8});
        auto glu = std::make_shared<ov::op::internal::GLU>(data, -1, 4, ov::op::internal::GLU::GluType::Swish, 0, element::f32);
        auto scale = ov::op::v0::Constant::create(element::f32, Shape{}, {0.5f});
        auto result = std::make_shared<ov::op::v1::Multiply>(glu, scale);
        model_ref = std::make_shared<ov::Model>(OutputVector{result}, ParameterVector{data});
    }
}

// A GLU stride of 2 means alternating pairs, so two halves of two elements must stay decomposed.
TEST_F(TransformationTestsF, AWQGLUFusionSkipsHalvesOfTwoElements) {
    {
        model = make_awq_glu(4);
        manager.register_pass<AWQGLUFusion>();
    }
    { model_ref = make_awq_glu(4); }
}
