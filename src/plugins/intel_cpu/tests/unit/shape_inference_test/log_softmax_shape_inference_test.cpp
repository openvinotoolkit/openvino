// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/log_softmax.hpp"
#include "openvino/op/parameter.hpp"
#include "shape_inference/shape_inference.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils.hpp"

using namespace ov;
using namespace ov::intel_cpu;

class LogSoftmaxStaticShapeInferenceTest : public OpStaticShapeInferenceTest<op::v5::LogSoftmax> {};

TEST_F(LogSoftmaxStaticShapeInferenceTest, static_rank) {
    const auto data = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1});
    const auto op = this->make_op(data, -1);

    const auto shape_infer = make_shape_inference(op);
    EXPECT_EQ(shape_infer->get_port_mask(), util::bit::mask());

    const auto result = shape_infer->infer({StaticShape{2, 4, 8}}, {});
    ASSERT_EQ(result.status, ShapeInferStatus::success);
    ASSERT_EQ(result.dims, (StaticShapeVector{{2, 4, 8}}));
}

TEST_F(LogSoftmaxStaticShapeInferenceTest, dynamic_rank) {
    const auto data = std::make_shared<op::v0::Parameter>(element::f32, PartialShape::dynamic());
    const auto op = this->make_op(data, 1);

    const auto shape_infer = make_shape_inference(op);
    EXPECT_EQ(shape_infer->get_port_mask(), util::bit::mask());

    const auto result = shape_infer->infer({StaticShape{1, 3, 16, 16}}, {});
    ASSERT_EQ(result.status, ShapeInferStatus::success);
    ASSERT_EQ(result.dims, (StaticShapeVector{{1, 3, 16, 16}}));
}
