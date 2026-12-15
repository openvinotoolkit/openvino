// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/log_softmax.hpp"
#include "openvino/op/parameter.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils.hpp"

using namespace ov::intel_cpu;
using ov::op::v0::Parameter;

struct LogSoftmaxTestParams {
    StaticShapeVector static_input_shapes;
    StaticShapeVector expected_output_shapes;
};

class LogSoftmaxStaticShapeInferenceTest : public OpStaticShapeInferenceTest<ov::op::v5::LogSoftmax> {
protected:
    void SetUp() override {
        auto data = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape::dynamic());
        op = make_op(data, -1);
    }
};

class LogSoftmaxStaticTestSuite : public LogSoftmaxStaticShapeInferenceTest,
                                  public ::testing::WithParamInterface<LogSoftmaxTestParams> {};

TEST_P(LogSoftmaxStaticTestSuite, log_softmax_static_shape_inference) {
    const auto& [static_input_shapes, expected_output_shapes] = GetParam();
    const auto shape_infer = make_shape_inference(op);
    EXPECT_EQ(shape_infer->get_port_mask(), util::bit::mask());
    const auto result = shape_infer->infer(static_input_shapes, {});
    ASSERT_EQ(result.status, ShapeInferStatus::success);
    ASSERT_EQ(result.dims, expected_output_shapes);
}

INSTANTIATE_TEST_SUITE_P(CpuShapeInfer,
                         LogSoftmaxStaticTestSuite,
                         ::testing::Values(LogSoftmaxTestParams{{{2, 4, 8}}, {{2, 4, 8}}},
                                           LogSoftmaxTestParams{{{1, 3, 16, 16}}, {{1, 3, 16, 16}}}),
                         PrintToStringParamName());
