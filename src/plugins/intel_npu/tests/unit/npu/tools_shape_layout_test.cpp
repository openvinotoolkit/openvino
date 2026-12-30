// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "tools_helpers.hpp"

namespace {

struct ShapeLayoutCase {
    std::string shape;
    ov::PartialShape expectedExternalShape;
    ov::PartialShape expectedInternalShape;
};

// Mirrors single-image-test with "--il NCHW --iml NHWC --shape <shape>".
void checkShapeIsInterpretedInUserLayout(const ShapeLayoutCase& testCase) {
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
    parameter->output(0).set_names({"input"});
    auto relu = std::make_shared<ov::op::v0::Relu>(parameter);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter});

    ov::preprocess::PrePostProcessor ppp(model);
    ppp.input(0).tensor().set_layout(ov::Layout("NCHW"));
    ppp.input(0).model().set_layout(ov::Layout("NHWC"));

    std::string shape = testCase.shape;
    model = buildPreprocessingAndReshape(ppp, shape, 1, "NPU");

    ASSERT_EQ(model->inputs().size(), 1u);
    EXPECT_EQ(model->input(0).get_partial_shape(), testCase.expectedExternalShape);
    EXPECT_EQ(model->get_parameters().front()->get_layout(), ov::Layout("NCHW"));
    EXPECT_EQ(relu->get_input_partial_shape(0), testCase.expectedInternalShape);
}

TEST(ToolsShapeLayoutTests, StaticShapeIsInterpretedInUserLayout) {
    checkShapeIsInterpretedInUserLayout({"[1,3,224,224]", {1, 3, 224, 224}, {1, 224, 224, 3}});
}

TEST(ToolsShapeLayoutTests, BoundedShapeIsInterpretedInUserLayout) {
    checkShapeIsInterpretedInUserLayout(
        {"[1,1,10..2160,10..3840]", {1, 1, {10, 2160}, {10, 3840}}, {1, {10, 2160}, {10, 3840}, 1}});
}

}  // namespace
