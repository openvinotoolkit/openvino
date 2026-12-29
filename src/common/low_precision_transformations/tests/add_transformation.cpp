// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "low_precision/add.hpp"
#include <memory>
#include <sstream>
#include <string>
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"
#include <utility>

#include "common_test_utils/ov_test_utils.hpp"
#include "layer_transformation.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "ov_lpt_models/add.hpp"
#include "ov_lpt_models/common/dequantization_operations.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "simple_low_precision_transformer.hpp"

namespace {
using namespace testing;
using namespace ov;
using namespace ov::pass;
using namespace ov::builder::subgraph;

class AddTransformationTestValues {
public:
    class Actual {
    public:
        ov::element::Type precision1;
        ov::builder::subgraph::DequantizationOperations dequantization1;
        ov::element::Type precision2;
        ov::builder::subgraph::DequantizationOperations dequantization2;
        std::vector<float> constValues;
    };

    class Expected {
    public:
        ov::element::Type precision1;
        ov::builder::subgraph::DequantizationOperations dequantization1;
        ov::element::Type precision2;
        ov::builder::subgraph::DequantizationOperations dequantization2;
        ov::builder::subgraph::DequantizationOperations dequantizationAfter;
        std::vector<float> constValues;
        std::string operationType;
        // shape of the constant after the transformation; dynamic rank means the shape of the original constant
        ov::PartialShape constShape = ov::PartialShape::dynamic();

        Expected() = default;

        Expected(const ov::element::Type& precision1,
                 ov::builder::subgraph::DequantizationOperations dequantization1,
                 const ov::element::Type& precision2,
                 ov::builder::subgraph::DequantizationOperations dequantization2,
                 ov::builder::subgraph::DequantizationOperations dequantizationAfter,
                 std::vector<float> constValues,
                 std::string operationType = "Add",
                 ov::PartialShape constShape = ov::PartialShape::dynamic())
            : precision1(precision1),
              dequantization1(std::move(dequantization1)),
              precision2(precision2),
              dequantization2(std::move(dequantization2)),
              dequantizationAfter(std::move(dequantizationAfter)),
              constValues(std::move(constValues)),
              operationType(std::move(operationType)),
              constShape(std::move(constShape)) {}
    };

    bool broadcast;
    int constInput;
    TestTransformationParams params;
    Actual actual;
    Expected expected;
    std::string additionalLayer;
    std::string postops_configuration;
};

typedef std::tuple<ov::element::Type,
                   std::pair<ov::PartialShape, ov::PartialShape>,  // PShapes for each input
                   AddTransformationTestValues>
    AddTransformationParams;

class AddTransformation : public LayerTransformation, public testing::WithParamInterface<AddTransformationParams> {
public:
    void SetUp() override {
        const ov::element::Type precision = std::get<0>(GetParam());
        const auto inputShapes = std::get<1>(GetParam());
        const AddTransformationTestValues& testValues = std::get<2>(GetParam());

        actualFunction = AddFunction::getOriginal(precision,
                                                  inputShapes.first,
                                                  inputShapes.second,
                                                  testValues.broadcast,
                                                  testValues.actual.precision1,
                                                  testValues.actual.dequantization1,
                                                  testValues.actual.precision2,
                                                  testValues.actual.dequantization2,
                                                  testValues.constInput,
                                                  testValues.actual.constValues,
                                                  testValues.additionalLayer,
                                                  testValues.postops_configuration);

        SimpleLowPrecisionTransformer transform;
        transform.add<ov::pass::low_precision::AddTransformation, ov::op::v1::Add>(testValues.params);
        transform.transform(actualFunction);

        auto inputShape1Ref = inputShapes.first;
        auto inputShape2Ref = inputShapes.second;
        if (testValues.constInput == 0) {
            std::swap(inputShape1Ref, inputShape2Ref);
        }
        if (testValues.expected.constShape.rank().is_static()) {
            inputShape2Ref = testValues.expected.constShape;
        }

        referenceFunction = AddFunction::getReference(precision,
                                                      inputShape1Ref,
                                                      inputShape2Ref,
                                                      testValues.broadcast,
                                                      testValues.expected.precision1,
                                                      testValues.expected.dequantization1,
                                                      testValues.expected.precision2,
                                                      testValues.expected.dequantization2,
                                                      testValues.expected.dequantizationAfter,
                                                      // Constant operations after transformations are on 1 input only
                                                      testValues.constInput == -1 ? -1 : 1,
                                                      testValues.expected.constValues,
                                                      testValues.additionalLayer,
                                                      testValues.expected.operationType,
                                                      testValues.postops_configuration);
    }

    static std::string getTestCaseName(testing::TestParamInfo<AddTransformationParams> obj) {
        const element::Type precision = std::get<0>(obj.param);
        const auto inputShapes = std::get<1>(obj.param);
        const AddTransformationTestValues testValues = std::get<2>(obj.param);

        std::ostringstream result;
        result << precision << "_" << inputShapes.first << "_" << inputShapes.second << "_" << testValues.broadcast
               << "_" << testValues.actual.precision1 << "_" << testValues.actual.dequantization1 << "_"
               << testValues.actual.precision2 << "_" << testValues.actual.dequantization2 << "_"
               << testValues.constInput << "_" << testValues.actual.constValues << "_" << testValues.additionalLayer
               << "_" << testValues.postops_configuration << "_"
               << (testValues.params.updatePrecisions ? "true" : "false");
        return result.str();
    }
};

TEST_P(AddTransformation, CompareFunctions) {
    actualFunction->validate_nodes_and_infer_types();
    auto res = compare_functions(actualFunction, referenceFunction, true, true, false);
    ASSERT_TRUE(res.first) << res.second;

    ASSERT_TRUE(LayerTransformation::allNamesAreUnique(actualFunction)) << "Not all names are unique";
}

const std::vector<ov::element::Type> netPrecision = {element::f32, element::f16};

namespace testValues1 {
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes4D = {
    {{1, 4, 16, 16}, {1, 4, 16, 16}},
    {{Dimension::dynamic(), 4, Dimension::dynamic(), Dimension::dynamic()},
     {Dimension::dynamic(), 4, Dimension::dynamic(), Dimension::dynamic()}},
};

const std::vector<AddTransformationTestValues> testValuesWithoutConstantBranches = {
    // Multiply with zero on the first branch
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::f32, {}, ov::element::u8, {{ov::element::f32}, {7.f}, {{1.f, 0.f, 2.f, 3.f}}}, {}},
     {ov::element::f32, {}, ov::element::u8, {{ov::element::f32}, {7.f}, {{1.f, 0.f, 2.f, 3.f}}}, {}, {}},
     ""},
    // Multiply with zero on the second branch
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {{ov::element::f32}, {7.f}, {{1.f, 0.f, 2.f, 3.f}}}, ov::element::f32, {}, {}},
     {ov::element::u8, {{ov::element::f32}, {7.f}, {{1.f, 0.f, 2.f, 3.f}}}, ov::element::f32, {}, {}, {}},
     ""},

    // Actual:
    //
    // Parameter           Parameter
    //   |U8                 |U8
    //   |                   |
    // Convert Constant    Convert  Constant
    //  \FP32  /FP32        \FP32   /FP32
    //   \    /              \     /
    //  Subtract  Constant  Subtract  Constant
    //     \FP32   /FP32       \FP32  /FP32
    //      \     /             \    /
    //      Multiply           Multiply
    //             \FP32      /FP32
    //              \        /
    //                 Add
    // Transformed:
    //
    // Parameter
    //   |U8
    //   |
    // Convert  Constant
    //   \FP32   /FP32
    //    \     /
    //   Subtract    Constant
    //      \FP32    /FP32
    //       \      /
    //      Multiply   Parameter
    //          \FP32  /U8
    //           \    /
    //            Add
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {8.5f}, {2.f}},
      ov::element::u8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},

    // Actual:
    //
    // Parameter Constant Parameter Constant
    //  |U8      |U8        |U8      |U8
    //  |        |          |        |
    // Convert Convert    Convert  Convert
    //  \FP32  /FP32        \FP32   /FP32
    //   \    /              \     /
    //  Subtract  Constant  Subtract  Constant
    //     \FP32   /FP32       \FP32  /FP32
    //      \     /             \    /
    //      Multiply           Multiply
    //             \FP32      /FP32
    //              \        /
    //                 Add
    // Transformed:
    //
    // Parameter
    //   |U8
    //   |
    // Convert  Constant
    //   \FP32   /FP32
    //    \     /
    //   Subtract    Constant
    //      \FP32    /FP32
    //       \      /
    //      Multiply   Parameter
    //          \FP32  /U8
    //           \    /
    //            Add
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {{7.f}, ov::element::f32, {}, false, 1, ov::element::u8, true}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {{3.f}, ov::element::f32, {}, false, 1, ov::element::u8, true}, {5.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {8.5f}, {2.f}},
      ov::element::u8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {2.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {}, {5.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {2.f}, {2.f}},
      ov::element::u8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {}, {5.f}},
      {}},
     {ov::element::u8, {{ov::element::f32}, {}, {2.f}}, ov::element::u8, {{}, {}, {}}, {{}, {}, {5.f}}, {}},
     ""},
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {2.f}, {}},
      ov::element::u8,
      {{ov::element::f32}, {}, {5.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {2.f}, {0.2f}},
      ov::element::u8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {2.f}, {}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {17.f}, {0.2f}},
      ov::element::u8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},

    // I8 + broadcast

    {true,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::i8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::i8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::i8,
      {{ov::element::f32}, {8.5f}, {2.f}},
      ov::element::i8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    {true,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::i8,
      {{ov::element::f32}, {2.f}, {10.f}},
      ov::element::i8,
      {{ov::element::f32}, {}, {5.f}},
      {}},
     {ov::element::i8,
      {{ov::element::f32}, {2.f}, {2.f}},
      ov::element::i8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    {true,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::i8,
      {{ov::element::f32}, {}, {10.f}},
      ov::element::i8,
      {{ov::element::f32}, {}, {5.f}},
      {}},
     {ov::element::i8, {{ov::element::f32}, {}, {2.f}}, ov::element::i8, {{}, {}, {}}, {{}, {}, {5.f}}, {}},
     ""},
    {true,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::i8,
      {{ov::element::f32}, {2.f}, {}},
      ov::element::i8,
      {{ov::element::f32}, {}, {5.f}},
      {}},
     {ov::element::i8,
      {{ov::element::f32}, {2.f}, {0.2f}},
      ov::element::i8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    {true,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::i8,
      {{ov::element::f32}, {2.f}, {}},
      ov::element::i8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::i8,
      {{ov::element::f32}, {17.f}, {0.2f}},
      ov::element::i8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     ""},
    // Multiply with the value that mustn't be transformed (to avoid infinite values in multiply constant)
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {1.f}, {std::numeric_limits<float>::max()}},
      ov::element::u8,
      {{ov::element::f32}, {}, {0.009f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {1.f}, {std::numeric_limits<float>::max()}},
      ov::element::u8,
      {{ov::element::f32}, {}, {0.009f}},
      {{}, {}, {}},
      {}},
     ""},
    // Subtract with the value that mustn't be transformed (to avoid infinite values in multiply constant)
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {}, {0.009f}},
      ov::element::u8,
      {{ov::element::f32}, {std::numeric_limits<float>::max()}, {2.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {}, {0.009f}},
      ov::element::u8,
      {{ov::element::f32}, {std::numeric_limits<float>::max()}, {2.f}},
      {{}, {}, {}},
      {}},
     ""},

    // convolution before FQ (choose that branch)
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {17.f}, {0.5f}},
      {{}, {}, {10.f}},
      {}},
     "convolution"},
    // convolution before FQ
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {17.f}, {0.5f}},
      {{}, {}, {10.f}},
      {}},
     "convolution",
     "bias_on_zero_input"},
    // convolution with multiple consumers before FQ ( FP32 on other branch due to possible quantize fusing )
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::u8,
      {{ov::element::f32}, {8.5f}, {2.f}},
      ov::element::u8,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {}},
     "convolution_multiconsumers"},
    // group convolution before FQ (choose that branch)
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {17.f}, {0.5f}},
      {{}, {}, {10.f}},
      {}},
     "group_convolution"},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes4D),
                                            ::testing::ValuesIn(testValuesWithoutConstantBranches)),
                         AddTransformation::getTestCaseName);
}  // namespace testValues1

namespace testValues2 {
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes4D = {
    {{1, 4, 16, 16}, {1, 4, 16, 16}},
    {{1, 4, 16, 16}, {Dimension::dynamic(), 4, Dimension::dynamic(), Dimension::dynamic()}},
};

const std::vector<AddTransformationTestValues> testValuesWithFirstConstantBranch{
    // Actual:
    //
    // Constant Constant   Parameter
    //  |U8      |U8        |U8
    //  |        |          |
    // Convert Convert    Convert  Constant
    //  \FP32  /FP32        \FP32   /FP32
    //   \    /              \     /
    //  Subtract  Constant  Subtract  Constant
    //     \FP32   /FP32       \FP32  /FP32
    //      \     /             \    /
    //      Multiply           Multiply
    //             \FP32      /FP32
    //              \        /
    //                 Add
    // Transformed:
    //
    // Parameter
    //   |U8
    //   |
    // Convert  Constant
    //   \FP32   /FP32
    //    \     /
    //   Subtract    Constant
    //      \FP32    /FP32
    //       \      /
    //      Multiply
    {false,
     0,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {{7.f}, ov::element::f32, {}, false, 1, ov::element::u8, true}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {3.f}, {5.f}},
      {10.f}},
     {ov::element::u8,
      {{ov::element::f32}, {}, {}},
      ov::element::u8,
      {},
      {{}, {}, {5.f}},
      {-3.f},
      "Subtract"},
     ""}};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes4D),
                                            ::testing::ValuesIn(testValuesWithFirstConstantBranch)),
                         AddTransformation::getTestCaseName);
}  // namespace testValues2

namespace testValues3 {
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes4D = {
    {{1, 4, 16, 16}, {1, 4, 16, 16}},
    {{Dimension::dynamic(), 4, Dimension::dynamic(), Dimension::dynamic()}, {1, 4, 16, 16}},
};

const std::vector<AddTransformationTestValues> testValuesWithSecondConstantBranch = {
    // Actual:
    //
    // Parameter          Parameter Constant
    //  |U8                 |U8      |U8
    //  |                   |        |
    // Convert Constant    Convert  Convert
    //  \FP32  /FP32        \FP32   /FP32
    //   \    /              \     /
    //  Subtract  Constant  Subtract  Constant
    //     \FP32   /FP32       \FP32  /FP32
    //      \     /             \    /
    //      Multiply           Multiply
    //             \FP32      /FP32
    //              \        /
    //                 Add
    // Transformed:
    //
    // Parameter
    //   |U8
    //   |
    // Convert  Constant
    //   \FP32   /FP32
    //    \     /
    //   Subtract    Constant
    //      \FP32    /FP32
    //       \      /
    //      Multiply
    {false,
     1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {7.f}, {10.f}},
      ov::element::u8,
      {{ov::element::f32}, {{3.f}, ov::element::f32, {}, false, 1, ov::element::u8, true}, {5.f}},
      {10.f}},
     {ov::element::u8,
      {{ov::element::f32}, {}, {}},
      ov::element::u8,
      {},
      {{}, {}, {10.f}},
      {3.5f},
      "Subtract"},
     ""},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes4D),
                                            ::testing::ValuesIn(testValuesWithSecondConstantBranch)),
                         AddTransformation::getTestCaseName);
}  // namespace testValues3

namespace spatialDimensions {
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes4D = {
    {{1, 2, 2, 2}, {1, 2, 2, 2}},
};

const std::vector<AddTransformationTestValues> specialTestValues = {
    // constant input: Add -> Subtract
    {false,
     1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::i8,
      {{ov::element::f32}, {}, {5.f}},
      ov::element::i8,
      {{}, {}, {}},
      {10.f, 5.f, 2.f, 4.f, 3.f, 12.f, 8.f, 14.f}},
     {ov::element::i8,
      {{ov::element::f32}, {}, {}},
      ov::element::f32,
      {{}, {}, {}},
      {{}, {}, {5.f}},
      {-2.f, -1.f, -0.4f, -0.8f, -0.6f, -2.4f, -1.6f, -2.8f},
      "Subtract"},
     ""},

    // constant input: Add -> Subtract
    {
        false,
        0,
        LayerTransformation::createParamsU8I8(),
        {ov::element::i8,
         {{}, {}, {}},
         ov::element::i8,
         {{ov::element::f32}, {}, {5.f}},
         {10.f, 5.f, 2.f, 4.f, 3.f, 12.f, 8.f, 14.f}},
        {ov::element::i8,
         {{ov::element::f32}, {}, {}},
         ov::element::f32,
         {{}, {}, {}},

         {{}, {}, {5.f}},
         {-2.f, -1.f, -0.4f, -0.8f, -0.6f, -2.4f, -1.6f, -2.8f},
         "Subtract"},
        "",
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes4D),
                                            ::testing::ValuesIn(specialTestValues)),
                         AddTransformation::getTestCaseName);
}  // namespace spatialDimensions

namespace broadcastedConstantShape {
// The Add constant {4, 1, 1, 1} and the dequantization Multiply constant {1, 4, 1, 1} have the same number of
// elements but broadcast to {4, 4, 1, 1}: the constant on Subtract has the broadcasted shape and the output
// shape is kept.
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes = {
    {{1, 4, 1, 1}, {4, 1, 1, 1}},
    {{Dimension::dynamic(), 4, Dimension::dynamic(), Dimension::dynamic()}, {4, 1, 1, 1}},
};

const std::vector<AddTransformationTestValues> testValues = {
    {false,
     1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {}, {{1.f, 2.f, 4.f, 8.f}}},
      ov::element::u8,
      {{}, {}, {}},
      {2.f, 4.f, 6.f, 8.f}},
     {ov::element::u8,
      {{ov::element::f32}, {}, {}},
      ov::element::f32,
      {{}, {}, {}},
      {{}, {}, {{1.f, 2.f, 4.f, 8.f}, ov::element::f32, {1, 4, 1, 1}}},
      {-2.f, -1.f, -0.5f, -0.25f,
       -4.f, -2.f, -1.f, -0.5f,
       -6.f, -3.f, -1.5f, -0.75f,
       -8.f, -4.f, -2.f, -1.f},
      "Subtract",
      {4, 4, 1, 1}},
     ""},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes),
                                            ::testing::ValuesIn(testValues)),
                         AddTransformation::getTestCaseName);
}  // namespace broadcastedConstantShape

namespace broadcastedConstantShapeHigherRank {
// The Add constant has a higher rank than the data and the dequantization Multiply constant {1, 4, 1, 1}:
// the constant on Subtract has the broadcasted shape {1, 1, 4, 1, 1} and the output keeps that rank.
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes = {
    {{1, 4, 1, 1}, {1, 1, 1, 1, 1}},
    {{1, 4, 1, 1}, {1, 1, 4, 1, 1}},
};

const std::vector<AddTransformationTestValues> testValues = {
    {false,
     1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {}, {{1.f, 2.f, 4.f, 8.f}}},
      ov::element::u8,
      {{}, {}, {}},
      {8.f}},
     {ov::element::u8,
      {{ov::element::f32}, {}, {}},
      ov::element::f32,
      {{}, {}, {}},
      {{}, {}, {{1.f, 2.f, 4.f, 8.f}, ov::element::f32, {1, 4, 1, 1}}},
      {-8.f, -4.f, -2.f, -1.f},
      "Subtract",
      {1, 1, 4, 1, 1}},
     ""},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes),
                                            ::testing::ValuesIn(testValues)),
                         AddTransformation::getTestCaseName);
}  // namespace broadcastedConstantShapeHigherRank

namespace tensor2D {
const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapes = {
    {{4, 1}, {4, 1}},
};

const std::vector<AddTransformationTestValues> specialTestValues = {
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {}, {{1.f, 2.f, 3.f, 4.f}, ov::element::f32, {4, 1}, true, 0ul}},
      ov::element::f32,
      {},
      {5.f, 6.f, 7.f, 8.f}},
     {ov::element::u8,
      {{ov::element::f32}, {}, {{1.f, 2.f, 3.f, 4.f}, ov::element::f32, {4, 1}, true, 0ul}},
      ov::element::f32,
      {{}, {}, {}},
      {{}, {}, {}},
      {5.f, 6.f, 7.f, 8.f}},
     ""},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapes),
                                            ::testing::ValuesIn(specialTestValues)),
                         AddTransformation::getTestCaseName);
}  // namespace tensor2D

namespace oneBranchQuantizationFp16 {
const std::vector<ov::element::Type> netPrecision = {element::f16};

const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapesWithDynamicChannels = {
    {{1, 4, 16, 16}, {1, 4, 16, 16}},
    {{1, 4, 16, 16}, {Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()}},
    {{Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()},
     {Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()}}};

const std::vector<AddTransformationTestValues> testValues = {
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::f32, {}, ov::element::u8, {{ov::element::f32}, {127.f}, {4.f}}, {}},
     {ov::element::f32, {{ov::element::f32}, {508.f}, {0.25f}}, ov::element::u8, {}, {{}, {}, {4.f}}, {}},
     ""},
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {{ov::element::f32}, {127.f}, {4.f}}, ov::element::f32, {}, {}},
     {ov::element::u8, {}, ov::element::f32, {{ov::element::f32}, {508.f}, {0.25f}}, {{}, {}, {4.f}}, {}},
     ""},
    // multiply with zero
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::f32,
      {},
      ov::element::u8,
      {{ov::element::f32}, {{7.f, 8.f, 9.f, 10.f}}, {{1.f, 0.f, 2.f, 3.f}}},
      {}},
     {ov::element::f32,
      {},
      ov::element::u8,
      {{ov::element::f32}, {{7.f, 8.f, 9.f, 10.f}}, {{1.f, 0.f, 2.f, 3.f}}},
      {},
      {}},
     ""},
    // float path without subtract
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::f32, {}, ov::element::u8, {{ov::element::f32}, {}, {4.f}}, {}},
     {ov::element::f32, {{ov::element::f32}, {}, {0.25f}}, ov::element::u8, {}, {{}, {}, {4.f}}, {}},
     ""},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapesWithDynamicChannels),
                                            ::testing::ValuesIn(testValues)),
                         AddTransformation::getTestCaseName);
}  // namespace oneBranchQuantizationFp16

namespace oneBranchQuantizationFp32 {
const std::vector<ov::element::Type> netPrecision = {
    element::f32,
};

const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapesWithDynamicChannels = {
    {{1, 4, 16, 16}, {1, 4, 16, 16}},
    {{1, 4, 16, 16}, {Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()}},
    {{Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()},
     {Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()}}};

const std::vector<AddTransformationTestValues> testValues = {
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::f32, {}, ov::element::u8, {{ov::element::f32}, {127.f}, {4.f}}, {}},
     {ov::element::f32, {{}, {508.f}, {0.25f}}, ov::element::u8, {}, {{}, {}, {4.f}}, {}},
     ""},
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {{ov::element::f32}, {127.f}, {4.f}}, ov::element::f32, {}, {}},
     {ov::element::u8, {}, ov::element::f32, {{}, {508.f}, {0.25f}}, {{}, {}, {4.f}}, {}},
     ""},
    // multiply with zero
    {false,
     -1,
     LayerTransformation::createParamsU8I8(),
     {ov::element::f32,
      {},
      ov::element::u8,
      {{ov::element::f32}, {{7.f, 8.f, 9.f, 10.f}}, {{1.f, 0.f, 2.f, 3.f}}},
      {}},
     {ov::element::f32,
      {},
      ov::element::u8,
      {{ov::element::f32}, {{7.f, 8.f, 9.f, 10.f}}, {{1.f, 0.f, 2.f, 3.f}}},
      {},
      {}},
     ""},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapesWithDynamicChannels),
                                            ::testing::ValuesIn(testValues)),
                         AddTransformation::getTestCaseName);
}  // namespace oneBranchQuantizationFp32

namespace oneBranchQuantizationFp32DontUpdatePrecision {
const std::vector<ov::element::Type> netPrecision = {
    element::f32,
};

const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> inputShapesWithDynamicChannels = {
    {{1, 4, 16, 16}, {1, 4, 16, 16}},
    {{1, 4, 16, 16}, {Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()}},
    {{Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()},
     {Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic(), Dimension::dynamic()}}};

const std::vector<AddTransformationTestValues> testValues = {
    // FP32 model, quantized branch: 1
    {false,
     -1,
     LayerTransformation::createParamsU8I8().setUpdatePrecisions(false),
     {ov::element::f32, {}, ov::element::f32, {{ov::element::f32}, {127.f}, {4.f}}, {}},
     {ov::element::f32, {{}, {508.f}, {0.25f}}, ov::element::f32, {}, {{}, {}, {4.f}}, {}},
     ""},
    // FP32 model, quantized branch: 0
    {false,
     -1,
     LayerTransformation::createParamsU8I8().setUpdatePrecisions(false),
     {ov::element::f32, {{ov::element::f32}, {127.f}, {4.f}}, ov::element::f32, {}, {}},
     {ov::element::f32, {}, ov::element::f32, {{}, {508.f}, {0.25f}}, {{}, {}, {4.f}}, {}},
     ""},
    // INT8 model (FQ decomposition before LPT), quantized branch: 1
    {false,
     -1,
     LayerTransformation::createParamsU8I8().setUpdatePrecisions(false),
     {ov::element::f32, {}, ov::element::u8, {{ov::element::f32}, {127.f}, {4.f}}, {}},
     {ov::element::f32, {{}, {508.f}, {0.25f}}, ov::element::u8, {}, {{}, {}, {4.f}}, {}},
     ""},
    // INT8 model (FQ decomposition before LPT), quantized branch: 0
    {false,
     -1,
     LayerTransformation::createParamsU8I8().setUpdatePrecisions(false),
     {ov::element::u8, {{ov::element::f32}, {127.f}, {4.f}}, ov::element::f32, {}, {}},
     {ov::element::u8, {}, ov::element::f32, {{}, {508.f}, {0.25f}}, {{}, {}, {4.f}}, {}},
     ""}};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecision),
                                            ::testing::ValuesIn(inputShapesWithDynamicChannels),
                                            ::testing::ValuesIn(testValues)),
                         AddTransformation::getTestCaseName);
}  // namespace oneBranchQuantizationFp32DontUpdatePrecision

namespace pdpdBroadcast {
// PDPD broadcasting aligns the second input of an eltwise at its axis, NUMPY broadcasting aligns it to the right.
// AddTransformation rebuilds the Add, the Multiply that feeds it and the dequantization Subtract with NUMPY
// broadcasting, so it transforms them only when their PDPD axis aligns the second input to the right: axis -1 or the
// rank difference.
struct PdpdBroadcastTestValues {
    ov::op::AutoBroadcastSpec multiplyBroadcast;
    ov::Shape scaleShape;
    ov::op::AutoBroadcastSpec addBroadcast;
    ov::Shape biasShape;
    // the second Add input is an f32 Parameter instead of a constant
    bool biasIsParameter;
    // dequantization Subtract before the Multiply; no Subtract when the shape is empty
    ov::op::AutoBroadcastSpec subtractBroadcast = ov::op::AutoBroadcastType::NUMPY;
    ov::Shape subtractShape = {};
};

using PdpdBroadcastParams = std::tuple<ov::PartialShape, PdpdBroadcastTestValues>;

// one value per channel
const std::vector<float> scaleValues{1.f, 2.f};
const std::vector<float> biasValues{2.f, 6.f};
const std::vector<float> subtractValues{3.f, 5.f};
// shift after the transformation, per channel: -bias / scale, or subtract - bias / scale with the Subtract
const ov::Shape shiftShape{1, 2, 1, 1};
const std::vector<float> shiftValues{-2.f, -3.f};
const std::vector<float> shiftWithSubtractValues{1.f, 2.f};

// u8 data -> Convert -> [Subtract(subtract)] -> Multiply(scale) -> Add(bias)
std::shared_ptr<ov::Model> getModel(const ov::PartialShape& inputShape, const PdpdBroadcastTestValues& values) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, inputShape);
    std::shared_ptr<ov::Node> parent = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    if (!values.subtractShape.empty()) {
        const auto subtractConst = ov::op::v0::Constant::create(ov::element::f32, values.subtractShape, subtractValues);
        parent = std::make_shared<ov::op::v1::Subtract>(parent, subtractConst, values.subtractBroadcast);
    }
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, values.scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(parent, scale, values.multiplyBroadcast);

    ov::ParameterVector parameters{input};
    std::shared_ptr<ov::Node> bias;
    if (values.biasIsParameter) {
        const auto biasInput = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, values.biasShape);
        parameters.push_back(biasInput);
        bias = biasInput;
    } else {
        bias = ov::op::v0::Constant::create(ov::element::f32, values.biasShape, biasValues);
    }
    const auto add = std::make_shared<ov::op::v1::Add>(multiply, bias, values.addBroadcast);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, parameters);
}

// (x - subtract) * scale + bias = (x - shift) * scale: u8 data -> Convert -> Subtract(shift) -> Multiply(scale)
std::shared_ptr<ov::Model> getModelRef(const ov::PartialShape& inputShape, const PdpdBroadcastTestValues& values) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, inputShape);
    const auto convert = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    const auto& expectedShift = values.subtractShape.empty() ? shiftValues : shiftWithSubtractValues;
    const auto shift = ov::op::v0::Constant::create(ov::element::f32, shiftShape, expectedShift);
    const auto subtract = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Subtract>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(convert, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(shift, ov::element::f32).get());
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, values.scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(subtract, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(scale, ov::element::f32).get());
    return std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{input});
}

class AddTransformationPdpdBroadcast : public TransformationTestsF, public WithParamInterface<PdpdBroadcastParams> {
public:
    AddTransformationPdpdBroadcast() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<PdpdBroadcastParams>& obj) {
        const auto& [inputShape, values] = obj.param;
        const auto toString = [](const ov::op::AutoBroadcastSpec& broadcast) {
            std::ostringstream result;
            result << broadcast.m_type;
            if (broadcast.m_type == ov::op::AutoBroadcastType::PDPD) {
                result << "_axis" << broadcast.m_axis;
            }
            return result.str();
        };
        std::ostringstream result;
        result << "inputShape=" << inputShape << "_multiply=" << toString(values.multiplyBroadcast)
               << "_scale=" << values.scaleShape << "_add=" << toString(values.addBroadcast)
               << (values.biasIsParameter ? "_biasParameter=" : "_biasConstant=") << values.biasShape;
        if (!values.subtractShape.empty()) {
            result << "_subtract=" << toString(values.subtractBroadcast) << "_shift=" << values.subtractShape;
        }
        return result.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [inputShape, values] = GetParam();
        model = getModel(inputShape, values);
        manager.register_pass<ov::pass::low_precision::AddTransformation>(
            TestTransformationParams::toParams(LayerTransformation::createParamsU8I8()));
    }
};

TEST_P(AddTransformationPdpdBroadcast, NotTransformedWhenAxisIsNotAlignedToTheRight) {
    // the Add, the Multiply and the Subtract keep their PDPD broadcasting
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

class AddTransformationPdpdBroadcastAlignedToTheRight : public AddTransformationPdpdBroadcast {
protected:
    void SetUp() override {
        AddTransformationPdpdBroadcast::SetUp();
        const auto& [inputShape, values] = GetParam();
        model_ref = getModelRef(inputShape, values);
    }

    void TearDown() override {
        AddTransformationPdpdBroadcast::TearDown();
        // FunctionsComparator::ATTRIBUTES cannot compare the type overrides of TypeRelaxed ops, so the broadcasting of
        // the rebuilt ops is checked here
        for (const auto& op : model->get_ordered_ops()) {
            if (const auto eltwise = ov::as_type_ptr<ov::op::util::BinaryElementwiseArithmetic>(op)) {
                EXPECT_EQ(eltwise->get_autob().m_type, ov::op::AutoBroadcastType::NUMPY) << *eltwise;
            }
        }
    }
};

TEST_P(AddTransformationPdpdBroadcastAlignedToTheRight, TransformedAsNumpyBroadcast) {}

const ov::op::AutoBroadcastSpec numpy(ov::op::AutoBroadcastType::NUMPY);
const ov::op::AutoBroadcastSpec pdpdAxis0(ov::op::AutoBroadcastType::PDPD, 0);
const ov::op::AutoBroadcastSpec pdpdAxis1(ov::op::AutoBroadcastType::PDPD, 1);
const ov::op::AutoBroadcastSpec pdpdAxisMinus1(ov::op::AutoBroadcastType::PDPD, -1);

const std::vector<ov::PartialShape> inputShapes = {
    {1, 2, 3, 4},
    {Dimension::dynamic(), 2, Dimension::dynamic(), Dimension::dynamic()},
};

const std::vector<PdpdBroadcastTestValues> notAlignedToTheRight = {
    // the Add aligns the bias {2} with the channels, NUMPY would align it with the last axis
    {numpy, {1, 2, 1, 1}, pdpdAxis1, {2}, false},
    // the Multiply aligns the scale {2} with the channels, NUMPY would align it with the last axis
    {pdpdAxis1, {2}, numpy, {1, 2, 1, 1}, false},
    // the Add aligns the second branch {2, 3} at axis 1, NUMPY would align it with the last two axes
    {numpy, {1, 2, 1, 1}, pdpdAxis1, {2, 3}, true},
    // the Multiply aligns the scale {2} with the channels, the second branch has the shape of the first one
    {pdpdAxis1, {2}, numpy, {1, 2, 3, 4}, true},
    // the dequantization Subtract aligns the shift {2} with the channels, NUMPY would align it with the last axis
    {numpy, {1, 2, 1, 1}, numpy, {1, 2, 1, 1}, false, pdpdAxis1, {2}},
    {numpy, {1, 2, 1, 1}, numpy, {1, 2, 3, 4}, true, pdpdAxis1, {2}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformationPdpdBroadcast,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::ValuesIn(notAlignedToTheRight)),
                         AddTransformationPdpdBroadcast::getTestCaseName);

const std::vector<PdpdBroadcastTestValues> alignedToTheRight = {
    // the axis is -1
    {numpy, {1, 2, 1, 1}, pdpdAxisMinus1, {1, 2, 1, 1}, false},
    {pdpdAxisMinus1, {1, 2, 1, 1}, numpy, {1, 2, 1, 1}, false},
    // the axis is the rank difference of the inputs
    {numpy, {1, 2, 1, 1}, pdpdAxis1, {2, 1, 1}, false},
    {pdpdAxis0, {1, 2, 1, 1}, numpy, {1, 2, 1, 1}, false},
    // the dequantization Subtract is fused with the Add
    {numpy, {1, 2, 1, 1}, numpy, {1, 2, 1, 1}, false, pdpdAxisMinus1, {1, 2, 1, 1}},
    {numpy, {1, 2, 1, 1}, numpy, {1, 2, 1, 1}, false, pdpdAxis1, {2, 1, 1}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         AddTransformationPdpdBroadcastAlignedToTheRight,
                         ::testing::Combine(::testing::ValuesIn(inputShapes), ::testing::ValuesIn(alignedToTheRight)),
                         AddTransformationPdpdBroadcastAlignedToTheRight::getTestCaseName);
}  // namespace pdpdBroadcast
}  // namespace
