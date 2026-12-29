// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "low_precision/gather.hpp"
#include <memory>
#include <sstream>
#include <string>
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

#include "common_test_utils/ov_test_utils.hpp"
#include "layer_transformation.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "ov_lpt_models/common/builders.hpp"
#include "ov_lpt_models/common/dequantization_operations.hpp"
#include "ov_lpt_models/gather.hpp"
#include "simple_low_precision_transformer.hpp"

namespace {
using namespace testing;
using namespace ov::pass;
using namespace ov;

class GatherTransformationTestValues {
public:
    class Actual {
    public:
        ov::element::Type precisionBeforeDequantization;
        ov::builder::subgraph::DequantizationOperations dequantization;
    };

    class Expected {
    public:
        ov::element::Type precisionBeforeDequantization;
        ov::builder::subgraph::DequantizationOperations dequantizationBefore;
        ov::element::Type precisionAfterOperation;
        ov::builder::subgraph::DequantizationOperations dequantizationAfter;
    };

    std::vector<size_t> gatherIndicesShape;
    std::vector<int> gatherIndicesValues;
    std::vector<int> axis;
    int64_t batch_dims;
    TestTransformationParams params;
    Actual actual;
    Expected expected;
};

typedef std::tuple<ov::PartialShape, GatherTransformationTestValues, int> GatherTransformationParams;

class GatherTransformation : public LayerTransformation,
                             public testing::WithParamInterface<GatherTransformationParams> {
public:
    void SetUp() override {
        const ov::PartialShape inputShape = std::get<0>(GetParam());
        const GatherTransformationTestValues testValues = std::get<1>(GetParam());
        const int opset_version = std::get<2>(GetParam());

        actualFunction =
            ov::builder::subgraph::GatherFunction::getOriginal(inputShape,
                                                                   testValues.gatherIndicesShape,
                                                                   testValues.gatherIndicesValues,
                                                                   testValues.axis,
                                                                   testValues.batch_dims,
                                                                   testValues.actual.precisionBeforeDequantization,
                                                                   testValues.actual.dequantization,
                                                                   opset_version);

        SimpleLowPrecisionTransformer transformer;
        transformer.add<ov::pass::low_precision::GatherTransformation, ov::op::v1::Gather>(testValues.params);
        transformer.transform(actualFunction);

        referenceFunction =
            ov::builder::subgraph::GatherFunction::getReference(inputShape,
                                                                    testValues.gatherIndicesShape,
                                                                    testValues.gatherIndicesValues,
                                                                    testValues.axis,
                                                                    testValues.batch_dims,
                                                                    testValues.expected.precisionBeforeDequantization,
                                                                    testValues.expected.dequantizationBefore,
                                                                    testValues.expected.precisionAfterOperation,
                                                                    testValues.expected.dequantizationAfter,
                                                                    opset_version);
    }

    static std::string getTestCaseName(testing::TestParamInfo<GatherTransformationParams> obj) {
        const ov::PartialShape inputShape = std::get<0>(obj.param);
        const GatherTransformationTestValues testValues = std::get<1>(obj.param);
        const int opset_version = std::get<2>(obj.param);

        std::ostringstream result;
        result << "_" << inputShape << "_" << testValues.gatherIndicesShape << "_" << testValues.gatherIndicesValues
               << "_" << testValues.axis << "_" << testValues.batch_dims << "_"
               << testValues.actual.precisionBeforeDequantization << "_" << testValues.actual.dequantization << "_"
               << testValues.expected.dequantizationBefore << "_" << opset_version;
        return result.str();
    }
};

TEST_P(GatherTransformation, CompareFunctions) {
    ov::pass::InitNodeInfo().run_on_model(actualFunction);
    actualFunction->validate_nodes_and_infer_types();
    auto res = compare_functions(actualFunction, referenceFunction, true, true);
    ASSERT_TRUE(res.first) << res.second;

    ASSERT_TRUE(LayerTransformation::allNamesAreUnique(actualFunction)) << "Not all names are unique";
}

namespace testValues1 {
const std::vector<int> opset_version = {1, 7, 8};

const std::vector<ov::PartialShape> inputShapes3D = {{3, 3, 4}, {-1, -1, -1}};
const std::vector<GatherTransformationTestValues> testValues = {
    // U8: per-tensor quantization
    {{1},
     {0},
     {0},
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32}, {{128}, ov::element::f32, {}, true, 1, ov::element::u8, true}, {0.1f}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {{128}, ov::element::f32, {}, true, 1, ov::element::u8, true}, {0.1f}}}},
    // U8: per-tensor quantization
    {{2},
     {0, 1},
     {0},
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {{ov::element::f32}, {128}, {0.1f}}},
     {ov::element::u8, {{}, {}, {}}, ov::element::u8, {{ov::element::f32}, {128}, {0.1f}}}},
    // U8: per-tensor quantization
    {{3, 2},
     {1, 2, 1, 2, 1, 2},
     {1},
     std::int64_t{1},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {{ov::element::f32}, {128}, {0.1f}}},
     {ov::element::u8, {{}, {}, {}}, ov::element::u8, {{ov::element::f32}, {128}, {0.1f}}}},
    // U8: per-channel quantization with the same values
    {{1},
     {0},
     {0},
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128.f}, element::dynamic, {1, 3, 1}, false, 1ul, element::u8, true},
       {{0.1f}, ov::element::f32, {1, 3, 1}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32},
       {{128.f}, element::dynamic, {1, 3, 1}, false, 1ul, element::u8, true},
       {{0.1f}, ov::element::f32, {1, 3, 1}}}}},
    // U8: per-channel quantization, gather axis match with channel
    {{1},
     {0},
     {1},  // axis
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32}, ov::element::f32, {1, 3, 1}},
       {{0.3f, 0.2f, 0.1f}, ov::element::f32, {1, 3, 1}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {{128}, ov::element::f32, {}}, {{0.3f}, ov::element::f32, {}}}}},
    // U8: per-channel quantization, gather axis match with channel, quantization constant shape size is
    // less than input shape
    {{1},
     {1},
     {1},  // axis
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32}, ov::element::f32, {3, 1}},
       {{0.3f, 0.2f, 0.1f}, ov::element::f32, {3, 1}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {{64}, ov::element::f32, {}}, {{0.2f}, ov::element::f32, {}}}}},
    // U8: rank-1 (model-declared, per-channel) dequantization constant, gather axis at the last
    // dimension == channel. The constant reaches LPT unpadded, so the transform must left-pad it
    // up to the data rank instead of indexing the dequantization shape out of bounds.
    {{1},
     {0},
     {2},  // axis: last dimension
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32, 16}, ov::element::f32, ov::Shape{4}},
       {{0.4f, 0.3f, 0.2f, 0.1f}, ov::element::f32, ov::Shape{4}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {{128}, ov::element::f32, {}}, {{0.4f}, ov::element::f32, {}}}}},
    // U8: per-channel quantization, gather axis and channel doesn't match
    {{1},
     {0},
     {0},
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32}, ov::element::f32, {1, 3, 1}},
       {{0.3f, 0.2f, 0.1f}, ov::element::f32, {1, 3, 1}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32}, ov::element::f32, {1, 3, 1}},
       {{0.3f, 0.2f, 0.1f}, ov::element::f32, {1, 3, 1}}}}},
    // U8: per-channel quantization,  negative axis, gather axis match with channel
    {{1},
     {0},
     {-2},  // axis
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32}, ov::element::f32, {1, 3, 1}},
       {{0.3f, 0.2f, 0.1f}, ov::element::f32, {1, 3, 1}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {{128}, ov::element::f32, {}}, {{0.3f}, ov::element::f32, {}}}}},
    // empty
    {{1},
     {0},
     {0},
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {}},
     {ov::element::u8, {}, ov::element::u8, {}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         GatherTransformation,
                         ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                                            ::testing::ValuesIn(testValues),
                                            ::testing::ValuesIn(opset_version)),
                         GatherTransformation::getTestCaseName);
}  // namespace testValues1

namespace testValues2 {
const std::vector<int> opset_version = {8};

const std::vector<ov::PartialShape> inputShapes3D = {{3, 3, 4}, {-1, -1, -1}};

const std::vector<GatherTransformationTestValues> testValues = {
    // U8: per-tensor quantization, negative indices value
    {{3, 2},
     {-2, 2, -2, 2, -2, 2},  // indices value
     {1},
     std::int64_t{1},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8, {{ov::element::f32}, {128}, {0.1f}}},
     {ov::element::u8, {{}, {}, {}}, ov::element::u8, {{ov::element::f32}, {128}, {0.1f}}}},
    // U8: per-channel quantization, negative indices value, gather axis match with channel
    {{1},
     {-1},  // indices value
     {1},   // axis
     std::int64_t{0},
     LayerTransformation::createParamsU8I8(),
     {ov::element::u8,
      {{ov::element::f32},
       {{128, 64, 32}, ov::element::f32, {1, 3, 1}},
       {{0.3f, 0.2f, 0.1f}, ov::element::f32, {1, 3, 1}}}},
     {ov::element::u8,
      {{}, {}, {}},
      ov::element::u8,
      {{ov::element::f32}, {{32}, ov::element::f32, {}}, {{0.1f}, ov::element::f32, {}}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         GatherTransformation,
                         ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                                            ::testing::ValuesIn(testValues),
                                            ::testing::ValuesIn(opset_version)),
                         GatherTransformation::getTestCaseName);
}  // namespace testValues2

// Gather indices (and optionally axis) are produced at runtime, so per-channel dequantization constants can't be
// folded with them
class GatherNonConstIndicesTestValues {
public:
    std::vector<int> axis;
    ov::builder::subgraph::DequantizationOperations actual;
    ov::builder::subgraph::DequantizationOperations expectedBefore;
    ov::builder::subgraph::DequantizationOperations expectedAfter;
    bool constantAxis = true;
};

typedef std::tuple<ov::PartialShape, GatherNonConstIndicesTestValues> GatherNonConstIndicesParams;

class GatherNonConstIndicesTransformation : public LayerTransformation,
                                            public testing::WithParamInterface<GatherNonConstIndicesParams> {
public:
    void SetUp() override {
        const auto& [inputShape, testValues] = GetParam();
        actualFunction = makeGatherWithNonConstIndices(inputShape, testValues, testValues.actual, {});

        SimpleLowPrecisionTransformer transformer;
        transformer.add<ov::pass::low_precision::GatherTransformation, ov::op::v1::Gather>(
            LayerTransformation::createParamsU8I8());
        transformer.transform(actualFunction);

        referenceFunction =
            makeGatherWithNonConstIndices(inputShape, testValues, testValues.expectedBefore, testValues.expectedAfter);
    }

    static std::string getTestCaseName(testing::TestParamInfo<GatherNonConstIndicesParams> obj) {
        const auto& [inputShape, testValues] = obj.param;
        std::ostringstream result;
        result << "_" << inputShape << "_" << testValues.axis << "_" << testValues.actual << "_"
               << testValues.expectedBefore << "_" << testValues.expectedAfter << "_constantAxis_"
               << testValues.constantAxis;
        return result.str();
    }

private:
    static std::shared_ptr<ov::Model> makeGatherWithNonConstIndices(
        const ov::PartialShape& inputShape,
        const GatherNonConstIndicesTestValues& testValues,
        const ov::builder::subgraph::DequantizationOperations& dequantizationBefore,
        const ov::builder::subgraph::DequantizationOperations& dequantizationAfter) {
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, inputShape);
        const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2});
        ov::ParameterVector parameters{input, indices};

        const ov::Shape axisShape{testValues.axis.size()};
        std::shared_ptr<ov::Node> axisNode;
        if (testValues.constantAxis) {
            axisNode = std::make_shared<ov::op::v0::Constant>(ov::element::i64, axisShape, testValues.axis);
        } else {
            const auto axisParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, axisShape);
            parameters.push_back(axisParameter);
            axisNode = axisParameter;
        }

        const auto parent = ov::builder::subgraph::makeDequantization(input, dequantizationBefore);
        const auto gather = std::make_shared<ov::op::v8::Gather>(parent, indices, axisNode, 0);

        const auto output = ov::builder::subgraph::makeDequantization(gather, dequantizationAfter);
        output->set_friendly_name("output");
        return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(output)},
                                           parameters,
                                           "GatherFunction");
    }
};

TEST_P(GatherNonConstIndicesTransformation, CompareFunctions) {
    ov::pass::InitNodeInfo().run_on_model(actualFunction);
    actualFunction->validate_nodes_and_infer_types();
    auto res = compare_functions(actualFunction, referenceFunction, true, true);
    ASSERT_TRUE(res.first) << res.second;

    ASSERT_TRUE(LayerTransformation::allNamesAreUnique(actualFunction)) << "Not all names are unique";
}

namespace testValues3 {
const std::vector<ov::PartialShape> inputShapes3D = {{3, 3, 4}, {-1, -1, -1}};

const std::vector<GatherNonConstIndicesTestValues> testValues = {
    // per-channel multiply with equal values, gather axis match with channel: converted to scalar
    {{1},
     {{ov::element::f32}, {}, {{0.1f, 0.1f, 0.1f}, ov::element::f32, {1, 3, 1}}},
     {},
     {{ov::element::f32}, {}, {{0.1f}, ov::element::f32, {}}}},
    // per-channel subtract and multiply with equal values, gather axis match with channel
    {{1},
     {{ov::element::f32},
      {{128.f, 128.f, 128.f}, ov::element::f32, {1, 3, 1}},
      {{0.1f, 0.1f, 0.1f}, ov::element::f32, {1, 3, 1}}},
     {},
     {{ov::element::f32}, {{128.f}, ov::element::f32, {}}, {{0.1f}, ov::element::f32, {}}}},
    // rank-1 per-channel multiply with equal values, gather axis at the last dimension
    {{2},
     {{ov::element::f32}, {}, {{0.1f, 0.1f, 0.1f, 0.1f}, ov::element::f32, ov::Shape{4}}},
     {},
     {{ov::element::f32}, {}, {{0.1f}, ov::element::f32, {}}}},
    // per-channel multiply with one different value, gather axis match with channel: not transformed
    {{1},
     {{ov::element::f32}, {}, {{0.1f, 0.1f, 0.2f}, ov::element::f32, {1, 3, 1}}},
     {{ov::element::f32}, {}, {{0.1f, 0.1f, 0.2f}, ov::element::f32, {1, 3, 1}}},
     {}},
    // per-channel multiply with equal values, non-constant gather axis: converted to scalar
    {{1},
     {{ov::element::f32}, {}, {{0.1f, 0.1f, 0.1f}, ov::element::f32, {1, 3, 1}}},
     {},
     {{ov::element::f32}, {}, {{0.1f}, ov::element::f32, {}}},
     false},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         GatherNonConstIndicesTransformation,
                         ::testing::Combine(::testing::ValuesIn(inputShapes3D), ::testing::ValuesIn(testValues)),
                         GatherNonConstIndicesTransformation::getTestCaseName);
}  // namespace testValues3

}  // namespace
