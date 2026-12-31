// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <array>
#include <cstring>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;
namespace ov {
namespace test {
using ScatterElementsUpdateShapes = std::vector<InputShape>;
using IndicesValues = std::vector<std::int64_t>;

struct ScatterElementsUpdateLayerParams {
    ScatterElementsUpdateShapes inputShapes;
    IndicesValues indicesValues;
};

using scatterUpdateParams = std::tuple<ScatterElementsUpdateLayerParams,
                                       std::int64_t,  // axis
                                       ElementType,   // input precision
                                       ElementType>;  // indices precision

class ScatterElementsUpdateLayerCPUTest : public testing::WithParamInterface<scatterUpdateParams>,
                                          public SubgraphBaseTest,
                                          public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<scatterUpdateParams>& obj) {
        const auto& [scatterParams, axis, inputPrecision, idxPrecision] = obj.param;
        const auto inputShapes = scatterParams.inputShapes;
        const auto indicesVals = scatterParams.indicesValues;

        std::ostringstream result;
        result << inputPrecision << "_IS=";
        for (const auto& shape : inputShapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result << "TS=";
        for (const auto& shape : inputShapes) {
            result << "(";
            for (const auto& targetShape : shape.second) {
                result << ov::test::utils::vec2str(targetShape) << "_";
            }
            result << ")_";
        }
        result << "_indices_values=" << ov::test::utils::vec2str(indicesVals) << "axis=" << axis
               << "_idx_precision=" << idxPrecision;
        return result.str();
    }

protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        for (size_t i = 0; i < funcInputs.size(); ++i) {
            const auto& funcInput = funcInputs[i];
            const auto& inputPrecision = funcInput.get_element_type();
            const auto& targetShape = targetInputStaticShapes[i];
            ov::Tensor tensor;
            if (i == 1) {
                tensor = ov::Tensor{inputPrecision, targetShape};
                const auto indicesVals = std::get<0>(this->GetParam()).indicesValues;
                if (inputPrecision == ElementType::i32) {
                    auto data = tensor.data<std::int32_t>();
                    for (size_t i = 0; i < tensor.get_size(); ++i) {
                        data[i] = static_cast<std::int32_t>(indicesVals[i]);
                    }
                } else if (inputPrecision == ElementType::i64) {
                    auto data = tensor.data<std::int64_t>();
                    for (size_t i = 0; i < tensor.get_size(); ++i) {
                        data[i] = indicesVals[i];
                    }
                } else {
                    OPENVINO_THROW("GatherElementsUpdate. Unsupported indices precision: ", inputPrecision);
                }
            } else {
                if (inputPrecision.is_real()) {
                    ov::test::utils::InputGenerateData in_data;
                    in_data.start_from = 0;
                    in_data.range = 10;
                    in_data.resolution = 1000;
                    tensor = ov::test::utils::create_and_fill_tensor(inputPrecision, targetShape, in_data);
                } else {
                    tensor = ov::test::utils::create_and_fill_tensor(inputPrecision, targetShape);
                }
            }
            inputs.insert({funcInput.get_node_shared_ptr(), tensor});
        }
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [scatterParams, axis, inputPrecision, idxPrecision] = this->GetParam();
        const auto inputShapes = scatterParams.inputShapes;
        const auto indicesDescr = scatterParams.indicesValues;

        init_input_shapes(inputShapes);
        selectedType = makeSelectedTypeStr("unknown", inputPrecision);

        ov::ParameterVector dataParams;
        for (auto&& shape : {inputDynamicShapes[0], inputDynamicShapes[2]}) {
            dataParams.push_back(std::make_shared<ov::op::v0::Parameter>(inputPrecision, shape));
        }
        auto indicesParam = std::make_shared<ov::op::v0::Parameter>(idxPrecision, inputDynamicShapes[1]);
        dataParams[0]->set_friendly_name("Param_1");
        indicesParam->set_friendly_name("Param_2");
        dataParams[1]->set_friendly_name("Param_3");

        auto axisNode = ov::op::v0::Constant::create(idxPrecision, {}, {axis});
        auto scatter =
            std::make_shared<ov::op::v3::ScatterElementsUpdate>(dataParams[0], indicesParam, dataParams[1], axisNode);

        ov::ParameterVector allParams{dataParams[0], indicesParam, dataParams[1]};
        function = create_ov_model(inputPrecision, allParams, scatter, "ScatterElementsUpdateLayerCPUTest");
    }
};

TEST_P(ScatterElementsUpdateLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "ScatterUpdate");
}

const std::vector<std::int64_t> axes = {-3, -2, -1, 0, 1, 2};

const std::vector<ScatterElementsUpdateLayerParams> scatterParams = {
    ScatterElementsUpdateLayerParams{
        ScatterElementsUpdateShapes{{{-1, -1, -1}, {{10, 12, 15}, {8, 9, 10}, {11, 8, 12}}},
                                    {{-1, -1, -1}, {{1, 2, 4}, {2, 1, 4}, {4, 1, 2}}},
                                    {{-1, -1, -1}, {{1, 2, 4}, {2, 1, 4}, {4, 1, 2}}}},
        IndicesValues{1, 0, 4, 6, 2, 3, 7, 5},
    },
    ScatterElementsUpdateLayerParams{
        ScatterElementsUpdateShapes{{{-1, -1, -1, -1}, {{10, 9, 8, 12}, {8, 12, 10, 9}, {11, 10, 12, 9}}},
                                    {{-1, -1, -1, -1}, {{1, 2, 2, 2}, {1, 2, 1, 4}, {1, 2, 2, 2}}},
                                    {{-1, -1, -1, -1}, {{1, 2, 2, 2}, {1, 2, 1, 4}, {1, 2, 2, 2}}}},
        IndicesValues{1, 0, 4, 6, 2, 3, 7, 5},
    },
    ScatterElementsUpdateLayerParams{
        ScatterElementsUpdateShapes{
            {{{7, 15}, {9, 12}, {1, 12}, {8, 12}}, {{10, 9, 8, 12}, {8, 12, 10, 9}, {11, 10, 12, 9}}},
            {{-1, -1, -1, -1}, {{1, 2, 2, 2}, {1, 2, 1, 4}, {1, 2, 2, 2}}},
            {{-1, -1, -1, -1}, {{1, 2, 2, 2}, {1, 2, 1, 4}, {1, 2, 2, 2}}}},
        IndicesValues{1, 0, 4, 6, 2, 3, 7, 5},
    },
    ScatterElementsUpdateLayerParams{
        ScatterElementsUpdateShapes{{{-1, -1, -1, -1}, {{11, 9, 8, 10}, {8, 12, 10, 9}, {11, 10, 12, 9}}},
                                    {{-1, -1, -1, -1}, {{1, 2, 2, 2}, {1, 2, 1, 4}, {1, 2, 2, 2}}},
                                    {{-1, -1, -1, -1}, {{1, 2, 2, 2}, {1, 2, 1, 4}, {1, 2, 2, 2}}}},
        IndicesValues{-1, 0, -4, -6, -2, -3, -7, -5},
    },
};

const std::vector<ElementType> inputPrecisions = {
    ElementType::f32,
    ElementType::i32,
};

const std::vector<ElementType> constantPrecisions = {
    ElementType::i32,
    ElementType::i64,
};

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs,
                         ScatterElementsUpdateLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(scatterParams),
                                            ::testing::ValuesIn(axes),
                                            ::testing::ValuesIn(inputPrecisions),
                                            ::testing::ValuesIn(constantPrecisions)),
                         ScatterElementsUpdateLayerCPUTest::getTestCaseName);

class ScatterElementsUpdateLayerCPUErrorConditionTest : public ScatterElementsUpdateLayerCPUTest {};

TEST_P(ScatterElementsUpdateLayerCPUErrorConditionTest, ThrowsOnOutOfRangeIndices) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    compile_model();
    // Both CPU and TEMPLATE plugins should throw; a mismatch is a bug.
    for (const auto& targetStaticShapeVec : targetStaticShapes) {
        generate_inputs(targetStaticShapeVec);
        OV_EXPECT_THROW(get_plugin_outputs(), ov::Exception, ::testing::_);
        OV_EXPECT_THROW(calculate_refs(), ov::Exception, ::testing::_);
    }
}

const std::vector<ScatterElementsUpdateLayerParams> scatterOutOfRangeParams = {
    ScatterElementsUpdateLayerParams{
        ScatterElementsUpdateShapes{{{-1, -1}, {{2, 2}}}, {{-1, -1}, {{2, 2}}}, {{-1, -1}, {{2, 2}}}},
        IndicesValues{-1000, 1, 0, 0},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_ScatterElementsUpdateOutOfRangeIndices,
                         ScatterElementsUpdateLayerCPUErrorConditionTest,
                         ::testing::Combine(::testing::ValuesIn(scatterOutOfRangeParams),
                                            ::testing::Values(std::int64_t{0}),
                                            ::testing::ValuesIn(inputPrecisions),
                                            ::testing::ValuesIn(constantPrecisions)),
                         ScatterElementsUpdateLayerCPUTest::getTestCaseName);

using ScatterElementsUpdateMeanParams = std::tuple<ElementType,   // data precision
                                                   std::int64_t,  // axis
                                                   bool>;         // use_init_val

// For integer types the mean must be rounded down (towards negative infinity), not towards zero.
class ScatterElementsUpdateNegativeMeanCPUTest : public testing::WithParamInterface<ScatterElementsUpdateMeanParams>,
                                                 public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ScatterElementsUpdateMeanParams>& obj) {
        const auto& [precision, axis, useInitVal] = obj.param;
        std::ostringstream result;
        result << precision << "_axis=" << axis << "_useInitVal=" << useInitVal;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [precision, axis, useInitVal] = this->GetParam();

        // The scatter is done along the dimension of size 2, axis selects whether this is the last one or not.
        const bool lastAxis = axis == 1;
        const ov::Shape dataShape = lastAxis ? ov::Shape{4, 2} : ov::Shape{2, 4};

        auto data = std::make_shared<ov::op::v0::Parameter>(precision, dataShape);
        auto updates = std::make_shared<ov::op::v0::Parameter>(precision, dataShape);
        auto indices = ov::op::v0::Constant::create(ElementType::i32, dataShape, {0});
        auto axisNode = ov::op::v0::Constant::create(ElementType::i32, {}, {axis});
        auto scatter =
            std::make_shared<ov::op::v12::ScatterElementsUpdate>(data,
                                                                 indices,
                                                                 updates,
                                                                 axisNode,
                                                                 ov::op::v12::ScatterElementsUpdate::Reduction::MEAN,
                                                                 useInitVal);
        function = std::make_shared<ov::Model>(ov::OutputVector{scatter}, ov::ParameterVector{data, updates});
    }

    // Four independent slices, each of them has two data elements and two updates of the first element.
    ov::Tensor make_tensor(const std::vector<std::array<float, 2>>& slices) const {
        const auto& [precision, axis, useInitVal] = this->GetParam();
        const bool lastAxis = axis == 1;
        std::vector<float> values(slices.size() * 2);
        for (size_t i = 0; i < slices.size(); ++i) {
            for (size_t j = 0; j < 2; ++j) {
                values[lastAxis ? i * 2 + j : j * slices.size() + i] = slices[i][j];
            }
        }
        const auto shape = lastAxis ? ov::Shape{slices.size(), 2} : ov::Shape{2, slices.size()};
        const auto constant = ov::op::v0::Constant::create(precision, shape, values);
        ov::Tensor tensor{precision, shape};
        std::memcpy(tensor.data(), constant->get_data_ptr(), tensor.get_byte_size());
        return tensor;
    }
};

TEST_P(ScatterElementsUpdateNegativeMeanCPUTest, RoundsDown) {
    const auto& [precision, axis, useInitVal] = this->GetParam();
    compile_model();
    auto request = compiledModel.create_infer_request();
    request.set_input_tensor(0, make_tensor({{-3, -7}, {-1, 5}, {-6, -9}, {7, -5}}));
    request.set_input_tensor(1, make_tensor({{-3, -4}, {0, -1}, {-2, -4}, {2, 5}}));
    request.infer();

    // The second element of every slice is not updated, so it must be kept as is.
    std::vector<std::array<float, 2>> expected;
    if (useInitVal) {
        // -10 / 3, -2 / 3, -12 / 3, 14 / 3
        expected = {{-4, -7}, {-1, 5}, {-4, -9}, {4, -5}};
    } else {
        // -7 / 2, -1 / 2, -6 / 2, 7 / 2
        expected = {{-4, -7}, {-1, 5}, {-3, -9}, {3, -5}};
    }
    ov::test::utils::compare(make_tensor(expected), request.get_output_tensor(), 0.0, 0.0);
}

INSTANTIATE_TEST_SUITE_P(smoke_ScatterElementsUpdateNegativeMean,
                         ScatterElementsUpdateNegativeMeanCPUTest,
                         ::testing::Combine(::testing::Values(ElementType::i32, ElementType::i8),
                                            ::testing::Values(std::int64_t{0}, std::int64_t{1}),
                                            ::testing::Bool()),
                         ScatterElementsUpdateNegativeMeanCPUTest::getTestCaseName);
}  // namespace test
}  // namespace ov
