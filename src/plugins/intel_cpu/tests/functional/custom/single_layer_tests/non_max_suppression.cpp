// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/single_op/non_max_suppression.hpp"

#include <algorithm>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_enums.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "shared_test_classes/base/utils/ranges.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace {
enum {
    BATCHES,
    BOXES,
    CLASSES
};

using TargetShapeParams = std::tuple<size_t,   // Number of batches
                                     size_t,   // Number of boxes
                                     size_t>;  // Number of classes

using InputShapeParams = std::tuple<std::vector<ov::Dimension>,       // bounds for input dynamic shape
                                    std::vector<TargetShapeParams>>;  // target input dimensions

using InputPrecisions = std::tuple<ov::element::Type,  // boxes and scores precisions
                                   ov::element::Type,  // max_output_boxes_per_class precision
                                   ov::element::Type>; // iou_threshold, score_threshold, soft_nms_sigma precisions

using ThresholdValues = std::tuple<float,  // IOU threshold
                                   float,  // Score threshold
                                   float>; // Soft NMS sigma

using NmsParams = std::tuple<InputShapeParams,                                   // Params using to create 1st and 2nd inputs
                             InputPrecisions,                                    // Input precisions
                             int32_t,                                            // Max output boxes per class
                             ThresholdValues,                                    // IOU, Score, Soft NMS sigma
                             ov::test::utils::InputLayerType,                    // max_output_boxes_per_class input type
                             ov::op::v9::NonMaxSuppression::BoxEncodingType,     // Box encoding
                             bool,                                               // Sort result descending
                             ov::element::Type,                                        // Output type
                             std::string>;                                       // Device name

class NmsLayerCPUTest : public testing::WithParamInterface<NmsParams>, virtual public ov::test::SubgraphBaseTest, public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<NmsParams>& obj) {
        const auto& [inShapeParams, inPrecisions, maxOutBoxesPerClass, thrValues, maxOutBoxesType, boxEncoding,
                     sortResDescend, outType, targetDevice] = obj.param;
        const auto& [iouThr, scoreThr, softNmsSigma] = thrValues;
        const auto& [paramsPrec, maxBoxPrec, thrPrec] = inPrecisions;
        const auto& [bounds, targetShapes] = inShapeParams;
        std::ostringstream result;
        if (!bounds.empty()) {
            OPENVINO_ASSERT(bounds.size() == 3);
            result << "BatchesBounds=" << bounds[BATCHES] << "_BoxesBounds=" << bounds[BOXES] << "_ClassesBounds=" << bounds[CLASSES] << "_";
        }
        for (const auto &ts : targetShapes) {
            const auto& [numBatches, numBoxes, numClasses] = ts;
            result << "(nB=" << numBatches << "_nBox=" << numBoxes << "_nC=" << numClasses << ")_";
        }
        using ov::operator<<;
        result << "paramsPrec=" << paramsPrec << "_maxBoxPrec=" << maxBoxPrec << "_thrPrec=" << thrPrec << "_";
        result << "maxOutBoxesPerClass=" << maxOutBoxesPerClass << "_";
        result << "iouThr=" << iouThr << "_scoreThr=" << scoreThr << "_softNmsSigma=" << softNmsSigma << "_";
        result << "maxOutBoxesType=" << maxOutBoxesType << "_";
        result << "boxEncoding=" << boxEncoding << "_sortResDescend=" << sortResDescend << "_outType=" << outType << "_";
        result << "TargetDevice=" << targetDevice;
        return result.str();
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        SubgraphBaseTest::generate_inputs(targetInputStaticShapes);
        if (targetInputStaticShapes.size() >= 2 && targetInputStaticShapes[0] == ov::Shape{1, 2, 4} &&
            targetInputStaticShapes[1] == ov::Shape{1, 1, 2}) {
            const auto& iv = function->inputs();
            const std::vector<float> boxes{0.f, 0.f, 2.f, 2.f, 0.f, 0.f, 2.f, 1.f}, scores{0.9f, 0.8f};
            auto boxes_tensor = ov::Tensor(ov::element::f32, {1, 2, 4});
            std::copy(boxes.begin(), boxes.end(), boxes_tensor.data<float>());
            auto scores_tensor = ov::Tensor(ov::element::f32, {1, 1, 2});
            std::copy(scores.begin(), scores.end(), scores_tensor.data<float>());
            inputs[iv[0].get_node_shared_ptr()] = boxes_tensor;
            inputs[iv[1].get_node_shared_ptr()] = scores_tensor;
        } else if (targetInputStaticShapes.size() >= 2 && targetInputStaticShapes[0] == ov::Shape{1, 17, 4} &&
                   targetInputStaticShapes[1] == ov::Shape{1, 1, 17}) {
            const auto& iv = function->inputs();
            std::vector<float> boxes;
            std::vector<float> scores;
            boxes.reserve(17 * 4);
            scores.reserve(17);
            for (size_t i = 0; i < 16; ++i) {
                const float offset = static_cast<float>(i) * 10.f;
                boxes.insert(boxes.end(), {0.f, offset, 2.f, offset + 2.f});
                scores.push_back(0.99f - static_cast<float>(i) * 0.01f);
            }
            boxes.insert(boxes.end(), {0.f, 50.f, 2.f, 51.f});
            scores.push_back(0.50f);
            auto boxes_tensor = ov::Tensor(ov::element::f32, {1, 17, 4});
            std::copy(boxes.begin(), boxes.end(), boxes_tensor.data<float>());
            auto scores_tensor = ov::Tensor(ov::element::f32, {1, 1, 17});
            std::copy(scores.begin(), scores.end(), scores_tensor.data<float>());
            inputs[iv[0].get_node_shared_ptr()] = boxes_tensor;
            inputs[iv[1].get_node_shared_ptr()] = scores_tensor;
        }
        // w/a to fill valid data for port 2
        const auto& funcInputs = function->inputs();
        if (funcInputs.size() < 3) return;
        auto node = funcInputs[2].get_node_shared_ptr();
        auto it = inputs.find(node);
        if (it == inputs.end()) return;
        auto tensor = ov::Tensor(node->get_element_type(), targetInputStaticShapes[2], &maxOutBoxesPerClass);
        inputs[node] = tensor;
    }

    void compare(const std::vector<ov::Tensor> &expected, const std::vector<ov::Tensor> &actual) override {
        std::pair<std::shared_ptr<ov::Node>, ov::Tensor> bboxes = *inputs.begin();
        for (const auto &input : inputs) {
            if (input.first->get_name() < bboxes.first->get_name()) {
                bboxes = input;
            }
        }
        const auto& [numBatches, numBoxes, numClasses] = targetInDims[inferRequestNum];
        ov::test::compare_b_boxes(expected, actual, bboxes.second, numBatches, numBoxes);
        inferRequestNum++;
    }

protected:
    void SetUp() override {
        const auto& [inShapeParams, inPrecisions, _maxOutBoxesPerClass, thrValues, maxOutBoxesType, boxEncoding,
                     sortResDescend, outType, _targetDevice] = this->GetParam();
        maxOutBoxesPerClass = _maxOutBoxesPerClass;
        targetDevice = _targetDevice;
        const auto& [paramsPrec, maxBoxPrec, thrPrec] = inPrecisions;
        const auto& [iouThr, scoreThr, softNmsSigma] = thrValues;
        const auto& [bounds, _targetInDims] = inShapeParams;
        targetInDims = _targetInDims;
        if (!bounds.empty()) {
            inputDynamicShapes = std::vector<ov::PartialShape>{{bounds[BATCHES], bounds[BOXES], 4}, {bounds[BATCHES], bounds[CLASSES], bounds[BOXES]}};
        } else {
            const auto& [batches, boxes, classes] = targetInDims.front();
            ov::Dimension numBatches(batches), numBoxes(boxes), numClasses(classes);
            inputDynamicShapes = std::vector<ov::PartialShape>{{numBatches, numBoxes, 4}, {numBatches, numClasses, numBoxes}};
        }

        for (const auto &ts : targetInDims) {
            const auto& [numBatches, numBoxes, numClasses] = ts;
            targetStaticShapes.push_back(std::vector<ov::Shape>{{numBatches, numBoxes, 4}, {numBatches, numClasses, numBoxes}});
            if (maxOutBoxesType == ov::test::utils::InputLayerType::PARAMETER) {
                targetStaticShapes.back().push_back(ov::Shape{1});
            }
        }

        std::shared_ptr<ov::Node> maxOutBoxesPerClassNode;
        ov::ParameterVector params;
        for (auto&& shape : inputDynamicShapes) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(paramsPrec, shape));
        }
        params[0]->set_friendly_name("param_1");
        params[1]->set_friendly_name("param_2");

        if (maxOutBoxesType == ov::test::utils::InputLayerType::PARAMETER) {
            inputDynamicShapes.push_back(ov::PartialShape{1});
            params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i32, inputDynamicShapes.back()));
            params[1]->set_friendly_name("param_3");
            maxOutBoxesPerClassNode = params.back();
        } else {
            maxOutBoxesPerClassNode = std::make_shared<ov::op::v0::Constant>(maxBoxPrec, ov::Shape{}, std::vector<int32_t>{maxOutBoxesPerClass});
        }

        auto iouThrNode = std::make_shared<ov::op::v0::Constant>(thrPrec, ov::Shape{}, std::vector<float>{iouThr})->output(0);
        auto scoreThrNode = std::make_shared<ov::op::v0::Constant>(thrPrec, ov::Shape{}, std::vector<float>{scoreThr})->output(0);
        auto softNmsSigmaNode = std::make_shared<ov::op::v0::Constant>(thrPrec, ov::Shape{}, std::vector<float>{softNmsSigma})->output(0);
        auto nms = std::make_shared<ov::op::v9::NonMaxSuppression>(params[0], params[1], maxOutBoxesPerClassNode, iouThrNode, scoreThrNode,
                                                                       softNmsSigmaNode, boxEncoding, sortResDescend, outType);

        function = create_ov_model(paramsPrec, params, nms, "NMS");
    }

private:
    std::vector<TargetShapeParams> targetInDims;
    size_t inferRequestNum = 0;
    int32_t maxOutBoxesPerClass;
};

TEST_P(NmsLayerCPUTest, CompareWithRefs) {
    run();
    // CheckPluginRelatedResults(compiledModel, "NonMaxSuppression");
};

const std::vector<InputShapeParams> inShapeParams = {
    InputShapeParams{std::vector<ov::Dimension>{-1, -1, -1}, std::vector<TargetShapeParams>{TargetShapeParams{2, 50, 50},
                                                                                            TargetShapeParams{3, 100, 5},
                                                                                            TargetShapeParams{1, 10, 50}}},
    InputShapeParams{std::vector<ov::Dimension>{{1, 5}, {1, 100}, {10, 75}}, std::vector<TargetShapeParams>{TargetShapeParams{4, 15, 10},
                                                                                                            TargetShapeParams{5, 5, 12},
                                                                                                            TargetShapeParams{1, 35, 15}}}
};

const std::vector<int32_t> maxOutBoxPerClass = {5, 20};
const std::vector<float> threshold = {0.3f, 0.7f};
const std::vector<float> sigmaThreshold = {0.0f, 0.5f};
const std::vector<ov::op::v9::NonMaxSuppression::BoxEncodingType> encodType = {ov::op::v9::NonMaxSuppression::BoxEncodingType::CENTER,
                                                                               ov::op::v9::NonMaxSuppression::BoxEncodingType::CORNER};
const std::vector<bool> sortResDesc = {true, false};
const std::vector<ov::element::Type> outType = {ov::element::i32, ov::element::i64};
const std::vector<ov::test::utils::InputLayerType> maxBoxInputTypes = {ov::test::utils::InputLayerType::PARAMETER, ov::test::utils::InputLayerType::CONSTANT};

const auto nmsParams = ::testing::Combine(::testing::ValuesIn(inShapeParams),
                                          ::testing::Combine(::testing::Values(ov::element::f32),
                                                             ::testing::Values(ov::element::i32),
                                                             ::testing::Values(ov::element::f32)),
                                          ::testing::ValuesIn(maxOutBoxPerClass),
                                          ::testing::Combine(::testing::ValuesIn(threshold),
                                                             ::testing::ValuesIn(threshold),
                                                             ::testing::ValuesIn(sigmaThreshold)),
                                          ::testing::ValuesIn(maxBoxInputTypes),
                                          ::testing::ValuesIn(encodType),
                                          ::testing::ValuesIn(sortResDesc),
                                          ::testing::ValuesIn(outType),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU)
);

INSTANTIATE_TEST_SUITE_P(smoke_NmsLayerCPUTest, NmsLayerCPUTest, nmsParams, NmsLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(
    smoke_NmsLayerCPUIoUBoundary,
    NmsLayerCPUTest,
    ::testing::Values(NmsParams{InputShapeParams{{1, 2, 1}, {TargetShapeParams{1, 2, 1}}},
                                InputPrecisions{ov::element::f32, ov::element::i32, ov::element::f32},
                                2,
                                ThresholdValues{0.5f, 0.f, 0.f},
                                ov::test::utils::InputLayerType::CONSTANT,
                                ov::op::v9::NonMaxSuppression::BoxEncodingType::CORNER,
                                true,
                                ov::element::i32,
                                ov::test::utils::DEVICE_CPU},
                      NmsParams{InputShapeParams{{1, 17, 1}, {TargetShapeParams{1, 17, 1}}},
                                InputPrecisions{ov::element::f32, ov::element::i32, ov::element::f32},
                                17,
                                ThresholdValues{0.5f, 0.f, 0.f},
                                ov::test::utils::InputLayerType::CONSTANT,
                                ov::op::v9::NonMaxSuppression::BoxEncodingType::CORNER,
                                true,
                                ov::element::i32,
                                ov::test::utils::DEVICE_CPU}),
    NmsLayerCPUTest::getTestCaseName);

}  // namespace
