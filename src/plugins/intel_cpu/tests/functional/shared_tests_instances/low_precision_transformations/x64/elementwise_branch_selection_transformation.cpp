// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "low_precision_transformations/elementwise_branch_selection_transformation.hpp"

#include <set>
#include <tuple>
#include <vector>

#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "utils/precision_support.h"

namespace LayerTestsDefinitions {
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(ElementwiseBranchSelectionTransformation);
}

using namespace LayerTestsDefinitions;

namespace {
class ElementwiseBranchSelectionTransformationCPU : public ElementwiseBranchSelectionTransformation {
protected:
    void run() override {
        if (ov::intel_cpu::hasAvx2Support()) {
            ElementwiseBranchSelectionTransformation::run();
            return;
        }

        LayerTestsUtils::LayerTransformation::run();
        const auto& testValues = std::get<3>(GetParam());
        const auto& elementwiseType = std::get<4>(GetParam());
        for (const auto& expected : testValues.expectedPrecisions) {
            const auto& name = expected.first == "eltwise" ? elementwiseType : expected.first;
            ASSERT_EQ(get_runtime_precision_by_fused_name(name), "f32") << name;
        }

        const auto layerType = [](const ov::Node* node) {
            return node->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
        };
        std::multiset<std::tuple<std::string, std::string, size_t>> actualReorders;
        size_t convolutionCount = 0;
        for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
            const auto type = layerType(node.get());
            if (type == "Convolution") {
                ++convolutionCount;
                ASSERT_EQ(node->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>(), "ref_any_f32");
            } else if (type == "Reorder") {
                ASSERT_EQ(node->get_input_size(), 1);
                ASSERT_EQ(node->get_output_size(), 1);
                const auto consumers = node->output(0).get_target_inputs();
                ASSERT_EQ(consumers.size(), 1);
                const auto& consumer = *consumers.begin();
                actualReorders.emplace(layerType(node->get_input_node_ptr(0)),
                                       layerType(consumer.get_node()),
                                       consumer.get_index());
            }
        }
        ASSERT_EQ(convolutionCount, 2);
        const size_t scaledBranch = testValues.branch1.fakeQuantizeAfter.empty() ? 0 : 1;
        std::multiset<std::tuple<std::string, std::string, size_t>> expectedReorders = {
            {"Convolution", "FakeQuantize", 0},
            {"FakeQuantize", "Pooling", 0},
            {"Pooling", "Eltwise", 0},
            {"Const", "Eltwise", 1},
            {"Eltwise", "Output", 0},
        };
        if (elementwiseType == "add") {
            expectedReorders.emplace("Eltwise", "Eltwise", scaledBranch);
        } else {
            ASSERT_EQ(elementwiseType, "multiply");
            expectedReorders.emplace("Eltwise", "FakeQuantize", 0);
            expectedReorders.emplace("FakeQuantize", "Eltwise", 1 - scaledBranch);
        }
        ASSERT_EQ(actualReorders, expectedReorders);
    }
};

TEST_P(ElementwiseBranchSelectionTransformationCPU, CompareWithRefImpl) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
}

const std::vector<ov::element::Type> netPrecisions = {
        ov::element::f32
};

const std::vector<std::string> elementwiseTypes = {
    "add",
    "multiply"
};

const std::vector<LayerTestsDefinitions::ElementwiseBranchSelectionTestValues> params = {
    {
        {
            { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
            {
                {},
                { std::vector<float>(9, 1.f), ov::element::i8, {3, 3, 1, 1} },
                { {ov::element::f32}, {}, {std::vector<float>(3, 1.f), ov::element::f32, {3, 1, 1, 1}} }
            },
            { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
        },
        {
            { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
            {
                {},
                { std::vector<float>(9, 1.f), ov::element::i8, {3, 3, 1, 1} },
                { {ov::element::f32}, {}, {std::vector<float>(3, 1.f), ov::element::f32, {3, 1, 1, 1}} }
            },
            {}
        },
        { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
        {
            {"fakeQuantizeBefore1", "convolution1"},
            {"fakeQuantizeBefore2", "convolution2"},
            {"maxPool", "result"}
        },
        {
            {"convolution1", "u8"},
            {"convolution2", "u8"},
            {"eltwise", "u8"}
        }
    },
    {
        {
            { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
            {
                {},
                { std::vector<float>(9, 1.f), ov::element::i8, {3, 3, 1, 1} },
                { {ov::element::f32}, {}, {std::vector<float>(3, 1.f), ov::element::f32, {3, 1, 1, 1}} }
            },
            {}
        },
        {
            { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
            {
                {},
                { std::vector<float>(9, 1.f), ov::element::i8, {3, 3, 1, 1} },
                { {ov::element::f32}, {}, {std::vector<float>(3, 1.f), ov::element::f32, {3, 1, 1, 1}} }
            },
            { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
        },
        { 256ul, ov::Shape { 1, 1, 1, 1 }, { 0.f }, { 2.55f }, { 0.f }, { 2.55f } },
        {
            {"fakeQuantizeBefore1", "convolution1"},
            {"fakeQuantizeBefore2", "convolution2"},
            {"maxPool", "result"}
        },
        {
            {"convolution1", "u8"},
            {"convolution2", "u8"},
            {"eltwise", "u8"}
        }
    }
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT, ElementwiseBranchSelectionTransformationCPU,
    ::testing::Combine(
        ::testing::ValuesIn(netPrecisions),
        ::testing::Values(ov::PartialShape({ 1, 3, 16, 16 })),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::ValuesIn(params),
        ::testing::ValuesIn(elementwiseTypes)),
    ElementwiseBranchSelectionTransformationCPU::getTestCaseName);
}  // namespace
