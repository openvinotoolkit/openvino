// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "custom/single_layer_tests/classes/segment_max.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/segment_max.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace SegmentMax {
INSTANTIATE_TEST_SUITE_P(smoke_SegmentMaxLayoutTestF32, SegmentMaxLayerCPUTest,
        ::testing::Combine(
                ::testing::Combine(
                        ::testing::ValuesIn(SegmentMaxParamsVector),
                        ::testing::ValuesIn(std::vector<ElementType>{ElementType::f32, ElementType::f16}),
                        ::testing::Bool(),
                        ::testing::ValuesIn(secondaryInputTypes),
                        ::testing::Values(ov::test::utils::DEVICE_CPU)),
                ::testing::Values(CPUSpecificParams{{}, {}, {}, "ref_f32"})),
                SegmentMaxLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_SegmentMaxLayoutTestI32, SegmentMaxLayerCPUTest,
        ::testing::Combine(
                ::testing::Combine(
                        ::testing::ValuesIn(SegmentMaxParamsVector),
                        ::testing::Values(ElementType::i32),
                        ::testing::Bool(),
                        ::testing::ValuesIn(secondaryInputTypes),
                        ::testing::Values(ov::test::utils::DEVICE_CPU)),
                ::testing::Values(CPUSpecificParams{{}, {}, {}, "ref_i32"})),
                SegmentMaxLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_SegmentMaxLayoutTestUI8, SegmentMaxLayerCPUTest,
        ::testing::Combine(
                ::testing::Combine(
                        ::testing::ValuesIn(SegmentMaxParamsVector),
                        ::testing::Values(ElementType::u8, ElementType::i8),
                        ::testing::Bool(),
                        ::testing::ValuesIn(secondaryInputTypes),
                        ::testing::Values(ov::test::utils::DEVICE_CPU)),
                ::testing::Values(CPUSpecificParams{{}, {}, {}, "ref_i8"})),
                SegmentMaxLayerCPUTest::getTestCaseName);

// Empty data with num_segments > 0: every output element must be the empty segment value.
class SegmentMaxEmptyDataCPUTest : public testing::TestWithParam<std::tuple<ov::op::FillMode, bool>> {
protected:
    static constexpr int32_t numSegments = 3;

    ov::InferRequest createRequest(const ov::PartialShape& dataShape, const ov::PartialShape& segmentIdsShape) {
        const auto& [fillMode, constNumSegments] = GetParam();
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, dataShape);
        auto segmentIds = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, segmentIdsShape);
        ov::ParameterVector params{data, segmentIds};
        std::shared_ptr<ov::Node> numSegmentsNode;
        if (constNumSegments) {
            numSegmentsNode = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {numSegments});
        } else {
            auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{});
            params.push_back(param);
            numSegmentsNode = param;
        }
        auto segmentMax = std::make_shared<ov::op::v16::SegmentMax>(data, segmentIds, numSegmentsNode, fillMode);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{segmentMax}, params);
        // f32 is set explicitly, because the LOWEST value depends on the inference precision
        auto request = ov::Core()
                           .compile_model(model,
                                          ov::test::utils::DEVICE_CPU,
                                          ov::hint::inference_precision(ov::element::f32))
                           .create_infer_request();
        if (!constNumSegments) {
            ov::Tensor tensor(ov::element::i32, ov::Shape{});
            tensor.data<int32_t>()[0] = numSegments;
            request.set_input_tensor(2, tensor);
        }
        return request;
    }

    // rows == 0 gives empty data, otherwise row i has value i + 1 and belongs to segment i
    static void inferAndCheck(ov::InferRequest& request, size_t rows) {
        SCOPED_TRACE("rows=" + std::to_string(rows));
        // use the tensors of the request: they have no memory allocated yet if the first inference has empty data
        auto data = request.get_input_tensor(0);
        auto segmentIds = request.get_input_tensor(1);
        data.set_shape({rows, 2});
        segmentIds.set_shape({rows});
        const auto fillMode = std::get<0>(GetParam());
        const float emptyValue = fillMode == ov::op::FillMode::ZERO ? 0.0F : std::numeric_limits<float>::lowest();
        std::vector<float> expected(numSegments * 2, emptyValue);
        for (size_t i = 0; i < rows; i++) {
            segmentIds.data<int32_t>()[i] = static_cast<int32_t>(i);
            for (size_t j = 0; j < 2; j++) {
                data.data<float>()[i * 2 + j] = static_cast<float>(i + 1);
                expected[i * 2 + j] = static_cast<float>(i + 1);
            }
        }
        ASSERT_NO_THROW(request.infer());

        const auto output = request.get_output_tensor(0);
        ASSERT_EQ(output.get_shape(), (ov::Shape{numSegments, 2}));
        const auto* values = output.data<float>();
        EXPECT_EQ(std::vector<float>(values, values + output.get_size()), expected);
    }
};

TEST_P(SegmentMaxEmptyDataCPUTest, AfterNonEmptyData) {
    auto request = createRequest({-1, 2}, {-1});
    // the request is reused, so the output must not keep the values of the previous inference
    for (const size_t rows : {3, 0, 3, 0}) {
        inferAndCheck(request, rows);
    }
}

TEST_P(SegmentMaxEmptyDataCPUTest, FirstInference) {
    auto request = createRequest({-1, 2}, {-1});
    inferAndCheck(request, 0);
}

TEST_P(SegmentMaxEmptyDataCPUTest, StaticShape) {
    auto request = createRequest({0, 2}, {0});
    inferAndCheck(request, 0);
}

// An inference with num_segments = 0 has an empty output, but the next one must still infer the output shape again.
TEST(smoke_SegmentMaxZeroNumSegments, OutputShapeIsUpdated) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 2});
    auto segmentIds = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    auto numSegments = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{});
    auto segmentMax =
        std::make_shared<ov::op::v16::SegmentMax>(data, segmentIds, numSegments, ov::op::FillMode::ZERO);
    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{segmentMax}, ov::ParameterVector{data, segmentIds, numSegments});
    auto request = ov::Core().compile_model(model, ov::test::utils::DEVICE_CPU).create_infer_request();

    const std::vector<std::pair<size_t, int32_t>> steps = {{4, 3}, {1, 0}, {1, 3}};  // {rows, num_segments}
    for (const auto& [rows, segments] : steps) {
        SCOPED_TRACE("rows=" + std::to_string(rows) + " num_segments=" + std::to_string(segments));
        auto dataTensor = request.get_input_tensor(0);
        auto idsTensor = request.get_input_tensor(1);
        dataTensor.set_shape({rows, 2});
        idsTensor.set_shape({rows});
        std::fill_n(dataTensor.data<float>(), dataTensor.get_size(), 1.0F);
        std::fill_n(idsTensor.data<int32_t>(), idsTensor.get_size(), 0);
        request.get_input_tensor(2).data<int32_t>()[0] = segments;
        request.infer();
        ASSERT_EQ(request.get_output_tensor(0).get_shape(), (ov::Shape{static_cast<size_t>(segments), 2}));
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_SegmentMaxEmptyData, SegmentMaxEmptyDataCPUTest,
        ::testing::Combine(
                ::testing::Values(ov::op::FillMode::ZERO, ov::op::FillMode::LOWEST),
                ::testing::Bool()),
        [](const testing::TestParamInfo<SegmentMaxEmptyDataCPUTest::ParamType>& info) {
            return std::string(std::get<0>(info.param) == ov::op::FillMode::ZERO ? "ZERO" : "LOWEST") +
                   (std::get<1>(info.param) ? "_ConstNumSegments" : "_ParamNumSegments");
        });

}  // namespace SegmentMax
}  // namespace test
}  // namespace ov
