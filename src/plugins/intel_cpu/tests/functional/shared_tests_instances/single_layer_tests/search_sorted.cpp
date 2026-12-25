// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/search_sorted.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "openvino/op/parameter.hpp"
#include "openvino/op/search_sorted.hpp"
#include "openvino/runtime/core.hpp"

namespace ov {
namespace test {

INSTANTIATE_TEST_SUITE_P(smoke_SearchSortedTest,
                         SearchSortedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(SearchSortedLayerTest::GenerateParams()),
                                            testing::Values(ElementType::f32, ElementType::f16, ElementType::i64, ElementType::u32),
                                            testing::Values(ov::test::utils::DEVICE_CPU)),
                         SearchSortedLayerTest::getTestCaseName);

// An empty sorted sequence must give index 0 for every value.
const std::vector<SearchSortedSpecificParams> emptySortedSequenceParams = {
    SearchSortedSpecificParams{InputShape{{}, {{2, 0}}}, InputShape{{}, {{2, 4}}}, false},
    SearchSortedSpecificParams{InputShape{{}, {{2, 0}}}, InputShape{{}, {{2, 4}}}, true},
    SearchSortedSpecificParams{InputShape{{}, {{0}}}, InputShape{{}, {{2, 3}}}, false},
    SearchSortedSpecificParams{InputShape{{2, -1}, {{2, 5}, {2, 0}, {2, 5}}},
                               InputShape{{2, -1}, {{2, 4}, {2, 4}, {2, 4}}},
                               false},
    SearchSortedSpecificParams{InputShape{{2, -1}, {{2, 5}, {2, 0}, {2, 5}}},
                               InputShape{{2, -1}, {{2, 4}, {2, 4}, {2, 4}}},
                               true},
    SearchSortedSpecificParams{InputShape{{2, -1}, {{2, 5}, {2, 0}, {2, 0}}},
                               InputShape{{2, -1}, {{2, 4}, {2, 0}, {2, 4}}},
                               false},
};

INSTANTIATE_TEST_SUITE_P(smoke_SearchSortedTest_EmptySortedSequence,
                         SearchSortedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(emptySortedSequenceParams),
                                            testing::Values(ElementType::f32),
                                            testing::Values(ov::test::utils::DEVICE_CPU)),
                         SearchSortedLayerTest::getTestCaseName);

// The layer test above creates a new infer request for every shape. Here the request is reused, so the output of the
// empty sequence must not keep the indices of the previous inference.
TEST(smoke_SearchSortedReusedRequestTest, EmptySequenceAfterNonEmpty) {
    for (const bool right_mode : {false, true}) {
        SCOPED_TRACE(right_mode ? "right_mode=true" : "right_mode=false");
        auto sorted = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1});
        auto values = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1});
        auto search_sorted = std::make_shared<ov::op::v15::SearchSorted>(sorted, values, right_mode);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{search_sorted}, ov::ParameterVector{sorted, values});
        auto request = ov::Core().compile_model(model, ov::test::utils::DEVICE_CPU).create_infer_request();

        // Every value is greater than the whole sequence, so every index equals the sequence length.
        ov::Tensor values_tensor(ov::element::f32, ov::Shape{2, 4});
        std::fill_n(values_tensor.data<float>(), values_tensor.get_size(), 10.0F);
        request.set_input_tensor(1, values_tensor);

        for (const size_t length : {size_t{5}, size_t{0}}) {
            SCOPED_TRACE("sequence length " + std::to_string(length));
            ov::Tensor sorted_tensor(ov::element::f32, ov::Shape{2, length});
            std::fill_n(sorted_tensor.data<float>(), sorted_tensor.get_size(), 1.0F);
            request.set_input_tensor(0, sorted_tensor);
            request.infer();

            const auto output = request.get_output_tensor(0);
            ASSERT_EQ(output.get_shape(), (ov::Shape{2, 4}));
            const auto* indices = output.data<int64_t>();
            EXPECT_EQ(std::vector<int64_t>(indices, indices + output.get_size()),
                      std::vector<int64_t>(output.get_size(), static_cast<int64_t>(length)));
        }
    }
}

}  // namespace test
}  // namespace ov
