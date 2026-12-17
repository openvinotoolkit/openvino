// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/test_constants.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/parameter.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {
using ov::test::InputShape;

using CumSumDecompositionParams = std::tuple<InputShape,         // input shape
                                             ov::element::Type,  // input precision
                                             int64_t,            // axis
                                             bool,               // exclusive
                                             bool,               // reverse
                                             size_t>;            // expected cum_sum primitives

// Integer CumSum on a long or unbounded axis is decomposed into two blocked CumSums; the result must match exactly.
class CumSumDecomposition : public testing::WithParamInterface<CumSumDecompositionParams>,
                            virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CumSumDecompositionParams>& test_info) {
        const auto& [input_shape, precision, axis, exclusive, reverse, expected_cum_sums] = test_info.param;
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({input_shape.first}) << "_TS=";
        for (const auto& shape : input_shape.second) {
            result << ov::test::utils::vec2str(shape) << "_";
        }
        result << "Prc=" << precision << "_axis=" << axis << "_exclusive=" << exclusive << "_reverse=" << reverse;
        return result.str();
    }

protected:
    size_t expected_cum_sum_count = 0;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& [input_shape, precision, axis, exclusive, reverse, expected_cum_sums] = GetParam();
        expected_cum_sum_count = expected_cum_sums;
        init_input_shapes({input_shape});
        inType = outType = precision;

        auto param = std::make_shared<ov::op::v0::Parameter>(precision, inputDynamicShapes.front());
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
        auto cum_sum = std::make_shared<ov::op::v0::CumSum>(param, axis_const, exclusive, reverse);
        function =
            std::make_shared<ov::Model>(ov::OutputVector{cum_sum}, ov::ParameterVector{param}, "CumSumDecomposition");
    }
};

TEST_P(CumSumDecomposition, Inference) {
    run();
    ov::test::CheckNumberOfNodesWithType(compiledModel, "cum_sum", expected_cum_sum_count);
}

const std::vector<ov::element::Type> precisions = {ov::element::i32, ov::element::i64};

// Static and dynamic lengths below, at, and above the block size (256).
const std::vector<InputShape> shapes_1d = {
    {{-1}, {{1}, {255}, {256}, {257}, {4099}}},
    {{{256, 400}}, {{256}, {300}}},
    {{300}, {{300}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_CumSumDecomposition_1D,
                         CumSumDecomposition,
                         ::testing::Combine(::testing::ValuesIn(shapes_1d),
                                            ::testing::ValuesIn(precisions),
                                            ::testing::Values(0),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Values(2)),
                         CumSumDecomposition::getTestCaseName);

// Outer and inner dims are flattened around the axis; negative axes are normalized.
INSTANTIATE_TEST_SUITE_P(smoke_CumSumDecomposition_ND,
                         CumSumDecomposition,
                         ::testing::Combine(::testing::Values(InputShape{{-1, -1, -1, -1},
                                                                         {{2, 3, 300, 5}, {1, 2, 7, 3}}}),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(0, 1, 2, -1),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Values(2)),
                         CumSumDecomposition::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_CumSumDecomposition_6D,
                         CumSumDecomposition,
                         ::testing::Combine(::testing::Values(InputShape{{2, 2, 3, 280, 2, 2}, {{2, 2, 3, 280, 2, 2}}}),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(3),
                                            ::testing::Values(false),
                                            ::testing::Values(true),
                                            ::testing::Values(2)),
                         CumSumDecomposition::getTestCaseName);

// An axis that never exceeds the block size keeps the single CumSum.
INSTANTIATE_TEST_SUITE_P(smoke_CumSumDecomposition_Skipped,
                         CumSumDecomposition,
                         ::testing::Combine(::testing::Values(InputShape{{256}, {{256}}},
                                                              InputShape{{{1, 256}}, {{17}, {256}}}),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(0),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(1)),
                         CumSumDecomposition::getTestCaseName);
}  // namespace
