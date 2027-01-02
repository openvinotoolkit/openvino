// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/transpose_softmax.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov {
namespace test {
namespace snippets {


namespace {

size_t expectedSubgraphs() {
#if defined(OPENVINO_ARCH_X86_64)
        return ov::with_cpu_x86_avx2() ? 1 : 0;
#else
        return 1;
#endif
}

const std::vector<std::vector<InputShape>> inputShape = {
    {{{}, {{1, 128, 3, 16}}}},
    {{{-1, -1, -1, -1}, {{1, 128, 3, 16}, {1, 64, 3, 8}, {1, 128, 3, 16}}}},
    {{{-1, 100, -1, -1}, {{1, 100, 3, 16}, {1, 100, 3, 8}, {1, 100, 2, 16}, {1, 100, 3, 8}}}},
    {{{-1, -1, -1, 16}, {{1, 128, 3, 16}, {1, 32, 3, 16}, {1, 32, 3, 16}, {1, 100, 2, 16}}}},
};

const std::vector<std::vector<InputShape>> inputShapeWithEltwise = {
    {{{}, {{1, 128, 3, 16}}},
     {{}, {{1, 3, 16, 128}}}},
    {{{-1, -1, -1, -1}, {{1, 128, 3, 16}, {1, 64, 3, 8}, {1, 128, 3, 16}}},
     {{-1, -1, -1, -1}, {{1, 3, 16, 128}, {1, 3, 8, 64}, {1, 3, 16, 128}}}},
    {{{-1, 100, -1, -1}, {{1, 100, 3, 16}, {1, 100, 3, 8}, {1, 100, 2, 16}, {1, 100, 3, 8}}},
     {{-1, -1, -1, 100}, {{1, 1, 1, 100}, {1, 3, 8, 100}, {1, 2, 16, 100}, {1, 3, 8, 100}}}},
    {{{-1, 100, -1, 3}, {{1, 100, 3, 3}, {1, 100, 3, 3}, {1, 100, 2, 3}, {1, 100, 3, 3}}},
     {{-1, -1, -1, 100}, {{1, 1, 1, 100}, {1, 3, 3, 100}, {1, 2, 3, 100}, {1, 1, 1, 100}}}},
    {{{-1, -1, -1, 16}, {{1, 128, 3, 16}, {1, 32, 3, 16}, {1, 32, 3, 16}, {1, 100, 2, 16}}},
     {{-1, -1, 16, -1}, {{1, 3, 16, 128}, {1, 1, 16, 32}, {1, 3, 16, 32}, {1, 2, 16, 100}}}},
};

std::vector<TransposeSoftmaxParams> transposeSoftmaxEltwiseParams() {
        std::vector<TransposeSoftmaxParams> params;
        const std::vector<int64_t> transposeOrder{0, 2, 3, 1};
        const size_t subgraphs = expectedSubgraphs();
        for (const auto& shapes : inputShapeWithEltwise) {
                const size_t nodes = subgraphs ? 1 : (shapes.front().first.is_static() ? 5 : 4);
                params.emplace_back(shapes, transposeOrder, -1, nodes, subgraphs, ov::test::utils::DEVICE_CPU);
        }
        return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_TransposeSoftmax, TransposeSoftmax,
                     ::testing::Combine(
                             ::testing::ValuesIn(inputShape),
                             ::testing::Values(std::vector<int64_t>{0, 2, 3, 1}),
                             ::testing::Values(-1),
                             ::testing::Values(expectedSubgraphs() ? 1 : 2),
                             ::testing::Values(expectedSubgraphs()),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                     TransposeSoftmax::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_TransposeSoftmaxEltwise, TransposeSoftmaxEltwise,
                         ::testing::ValuesIn(transposeSoftmaxEltwiseParams()),
                         TransposeSoftmax::getTestCaseName);

} // namespace
} // namespace snippets
} // namespace test
} // namespace ov