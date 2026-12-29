// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/reduce.hpp"

#include <tuple>

#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov {
namespace test {
namespace snippets {


namespace {

const std::vector<InputShape> inputShape = {
    {{}, {{1, 3, 128, 1}}},
    {{}, {{1, 3, 128, 7}}},
    {{}, {{1, 3, 128, 9}}},
    {{}, {{1, 3, 128, 128}}},
    {{}, {{1, 3, 128, 15}}},
    {{}, {{1, 3, 15, 16}}},
    {{-1, -1, -1, -1}, {{1, 3, 128, 128}, {1, 3, 128, 15}, {1, 3, 15, 16}}}
};

const std::vector<ov::test::utils::ReductionType> reduce_types = {ov::test::utils::ReductionType::Max,
                                                                  ov::test::utils::ReductionType::Sum};

const std::vector<std::vector<int>> axes = {{3}, {-1}};

#if defined(OPENVINO_ARCH_X86_64)
const size_t numSubgraphs = ov::with_cpu_x86_avx2() ? 1 : 0;
#else
const size_t numSubgraphs = 1;
#endif

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_Reduce,
                         Reduce,
                         ::testing::Combine(::testing::ValuesIn(inputShape),
                                            ::testing::ValuesIn(reduce_types),
                                            ::testing::ValuesIn(axes),
                                            ::testing::Values(true),
                                            ::testing::Values(1),
                                            ::testing::Values(numSubgraphs),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         [](const auto& info) {
                             auto originalInfo = info;
                             std::get<5>(originalInfo.param) = 1;
                             return Reduce::getTestCaseName(originalInfo);
                         });
} // namespace
} // namespace snippets
} // namespace test
} // namespace ov