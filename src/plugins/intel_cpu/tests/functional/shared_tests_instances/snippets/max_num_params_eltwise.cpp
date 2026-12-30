// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/max_num_params_eltwise.hpp"

#include <tuple>

#include "common_test_utils/test_constants.hpp"
#include "utils/precision_support.h"

namespace ov {
namespace test {
namespace snippets {
namespace {
#if defined(OPENVINO_ARCH_X86_64)
const bool snippetsAvailable = ov::intel_cpu::hasAvx2Support();
#else
const bool snippetsAvailable = true;
#endif

// Note that we need these shapes to cover all cases of code emission (none/one/multiple of scalar/vector tiles)
std::vector<InputShape> input_shapes {{{}, {{1, 64, 10, 10}}},
                                      {{}, {{1, 1, 17, 37}}},
                                      {{}, {{1, 1, 1, 1}}},
                                      {{}, {{1, 1, 1, 7}}},
                                      {{}, {{1, 1, 1, 128}}},
                                      {{}, {{1, 1, 1, 14}}},
                                      {{}, {{1, 1, 1, 16}}},
                                      {{}, {{1, 1, 1, 30}}},
                                      // DS
                                      {{-1, -1, -1, -1}, {{1, 64, 10, 10}, {1, 1, 17, 37}, {1, 64, 10, 10}}},
                                      {{1, {1, 64}, {10, 20}, -1}, {{1, 64, 10, 10}, {1, 1, 17, 37}, {1, 64, 10, 10}}},
                                      {{1, 1, 1, {1, 128}}, {{1, 1, 1, 1}, {1, 1, 1, 7}, {1, 1, 1, 128}, {1, 1, 1, 14}, {1, 1, 1, 16}, {1, 1, 1, 1}}}};

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_MaxNumParamsEltwise,
                         MaxNumParamsEltwise,
                         ::testing::Combine(::testing::ValuesIn(input_shapes),
                                            ::testing::Values(snippetsAvailable ? 2 : 9),
                                            ::testing::Values(snippetsAvailable ? 1 : 0),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         [](const auto& info) {
                             auto originalInfo = info;
                             std::get<1>(originalInfo.param) = 2;
                             std::get<2>(originalInfo.param) = 1;
                             return MaxNumParamsEltwise::getTestCaseName(originalInfo);
                         });

}  // namespace
}  // namespace snippets
}  // namespace test
}  // namespace ov