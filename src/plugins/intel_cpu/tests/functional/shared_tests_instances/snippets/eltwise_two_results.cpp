// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/eltwise_two_results.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov {
namespace test {
namespace snippets {
namespace {

#if defined(OPENVINO_ARCH_X86_64)
const bool snippets_available = ov::with_cpu_x86_avx2();
#else
const bool snippets_available = true;
#endif

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_Eltwise_TwoResults, EltwiseTwoResults,
                        ::testing::Combine(
                             ::testing::Values(InputShape {{}, {{1, 64, 10, 10}}}),
                             ::testing::Values(InputShape {{}, {{1, 64, 10,  1}}}),
                             ::testing::Values(snippets_available ? 2 : 3),
                             ::testing::Values(snippets_available ? 2 : 0),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseTwoResults::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_Eltwise_TwoResults_Dynamic, EltwiseTwoResults,
                        ::testing::Combine(
                             ::testing::Values(InputShape {{-1, -1, -1, -1}, {{1, 64, 10, 10}, {2, 8, 2, 1}, {1, 64, 10, 10}}}),
                             ::testing::Values(InputShape {{{1, 2}, {1, 64}, {1, 10}, 1}, {{1, 64, 10, 1}, {2, 1, 1, 1}, {1, 64, 10, 1}}}),
                             ::testing::Values(snippets_available ? 2 : 3),
                             ::testing::Values(snippets_available ? 2 : 0),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseTwoResults::getTestCaseName);

} // namespace
} // namespace snippets
} // namespace test
} // namespace ov