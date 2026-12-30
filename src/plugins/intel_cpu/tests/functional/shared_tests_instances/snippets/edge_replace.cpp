// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/edge_replace.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov {
namespace test {
namespace snippets {

namespace {

#if defined(OPENVINO_ARCH_X86_64)
const bool snippetsAvailable = ov::with_cpu_x86_avx2();
#else
constexpr bool snippetsAvailable = true;
#endif

std::vector<ov::PartialShape> input_shapes{{4}};

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_edge_replace, EdgeReplace,
                         ::testing::Combine(
                                 ::testing::ValuesIn(input_shapes),
                                 ::testing::Values(ov::element::f32),
                                 ::testing::Values(snippetsAvailable ? 3 : 9),
                                 ::testing::Values(snippetsAvailable ? 1 : 0),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EdgeReplace::getTestCaseName);

} // namespace
} // namespace snippets
} // namespace test
} // namespace ov