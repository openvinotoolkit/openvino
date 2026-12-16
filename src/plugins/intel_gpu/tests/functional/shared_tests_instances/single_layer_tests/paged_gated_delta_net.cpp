// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/paged_gated_delta_net.hpp"

namespace ov::test {

std::vector<PagedGatedDeltaNetLayerParams> paged_gdn_test_cases = {
    {2, 4, 8, 8, {3, 3}, {2, 3}, ov::element::f32, "GPU"},
    {2, 4, 8, 8, {3, 2}, {0, 0}, ov::element::f32, "GPU"},
    {1, 4, 16, 8, {2, 5, 1}, {1, 4, 2}, ov::element::f32, "GPU"},
    {2, 6, 32, 64, {4, 2, 3}, {3, 2, 5}, ov::element::f32, "GPU"},
    {4, 8, 32, 64, {15, 32, 33}, {16, 16, 16}, ov::element::f32, "GPU"},
    {8, 8, 128, 128, {15, 32, 33}, {16, 16, 16}, ov::element::f32, "GPU"},
    {2, 4, 8, 8, {3, 3}, {2, 3}, ov::element::f16, "GPU"},
    {2, 4, 8, 8, {3, 2}, {0, 0}, ov::element::f16, "GPU"},
    {1, 4, 16, 8, {2, 5, 1}, {1, 4, 2}, ov::element::f16, "GPU"},
    {2, 6, 32, 64, {4, 2, 3}, {3, 2, 5}, ov::element::f16, "GPU"},
    {4, 8, 32, 64, {15, 32, 33}, {16, 16, 16}, ov::element::f16, "GPU"},
    {8, 8, 128, 128, {15, 32, 33}, {16, 16, 16}, ov::element::f16, "GPU"},
};

INSTANTIATE_TEST_SUITE_P(smoke_PagedGatedDeltaNet,
                         PagedGatedDeltaNetLayerTest,
                         ::testing::ValuesIn(paged_gdn_test_cases),
                         PagedGatedDeltaNetLayerTest::getTestCaseName);

// Per-key gate [tokens, v_heads, qk_head_size]. K = 64, 128 and 256 cover both tilings of the optimized
// kernel; several chunks per sequence check the carried and snapshot states.
std::vector<PagedGatedDeltaNetLayerParams> paged_gdn_per_key_gate_test_cases = {
    {2, 4, 8, 8, {3, 3}, {2, 3}, ov::element::f32, "GPU"},
    {1, 4, 16, 8, {2, 5, 1}, {1, 4, 2}, ov::element::f32, "GPU"},
    {2, 4, 64, 64, {1, 1}, {0, 0}, ov::element::f32, "GPU"},
    {4, 8, 64, 64, {15, 32, 33}, {16, 16, 16}, ov::element::f32, "GPU"},
    {8, 8, 128, 128, {15, 32, 33}, {16, 16, 16}, ov::element::f32, "GPU"},
    {2, 4, 256, 128, {15, 33}, {16, 16}, ov::element::f32, "GPU"},
    {2, 4, 8, 8, {3, 3}, {2, 3}, ov::element::f16, "GPU"},
    {2, 4, 64, 64, {1, 1}, {0, 0}, ov::element::f16, "GPU"},
    {4, 8, 64, 64, {15, 32, 33}, {16, 16, 16}, ov::element::f16, "GPU"},
    {8, 8, 128, 128, {15, 32, 33}, {16, 16, 16}, ov::element::f16, "GPU"},
    {2, 4, 256, 128, {15, 33}, {16, 16}, ov::element::f16, "GPU"},
};

INSTANTIATE_TEST_SUITE_P(smoke_PagedGatedDeltaNetPerKeyGate,
                         PagedGatedDeltaNetPerKeyGateLayerTest,
                         ::testing::ValuesIn(paged_gdn_per_key_gate_test_cases),
                         PagedGatedDeltaNetLayerTest::getTestCaseName);

}  // namespace ov::test
