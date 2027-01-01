// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/precision_propagation_convertion.hpp"
#include <gtest/gtest.h>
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

const std::vector<std::vector<ov::test::InputShape>> input_shapes = {
        { {{}, {{1, 3, 16, 16}}}, {{}, {{1, 1, 1, 16}}} },
        // DS
        { {{-1, -1, -1, -1}, {{1, 3, 16, 16}, {1, 1, 1, 16}, {1, 3, 16, 16}}}, {{-1, -1, -1, -1}, {{1, 3, 16, 16}, {1, 1, 1, 16}, {1, 3, 16, 16}}} },
        { {{1, 16, -1, {1, 16}}, {{1, 16, 32, 1}, {1, 16, 1, 16}, {1, 16, 32, 1}}}, {{1, 1, -1, {1, 20}}, {{1, 1, 1, 16}, {1, 1, 8, 16}, {1, 1, 1, 16}}} }
};

const std::vector<std::vector<float>> fake_quantize_intervals = {
    {0.f, 2.55f, 0.f, 2.55f},
    {-1.28f, 1.27f, -1.28f, 1.27f}
};

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_PrecisionPropagation_Convertion, PrecisionPropagationConvertion,
                         ::testing::Combine(
                                 ::testing::ValuesIn(input_shapes),
                                 ::testing::ValuesIn(fake_quantize_intervals),
                                 ::testing::Values(snippets_available ? 1 : 4),
                                 ::testing::Values(snippets_available ? 1 : 0),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         PrecisionPropagationConvertion::getTestCaseName);

} // namespace
} // namespace snippets
} // namespace test
} // namespace ov
