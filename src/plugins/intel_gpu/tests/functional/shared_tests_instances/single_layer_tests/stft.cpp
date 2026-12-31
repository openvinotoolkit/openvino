// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/stft.hpp"

#include "common_test_utils/test_constants.hpp"
#include "smoke_nightly_split.hpp"

namespace ov {
namespace test {

namespace {
// PR runs i32 step with a parameter input only, the rest of the combinations run nightly.
// Evaluated on first use: the shared generator must not run during static initialization.
const std::pair<std::vector<STFTParams>, std::vector<STFTParams>>& stft_params() {
    static const auto params = split_smoke_nightly<STFTParams>(
        STFTLayerTest::GetTestDataForDevice(ov::test::utils::DEVICE_GPU),
        [](const STFTParams& param) {
            return std::get<5>(param) == ov::element::i32 &&
               std::get<6>(param) == ov::test::utils::InputLayerType::PARAMETER;
        });
    return params;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_STFT_static,
                         STFTLayerTest,
                         testing::ValuesIn(stft_params().first),
                         STFTLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(STFT_static,
                         STFTLayerTest,
                         testing::ValuesIn(stft_params().second),
                         STFTLayerTest::getTestCaseName);
}  // namespace test
}  // namespace ov
