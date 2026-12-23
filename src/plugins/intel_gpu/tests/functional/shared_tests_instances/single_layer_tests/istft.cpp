// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/istft.hpp"

#include "common_test_utils/test_constants.hpp"
#include "smoke_nightly_split.hpp"

namespace ov {
namespace test {

namespace {
// PR runs f32 with i64 step only, the rest of the combinations run nightly.
// Evaluated on first use: the shared generator must not run during static initialization.
const std::pair<std::vector<ISTFTParams>, std::vector<ISTFTParams>>& istft_params() {
    static const auto params = split_smoke_nightly<ISTFTParams>(
        ISTFTLayerTest::GetTestDataForDevice(ov::test::utils::DEVICE_GPU),
        [](const ISTFTParams& param) {
            return std::get<6>(param) == ov::element::f32 && std::get<7>(param) == ov::element::i64;
        });
    return params;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_ISTFT_static,
                         ISTFTLayerTest,
                         testing::ValuesIn(istft_params().first),
                         ISTFTLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(ISTFT_static,
                         ISTFTLayerTest,
                         testing::ValuesIn(istft_params().second),
                         ISTFTLayerTest::getTestCaseName);
}  // namespace test
}  // namespace ov
