// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/mp/collective_contract.hpp"

#include "common_test_utils/test_constants.hpp"

namespace {

using ov::test::behavior::MPCollectiveContractTest;

INSTANTIATE_TEST_SUITE_P(smoke_MP,
                         MPCollectiveContractTest,
                         ::testing::Combine(::testing::Values(std::string(ov::test::utils::DEVICE_GPU)),
                                            ::testing::Values(2u, 3u, 4u)),
                         MPCollectiveContractTest::get_test_case_name);

}  // namespace
