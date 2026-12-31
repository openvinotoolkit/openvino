// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/mp/collective_contract.hpp"

#include "common_test_utils/test_constants.hpp"

namespace {

using ov::test::behavior::MPCollectiveContractPrecisionTest;
using ov::test::behavior::MPCollectiveContractRejectionTest;
using ov::test::behavior::MPCollectiveContractShapeTest;
using ov::test::behavior::MPCollectiveContractTest;

const auto gpu = ::testing::Values(std::string(ov::test::utils::DEVICE_GPU));
const auto world_sizes = ::testing::Values(2u, 3u, 4u);

INSTANTIATE_TEST_SUITE_P(smoke_MP, MPCollectiveContractTest, ::testing::Combine(gpu, world_sizes), MPCollectiveContractTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MP,
                         MPCollectiveContractPrecisionTest,
                         ::testing::Combine(gpu, world_sizes, ::testing::Values(ov::element::f32, ov::element::f16, ov::element::bf16)),
                         MPCollectiveContractPrecisionTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MP,
                         MPCollectiveContractShapeTest,
                         ::testing::Combine(gpu, world_sizes, ::testing::Values(ov::Shape{2, 3, 128}, ov::Shape{4, 128}, ov::Shape{1, 512})),
                         MPCollectiveContractShapeTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MP,
                         MPCollectiveContractRejectionTest,
                         ::testing::Combine(gpu, world_sizes, ::testing::ValuesIn(MPCollectiveContractRejectionTest::cases())),
                         MPCollectiveContractRejectionTest::get_test_case_name);

}  // namespace
