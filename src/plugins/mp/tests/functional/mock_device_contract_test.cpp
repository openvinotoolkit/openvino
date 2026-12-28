// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/mp/collective_contract.hpp"
#include "mock_device.hpp"

namespace {

using ov::test::behavior::MPCollectiveContractBase;
using ov::test::behavior::MPCollectiveContractPrecisionTest;
using ov::test::behavior::MPCollectiveContractRejectionTest;
using ov::test::behavior::MPCollectiveContractShapeTest;
using ov::test::behavior::MPCollectiveContractTest;

// The mock rank devices meet the collective contract as a device plugin does.
const bool mock_devices_registered = [] {
    MPCollectiveContractBase::core_setup() = [](ov::Core& core) {
        ov::test::mp_mock::register_devices(core);
    };
    return true;
}();

const auto mock = ::testing::Values(std::string(ov::test::mp_mock::device_type));
const auto world_sizes = ::testing::Values(2u, 3u, 4u);

INSTANTIATE_TEST_SUITE_P(MPMockDevice,
                         MPCollectiveContractTest,
                         ::testing::Combine(mock, world_sizes),
                         MPCollectiveContractTest::get_test_case_name);

// The mock lists only FP32 in its capabilities.
INSTANTIATE_TEST_SUITE_P(MPMockDevice,
                         MPCollectiveContractPrecisionTest,
                         ::testing::Combine(mock, world_sizes, ::testing::Values(ov::element::f32)),
                         MPCollectiveContractPrecisionTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(
    MPMockDevice,
    MPCollectiveContractShapeTest,
    ::testing::Combine(mock,
                       world_sizes,
                       ::testing::Values(ov::Shape{2, 3, 128}, ov::Shape{4, 128}, ov::Shape{1, 512})),
    MPCollectiveContractShapeTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(MPMockDevice,
                         MPCollectiveContractRejectionTest,
                         ::testing::Combine(mock,
                                            world_sizes,
                                            ::testing::ValuesIn(MPCollectiveContractRejectionTest::cases())),
                         MPCollectiveContractRejectionTest::get_test_case_name);

}  // namespace
