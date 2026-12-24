// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/mp/collective_contract.hpp"
#include "mock_device.hpp"

namespace {

using ov::test::behavior::MPCollectiveContractTest;

// The mock rank devices meet the collective contract as a device plugin does.
const bool mock_devices_registered = [] {
    MPCollectiveContractTest::core_setup() = [](ov::Core& core) {
        ov::test::mp_mock::register_devices(core);
    };
    return true;
}();

INSTANTIATE_TEST_SUITE_P(MPMockDevice,
                         MPCollectiveContractTest,
                         ::testing::Combine(::testing::Values(std::string(ov::test::mp_mock::device_type)),
                                            ::testing::Values(2u, 3u, 4u)),
                         MPCollectiveContractTest::get_test_case_name);

}  // namespace
