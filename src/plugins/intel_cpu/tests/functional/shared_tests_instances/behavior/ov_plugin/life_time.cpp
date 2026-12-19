// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/ov_plugin/life_time.hpp"

#include <cstdlib>
#include <memory>

#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

using namespace ov::test::behavior;
namespace {
    INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests, OVHoldersTest,
            ::testing::Values(ov::test::utils::DEVICE_CPU),
            OVHoldersTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests, OVHoldersTestOnImportedNetwork,
            ::testing::Values(ov::test::utils::DEVICE_CPU),
            OVHoldersTestOnImportedNetwork::getTestCaseName);

#ifdef GTEST_HAS_DEATH_TEST
    // Register the Core owner's destructor before the executor manager is first used.
    std::unique_ptr<ov::Core> core_at_exit;

    TEST(smoke_CPUPluginLifetimeDeathTest, StaticCoreExitsCleanly) {
        ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
        ASSERT_EXIT(
            {
                core_at_exit = std::make_unique<ov::Core>();
                static_cast<void>(core_at_exit->get_property(ov::test::utils::DEVICE_CPU, ov::device::full_name));
                std::exit(EXIT_SUCCESS);
            },
            ::testing::ExitedWithCode(0),
            "");
    }
#endif

}  // namespace
