// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#ifdef GTEST_HAS_DEATH_TEST

#    include <cstdlib>
#    include <memory>
#    include <string>

#    include "common_test_utils/test_constants.hpp"
#    include "functional_test_utils/skip_tests_config.hpp"
#    include "openvino/runtime/core.hpp"
#    include "openvino/runtime/properties.hpp"

namespace {
// Register the Core owner's destructor before the executor manager is first used.
std::unique_ptr<ov::Core> core_at_exit;

// Restore the re-exec setting even if the death assertion fails.
class smoke_CPUPluginLifetimeDeathTest : public ::testing::Test {
protected:
    void TearDown() override {
        ::testing::GTEST_FLAG(death_test_style) = m_saved_death_test_style;
    }

private:
    const std::string m_saved_death_test_style = ::testing::GTEST_FLAG(death_test_style);
};

TEST_F(smoke_CPUPluginLifetimeDeathTest, StaticCoreExitsCleanly) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    // macOS CI reliably catches the crash when static teardown reaches a destroyed mutex.
    ASSERT_EXIT(
        {
            core_at_exit = std::make_unique<ov::Core>();
            static_cast<void>(core_at_exit->get_property(ov::test::utils::DEVICE_CPU, ov::device::full_name));
            std::exit(EXIT_SUCCESS);
        },
        ::testing::ExitedWithCode(EXIT_SUCCESS),
        "");
}
}  // namespace

#endif
