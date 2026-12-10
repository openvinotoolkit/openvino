// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "schedule_policies.hpp"

#include <gtest/gtest.h>

using Time = std::chrono::steady_clock::time_point;
using ov::auto_plugin::FailurePolicy;

TEST(FailurePolicyTest, backsOffLongerAfterEachFailure) {
    const auto now = std::chrono::steady_clock::now();
    FailurePolicy policy(std::chrono::milliseconds(100), 3);
    EXPECT_TRUE(policy.is_available("GPU.0", now));
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    EXPECT_FALSE(policy.is_available("GPU.0", now + std::chrono::milliseconds(99)));
    EXPECT_TRUE(policy.is_available("GPU.0", now + std::chrono::milliseconds(100)));
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    EXPECT_FALSE(policy.is_available("GPU.0", now + std::chrono::milliseconds(199)));
    EXPECT_TRUE(policy.is_available("GPU.0", now + std::chrono::milliseconds(200)));
    EXPECT_TRUE(policy.is_available("CPU", now));
}

TEST(FailurePolicyTest, givesUpAfterTooManyFailures) {
    const auto now = std::chrono::steady_clock::now();
    FailurePolicy policy(std::chrono::milliseconds(1), 2);
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    EXPECT_TRUE(policy.record_failure("GPU.0", now));
}

TEST(FailurePolicyTest, successClearsTheFailures) {
    const auto now = std::chrono::steady_clock::now();
    FailurePolicy policy(std::chrono::seconds(10), 2);
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    policy.record_success("GPU.0");
    EXPECT_TRUE(policy.is_available("GPU.0", now));
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
}
