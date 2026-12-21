// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "intel_npu/utils/zero/zero_mem_types.hpp"

using ::intel_npu::AllocationInfo;
using ::intel_npu::memory_purpose;
using ::intel_npu::memory_purpose_to_string;

TEST(ZeroMemTypesTests, DefaultInfoIsUnknownOtherDash) {
    const AllocationInfo default_info;
    EXPECT_EQ(default_info.purpose, memory_purpose::unknown);
    EXPECT_EQ(default_info.name, "other:-");
}

TEST(ZeroMemTypesTests, InfoKeepsThePurposeAndTheName) {
    const AllocationInfo info(memory_purpose::input_output, "variable_state:state");
    EXPECT_EQ(info.purpose, memory_purpose::input_output);
    EXPECT_EQ(info.name, "variable_state:state");
}

TEST(ZeroMemTypesTests, PurposeToString) {
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::unknown), "unknown");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::input), "input");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::output), "output");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::input_output), "input_output");
    // out of range values must not crash the logger
    EXPECT_STREQ(memory_purpose_to_string(static_cast<memory_purpose>(255)), "unknown");
}
