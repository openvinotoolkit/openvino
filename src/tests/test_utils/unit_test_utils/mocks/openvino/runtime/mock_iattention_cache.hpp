// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <gmock/gmock.h>

#include <utility>
#include <vector>

#include "openvino/runtime/iattention_cache.hpp"

namespace ov {

class MockIAttentionCache : public ov::IAttentionCache {
public:
    MOCK_METHOD(std::vector<ov::AttentionCache::GroupInfo>, get_groups, (), (const, override));
    MOCK_METHOD(size_t, get_available_memory, (), (const, override));
    MOCK_METHOD(void, allocate, (size_t, size_t, bool), (override));
    MOCK_METHOD(void, reallocate, (size_t, size_t, bool), (override));
    MOCK_METHOD(void, deallocate, (size_t), (override));
    MOCK_METHOD(size_t, get_num_allocated_blocks, (size_t), (const, override));
    MOCK_METHOD(void, copy_blocks, (size_t, (const std::vector<std::pair<size_t, size_t>>&)), (override));
    MOCK_METHOD(void, zero_blocks, (size_t, const std::vector<size_t>&), (override));
};

}  // namespace ov
