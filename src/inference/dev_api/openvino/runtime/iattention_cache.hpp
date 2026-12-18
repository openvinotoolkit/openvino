// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Interface a plugin implements to manage the attention-state storage of its compiled models itself.
 * @file openvino/runtime/iattention_cache.hpp
 */

#pragma once

#include "openvino/runtime/attention_cache.hpp"

namespace ov {

/**
 * @brief Plugin side of ov::AttentionCache; called only through it.
 *
 * The semantics of every method are those of the ov::AttentionCache method of the same name; errors are thrown.
 */
class OPENVINO_RUNTIME_API IAttentionCache {
public:
    virtual ~IAttentionCache();

    virtual std::vector<AttentionCache::GroupInfo> get_groups() const = 0;
    virtual size_t get_available_memory() const = 0;
    virtual void allocate(size_t group, size_t num_blocks, bool zero_initialize) = 0;
    virtual void reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks) = 0;
    virtual void deallocate(size_t group) = 0;
    virtual size_t get_num_allocated_blocks(size_t group) const = 0;
    virtual void copy_blocks(size_t group, const std::vector<std::pair<size_t, size_t>>& block_copies) = 0;
    virtual void zero_blocks(size_t group, const std::vector<size_t>& block_indices) = 0;
};

}  // namespace ov
