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

    /// @brief The groups whose storage the plugin manages, model-level.
    virtual std::vector<AttentionCache::GroupInfo> get_groups() const = 0;

    /// @brief Memory, in bytes, available to all groups together.
    virtual size_t get_available_memory() const = 0;

    /// @brief Allocates `num_blocks` blocks for a group that holds none.
    virtual void allocate(size_t group, size_t num_blocks, bool zero_initialize) = 0;

    /// @brief Resizes a group's storage, keeping the contents of the blocks both sizes have.
    virtual void reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks) = 0;

    /// @brief Frees a group's storage.
    virtual void deallocate(size_t group) = 0;

    /// @brief Blocks the group holds now; 0 when it holds none.
    virtual size_t get_num_allocated_blocks(size_t group) const = 0;

    /// @brief Copies blocks within a group, one {source, destination} pair per copy.
    virtual void copy_blocks(size_t group, const std::vector<std::pair<size_t, size_t>>& block_copies) = 0;

    /// @brief Zeroes the listed blocks of a group; the indices may come in any order and repeat.
    virtual void zero_blocks(size_t group, const std::vector<size_t>& block_indices) = 0;
};

}  // namespace ov
