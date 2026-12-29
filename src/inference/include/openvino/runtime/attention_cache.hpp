// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Plugin-owned paged storage for attention state: the paged-attention KV cache and the linear-attention
 * state tables of a compiled model whose plugin manages them.
 * @file openvino/runtime/attention_cache.hpp
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/common.hpp"

namespace ov {

class CompiledModel;
class IAttentionCache;

/**
 * @brief Paged storage for attention state that the plugin of a compiled model manages, e.g. because it splits
 * the state across devices.
 *
 * Obtained with from_compiled_model(); when the plugin does not manage the storage, the application allocates and
 * binds the cache inputs itself. The object keeps the plugin loaded and may outlive the compiled model; what it
 * allocates then is bound to no infer request.
 *
 * Everything is model-level: layouts, sizes and block indices refer to the model as if it were not split. A
 * block index addresses the same tokens (KEY_VALUE) or the same sequence slot (LINEAR_ATTENTION_STATE) in every
 * layer of the group, and an operation applies to all tensors of the group. An operation's effect is visible to
 * the next inference when it returns; operations must not overlap an inference.
 * @ingroup ov_runtime_cpp_api
 */
class OPENVINO_RUNTIME_API AttentionCache final {
public:
    /// @brief One model input whose storage the plugin manages, in the model-level representation. Later versions
    /// may add members.
    struct TensorInfo {
        std::string name;  ///< e.g. "key_cache.3"
        size_t layer = 0;  ///< the index that ends the name, e.g. 3 for "key_cache.3"
        ov::element::Type element_type;
        ov::PartialShape shape;  ///< as the compiled model reports the input; dimension 0: blocks (dynamic)
    };

    /// @brief One kind of attention state with its own block pool. Later versions may add members.
    struct GroupInfo {
        /// @brief Later versions may add kinds: a consumer must handle a kind it does not know, e.g. by rejecting
        /// the model.
        enum class Kind : uint8_t {
            KEY_VALUE = 0,               ///< paged-attention KV cache: key_cache.N / value_cache.N
            LINEAR_ATTENTION_STATE = 1,  ///< fixed-size per-sequence state: <prefix>_state_table.N
        };

        Kind kind = Kind::KEY_VALUE;
        std::vector<TensorInfo> tensors;  ///< all tensors of the group
        size_t block_size = 0;            ///< tokens per block (KEY_VALUE); 1 for LINEAR_ATTENTION_STATE
        /// One block of all tensors of the group as if the model were not split: a KV head that several devices
        /// hold counts once.
        size_t block_size_in_bytes = 0;
    };

    /// @brief The storage the plugin of @p compiled_model manages; an empty object if the plugin manages none.
    static AttentionCache from_compiled_model(const CompiledModel& compiled_model);

    /// @brief An empty object.
    AttentionCache() = default;

    /// @brief Copies share the storage.
    AttentionCache(const AttentionCache& other) = default;
    AttentionCache(AttentionCache&& other) = default;

    /// @brief Releases the storage held before, then the plugin library if this was its last holder.
    AttentionCache& operator=(AttentionCache other) noexcept;

    /// @brief Whether the object holds a plugin's storage.
    explicit operator bool() const noexcept;

    /// @brief The groups the plugin manages, model-level.
    std::vector<GroupInfo> get_groups() const;

    /// @brief Memory, in bytes, available to all groups together.
    size_t get_available_memory() const;

    /// @brief Allocates `num_blocks` blocks for a group that holds none.
    void allocate(size_t group, size_t num_blocks, bool zero_initialize);

    /// @brief Grows or shrinks a group's storage; blocks [0, min(old, new)) keep their contents.
    ///
    /// Failure leaves the previous storage, its size and its contents unchanged.
    void reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks);

    /// @brief Frees a group's storage.
    void deallocate(size_t group);

    /// @brief Blocks the group holds now; 0 before allocate() and after deallocate().
    size_t get_num_allocated_blocks(size_t group) const;

    /// @brief Copies blocks within a group, one {source, destination} pair per copy.
    void copy_blocks(size_t group, const std::vector<std::pair<size_t, size_t>>& block_copies);

    /// @brief Zeroes the listed blocks of a group; order and repeats do not matter.
    void zero_blocks(size_t group, const std::vector<size_t>& block_indices);

private:
    /// The value of the compiled-model property ov::internal::attention_cache (dev API).
    explicit AttentionCache(const ov::Any& value);

    ov::Any _value;                          ///< the plugin's implementation and the library that holds its code
    std::shared_ptr<IAttentionCache> _impl;  ///< declared last: released before _value unloads the library
};

}  // namespace ov
