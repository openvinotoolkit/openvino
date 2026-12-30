// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/attention_cache.hpp"

#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/iattention_cache.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/util/container_util.hpp"

#define OV_ATTENTION_CACHE_CALL(...)                                          \
    OPENVINO_ASSERT(_impl != nullptr, "AttentionCache was not initialized."); \
    try {                                                                     \
        __VA_ARGS__;                                                          \
    } catch (const std::exception& ex) {                                      \
        OPENVINO_THROW(ex.what());                                            \
    } catch (...) {                                                           \
        OPENVINO_THROW("Unexpected exception");                               \
    }

namespace ov {

IAttentionCache::~IAttentionCache() = default;

AttentionCache AttentionCache::from_compiled_model(const CompiledModel& compiled_model) {
    OPENVINO_ASSERT(compiled_model, "AttentionCache::from_compiled_model() needs an initialized CompiledModel.");
    std::vector<PropertyName> internal_properties;
    try {
        internal_properties = compiled_model.get_property(ov::internal::supported_properties);
    } catch (const ov::Exception&) {
        // A compiled model that reports no internal properties has no attention cache.
        return {};
    }
    if (!util::contains(internal_properties, ov::internal::attention_cache.name())) {
        return {};
    }
    // The value carries the library of the plugin that implements it.
    return AttentionCache{compiled_model.get_property(ov::internal::attention_cache.name())};
}

AttentionCache::AttentionCache(const ov::Any& value)
    : _value{value},
      _impl{_value.as<std::shared_ptr<IAttentionCache>>()} {
    OPENVINO_ASSERT(_impl != nullptr, "AttentionCache was not initialized.");
}

// The old contents leave with `other`, whose destructor releases _impl before _value unloads the library.
AttentionCache& AttentionCache::operator=(AttentionCache other) noexcept {
    std::swap(_impl, other._impl);
    std::swap(_value, other._value);
    return *this;
}

AttentionCache::operator bool() const noexcept {
    return _impl != nullptr;
}

std::vector<AttentionCache::GroupInfo> AttentionCache::get_groups() const {
    OV_ATTENTION_CACHE_CALL(return _impl->get_groups());
}

size_t AttentionCache::get_available_memory() const {
    OV_ATTENTION_CACHE_CALL(return _impl->get_available_memory());
}

void AttentionCache::allocate(size_t group, size_t num_blocks, bool zero_initialize) {
    OV_ATTENTION_CACHE_CALL(_impl->allocate(group, num_blocks, zero_initialize));
}

void AttentionCache::reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks) {
    OV_ATTENTION_CACHE_CALL(_impl->reallocate(group, num_blocks, zero_initialize_new_blocks));
}

void AttentionCache::deallocate(size_t group) {
    OV_ATTENTION_CACHE_CALL(_impl->deallocate(group));
}

size_t AttentionCache::get_num_allocated_blocks(size_t group) const {
    OV_ATTENTION_CACHE_CALL(return _impl->get_num_allocated_blocks(group));
}

void AttentionCache::copy_blocks(size_t group, const std::vector<std::pair<size_t, size_t>>& block_copies) {
    OV_ATTENTION_CACHE_CALL(_impl->copy_blocks(group, block_copies));
}

void AttentionCache::zero_blocks(size_t group, const std::vector<size_t>& block_indices) {
    OV_ATTENTION_CACHE_CALL(_impl->zero_blocks(group, block_indices));
}

}  // namespace ov
