// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Helpers to export a runtime extension library through the two-phase C ABI handshake.
 * @file runtime_extension.hpp
 */

#pragma once

#include <cstring>
#include <new>
#include <vector>

#include "openvino/core/extension.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/core/version.hpp"

namespace ov::detail {

/**
 * @brief Payload allocated and destroyed inside the runtime extension library.
 */
struct RuntimeExtensionPayload {
    std::vector<ov::Extension::Ptr> extensions;
};

/**
 * @brief Returns the macro expression of the phase 1 `extension_name` field; a wider value type (a string literal
 * array) is converted to `const char*`, a pointer (`nullptr`, `char*`) is used as is.
 */
template <typename T>
const char* runtime_extension_static_name(T&& value) noexcept {
    return value;
}

template <size_t N>
const char* runtime_extension_static_name(const char (&value)[N]) noexcept {
    return value;
}

}  // namespace ov::detail

/**
 * @brief Generates both entry points of a runtime extension library: `ov_query_runtime_extension` (phase 1) and
 * `ov_create_runtime_extensions` (phase 2).
 *
 * @param ext_name         Static string with the extension library name (a string literal or a `const char*`).
 * @param ext_version      Static string with the extension library version.
 * @param make_fn          Function returning std::vector<ov::Extension::Ptr>; called once, in phase 2 only.
 *
 * Usage:
 * @code
 * std::vector<ov::Extension::Ptr> make_extensions() {
 *     return {std::make_shared<ov::OpExtension<MyOp>>(), std::make_shared<MyKernelProvider>()};
 * }
 *
 * OPENVINO_RUNTIME_EXTENSION_ENTRY("my_extension", "1.0.0", make_extensions)
 * @endcode
 */
#define OPENVINO_RUNTIME_EXTENSION_ENTRY(ext_name, ext_version, make_fn)                                             \
    extern "C" {                                                                                                       \
    static void* ov_detail_runtime_ext_get(void* payload, size_t index) noexcept {                                     \
        if (!payload) {                                                                                                \
            return nullptr;                                                                                            \
        }                                                                                                              \
        auto* typed = static_cast<::ov::detail::RuntimeExtensionPayload*>(payload);                                    \
        if (index >= typed->extensions.size()) {                                                                       \
            return nullptr;                                                                                            \
        }                                                                                                              \
        return typed->extensions[index].get();                                                                         \
    }                                                                                                                  \
    static void ov_detail_runtime_ext_destroy(void* payload) noexcept {                                                \
        delete static_cast<::ov::detail::RuntimeExtensionPayload*>(payload);                                           \
    }                                                                                                                  \
    }                                                                                                                  \
    OPENVINO_EXTENSION_C_API int32_t ov_query_runtime_extension(OvRuntimeExtensionInfo* info) noexcept;                \
    OPENVINO_EXTENSION_C_API int32_t ov_query_runtime_extension(OvRuntimeExtensionInfo* info) noexcept {               \
        /* Phase 1 is pure POD: zero allocation, no C++ object is constructed. */                                      \
        if (!info) {                                                                                                   \
            return OV_EXT_STATUS_INVALID_ARGUMENT;                                                                     \
        }                                                                                                              \
        const uint32_t host_size = info->struct_size;                                                                  \
        if (host_size < static_cast<uint32_t>(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE)) {                                \
            return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;                                                                \
        }                                                                                                              \
        /* Only the bytes the host declared are ever written. */                                                       \
        std::memset(info, 0, host_size < sizeof(OvRuntimeExtensionInfo) ? host_size : sizeof(OvRuntimeExtensionInfo)); \
        const uint32_t written = host_size < sizeof(OvRuntimeExtensionInfo)                                            \
                                     ? host_size                                                                       \
                                     : static_cast<uint32_t>(sizeof(OvRuntimeExtensionInfo));                          \
        /* written >= OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE is already guaranteed above. */                            \
        info->struct_size = written;                                                                                   \
        info->abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;                                                              \
        info->ov_version_major = static_cast<uint32_t>(OPENVINO_VERSION_MAJOR);                                        \
        info->ov_version_minor = static_cast<uint32_t>(OPENVINO_VERSION_MINOR);                                        \
        info->ov_version_patch = static_cast<uint32_t>(OPENVINO_VERSION_PATCH);                                        \
        if (written < sizeof(OvRuntimeExtensionInfo)) {                                                                \
            return OV_EXT_STATUS_OK;                                                                                   \
        }                                                                                                              \
        info->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();                                    \
        info->compiler_id = ov_runtime_extension_current_compiler_id();                                                \
        info->extension_name = ::ov::detail::runtime_extension_static_name(ext_name);                                  \
        info->extension_version = ::ov::detail::runtime_extension_static_name(ext_version);                            \
        return OV_EXT_STATUS_OK;                                                                                       \
    }                                                                                                                  \
    OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionPayload* payload) noexcept;        \
    OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionPayload* payload) noexcept {       \
        if (!payload) {                                                                                                \
            return OV_EXT_STATUS_INVALID_ARGUMENT;                                                                     \
        }                                                                                                              \
        const uint32_t host_size = payload->struct_size;                                                               \
        if (host_size < sizeof(OvRuntimeExtensionPayload)) {                                                           \
            return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;                                                                \
        }                                                                                                              \
        try {                                                                                                          \
            auto* created = new ::ov::detail::RuntimeExtensionPayload{make_fn()};                                      \
            /* min(host size, own size): fields beyond the size passed by the host are never written */                \
            const uint32_t own_size = static_cast<uint32_t>(sizeof(OvRuntimeExtensionPayload));                        \
            const uint32_t written = host_size < own_size ? host_size : own_size;                                      \
            payload->struct_size = written;                                                                            \
            payload->extension_payload = created;                                                                      \
            payload->extension_count = created->extensions.size();                                                     \
            payload->get_extension = &ov_detail_runtime_ext_get;                                                       \
            payload->destroy_payload = &ov_detail_runtime_ext_destroy;                                                 \
            return OV_EXT_STATUS_OK;                                                                                   \
        } catch (const std::bad_alloc&) {                                                                              \
            return OV_EXT_STATUS_ALLOC_FAILED;                                                                         \
        } catch (...) {                                                                                                \
            return OV_EXT_STATUS_INTERNAL_ERROR;                                                                       \
        }                                                                                                              \
    }
