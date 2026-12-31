// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/core/extension.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/core/visibility.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/shared_object.hpp"

namespace ov {
namespace detail {

/**
 * @brief Prefix of the error of the last resort when a library exports neither runtime extension nor legacy entry
 * points. Diagnostic only: it is part of the message of load_extensions(), never a way to tell "no extension" apart
 * from "a broken extension" - call has_extension_entry_points() before loading instead of matching this text.
 */
inline constexpr const char* kNoExtensionEntryPointPrefix = "Cannot add extension. Cannot find entry point";

class OPENVINO_API SOExtension : public Extension {
public:
    virtual ~SOExtension() override;

    SOExtension(const Extension::Ptr& ext, const std::shared_ptr<void>& so) : m_ext(ext), m_so(so) {}

    const Extension::Ptr& extension() const;

    const std::shared_ptr<void> shared_object() const;

private:
    Extension::Ptr m_ext;
    std::shared_ptr<void> m_so;
};

inline std::filesystem::path resolve_extension_path(const std::filesystem::path& path) {
    try {
        auto absolute_path = std::filesystem::absolute(std::filesystem::weakly_canonical(path));
        return ov::util::file_exists(absolute_path) ? absolute_path : path;
    } catch (const std::runtime_error&) {
        return path;
    }
}

/**
 * @brief Validates the phase 1 result of a runtime extension library against host parameters.
 * The checks run in this order and never read beyond the size declared by the library: frozen prefix -> ABI major ->
 * exact struct size -> toolchain flags -> OpenVINO major/minor -> extension name/version.
 * Exposed separately so that version/toolchain combinations can be unit tested without rebuilding OpenVINO.
 * @throws ov::Exception if the info is not acceptable.
 */
OPENVINO_API void validate_runtime_extension_info(const OvRuntimeExtensionInfo& info,
                                                  uint32_t host_abi_major,
                                                  uint32_t host_ov_major,
                                                  uint32_t host_ov_minor,
                                                  uint32_t expected_toolchain_flags);

/**
 * @brief Loads extensions from a runtime extension library through the two-phase C ABI handshake.
 * The library is registered in the process-wide runtime extension registry: `ov_query_runtime_extension` and
 * `ov_create_runtime_extensions` are executed at most once per process and module, and the library is pinned for the
 * process lifetime (never unloaded).
 * @throws ov::Exception if the entry points are incomplete or the handshake fails.
 */
OPENVINO_API std::vector<Extension::Ptr> load_extensions(std::shared_ptr<void>& so);

/**
 * @brief Tells whether a loaded library can be asked for extensions at all: it exports a runtime extension entry point
 * (any of the two phase pair, or the pre-release single-phase one, which load_extensions() then rejects with a clear
 * diagnostic instead of reporting "no extensions") or the legacy `create_extensions` symbol.
 * A caller that treats a library without extensions as benign (e.g. a plugin loaded by ov::Core) must branch on this
 * predicate and let load_extensions() report every actual loading failure.
 */
OPENVINO_API bool has_extension_entry_points(const std::shared_ptr<void>& so);

/**
 * @brief Loads extensions from a library file: the single path shared by ov::Core::add_extension(path) and every other
 * loader. A file that cannot be loaded is reported with the historical "Cannot find entry point to the extension
 * library" diagnostic; runtime extension handshake failures are reported as is.
 */
OPENVINO_API std::vector<Extension::Ptr> load_extensions(const std::filesystem::path& path);

}  // namespace detail
}  // namespace ov
