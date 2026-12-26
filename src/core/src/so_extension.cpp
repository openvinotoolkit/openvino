// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/so_extension.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/version.hpp"

// The frozen ABI layout is enforced by static_assert in extension_abi.h.
ov::detail::SOExtension::~SOExtension() {
    m_ext.reset();
}

const ov::Extension::Ptr& ov::detail::SOExtension::extension() const {
    return m_ext;
}

const std::shared_ptr<void> ov::detail::SOExtension::shared_object() const {
    return m_so;
}

namespace {

std::string to_hex(uint32_t value) {
    std::ostringstream ss;
    ss << "0x" << std::hex << value;
    return ss.str();
}

std::string info_name(const OvRuntimeExtensionInfo& info) {
    return info.extension_name ? std::string(info.extension_name) : std::string("<unnamed>");
}

/**
 * @brief Returns the address of a symbol of the library, or nullptr if the library does not export it.
 */
void* find_entry(const std::shared_ptr<void>& so, const char* name) {
    try {
        return ov::util::get_symbol(so, name);
    } catch (const std::runtime_error&) {
        return nullptr;
    }
}

constexpr const char* kPreReleaseAbiMessage =
    "Cannot load runtime extension: library was built against a pre-release runtime-extension ABI; rebuild against the "
    "current OpenVINO SDK";

}  // namespace

void ov::detail::validate_runtime_extension_info(const OvRuntimeExtensionInfo& info,
                                                 uint32_t host_abi_major,
                                                 uint32_t host_ov_major,
                                                 uint32_t host_ov_minor,
                                                 uint32_t expected_toolchain_flags) {
    // The prefix is the only part of the info any library reports the same way: it is checked first, so that the fields
    // inside it (the ABI major version) can be read whatever the size the library declared. A smaller info is a
    // diagnostic here; it is rejected below as well.
    OPENVINO_ASSERT(info.struct_size >= static_cast<uint32_t>(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE),
                    "Runtime extension info is too small: ",
                    info.struct_size,
                    " < ",
                    static_cast<uint32_t>(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE));
    // The remaining fields are only trusted once the ABI major version is known to match: a different major may change
    // the layout.
    OPENVINO_ASSERT(info.abi_major == host_abi_major,
                    "Runtime extension C ABI version ",
                    info.abi_major,
                    " is not supported by OpenVINO C ABI version ",
                    host_abi_major);
    // ABI 1 has exactly one layout: the struct is frozen and every field of it is required. A library reports the size
    // it was built with, so a different size means it was built against another C ABI version.
    OPENVINO_ASSERT(info.struct_size == static_cast<uint32_t>(sizeof(OvRuntimeExtensionInfo)),
                    "Runtime extension info size ",
                    info.struct_size,
                    " is not the size of OvRuntimeExtensionInfo this OpenVINO C ABI ",
                    host_abi_major,
                    " expects (",
                    static_cast<uint32_t>(sizeof(OvRuntimeExtensionInfo)),
                    "): the library was built against another C ABI version");
    const auto name = info_name(info);
    OPENVINO_ASSERT(info.toolchain_abi_flags == expected_toolchain_flags,
                    "Runtime extension '",
                    name,
                    "' was built with an incompatible C++ toolchain: flags ",
                    to_hex(info.toolchain_abi_flags),
                    " (compiler id ",
                    info.compiler_id,
                    ") vs OpenVINO flags ",
                    to_hex(expected_toolchain_flags));
    OPENVINO_ASSERT(info.ov_version_major == host_ov_major && info.ov_version_minor == host_ov_minor,
                    "Runtime extension '",
                    name,
                    "' was built for OpenVINO ",
                    info.ov_version_major,
                    ".",
                    info.ov_version_minor,
                    ".",
                    info.ov_version_patch,
                    " but is loaded into OpenVINO ",
                    host_ov_major,
                    ".",
                    host_ov_minor,
                    ". Rebuild the extension from the sources matching this OpenVINO release.");
    OPENVINO_ASSERT(info.extension_name != nullptr && info.extension_version != nullptr,
                    "Runtime extension info has no name or version");
    OPENVINO_ASSERT(info.extension_name[0] != '\0' && info.extension_version[0] != '\0',
                    "Runtime extension info has an empty name or version");
}

namespace {

/**
 * @brief RAII flag for the duration of one extension load: a second load started from the same thread (e.g. from an
 * extension callback) would have to take the same non-recursive registry mutex or read a half-registered module state.
 */
class LoadReentrancyGuard {
public:
    LoadReentrancyGuard() {
        if (loading()) {
            OPENVINO_THROW(
                "Cannot load a runtime extension library from an extension callback: re-entrant extension loading is "
                "not supported. Do not call ov::Core::add_extension() or load extensions from "
                "ov_query_runtime_extension / ov_create_runtime_extensions / get_extension / destroy_payload "
                "callbacks.");
        }
        loading() = true;
    }
    LoadReentrancyGuard(const LoadReentrancyGuard&) = delete;
    LoadReentrancyGuard& operator=(const LoadReentrancyGuard&) = delete;
    ~LoadReentrancyGuard() {
        loading() = false;
    }

private:
    static bool& loading() {
        static thread_local bool s_loading = false;
        return s_loading;
    }
};

}  // namespace

namespace {

/**
 * @brief Process-wide registry of runtime extension libraries that went through the two-phase handshake.
 *
 * Hard constraints (see the v5.5 architecture plan, §2.2.2):
 *  1. Intentional leak: the registry is never destructed. Otherwise the static destructors of libopenvino would
 *     destroy extension objects after the static objects of the (pinned, but statically already torn down) extension
 *     library.
 *  2. Key = canonical OS module base, so that the same module is recognized whatever path it was loaded from.
 *  3. Only a module that was pinned enters the registry. Failures before the pin (missing entry point, phase 1
 *     validation, duplicate extension name) are neither pinned nor cached: their module keeps a normal load handle and
 *     may be unloaded (the handle address could otherwise be reused). Failures after the pin (phase 2) are cached
 *     forever: the static state of the extension may be partially initialized and phase 2 must never run again.
 *  4. Single insert: the fast lookup and the whole slow path (query -> validate -> duplicate name check -> pin ->
 *     create -> insert) of a module are serialized by one mutex, so that concurrent loads create once.
 *  5. Scope: two-phase runtime extension libraries only. Legacy `create_extensions` libraries keep the per-Core
 *     SOExtension semantics: not pinned, not registered, not deduplicated.
 *  6. Duplicate extension name is an error: two different module bases reporting the same extension_name mean that
 *     the same extension is loaded twice from different paths.
 *  7. No re-entrancy: the mutex is not recursive and the module state is not valid until the slow path completed, so a
 *     load started from an extension callback of the same thread is rejected (see LoadReentrancyGuard).
 */
class RuntimeExtensionLibraryRegistry {
public:
    std::vector<ov::Extension::Ptr> load(const std::shared_ptr<void>& so, void* query_symbol, void* create_symbol);

private:
    std::mutex m_mutex;
    // Module base -> extensions created by that module, or the error phase 2 failed with (never retried).
    std::map<const void*, std::pair<std::vector<ov::Extension::Ptr>, std::string>> m_libraries;
    // extension_name -> module base that registered it.
    std::unordered_map<std::string, const void*> m_names;
};

std::vector<ov::Extension::Ptr> RuntimeExtensionLibraryRegistry::load(const std::shared_ptr<void>& so,
                                                                     void* query_symbol,
                                                                     void* create_symbol) {
    // Fast path: an already registered module. Only the base is taken here, the cache itself is checked under the lock.
    const void* base = ov::util::get_shared_object_base(query_symbol);
    // Taken before the mutex: it also covers the callbacks below, which must not start another load on this thread.
    LoadReentrancyGuard reentrancy_guard;
    std::lock_guard<std::mutex> lock(m_mutex);

    const auto it = m_libraries.find(base);
    if (it != m_libraries.end()) {
        const auto& entry = it->second;
        if (!entry.second.empty()) {
            // Phase 2 already failed for this pinned module: report the same error, never call it again.
            OPENVINO_THROW(entry.second);
        }
        return entry.first;
    }

    // Phase 1: identify the library. A failure here does not pin the module and is not cached. The buffer is exactly
    // sizeof(OvRuntimeExtensionInfo) bytes and everything in it is validated before any field is used (see
    // validate_runtime_extension_info).
    OvRuntimeExtensionInfo info{};
    info.struct_size = sizeof(info);
    const int32_t query_status = reinterpret_cast<ov_query_runtime_extension_fn>(query_symbol)(&info);
    OPENVINO_ASSERT(query_status == OV_EXT_STATUS_OK,
                    "Runtime extension query entry point failed with status ",
                    query_status);

    ov::detail::validate_runtime_extension_info(info,
                                                OV_RUNTIME_EXTENSION_ABI_MAJOR,
                                                OPENVINO_VERSION_MAJOR,
                                                OPENVINO_VERSION_MINOR,
                                                ov_runtime_extension_current_toolchain_flags());
    // Read extension_name only after ABI major and struct_size have been validated above.
    const std::string name = info_name(info);

    // Two different modules may not register the same extension: the same extension is being loaded twice from
    // different paths. Checked before the pin, so that a rejected copy is never pinned and never enters the registry.
    const auto name_it = m_names.find(name);
    if (name_it != m_names.end() && name_it->second != base) {
        OPENVINO_THROW("Cannot load runtime extension '",
                       name,
                       "': an extension with the same name was already loaded from another path");
    }

    // From now on the library is pinned for the process lifetime: nodes, models and compiled models created from its
    // code may outlive every ov::Core instance.
    const void* pinned_base = nullptr;
    try {
        pinned_base = ov::util::pin_shared_object(query_symbol);
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW("Cannot pin runtime extension '", name, "': ", e.what());
    }
    if (pinned_base != base) {
        OPENVINO_THROW("Cannot pin runtime extension '",
                       name,
                       "': the module base changed while it was being pinned");
    }
    // The name is taken as soon as the module is pinned: a copy of the same extension from another path must not be
    // pinned too, not even when phase 2 of this module fails below.
    m_names.emplace(name, pinned_base);

    // Phase 2: create the extension objects. The module is pinned, so a failure is cached forever.
    const auto create = reinterpret_cast<ov_create_runtime_extensions_fn>(create_symbol);
    // Caches the error under the pinned module base (it is never retried) and throws it.
    const auto fail = [&](const std::string& what) -> void {
        const std::string message = "Runtime extension '" + name + "' " + what;
        m_libraries.emplace(base, std::make_pair(std::vector<ov::Extension::Ptr>{}, message));
        OPENVINO_THROW(message);
    };

    OvRuntimeExtensionPayload payload{};
    payload.struct_size = static_cast<uint32_t>(sizeof(payload));
    const int32_t create_status = create(&payload);
    if (create_status != OV_EXT_STATUS_OK) {
        fail("create entry point failed with status " + std::to_string(create_status));
    }
    // ABI 1 has exactly one payload layout: the struct is frozen and every field of it is required.
    if (payload.struct_size != static_cast<uint32_t>(sizeof(OvRuntimeExtensionPayload))) {
        fail("returned a payload of " + std::to_string(payload.struct_size) + " bytes, which is not the size of "
             "OvRuntimeExtensionPayload this OpenVINO C ABI " + std::to_string(OV_RUNTIME_EXTENSION_ABI_MAJOR) +
             " expects (" + std::to_string(sizeof(OvRuntimeExtensionPayload)) +
             "): the library was built against another C ABI version");
    }
    // A payload without a destroy callback cannot be released: taking it over would leak it inside the library.
    if (payload.extension_payload != nullptr && payload.destroy_payload == nullptr) {
        fail("returned a payload without a destroy callback: the payload could never be released");
    }

    // The owner releases the payload through destroy_payload: it is destroyed when the last extension object is
    // released and also when any of the checks below fail, so the payload never leaks.
    // The library is pinned, so the payload owner does not need to keep it loaded: the SOExtension wrappers below are
    // the only holders of the library handle.
    std::shared_ptr<void> payload_owner;
    if (payload.extension_payload) {
        payload_owner = std::shared_ptr<void>(payload.extension_payload,
                                              [destroy = payload.destroy_payload](void* raw) noexcept {
                                                  if (raw && destroy) {
                                                      destroy(raw);
                                                  }
                                              });
    }

    // Bound checked before anything is allocated or iterated.
    if (payload.extension_count > OV_RUNTIME_EXTENSION_MAX_COUNT) {
        fail("returned " + std::to_string(payload.extension_count) +
             " extensions, more than the supported maximum of " + std::to_string(OV_RUNTIME_EXTENSION_MAX_COUNT));
    }

    if (payload.extension_count > 0 && (payload.extension_payload == nullptr || payload.get_extension == nullptr)) {
        fail("returned an incomplete payload");
    }

    std::vector<ov::Extension::Ptr> so_extensions;
    so_extensions.reserve(payload.extension_count);
    for (size_t i = 0; i < payload.extension_count; ++i) {
        auto* raw = static_cast<ov::Extension*>(payload.get_extension(payload.extension_payload, i));
        if (raw == nullptr) {
            fail("returned a null extension at index " + std::to_string(i));
        }
        ov::Extension::Ptr aliased(payload_owner, raw);
        so_extensions.emplace_back(std::make_shared<ov::detail::SOExtension>(aliased, so));
    }

    m_libraries.emplace(base, std::make_pair(so_extensions, std::string{}));
    return so_extensions;
}

RuntimeExtensionLibraryRegistry& runtime_extension_registry() {
    // Intentional leak: the registry must never be destructed (see constraint 1 of RuntimeExtensionLibraryRegistry).
    static auto* registry = new RuntimeExtensionLibraryRegistry();
    return *registry;
}

/**
 * @brief A runtime extension library that defines both of the two phase entry points, or neither (they are checked
 * together). A library that defines only one of them is a broken runtime extension library.
 *
 * The entry points must be defined by the library itself: a symbol lookup through the handle of a library also finds
 * the symbols of the libraries it depends on, so a legacy extension library that links a runtime extension library
 * would otherwise be taken for a runtime extension library and its dependency's handshake would run.
 */
enum class EntryPointState {
    NONE,
    PRE_RELEASE_CREATE_ONLY,
    QUERY_ONLY,
    TWO_PHASE
};

/**
 * @brief Runtime extension entry points of a library, already resolved, so that no symbol is looked up twice.
 */
struct RuntimeExtensionEntryPoints {
    EntryPointState state = EntryPointState::NONE;
    void* query_symbol = nullptr;
    void* create_symbol = nullptr;
};

RuntimeExtensionEntryPoints detect_entry_points(const std::shared_ptr<void>& so) {
    const auto own_entry = [&so](const char* name) -> void* {
        void* symbol = find_entry(so, name);
        return symbol != nullptr && ov::util::is_address_in_shared_object(so, symbol) ? symbol : nullptr;
    };
    RuntimeExtensionEntryPoints entries;
    entries.query_symbol = own_entry(OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME);
    entries.create_symbol = own_entry(OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME);
    if (entries.query_symbol != nullptr) {
        entries.state = entries.create_symbol != nullptr ? EntryPointState::TWO_PHASE : EntryPointState::QUERY_ONLY;
    } else {
        entries.state =
            entries.create_symbol != nullptr ? EntryPointState::PRE_RELEASE_CREATE_ONLY : EntryPointState::NONE;
    }
    return entries;
}

// The single-phase entry point of the pre-release ABI: the legacy extension interface (created in process, not exported
// by this library) uses the same symbol, so it is also the last resort of load_extensions().
constexpr const char* kCreateExtensionsEntryName = "create_extensions";

}  // namespace

bool ov::detail::has_extension_entry_points(const std::shared_ptr<void>& so) {
    if (detect_entry_points(so).state != EntryPointState::NONE) {
        return true;
    }
    return find_entry(so, kCreateExtensionsEntryName) != nullptr;
}

std::vector<ov::Extension::Ptr> ov::detail::load_extensions(std::shared_ptr<void>& so) {
    const auto entries = detect_entry_points(so);
    switch (entries.state) {
    case EntryPointState::TWO_PHASE:
        // The symbols resolved above are handed over: no second dlsym of the same library.
        return runtime_extension_registry().load(so, entries.query_symbol, entries.create_symbol);
    case EntryPointState::PRE_RELEASE_CREATE_ONLY:
        // A library that exports only the create entry point was built against the first, single-phase (pre-release)
        // runtime extension ABI.
        OPENVINO_THROW(kPreReleaseAbiMessage);
    case EntryPointState::QUERY_ONLY:
        OPENVINO_THROW("Cannot load runtime extension: library does not export the '",
                       OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME,
                       "' entry point");
    case EntryPointState::NONE:
    default:
        break;
    }

    using CreateFunction = void(std::vector<Extension::Ptr>&);
    std::vector<Extension::Ptr> extensions;
    void* create_extensions = find_entry(so, kCreateExtensionsEntryName);
    if (create_extensions == nullptr) {
        OPENVINO_THROW(kNoExtensionEntryPointPrefix,
                       ". The library exports neither runtime extension entry points nor '",
                       kCreateExtensionsEntryName,
                       "'");
    }
    reinterpret_cast<CreateFunction*>(create_extensions)(extensions);

    std::vector<Extension::Ptr> so_extensions;
    so_extensions.reserve(extensions.size());
    for (auto&& ex : extensions) {
        so_extensions.emplace_back(std::make_shared<SOExtension>(ex, so));
    }
    return so_extensions;
}

std::vector<ov::Extension::Ptr> ov::detail::load_extensions(const std::filesystem::path& path) {
    const auto resolved_path = resolve_extension_path(path);
    std::shared_ptr<void> so;
    try {
        so = ov::util::load_shared_object(resolved_path);
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW(kNoExtensionEntryPointPrefix, ". This error happened: ", e.what());
    }
    return load_extensions(so);
}
