// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-1: two-phase C ABI handshake, phase 1 validation and the process-wide runtime extension library registry.

#include <gtest/gtest.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#    include <dlfcn.h>
#endif

#include "openvino/core/except.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/core/version.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/shared_object.hpp"
#include "test_utils.hpp"

namespace {

using ov_ext_test::mock_library;

constexpr const char* kPreReleaseAbiMessage = "pre-release runtime-extension ABI";

OvRuntimeExtensionInfo make_valid_info() {
    OvRuntimeExtensionInfo info{};
    info.struct_size = sizeof(info);
    info.abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;
    info.ov_version_major = OPENVINO_VERSION_MAJOR;
    info.ov_version_minor = OPENVINO_VERSION_MINOR;
    info.ov_version_patch = OPENVINO_VERSION_PATCH;
    info.toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();
    info.extension_name = "test";
    info.extension_version = "0";
    return info;
}

void validate(const OvRuntimeExtensionInfo& info, uint32_t host_major = OPENVINO_VERSION_MAJOR) {
    ov::detail::validate_runtime_extension_info(info,
                                                OV_RUNTIME_EXTENSION_ABI_MAJOR,
                                                host_major,
                                                OPENVINO_VERSION_MINOR,
                                                ov_runtime_extension_current_toolchain_flags());
}

/// A symbol of the mock library, e.g. its phase 2 call counter.
template <typename Fn>
Fn mock_function(const std::shared_ptr<void>& so, const char* name) {
    return reinterpret_cast<Fn>(ov::util::get_symbol(so, name));
}

uint32_t create_calls(const std::shared_ptr<void>& so) {
    return mock_function<uint32_t (*)()>(so, "ov_runtime_ext_mock_create_calls")();
}

int destroy_count(const std::shared_ptr<void>& so) {
    return mock_function<int (*)()>(so, "ov_runtime_ext_mock_destroy_count")();
}

/// Asserts that the library at path is already loaded and pinned (no handle is needed to keep it loaded).
void expect_pinned(const std::filesystem::path& path) {
#ifndef _WIN32
    void* probe = dlopen(path.c_str(), RTLD_NOLOAD | RTLD_NOW);
    // dlerror() consumes the error: it must be called once, before it is used.
    const char* err = dlerror();
    EXPECT_NE(probe, nullptr) << path << " is not pinned: " << (err ? err : "");
    if (probe != nullptr) {
        dlclose(probe);
    }
#else
    (void)path;
#endif
}

/// Asserts that no reference to the library at path is held any more, i.e. it is not pinned.
void expect_not_pinned(const std::filesystem::path& path) {
#ifndef _WIN32
    void* probe = dlopen(path.c_str(), RTLD_NOLOAD | RTLD_NOW);
    EXPECT_EQ(probe, nullptr) << path << " is pinned, but it was never accepted";
    if (probe != nullptr) {
        dlclose(probe);
    }
#else
    (void)path;
#endif
}

}  // namespace

TEST(RuntimeExtensionHandshake, ValidateCurrentVersion) {
    EXPECT_NO_THROW(validate(make_valid_info()));
}

TEST(RuntimeExtensionHandshake, ValidateRejectsOtherVersions) {
    auto older = make_valid_info();
    older.ov_version_major -= 2;
    EXPECT_THROW(validate(older, OPENVINO_VERSION_MAJOR - 1), ov::Exception);
    auto newer = make_valid_info();
    newer.ov_version_minor += 7;  // pretend the extension was built for another release
    EXPECT_THROW(validate(newer), ov::Exception);
    try {
        validate(newer);
        FAIL() << "an extension built for another release must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("was built for OpenVINO"), std::string::npos) << msg;
        EXPECT_NE(msg.find("Rebuild the extension"), std::string::npos) << msg;
    }
}

TEST(RuntimeExtensionHandshake, ValidateRejectsAbiAndToolchainMismatch) {
    auto abi_major = make_valid_info();
    abi_major.abi_major += 1;
    EXPECT_THROW(validate(abi_major), ov::Exception);
    auto toolchain = make_valid_info();
    toolchain.toolchain_abi_flags ^= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
    EXPECT_THROW(validate(toolchain), ov::Exception);
    try {
        validate(toolchain);
        FAIL() << "an extension built with an incompatible toolchain must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("incompatible C++ toolchain"), std::string::npos) << msg;
        EXPECT_NE(msg.find("test"), std::string::npos) << msg;
    }
    try {
        validate(abi_major);
        FAIL() << "an extension built against another ABI major must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("is not supported by OpenVINO C ABI version"), std::string::npos) << msg;
    }
}

TEST(RuntimeExtensionHandshake, ValidateDoesNotReadPointersOfOtherAbiMajor) {
    // A different ABI major may change the layout: the string pointers must not be dereferenced before the check.
    auto info = make_valid_info();
    info.abi_major += 1;
    info.extension_name = reinterpret_cast<const char*>(0x10);
    info.extension_version = reinterpret_cast<const char*>(0x10);
    EXPECT_THROW(validate(info), ov::Exception);
}

TEST(RuntimeExtensionHandshake, ValidateRejectsMissingOrEmptyIdentity) {
    auto small = make_valid_info();
    small.struct_size = 16;
    EXPECT_THROW(validate(small), ov::Exception);
    try {
        validate(small);
        FAIL() << "an info smaller than the frozen prefix must be rejected";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("is too small"), std::string::npos) << e.what();
    }
    auto prefix_only = make_valid_info();
    prefix_only.struct_size = OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE;
    try {
        validate(prefix_only);
        FAIL() << "an info that ends at the frozen prefix must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("is not the size of OvRuntimeExtensionInfo"), std::string::npos) << msg;
    }
    auto no_name = make_valid_info();
    no_name.extension_name = nullptr;
    EXPECT_THROW(validate(no_name), ov::Exception);
    auto empty_version = make_valid_info();
    empty_version.extension_version = "";
    EXPECT_THROW(validate(empty_version), ov::Exception);
    try {
        validate(empty_version);
        FAIL() << "an empty version must be rejected";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("empty name or version"), std::string::npos) << e.what();
    }
}

TEST(RuntimeExtensionHandshake, Abi1SizesAreFrozen) {
    // The layout of both structs is frozen by the C ABI major version: a field cannot be added to it.
    EXPECT_EQ(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE, 20u);
    EXPECT_EQ(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE, offsetof(OvRuntimeExtensionInfo, ov_version_patch) + 4u);
    // Neither struct has a required-to-be-zero slot: the tail of each one is its last real field.
    EXPECT_EQ(sizeof(OvRuntimeExtensionInfo), sizeof(void*) == 8 ? 48u : 36u);
    EXPECT_EQ(sizeof(OvRuntimeExtensionPayload), sizeof(void*) == 8 ? 40u : 20u);
    EXPECT_EQ(offsetof(OvRuntimeExtensionInfo, toolchain_abi_flags), 20u);
    EXPECT_EQ(offsetof(OvRuntimeExtensionInfo, extension_name), sizeof(void*) == 8 ? 32u : 28u);
    // The layout is not padding-free on a 64-bit platform: the 32-bit fields of the info end at 28 and its first
    // pointer starts at 32, the payload's struct_size ends at 4 and its first pointer starts at 8. Those 4 bytes are
    // not a field, and the exact sizes above are what keeps a field from being placed into them.
    EXPECT_EQ(offsetof(OvRuntimeExtensionInfo, compiler_id) + sizeof(uint32_t),
              offsetof(OvRuntimeExtensionInfo, extension_name) - (sizeof(void*) == 8 ? 4u : 0u));
    EXPECT_EQ(offsetof(OvRuntimeExtensionPayload, struct_size) + sizeof(uint32_t),
              offsetof(OvRuntimeExtensionPayload, extension_payload) - (sizeof(void*) == 8 ? 4u : 0u));
    EXPECT_EQ(offsetof(OvRuntimeExtensionPayload, destroy_payload) + sizeof(ov_runtime_extension_destroy_fn),
              sizeof(OvRuntimeExtensionPayload));
}

// The entry points generated by OPENVINO_RUNTIME_EXTENSION_ENTRY (the "pair" test library is built with the macro).
TEST(RuntimeExtensionHandshake, GeneratedQueryHonoursTheHostInfoSize) {
    auto so = ov::util::load_shared_object(mock_library("pair"));
    auto query = mock_function<ov_query_runtime_extension_fn>(so, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME);

    const auto call = [&](uint32_t host_size, uint32_t& written, OvRuntimeExtensionInfo& info) {
        info = {};
        info.struct_size = host_size;
        const auto status = query(&info);
        written = info.struct_size;
        return status;
    };

    uint32_t written = 0;
    OvRuntimeExtensionInfo info{};
    EXPECT_EQ(call(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE, written, info), OV_EXT_STATUS_OK);
    EXPECT_EQ(written, OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE);
    EXPECT_EQ(info.abi_major, OV_RUNTIME_EXTENSION_ABI_MAJOR);
    EXPECT_EQ(info.ov_version_major, static_cast<uint32_t>(OPENVINO_VERSION_MAJOR));
    EXPECT_EQ(call(sizeof(OvRuntimeExtensionInfo), written, info), OV_EXT_STATUS_OK);
    EXPECT_EQ(written, sizeof(OvRuntimeExtensionInfo));
    EXPECT_STREQ(info.extension_name, "test_pair_extension");
    EXPECT_EQ(call(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE - 1, written, info), OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL);
}

TEST(RuntimeExtensionHandshake, GeneratedCreateHonoursTheHostPayloadSize) {
    auto so = ov::util::load_shared_object(mock_library("pair"));
    auto create = mock_function<ov_create_runtime_extensions_fn>(so, OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME);

    const auto call = [&](uint32_t host_size, uint32_t& written) {
        OvRuntimeExtensionPayload payload{};
        payload.struct_size = host_size;
        const auto status = create(&payload);
        written = payload.struct_size;
        if (status == OV_EXT_STATUS_OK && payload.destroy_payload) {
            payload.destroy_payload(payload.extension_payload);
        }
        return status;
    };

    uint32_t written = 0;
    EXPECT_EQ(call(sizeof(OvRuntimeExtensionPayload), written), OV_EXT_STATUS_OK);
    EXPECT_EQ(written, sizeof(OvRuntimeExtensionPayload));
    EXPECT_EQ(call(sizeof(OvRuntimeExtensionPayload) - 1, written), OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL);
}

TEST(RuntimeExtensionHandshake, IncompleteEntryPointsAreRejectedWithATargetedDiagnostic) {
    auto pre_release = ov::util::load_shared_object(mock_library("pre_release_create_only"));
    // A library that exports one of the two entry points is not a legacy library: load_extensions() routes it through
    // the runtime extension path, so neither an incomplete set nor the pre-release ABI is ever mistaken for a fallback.
    try {
        ov::detail::load_extensions(pre_release);
        FAIL() << "a create-only library must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(kPreReleaseAbiMessage), std::string::npos) << msg;
        EXPECT_EQ(msg.find("Cannot find entry point"), std::string::npos) << msg;
    }
    // Never pinned, never created, so no extension can be created twice later.
    EXPECT_EQ(create_calls(pre_release), 0u);

    auto query_only = ov::util::load_shared_object(mock_library("query_only"));
    try {
        ov::detail::load_extensions(query_only);
        FAIL() << "a query-only library must not fall back to the legacy entry point";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME), std::string::npos) << msg;
        EXPECT_EQ(msg.find("Cannot find entry point"), std::string::npos) << msg;
    }
    EXPECT_THROW(ov::detail::load_extensions(query_only), ov::Exception);
}

TEST(RuntimeExtensionHandshake, PhaseOneFailuresNeverCallCreate) {
    for (const auto* kind : {"ov_next_minor",
                             "ov_prev_major",
                             "ov_prev_release",
                             "abi_major",
                             "toolchain",
                             "small_struct"}) {
        SCOPED_TRACE(kind);
        {
            const auto path = mock_library(kind);
            auto so = ov::util::load_shared_object(path);
            const int destroyed_before = destroy_count(so);
            EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
            EXPECT_EQ(create_calls(so), 0u) << "phase 2 must never run after a phase 1 failure";
            EXPECT_EQ(destroy_count(so), destroyed_before);
            // load_extensions() must not fall back to the legacy entry point for a runtime extension library.
            EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
        }
        // No handle is left: a library rejected in phase 1 must be unloaded, never pinned.
        expect_not_pinned(mock_library(kind));
    }
}

// N1-d: the library built for the previous release (N-1) and the one built for this release are never mixed: the
// version window is closed, whichever release is the host.
namespace {

/// The phase 1 result of a mock library; the library stays loaded until the destructor.
struct LoadedInfo {
    explicit LoadedInfo(const char* mock_kind) : so(ov::util::load_shared_object(mock_library(mock_kind))) {
        auto query = mock_function<ov_query_runtime_extension_fn>(so, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME);
        info.struct_size = sizeof(info);
        EXPECT_EQ(query(&info), OV_EXT_STATUS_OK);
    }
    std::shared_ptr<void> so;
    OvRuntimeExtensionInfo info{};
};

void validate_as_host(const OvRuntimeExtensionInfo& info, uint32_t host_major, uint32_t host_minor) {
    ov::detail::validate_runtime_extension_info(info,
                                                OV_RUNTIME_EXTENSION_ABI_MAJOR,
                                                host_major,
                                                host_minor,
                                                ov_runtime_extension_current_toolchain_flags());
}

}  // namespace

TEST(RuntimeExtensionHandshake, PrevReleaseInfoMatchesOnlyAPrevReleaseHost) {
    LoadedInfo prev_library("ov_prev_release");
    LoadedInfo current_library("ok");
    const auto& prev = prev_library.info;
    const auto& current = current_library.info;
    EXPECT_EQ(prev.ov_version_major, static_cast<uint32_t>(OV_EXT_PREV_RELEASE_MAJOR));
    EXPECT_EQ(prev.ov_version_minor, static_cast<uint32_t>(OV_EXT_PREV_RELEASE_MINOR));

    // host = this release
    EXPECT_THROW(validate_as_host(prev, OPENVINO_VERSION_MAJOR, OPENVINO_VERSION_MINOR), ov::Exception);
    EXPECT_NO_THROW(validate_as_host(current, OPENVINO_VERSION_MAJOR, OPENVINO_VERSION_MINOR));
    // host = N-1
    EXPECT_NO_THROW(validate_as_host(prev, OV_EXT_PREV_RELEASE_MAJOR, OV_EXT_PREV_RELEASE_MINOR));
    EXPECT_THROW(validate_as_host(current, OV_EXT_PREV_RELEASE_MAJOR, OV_EXT_PREV_RELEASE_MINOR), ov::Exception);
}

TEST(RuntimeExtensionHandshake, LegacyEntryFallback) {
    auto so = ov::util::load_shared_object(mock_library("legacy"));
    // Only the legacy create_extensions entry point: it is taken as a legacy library, never as a runtime extension.
    std::vector<ov::Extension::Ptr> exts;
    EXPECT_NO_THROW(exts = ov::detail::load_extensions(so));
    EXPECT_EQ(exts.size(), 1u);
}

#ifdef __linux__
TEST(RuntimeExtensionHandshake, EntryPointsOfADependencyAreNotTheLibrarysOwn) {
    // The library defines only create_extensions, but the symbol of its dependency is visible through its handle: the
    // dependency's two-phase entry points must not make a legacy library a runtime extension library.
    auto dependency = ov::util::load_shared_object(mock_library("dependency"));
    auto so = ov::util::load_shared_object(mock_library("legacy_linked"));
    ASSERT_NE(dlsym(so.get(), OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME), nullptr)
        << "precondition: the entry point of the dependency is visible through this library";
    ASSERT_NE(dlsym(dependency.get(), OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME), nullptr);

    std::vector<ov::Extension::Ptr> exts;
    ASSERT_NO_THROW(exts = ov::detail::load_extensions(so));
    EXPECT_EQ(exts.size(), 1u);
    EXPECT_EQ(create_calls(dependency), 0u) << "the dependency's handshake ran instead of create_extensions";
}

TEST(RuntimeExtensionHandshake, ADependencyDoesNotGiveAPlainLibraryEntryPoints) {
    auto so = ov::util::load_shared_object(mock_library("plain_linked"));
    ASSERT_NE(dlsym(so.get(), OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME), nullptr)
        << "precondition: the entry point of the dependency is visible through this library";
    EXPECT_FALSE(ov::detail::has_extension_entry_points(so));
}
#endif

TEST(RuntimeExtensionHandshake, CoreAddExtensionReportsHandshakeError) {
    ov::Core core;
    try {
        core.add_extension(mock_library("ov_next_minor"));
        FAIL() << "add_extension must fail";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("was built for OpenVINO"), std::string::npos) << msg;
        EXPECT_EQ(msg.find("Cannot find entry point"), std::string::npos) << msg;
    }
}

TEST(RuntimeExtensionHandshake, RealExtensionDuplicateLoadIsIdempotent) {
    ov::Core core;
    EXPECT_NO_THROW(core.add_extension(ov_ext_test::extension_library()));
    EXPECT_NO_THROW(core.add_extension(ov_ext_test::extension_library()));
}

//
// Process-wide RuntimeExtensionLibraryRegistry: phase 2 runs once per module, a failure after the pin is cached, and a
// module that failed before the pin is not pinned and is retried.
//

TEST(RuntimeExtensionRegistry, PhaseTwoRunsOncePerModuleAcrossLoadsAndCores) {
    ov::Core core1;
    ov::Core core2;
    core1.add_extension(mock_library("ok"));
    const auto calls_after_first = create_calls(ov::util::load_shared_object(mock_library("ok")));
    EXPECT_EQ(calls_after_first, 1u);

    // A second Core, the same Core again and a direct loader get the same objects without a second phase 2.
    EXPECT_NO_THROW(core2.add_extension(mock_library("ok")));
    EXPECT_NO_THROW(core1.add_extension(mock_library("ok")));
    auto exts = ov::detail::load_extensions(mock_library("ok"));
    EXPECT_EQ(exts.size(), 1u);
    EXPECT_EQ(create_calls(ov::util::load_shared_object(mock_library("ok"))), calls_after_first);

    // Repeated loads return the exact same underlying extension objects (process-wide module-base dedup).
    auto exts2 = ov::detail::load_extensions(mock_library("ok"));
    ASSERT_EQ(exts2.size(), 1u);
    auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(exts.front());
    auto so_ext2 = std::dynamic_pointer_cast<ov::detail::SOExtension>(exts2.front());
    ASSERT_NE(so_ext, nullptr);
    ASSERT_NE(so_ext2, nullptr);
    EXPECT_EQ(so_ext->extension().get(), so_ext2->extension().get());
}

TEST(RuntimeExtensionRegistry, ConcurrentLoadsCreateOnce) {
    // A library of its own, so that phase 2 has not run yet whatever the order of the tests.
    const auto path = mock_library("concurrent");
    const auto calls_before = create_calls(ov::util::load_shared_object(path));
    EXPECT_EQ(calls_before, 0u);
    std::atomic<int> successes{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&]() {
            try {
                ov::Core core;
                core.add_extension(path);
                ++successes;
            } catch (...) {
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    EXPECT_EQ(successes.load(), 8);
    EXPECT_EQ(create_calls(ov::util::load_shared_object(path)), 1u) << "concurrent loads must create the extensions once";
}

TEST(RuntimeExtensionRegistry, FailureAfterThePinIsCachedAndNeverRetried) {
    auto so = ov::util::load_shared_object(mock_library("create_fail"));
    EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
    EXPECT_EQ(create_calls(so), 1u);

    // Every later load of the same (pinned) module reports the cached error without calling phase 2 again.
    for (int i = 0; i < 3; ++i) {
        EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
        ov::Core core;
        EXPECT_THROW(core.add_extension(mock_library("create_fail")), ov::Exception);
    }
    EXPECT_EQ(create_calls(so), 1u);
    EXPECT_EQ(mock_function<uint32_t (*)()>(so, "ov_runtime_ext_mock_create_calls_after_failure")(), 0u);
}

TEST(RuntimeExtensionRegistry, SameExtensionFromTwoCopiesIsRefusedBeforeThePin) {
    // Two files with the same content (two different inodes) that report the same extension_name.
    const auto first = mock_library("duplicate_a");
    const auto second = mock_library("duplicate_b");
    ASSERT_NE(first, second);
    ov::Core core;
    ASSERT_NO_THROW(core.add_extension(first));
    {
        auto second_so = ov::util::load_shared_object(second);
        EXPECT_EQ(create_calls(second_so), 0u);
        try {
            core.add_extension(second);
            FAIL() << "the second copy of the same extension must be refused";
        } catch (const ov::Exception& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("ov_runtime_ext_mock_duplicate"), std::string::npos) << msg;
            EXPECT_NE(msg.find("same name was already loaded from another path"), std::string::npos) << msg;
        }
        // Refused before the pin: phase 2 never ran and the refusal is not cached, so it repeats identically.
        EXPECT_EQ(create_calls(second_so), 0u);
    }
    // Every handle of the refused copy is released here: it must not be pinned (while the accepted one is).
    expect_not_pinned(second);
    expect_pinned(first);
    EXPECT_THROW(core.add_extension(second), ov::Exception);
    expect_not_pinned(second);
}

#ifndef _WIN32
TEST(RuntimeExtensionRegistry, SameFileBySymlinkIsTheSameModule) {
    // A library of its own, so that phase 2 has not run yet whatever the order of the tests.
    const auto path = ov_ext_test::mock_library("symlink");
    ov_ext_test::TempDir dir;
    const std::filesystem::path link = dir.path() / "link_to_mock.so";
    std::error_code ec;
    std::filesystem::create_symlink(path, link, ec);
    if (ec) {
        GTEST_SKIP() << "symbolic links are not supported: " << ec.message();
    }
    const auto calls_before = create_calls(ov::util::load_shared_object(path));
    EXPECT_EQ(calls_before, 0u);

    // The symlink is loaded directly, without weakly_canonical (the loader of a path resolves it, this one does not):
    // the registry must still recognize the module by its base.
    auto so = ov::util::load_shared_object(link);
    auto from_link = ov::detail::load_extensions(so);
    EXPECT_EQ(from_link.size(), 1u);
    EXPECT_EQ(create_calls(so), 1u);

    // The real path resolves to the same module and gets the same extensions without a second phase 2.
    auto from_path = ov::detail::load_extensions(path);
    EXPECT_EQ(from_path.size(), 1u);
    EXPECT_EQ(from_path.front(), from_link.front());
    EXPECT_EQ(create_calls(ov::util::load_shared_object(path)), 1u);

    // A Core sees the same registry.
    ov::Core core;
    EXPECT_NO_THROW(core.add_extension(link));
    EXPECT_EQ(create_calls(ov::util::load_shared_object(path)), 1u);
}
#endif

//
// Issue #3: a phase 1 / phase 2 result the host cannot trust is rejected before anything is adopted. Neither a rejected
// phase 1 nor a rejected payload pins the module, so each library is loaded afresh here.
//

TEST(RuntimeExtensionValidation, RejectsAStructSizeThatDiffersFromTheHostLayout) {
    // The C ABI version freezes the layout: a library reports the size it was built with, and any size other than the
    // one of the host struct means it was built against another version. Nothing bigger than the host struct is read.
    // Both deltas must stay below the size of the struct: the smaller info is derived by subtracting them as uint32_t.
    for (const uint32_t delta : {1u, 8u}) {
        auto bigger = make_valid_info();
        bigger.struct_size = static_cast<uint32_t>(sizeof(OvRuntimeExtensionInfo)) + delta;
        try {
            validate(bigger);
            FAIL() << "an info of another size must be rejected";
        } catch (const ov::Exception& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("is not the size of OvRuntimeExtensionInfo"), std::string::npos) << msg;
            EXPECT_NE(msg.find("another C ABI version"), std::string::npos) << msg;
        }
        auto smaller = make_valid_info();
        smaller.struct_size = static_cast<uint32_t>(sizeof(OvRuntimeExtensionInfo)) - delta;
        EXPECT_THROW(validate(smaller), ov::Exception);
    }

    // A library that writes back the size of its own, larger info is rejected before phase 2 runs.
    auto so = ov::util::load_shared_object(mock_library("struct_size_too_large"));
    EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
    EXPECT_EQ(create_calls(so), 0u) << "phase 2 must never run for a rejected phase 1";
    so.reset();
    expect_not_pinned(mock_library("struct_size_too_large"));
}

TEST(RuntimeExtensionValidation, RejectsAPayloadSizeThatDiffersFromTheHostLayout) {
    // The same exact-size rule as phase 1, on the payload: a library that reports the size of its own, larger payload
    // was built against another C ABI version, and phase 2 already ran for the (pinned) module, so the failure is
    // cached.
    auto so = ov::util::load_shared_object(mock_library("payload_size_too_large"));
    EXPECT_EQ(create_calls(so), 0u);
    EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
    EXPECT_EQ(create_calls(so), 1u);
    so.reset();
    expect_pinned(mock_library("payload_size_too_large"));
}

TEST(RuntimeExtensionValidation, RejectsAnExtensionCountAboveTheUpperBound) {
    // extension_count is what the host reserves and iterates: it is bounded before anything is allocated.
    auto so = ov::util::load_shared_object(mock_library("payload_count_overflow"));
    const int destroyed_before = destroy_count(so);
    try {
        ov::detail::load_extensions(so);
        FAIL() << "an extension_count above the supported maximum must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("more than the supported maximum"), std::string::npos) << msg;
        EXPECT_NE(msg.find(std::to_string(OV_RUNTIME_EXTENSION_MAX_COUNT)), std::string::npos) << msg;
    }
    // The payload is released by the library itself: nothing is leaked and nothing is adopted.
    EXPECT_EQ(destroy_count(so), destroyed_before + 1);
    so.reset();
    expect_pinned(mock_library("payload_count_overflow"));
}

TEST(RuntimeExtensionValidation, RejectsAPayloadWithoutDestroyCallback) {
    // Extensions without a way to release their payload: taking them over would leak them inside the library.
    auto so = ov::util::load_shared_object(mock_library("payload_no_destroy"));
    const int destroyed_before = destroy_count(so);
    try {
        ov::detail::load_extensions(so);
        FAIL() << "a payload without destroy_payload must be rejected";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("without a destroy callback"), std::string::npos) << msg;
        EXPECT_NE(msg.find("ov_runtime_ext_mock_payload_no_destroy"), std::string::npos) << msg;
    }
    EXPECT_EQ(destroy_count(so), destroyed_before) << "a payload the host cannot destroy must not be touched";
    so.reset();
    expect_pinned(mock_library("payload_no_destroy"));
}

//
// Issue #6: a phase 2 entry point that loads a library again gets a clear reentrancy exception instead of a deadlock
// (the registry serializes the whole handshake of a module under one non-recursive mutex). A silent deadlock instead of
// a diagnostic fails these tests by timeout; the mocks record the attempt before they call the loader.
//

namespace {

void expect_reentrancy_diagnostic(const std::shared_ptr<void>& so) {
    EXPECT_EQ(mock_function<uint32_t (*)()>(so, "ov_runtime_ext_mock_reentrant_load_attempts")(), 1u)
        << "phase 2 must have attempted the nested load exactly once";
    const std::string msg = mock_function<const char* (*)()>(so, "ov_runtime_ext_mock_reentrant_load_error")();
    EXPECT_NE(msg.find("re-entrant extension loading is not supported"), std::string::npos) << msg;
    EXPECT_NE(msg.find("ov_create_runtime_extensions"), std::string::npos) << msg;
}

}  // namespace

TEST(RuntimeExtensionReentrancy, NestedLoadOfTheSameLibraryThrows) {
    auto so = ov::util::load_shared_object(mock_library("reentrant_load"));
    EXPECT_EQ(create_calls(so), 0u);
    // Only the nested load is rejected: phase 2 of the library completes and the outer load succeeds.
    std::vector<ov::Extension::Ptr> exts;
    EXPECT_NO_THROW(exts = ov::detail::load_extensions(so));
    EXPECT_EQ(exts.size(), 1u);
    EXPECT_EQ(create_calls(so), 1u);
    expect_reentrancy_diagnostic(so);
}

TEST(RuntimeExtensionReentrancy, CoreAddExtensionFromPhaseTwoOfAnExtensionThrows) {
    auto so = ov::util::load_shared_object(mock_library("reentrant_core"));
    EXPECT_EQ(create_calls(so), 0u);
    ov::Core core;
    EXPECT_NO_THROW(core.add_extension(mock_library("reentrant_core")));
    EXPECT_EQ(create_calls(so), 1u);
    expect_reentrancy_diagnostic(so);
}

TEST(RuntimeExtensionRegistry, LoadedModuleStaysPinnedAfterHandlesReleased) {
    // A library of its own, so that phase 2 has not run yet whatever the order of the tests.
    const auto path = mock_library("pinned");
    {
        auto so = ov::util::load_shared_object(path);
        EXPECT_EQ(ov::detail::load_extensions(so).size(), 1u);
        EXPECT_EQ(create_calls(so), 1u);
    }
    // The only handle of the test is released: the accepted library must be pinned for the process lifetime.
    expect_pinned(path);
}
