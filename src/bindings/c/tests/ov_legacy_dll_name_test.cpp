// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// With ENABLE_WIN_LIBRARY_SUFFIX, openvino_c.dll / openvino.dll only forward to the versioned DLLs
// (openvino_c2700.dll / openvino2700.dll) this test is linked to.

#if defined(_WIN32) && defined(OV_LEGACY_C_DLL)
#    include <gtest/gtest.h>
#    include <windows.h>

#    include "openvino/c/openvino.h"

TEST(ov_legacy_dll_name_test, linked_runtime_does_not_load_legacy_names) {
    EXPECT_EQ(GetModuleHandleA(OV_LEGACY_C_DLL), nullptr);
    EXPECT_EQ(GetModuleHandleA(OV_LEGACY_CORE_DLL), nullptr);
}

TEST(ov_legacy_dll_name_test, c_api_by_name_resolves_into_linked_runtime) {
    HMODULE legacy = LoadLibraryA(OV_LEGACY_C_DLL);
    ASSERT_NE(legacy, nullptr) << GetLastError();
    EXPECT_EQ(reinterpret_cast<void*>(GetProcAddress(legacy, "ov_core_create")),
              reinterpret_cast<void*>(&ov_core_create));
    auto key = reinterpret_cast<const char**>(GetProcAddress(legacy, "ov_property_key_cache_dir"));
    ASSERT_NE(key, nullptr);
    EXPECT_STREQ(*key, ov_property_key_cache_dir);
    FreeLibrary(legacy);
    EXPECT_EQ(GetModuleHandleA(OV_LEGACY_C_DLL), nullptr);
}

TEST(ov_legacy_dll_name_test, core_by_name_resolves_into_linked_runtime) {
    HMODULE core = GetModuleHandleA(OV_CORE_DLL);
    ASSERT_NE(core, nullptr);
    HMODULE legacy = LoadLibraryA(OV_LEGACY_CORE_DLL);
    ASSERT_NE(legacy, nullptr) << GetLastError();
    for (const char* name : {"get_openvino_version", "??_7Exception@ov@@6B@"}) {
        EXPECT_NE(GetProcAddress(core, name), nullptr) << name;
        EXPECT_EQ(GetProcAddress(legacy, name), GetProcAddress(core, name)) << name;
    }
    FreeLibrary(legacy);
}
#endif
