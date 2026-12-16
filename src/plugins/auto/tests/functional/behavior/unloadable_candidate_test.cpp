// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// AUTO must skip a candidate whose plugin library cannot be loaded and use the next one.

#include "auto_func_test.hpp"
#include "common_test_utils/file_utils.hpp"
#include "openvino/util/file_util.hpp"

using namespace ov::auto_plugin::tests;

TEST_F(AutoFuncTests, compileSkipsUnloadableAutoCandidate) {
    const std::string broken_plugin_name{"MOCK_BROKEN"};
    OV_ASSERT_NO_THROW(core.register_plugin("not_existing_plugin_library", broken_plugin_name));

    // The broken candidate is skipped and MOCK_CPU is used.
    OV_ASSERT_NO_THROW(core.compile_model(model_can_batch, "AUTO:" + broken_plugin_name + ",MOCK_CPU"));

    // With no usable candidate AUTO reports its own error, not the loader's.
    ASSERT_THROW_WITH_MESSAGE(core.compile_model(model_can_batch, "AUTO:" + broken_plugin_name),
                              ov::Exception,
                              "No available device to filter AUTO plugin");
}

TEST_F(AutoFuncTests, compileSkipsCandidateWithoutPluginEntryPoint) {
    const std::string no_entry_name{"NO_ENTRY_POINT"};
    // The core runtime library is always built, is loadable and exports no plugin entry point.
    const auto lib_path = ov::util::make_plugin_library_name(ov::test::utils::getExecutableDirectory(),
                                                             std::string("openvino") + OV_BUILD_POSTFIX);
    ASSERT_TRUE(ov::util::file_exists(lib_path)) << lib_path;
    OV_ASSERT_NO_THROW(core.register_plugin(lib_path, no_entry_name));

    OV_ASSERT_NO_THROW(core.compile_model(model_can_batch, "AUTO:" + no_entry_name + ",MOCK_CPU"));
}
