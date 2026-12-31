// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Runtime extensions are never loaded implicitly: a library is loaded only by ov::Core::add_extension(), and only
// into the ov::Core object that was given its path.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/file_util.hpp"
#include "test_utils.hpp"

namespace fs = std::filesystem;
using namespace ov_ext_test;

namespace {

std::shared_ptr<ov::Model> make_scale_add_model() {
    return ov_ext_test::make_scale_add_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f);
}

void copy_into(const fs::path& lib, const fs::path& dir) {
    fs::copy_file(lib, dir / lib.filename(), fs::copy_options::overwrite_existing);
}

// A fresh ov::Core must fail to read the model with the unsupported operation error and must not print anything.
void expect_op_not_loaded(const SerializedModel& ir) {
    testing::internal::CaptureStderr();
    std::string message;
    try {
        ov::Core core;
        core.read_model(ir.xml, ir.weights());
    } catch (const ov::Exception& e) {
        message = e.what();
    }
    const auto err = testing::internal::GetCapturedStderr();
    EXPECT_NE(message.find("SampleScaleAdd"), std::string::npos)
        << "read_model must fail with the unsupported op error: " << message;
    EXPECT_TRUE(err.empty()) << err;
}

}  // namespace

TEST(RuntimeExtensionLoading, EnvironmentDirectoryIsIgnored) {
    TempDir dir;
    copy_into(sample_library(), dir.path());
    copy_into(mock_library("ov_next_minor"), dir.path());
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());

    const auto ir = serialize(make_scale_add_model());
    expect_op_not_loaded(ir);
}

// The extension is registered in the ov::Core object that called add_extension() only.
TEST(RuntimeExtensionLoading, CoresAreIndependent) {
    const auto ir = serialize(make_scale_add_model());
    ov::Core with_extension;
    ov::Core without_extension;
    with_extension.add_extension(sample_library());

    EXPECT_NO_THROW(with_extension.read_model(ir.xml, ir.weights()));
    EXPECT_THROW(without_extension.read_model(ir.xml, ir.weights()), ov::Exception);
    // The first core keeps working after the second one was used.
    EXPECT_NO_THROW(with_extension.read_model(ir.xml, ir.weights()));
}

// The directory of libopenvino (where the extension library is installed) is not scanned: neither a usable nor a broken
// library placed there is loaded, and nothing is reported.
TEST(RuntimeExtensionLoading, DefaultDirectoryIsNotScanned) {
    const auto default_dir = ov::util::get_ov_lib_path();
    const auto ir = serialize(make_scale_add_model());

    std::vector<fs::path> placed;
    struct Cleanup {
        std::vector<fs::path>& files;
        fs::path dir;
        bool created_dir = false;
        ~Cleanup() {
            std::error_code ec;
            for (const auto& f : files) {
                fs::remove(f, ec);
            }
            if (created_dir) {
                fs::remove(dir, ec);
            }
        }
    } cleanup{placed, default_dir};

    std::error_code ec;
    if (!fs::is_directory(default_dir)) {
        cleanup.created_dir = fs::create_directories(default_dir, ec);
        if (ec) {
            GTEST_SKIP() << "Cannot create " << default_dir << ": " << ec.message();
        }
    }
    for (const auto& lib : {sample_library(), mock_library("ov_next_minor")}) {
        const auto target = default_dir / ("zz_test_" + lib.filename().string());
        fs::copy_file(lib, target, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            GTEST_SKIP() << "Cannot write to " << default_dir << ": " << ec.message();
        }
        placed.push_back(target);
    }

    expect_op_not_loaded(ir);
}
