// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "openvino/runtime/core.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace {

// OV_GPU_MEMORY_OPTIMIZATION_MODE is the environment form of the release-internal GPU_MEMORY_OPTIMIZATION_MODE option (values: legacy, unified_pool).
constexpr const char* kModeEnv = "OV_GPU_MEMORY_OPTIMIZATION_MODE";

class ScopedEnv {
public:
    explicit ScopedEnv(const char* name, const char* value) : m_name(name) {
        const char* prev = std::getenv(m_name);
        m_had_previous = prev != nullptr;
        if (m_had_previous) {
            m_previous = prev;
        }
        apply(value);
    }

    ~ScopedEnv() {
        apply(m_had_previous ? m_previous.c_str() : nullptr);
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

    void set(const char* value) {
        apply(value);
    }

private:
    void apply(const char* value) {
#ifdef _WIN32
        _putenv_s(m_name, value != nullptr ? value : "");
#else
        if (value != nullptr) {
            ::setenv(m_name, value, 1);
        } else {
            ::unsetenv(m_name);
        }
#endif
    }

    const char* m_name;
    bool m_had_previous = false;
    std::string m_previous;
};

std::vector<ov::Tensor> infer_once(ov::CompiledModel& compiled, const ov::Tensor& input) {
    auto request = compiled.create_infer_request();
    request.set_input_tensor(input);
    request.infer();
    std::vector<ov::Tensor> outputs;
    for (const auto& output : compiled.outputs()) {
        ov::Tensor copy(request.get_tensor(output).get_element_type(), request.get_tensor(output).get_shape());
        request.get_tensor(output).copy_to(copy);
        outputs.push_back(copy);
    }
    return outputs;
}

class MemoryModeImportMismatch : public ::testing::Test {
public:
    std::shared_ptr<ov::Model> model;

    void SetUp() override {
        model = ov::test::utils::make_conv_pool_relu();
    }

    std::stringstream compile_and_export(const char* mode) {
        ScopedEnv env(kModeEnv, mode);
        ov::Core core;
        auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU);
        std::stringstream blob;
        compiled.export_model(blob);
        return blob;
    }
};

// A blob compiled with unified_pool must not be silently imported into a process that requests another mode. Without the environment variable the
// imported configuration keeps the value stored in the blob, so the mismatch can only come from an explicit request.
TEST_F(MemoryModeImportMismatch, ImportWithAnotherModeThrows) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    auto blob = compile_and_export("unified_pool");

    ScopedEnv env(kModeEnv, "legacy");
    ov::Core core;
    try {
        core.import_model(blob, ov::test::utils::DEVICE_GPU);
        FAIL() << "importing a unified_pool blob while legacy is requested must throw";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("GPU_MEMORY_OPTIMIZATION_MODE"), std::string::npos) << msg;
    }
}

// The same holds in the other direction: a legacy blob is not imported while unified_pool is requested.
TEST_F(MemoryModeImportMismatch, ImportLegacyBlobWithUnifiedModeThrows) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    auto blob = compile_and_export("legacy");

    ScopedEnv env(kModeEnv, "unified_pool");
    ov::Core core;
    try {
        core.import_model(blob, ov::test::utils::DEVICE_GPU);
        FAIL() << "importing a legacy blob while unified_pool is requested must throw";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("GPU_MEMORY_OPTIMIZATION_MODE"), std::string::npos) << msg;
    }
}

// unified_pool analyses the graph for the in-order queue the blob was compiled for: an import that requests the out-of-order queue (through the
// environment, with oneDNN disabled so that the configuration does not force the in-order queue again) must not be accepted.
TEST_F(MemoryModeImportMismatch, ImportWithAnotherQueueTypeThrows) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ScopedEnv mode_env(kModeEnv, "unified_pool");
    std::stringstream blob;
    {
        ScopedEnv queue_env("OV_GPU_QUEUE_TYPE", "in-order");
        ov::Core core;
        auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU);
        compiled.export_model(blob);
    }

    ScopedEnv queue_env("OV_GPU_QUEUE_TYPE", "out-of-order");
    ScopedEnv onednn_env("OV_GPU_USE_ONEDNN", "0");
    ov::Core core;
    try {
        core.import_model(blob, ov::test::utils::DEVICE_GPU);
        FAIL() << "importing a unified_pool blob compiled for the in-order queue while the out-of-order queue is requested must throw";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("queue type"), std::string::npos) << msg;
    }
}

// The same mode at compile and at import: the import works and the imported model gives the same outputs as the compiled one.
TEST_F(MemoryModeImportMismatch, ImportWithSameModeSucceedsWithEqualOutputs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ScopedEnv env(kModeEnv, "unified_pool");
    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU);
    std::stringstream blob;
    compiled.export_model(blob);

    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_GPU));

    const auto input = ov::test::utils::create_and_fill_tensor(compiled.input().get_element_type(), compiled.input().get_shape());
    const auto expected = infer_once(compiled, input);
    const auto actual = infer_once(imported, input);
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i].get_byte_size(), actual[i].get_byte_size());
        EXPECT_EQ(0, std::memcmp(expected[i].data(), actual[i].data(), expected[i].get_byte_size())) << "output " << i << " differs";
    }
}

}  // namespace
