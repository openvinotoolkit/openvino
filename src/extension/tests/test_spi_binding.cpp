// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SPI binding of the GPU adapter layer, against the single SPI of this OpenVINO tree (compiled into
// ov_runtime_extension_unit_tests). It checks:
//  - the framework skeleton of the library (src/extension/src/gpu/binder) is a GpuExtension that binds no provider and
//    no pass (PR #30 ships the framework only);
//  - the sample extension (mocks/sample/sample_extension.cpp) binds one provider and two PRE passes, ordered by priority.

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "openvino/core/extension.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

#include "embedded_kernels.hpp"
#include "gpu/binder/gpu_runtime_kernel_extension.hpp"

namespace {

using namespace ov::intel_gpu::ext;

// The sample extension lives in the anonymous namespace of
// mocks/sample/sample_extension.cpp, which this executable compiles in (sample_extension_under_test.cpp).

class MockRegistry final : public IGpuExtensionRegistry {
public:
    bool register_provider(const ov::DiscreteTypeInfo& op_type,
                           std::shared_ptr<const IGpuKernelProvider> provider,
                           std::string& error) override {
        if (!provider) {
            error = "null provider";
            return false;
        }
        if (providers.count(op_type.name)) {
            error = std::string("operation type '") + op_type.name + "' is registered twice";
            return false;
        }
        // The provider id is derived by the plugin from the operation type; the registry key is the type alone.
        provider_ids.push_back(std::string(op_type.name) + "@" + (op_type.version_id == nullptr ? "" : op_type.version_id));
        providers.emplace(op_type.name, std::move(provider));
        return true;
    }
    bool register_pass(GpuPassDescriptor desc, std::string& error) override {
        if (!desc.register_fn) {
            error = "pass '" + desc.name + "' has no register function";
            return false;
        }
        if (std::find(names.begin(), names.end(), desc.name) != names.end()) {
            error = "pass '" + desc.name + "' is registered twice";
            return false;
        }
        names.push_back(desc.name);
        stages.push_back(desc.stage);
        priorities.push_back(desc.priority);
        return true;
    }
    std::map<std::string, std::shared_ptr<const IGpuKernelProvider>> providers;
    std::vector<std::string> provider_ids;
    std::vector<std::string> names;  // registration order
    std::vector<GpuPassStage> stages;
    std::vector<int32_t> priorities;
};

/// The GPU extension object of the sample extension.
const GpuExtension& sample_gpu_extension() {
    static const std::vector<ov::Extension::Ptr> extensions = make_sample_extensions();
    for (const auto& ext : extensions) {
        if (auto gpu = ov::as_type_ptr<GpuExtension>(ext)) {
            return *gpu;
        }
    }
    OPENVINO_THROW("the sample extension provides no GpuExtension");
}

}  // namespace

//
// Framework skeleton of the library (src/extension/src/gpu/binder): no version conditional, no provider, no pass.
//

TEST(SpiBinding, LibrarySkeletonBindsNothing) {
    const ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    MockRegistry registry;
    std::string error;
    EXPECT_TRUE(ext.bind(registry, error)) << error;
    // PR #30 ships the framework only: the library carries no operation, so there is nothing to bind.
    EXPECT_TRUE(registry.providers.empty());
    EXPECT_TRUE(registry.names.empty());
    // The hash covers every source of the library (embed_kernels.py --hash-dir) and therefore exists even with no kernel:
    // with 0 .cl files it is still a valid, non-empty sha256 of those sources.
    ASSERT_NE(ext.content_hash(), nullptr);
    EXPECT_STREQ(ext.content_hash(), ov::op::extension::gpu::kernels::sources_hash);
    EXPECT_EQ(std::string(ext.content_hash()).size(), 64u);
}

//
// Sample extension (mocks/sample): one provider, two PRE passes whose order is given by their priority.
//

TEST(SpiBinding, SampleExtensionBindsItsProviderAndPasses) {
    const auto& ext = sample_gpu_extension();
    MockRegistry registry;
    std::string error;
    EXPECT_TRUE(ext.bind(registry, error)) << error;

    ASSERT_EQ(registry.providers.size(), 1u);
    EXPECT_EQ(registry.providers.count("SampleScaleAdd"), 1u);
    ASSERT_EQ(registry.provider_ids.size(), 1u);
    EXPECT_EQ(registry.provider_ids.front(), std::string("SampleScaleAdd@ve1"));

    // Both passes are PRE and FuseSampleScaleAddRelu runs after FuseSampleScaleAdd (D4): the default variant gives it
    // the higher priority value, so the Relu pass also fuses the SampleScaleAdd of the first one.
    ASSERT_EQ(registry.names.size(), 2u);
    EXPECT_EQ(registry.names.at(0), std::string("ov_ext_sample.FuseSampleScaleAdd"));
    EXPECT_EQ(registry.names.at(1), std::string("ov_ext_sample.FuseSampleScaleAddRelu"));
    EXPECT_EQ(registry.stages.at(0), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_EQ(registry.stages.at(1), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_NE(registry.priorities.at(0), registry.priorities.at(1));
    EXPECT_STRNE(ext.content_hash(), "");
}

// Binding the same extension twice into one registry is a duplicate registration.
TEST(SpiBinding, SecondBindingIntoTheSameRegistryFails) {
    const auto& ext = sample_gpu_extension();
    MockRegistry registry;
    std::string error;
    EXPECT_TRUE(ext.bind(registry, error)) << error;
    error.clear();
    EXPECT_FALSE(ext.bind(registry, error));
    EXPECT_FALSE(error.empty());
}
