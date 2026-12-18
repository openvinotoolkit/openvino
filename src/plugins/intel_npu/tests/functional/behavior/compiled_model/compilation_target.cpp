// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "behavior/compiled_model/properties.hpp"
#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/multi_single_conv.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace ov::test::behavior {

// Offline compilation targets (ov::offline_compilation_targets / ov::compilation_target) on a machine with an NPU: a
// model compiled for the platform of the attached device is exported, imported on the device, and has to run there.
//
// The tests are independent of the layout of the exported artifact: they only observe it through the public API.
class CompilationTargetImportTests : public OVCompiledModelPropertiesBase,
                                     public ::testing::WithParamInterface<std::string> {
public:
    static std::string getTestCaseName(testing::TestParamInfo<std::string> obj) {
        auto targetDevice = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');
        std::ostringstream result;
        result << "targetDevice=" << ov::test::utils::getDeviceNameTestCase(targetDevice) << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU);
        return result.str();
    }

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        OVCompiledModelPropertiesBase::SetUp();
        deviceName = GetParam();

        const auto devices = core.get_available_devices();
        const bool hasNpu = std::any_of(devices.begin(), devices.end(), [](const std::string& device) {
            return device.rfind(ov::test::utils::DEVICE_NPU, 0) == 0;
        });
        if (!hasNpu) {
            GTEST_SKIP() << "No NPU device is available";
        }

        const std::string architecture = core.get_property(deviceName, ov::device::architecture);
        devicePlatform = ov::intel_npu::Platform::standardize(architecture);

        targets = core.get_property(deviceName, ov::offline_compilation_targets);
        ASSERT_FALSE(targets.empty()) << "The compiler does not list any offline compilation target";

        const auto it = std::find_if(targets.begin(), targets.end(), [this](const std::string& target) {
            return ov::intel_npu::Platform::standardize(target) == devicePlatform;
        });
        if (it == targets.end()) {
            GTEST_SKIP() << "The platform of the device (" << architecture
                         << ") is not an offline compilation target of the compiler";
        }
        deviceTarget = *it;

        model = ov::test::utils::make_multi_single_conv();
    }

protected:
    ov::Tensor makeInput() const {
        return ov::test::utils::create_and_fill_tensor(model->input().get_element_type(),
                                                       model->input().get_shape());
    }

    // Runs one inference and returns a copy of the first output
    static ov::Tensor infer(ov::CompiledModel& compiledModel, const ov::Tensor& input) {
        ov::InferRequest request = compiledModel.create_infer_request();
        request.set_input_tensor(input);
        request.infer();
        const ov::Tensor output = request.get_output_tensor();
        ov::Tensor copy(output.get_element_type(), output.get_shape());
        output.copy_to(copy);
        return copy;
    }

    // The result of the model compiled online, for the attached device, with the compiler-in-plugin.
    // An exception thrown by the helpers below fails the test that called them.
    ov::Tensor referenceOutput(const ov::Tensor& input) {
        ov::CompiledModel online =
            core.compile_model(model, deviceName, {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)});
        return infer(online, input);
    }

    ov::CompiledModel compileForTarget(const std::string& target) {
        return core.compile_model(model, deviceName, ov::compilation_target(target));
    }

    std::string deviceName;
    std::string devicePlatform;
    std::string deviceTarget;
    std::vector<std::string> targets;
    std::shared_ptr<ov::Model> model;
    ov::Core core;
};

// compile for the target of the device -> export -> import on the device -> infer: same result as an online compile
TEST_P(CompilationTargetImportTests, CompileExportImportAndInfer) {
    const ov::Tensor input = makeInput();
    const ov::Tensor expected = referenceOutput(input);

    std::stringstream artifact;
    {
        ov::CompiledModel compiledForTarget = compileForTarget(deviceTarget);
        OV_ASSERT_NO_THROW(compiledForTarget.export_model(artifact));
    }
    ASSERT_GT(artifact.str().size(), 0u);

    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(artifact, deviceName));

    ov::Tensor actual;
    OV_ASSERT_NO_THROW(actual = infer(imported, input));
    OV_ASSERT_NO_THROW(ov::test::utils::compare(expected, actual, 1e-2));
}

// the device supports the artifact compiled for its own platform
TEST_P(CompilationTargetImportTests, CompatibilityCheckSupportsTargetOfTheDevice) {
    ov::CompiledModel compiledForTarget = compileForTarget(deviceTarget);

    std::string requirements;
    OV_ASSERT_NO_THROW(requirements = compiledForTarget.get_property(ov::runtime_requirements));
    ASSERT_FALSE(requirements.empty());

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(deviceName,
                                                  ov::compatibility_check,
                                                  std::make_pair(ov::runtime_requirements.name(), requirements)));
    ASSERT_EQ(result, ov::CompatibilityCheck::SUPPORTED);
}

// an artifact compiled for another platform is not supported by the device
TEST_P(CompilationTargetImportTests, CompatibilityCheckRejectsTargetOfAnotherPlatform) {
    const auto other = std::find_if(targets.begin(), targets.end(), [this](const std::string& target) {
        return ov::intel_npu::Platform::standardize(target) != devicePlatform;
    });
    if (other == targets.end()) {
        GTEST_SKIP() << "The compiler lists no target of a platform other than the one of the device";
    }

    ov::CompiledModel compiledForOther = compileForTarget(*other);

    std::string requirements;
    OV_ASSERT_NO_THROW(requirements = compiledForOther.get_property(ov::runtime_requirements));
    ASSERT_FALSE(requirements.empty());

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(deviceName,
                                                  ov::compatibility_check,
                                                  std::make_pair(ov::runtime_requirements.name(), requirements)));
    ASSERT_EQ(result, ov::CompatibilityCheck::UNSUPPORTED);
}

// the compiled model is never loaded onto the attached device: it has to be exported and imported to run
TEST_P(CompilationTargetImportTests, TargetCompiledModelCannotCreateInferRequest) {
    ov::CompiledModel compiledForTarget = compileForTarget(deviceTarget);
    OV_EXPECT_THROW_HAS_SUBSTRING(compiledForTarget.create_infer_request(),
                                  ov::Exception,
                                  "Export it and import it to run it");
}

}  // namespace ov::test::behavior

using namespace ov::test::behavior;

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         CompilationTargetImportTests,
                         ::testing::Values(ov::test::utils::DEVICE_NPU),
                         CompilationTargetImportTests::getTestCaseName);
