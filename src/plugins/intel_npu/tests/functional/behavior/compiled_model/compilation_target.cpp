// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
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

namespace {

std::string stripAnsi(const std::string& text) {
    static const std::regex ansi("\x1b\\[[0-9;]*m");
    return std::regex_replace(text, ansi, "");
}

// Prints one line of the multi-blob report, so that it stands out in the output of the tests
void report(const std::string& text) {
    std::cout << "[ MULTI-BLOB ] " << text << std::endl;
}

// Collects the log messages of the NPU plugin written while it is alive. At INFO level the plugin writes which of the
// bundles of a compilation target were compiled, and which schedule variant was imported on the device.
class PluginLogCollector {
public:
    PluginLogCollector(ov::Core& core, const std::string& deviceName)
        : m_core(core),
          m_deviceName(deviceName),
          m_originalLevel(core.get_property(deviceName, ov::log::level)),
          m_callback([this](std::string_view message) {
              std::lock_guard<std::mutex> lock(m_mutex);
              m_messages.emplace_back(stripAnsi(std::string(message)));
          }),
          m_callbackGuard(m_callback) {
        m_core.set_property(m_deviceName, ov::log::level(ov::log::Level::INFO));
    }

    ~PluginLogCollector() {
        try {
            m_core.set_property(m_deviceName, ov::log::level(m_originalLevel));
        } catch (...) {
        }
    }

    PluginLogCollector(const PluginLogCollector&) = delete;
    PluginLogCollector& operator=(const PluginLogCollector&) = delete;

    // The messages containing `text`, in the order they were written
    std::vector<std::string> messagesWith(const std::string& text) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<std::string> result;
        for (const auto& message : m_messages) {
            if (message.find(text) != std::string::npos) {
                result.push_back(message);
            }
        }
        return result;
    }

private:
    ov::Core& m_core;
    std::string m_deviceName;
    ov::log::Level m_originalLevel;
    mutable std::mutex m_mutex;
    std::vector<std::string> m_messages;
    // ov::util::set_log_callback keeps a pointer to the callback, not a copy: it has to outlive the guard
    std::function<void(std::string_view)> m_callback;
    ov::test::utils::LogCallbackGuard m_callbackGuard;  // last: it stops using the members above first
};

// The number captured by the `group`-th group of `pattern` in `text`, if it matches
std::optional<size_t> capturedNumber(const std::string& text, const std::regex& pattern, size_t group = 1) {
    std::smatch match;
    if (std::regex_search(text, match, pattern) && match.size() > group) {
        return static_cast<size_t>(std::stoull(match[group].str()));
    }
    return std::nullopt;
}

}  // namespace

// Offline compilation targets (ov::offline_compilation_targets / ov::compilation_target) on a machine with an NPU: a
// model compiled for the platform of the attached device is exported, imported on the device, and has to run there.
// For a platform whose target resolves to several config bundles (e.g. 6010: one per tile count) the artifact holds
// several blobs, and the import picks the one the device supports.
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
        target_device = GetParam();
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        OVCompiledModelPropertiesBase::SetUp();

        const auto devices = core->get_available_devices();
        const bool hasNpu = std::any_of(devices.begin(), devices.end(), [](const std::string& device) {
            return device.rfind(ov::test::utils::DEVICE_NPU, 0) == 0;
        });
        if (!hasNpu) {
            GTEST_SKIP() << "No NPU device is available";
        }

        const std::string architecture = core->get_property(target_device, ov::device::architecture);
        devicePlatform = ov::intel_npu::Platform::standardize(architecture);

        targets = core->get_property(target_device, ov::offline_compilation_targets);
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
        ov::CompiledModel online = core->compile_model(model,
                                                       target_device,
                                                       {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)});
        return infer(online, input);
    }

    ov::CompiledModel compileForTarget(const std::string& target) {
        return core->compile_model(model, target_device, ov::compilation_target(target));
    }

    // `core` (the one of the PluginCache), `model` and `target_device` are inherited from the base classes
    std::string devicePlatform;
    std::string deviceTarget;
    std::vector<std::string> targets;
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
    OV_ASSERT_NO_THROW(imported = core->import_model(artifact, target_device));

    ov::Tensor actual;
    OV_ASSERT_NO_THROW(actual = infer(imported, input));
    OV_ASSERT_NO_THROW(ov::test::utils::compare(expected, actual, 1e-2));
}

// import -> export -> import again: the exported imported model must still hold what the device needs
TEST_P(CompilationTargetImportTests, ReExportedImportedModelRuns) {
    const ov::Tensor input = makeInput();
    const ov::Tensor expected = referenceOutput(input);

    std::stringstream firstArtifact;
    {
        ov::CompiledModel compiledForTarget = compileForTarget(deviceTarget);
        OV_ASSERT_NO_THROW(compiledForTarget.export_model(firstArtifact));
    }

    std::stringstream secondArtifact;
    {
        ov::CompiledModel imported;
        OV_ASSERT_NO_THROW(imported = core->import_model(firstArtifact, target_device));
        OV_ASSERT_NO_THROW(imported.export_model(secondArtifact));
    }
    ASSERT_GT(secondArtifact.str().size(), 0u);

    ov::CompiledModel reimported;
    OV_ASSERT_NO_THROW(reimported = core->import_model(secondArtifact, target_device));

    ov::Tensor actual;
    OV_ASSERT_NO_THROW(actual = infer(reimported, input));
    OV_ASSERT_NO_THROW(ov::test::utils::compare(expected, actual, 1e-2));
}

// the device supports the artifact compiled for its own platform, whatever the number of blobs it holds
TEST_P(CompilationTargetImportTests, CompatibilityCheckSupportsTargetOfTheDevice) {
    ov::CompiledModel compiledForTarget = compileForTarget(deviceTarget);

    std::string requirements;
    OV_ASSERT_NO_THROW(requirements = compiledForTarget.get_property(ov::runtime_requirements));
    ASSERT_FALSE(requirements.empty());

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core->get_property(target_device,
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
    OV_ASSERT_NO_THROW(result = core->get_property(target_device,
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

// The target of the device resolves to several config bundles (e.g. 6010: one per tile count). Makes visible, with
// explicit prints, how many blobs were compiled, what the device supports and which blob was imported to run, and
// checks that the blob that runs is the preferred one the device supports.
TEST_P(CompilationTargetImportTests, MultiBlobTargetReportsCompiledSupportedAndChosenVariants) {
    // 1. Compile: one blob is compiled per config bundle the compiler resolves the target to
    std::stringstream artifact;
    std::string requirements;
    std::vector<std::string> bundlesCompiled;
    std::optional<size_t> bundlesResolved;
    {
        PluginLogCollector logs(*core, target_device);
        ov::CompiledModel compiledForTarget = compileForTarget(deviceTarget);
        OV_ASSERT_NO_THROW(compiledForTarget.export_model(artifact));
        OV_ASSERT_NO_THROW(requirements = compiledForTarget.get_property(ov::runtime_requirements));

        const auto resolved = logs.messagesWith("compilation target bundle(s)");
        if (!resolved.empty()) {
            bundlesResolved = capturedNumber(resolved.back(), std::regex("Resolved (\\d+) compilation target bundle"));
        }
        bundlesCompiled = logs.messagesWith("Compiled compilation target bundle");
    }

    // Not being able to read the number of bundles is a failure of the test, not a single bundle target
    ASSERT_TRUE(bundlesResolved.has_value())
        << "The plugin log has no 'Resolved N compilation target bundle(s)' message for the compilation";
    if (*bundlesResolved < 2) {
        GTEST_SKIP() << "The target " << deviceTarget << " of the device resolves to a single config bundle: there "
                     << "are no several blobs to choose from";
    }

    report("target '" + deviceTarget + "' resolved by the compiler to " + std::to_string(*bundlesResolved) +
           " config bundles");
    report(std::to_string(bundlesCompiled.size()) + " blob(s) compiled, one per bundle:");
    std::vector<size_t> tilesOfBundles;
    for (const auto& line : bundlesCompiled) {
        report("  - " + line.substr(line.find("Compiled compilation target bundle")));
        if (const auto tiles = capturedNumber(line, std::regex("NPU_MAX_TILES=\"(\\d+)\""))) {
            tilesOfBundles.push_back(*tiles);
        }
    }
    report("exported artifact: " + std::to_string(artifact.str().size()) + " bytes");
    EXPECT_EQ(bundlesCompiled.size(), *bundlesResolved) << "One blob has to be compiled for each config bundle";

    // 2. What the device supports
    std::optional<size_t> deviceTiles;
    try {
        deviceTiles = static_cast<size_t>(core->get_property(target_device, ov::intel_npu::max_tiles));
    } catch (const std::exception&) {
    }
    std::string fullName = "n/a";
    try {
        fullName = core->get_property(target_device, ov::device::full_name);
    } catch (const std::exception&) {
    }
    report("device: " + fullName + ", platform " + devicePlatform +
           ", tiles: " + (deviceTiles ? std::to_string(*deviceTiles) : std::string("n/a")));
    report("runtime requirements of the artifact (what the device is checked against): " + requirements);

    std::optional<size_t> expectedTiles;  // the blob with the most tiles the device has
    if (deviceTiles.has_value()) {
        std::string supported;
        for (const size_t tiles : tilesOfBundles) {
            if (tiles <= *deviceTiles) {
                supported += (supported.empty() ? "" : ", ") + std::to_string(tiles) + " tiles";
                expectedTiles = std::max(expectedTiles.value_or(0), tiles);
            }
        }
        report("blobs this device can run, by tile count: " + (supported.empty() ? std::string("none") : supported));
        if (expectedTiles.has_value()) {
            report("expected to run: the blob using the most tiles the device has: " + std::to_string(*expectedTiles) +
                   " tiles");
        }
    }

    // 3. Import: the device picks the blob to run
    std::vector<std::string> picked;
    std::vector<std::string> notDetermined;
    ov::CompiledModel imported;
    {
        PluginLogCollector logs(*core, target_device);
        OV_ASSERT_NO_THROW(imported = core->import_model(artifact, target_device));
        picked = logs.messagesWith("Importing schedule variant");
        notDetermined = logs.messagesWith("Could not determine which schedule variant the device supports");
    }
    ASSERT_EQ(picked.size(), 1u) << "The import is expected to log exactly one schedule variant picked";
    EXPECT_TRUE(notDetermined.empty()) << "The device did not tell which schedule variant it supports";

    const std::string pickedLine = picked.front().substr(picked.front().find("Importing schedule variant"));
    report("chosen on import: " + pickedLine);
    const std::regex variantPosition("variant (\\d+)/(\\d+)");
    const auto pickedIndex = capturedNumber(pickedLine, variantPosition, 1);
    const auto kept = capturedNumber(pickedLine, variantPosition, 2);
    if (pickedIndex.has_value() && kept.has_value()) {
        // The variants the device could not run are dropped on import. The ones after the first supported variant are
        // not evaluated (an OR stops at its first supported operand): they stay in the artifact, so that a new
        // export writes them back, whether the device could run them or not.
        report("variants kept in the imported model: " + std::to_string(*kept) + " of the " +
               std::to_string(*bundlesResolved) + " compiled. Imported to run: #" + std::to_string(*pickedIndex) +
               ", the first one, in order of preference, that the device supports");
    }

    // The blob that runs has to be the expected one, if the plugin describes it with its tile count
    if (const auto chosenTiles = capturedNumber(pickedLine, std::regex("(^|[^A-Za-z0-9_])t=(\\d+)"), 2)) {
        report("tiles of the chosen blob: " + std::to_string(*chosenTiles));
        if (expectedTiles.has_value()) {
            EXPECT_EQ(*chosenTiles, *expectedTiles);
        }
    }

    // 4. The chosen blob runs on the device
    const ov::Tensor input = makeInput();
    const ov::Tensor expected = referenceOutput(input);
    ov::Tensor actual;
    OV_ASSERT_NO_THROW(actual = infer(imported, input));
    OV_ASSERT_NO_THROW(ov::test::utils::compare(expected, actual, 1e-2));
    report("inference with the chosen blob matches the online compiled model");
}

}  // namespace ov::test::behavior

using namespace ov::test::behavior;

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         CompilationTargetImportTests,
                         ::testing::Values(ov::test::utils::DEVICE_NPU),
                         CompilationTargetImportTests::getTestCaseName);
