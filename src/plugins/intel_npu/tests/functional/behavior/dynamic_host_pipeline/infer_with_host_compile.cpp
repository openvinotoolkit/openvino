// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <common_test_utils/ov_tensor_utils.hpp>
#include <cstring>
#include <functional>
#include <level_zero/ze_api.h>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
#include <ze_command_queue_npu_ext.h>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "espcn_x2_model.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace ov {
namespace test {
namespace behavior {

using InferWithHostCompileParams = std::tuple<std::string,  // Device name
                                              ov::AnyMap,   // Config
                                              std::string   // Model name
                                              >;

// These tests are required by the NPU plugin to verify the support of dynamic shape during
// compilation and inference on different NPU drivers
class InferWithHostCompileTests : public testing::WithParamInterface<InferWithHostCompileParams>,
                                  public OVInferRequestTestBase {
public:
    enum class RuntimeCompareStatus {
        ready,
        skip,
        fail,
    };

    struct ScopedLogCapture {
        ScopedLogCapture();
        ~ScopedLogCapture();

        void clear();
        std::string str() const;

    private:
        std::stringstream stream;
        std::function<void(std::string_view)> callback;

        friend class InferWithHostCompileTests;
    };

    struct RuntimeCompareContext {
        std::shared_ptr<ov::Model> model;
        ov::CompiledModel compiledModel;
        ov::CompiledModel referenceCompiledModel;
        ov::InferRequest reqDynamic;
        ov::InferRequest reqReference;
    };

    struct RuntimeCompareSetupResult {
        RuntimeCompareStatus status = RuntimeCompareStatus::ready;
        std::string message;
        RuntimeCompareContext context;
    };

    static std::string getTestCaseName(testing::TestParamInfo<InferWithHostCompileParams> obj) {
        std::string target_device;
        ov::AnyMap configuration;
        std::string modelName;
        std::tie(target_device, configuration, modelName) = obj.param;
        std::replace(target_device.begin(), target_device.end(), ':', '.');
        std::ostringstream result;
        result << "targetDevice=" << target_device << "_";
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
                result << "_";
            }
        }
        result << "model=" << modelName;
        return result.str();
    }

    void SetUp() override {
        // Skip test according to plugin specific disabledTestPatterns() (if any)
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        std::tie(target_device, configuration, selectedModelName) = this->GetParam();

        configuration[ov::intel_npu::compile_log_level.name()] = ov::log::Level::ERR;
#if !defined(OPENVINO_STATIC_LIBRARY) && !defined(USE_STATIC_IE)
        ov::test::utils::register_template_plugin(core);
#endif  // !OPENVINO_STATIC_LIBRARY && !USE_STATIC_IE
        originalLogLevel = core.get_property("NPU", ov::log::level.name()).as<ov::log::Level>();

        APIBaseTest::SetUp();
    }

    void TearDown() override {
        core.set_property("NPU", ov::log::level(originalLogLevel));
        APIBaseTest::TearDown();
    }

    static void compareInferenceResult(const std::shared_ptr<ov::Model>& model,
                                       ov::InferRequest& reqDynamic,
                                       ov::InferRequest& reqReference,
                                       size_t outputIndex = 0);

    static void inferAndCompare(const std::shared_ptr<ov::Model>& model,
                                ov::InferRequest& reqDynamic,
                                ov::InferRequest& reqReference,
                                const std::string& dumpPrefix);

    static void setInputInferAndCompare(const std::shared_ptr<ov::Model>& model,
                                        ov::InferRequest& reqDynamic,
                                        ov::InferRequest& reqReference,
                                        const ov::Tensor& inputTensor,
                                        const std::string& dumpPrefix);

    static std::shared_ptr<ov::Model> createModelByName(const std::string& modelName);

    RuntimeCompareSetupResult prepareRuntimeCompareContext(const std::shared_ptr<ov::Model>& model);

protected:
    ov::Core core;
    ov::AnyMap configuration;
    std::string selectedModelName;
    ov::log::Level originalLogLevel = ov::log::Level::ERR;
};

InferWithHostCompileTests::ScopedLogCapture::ScopedLogCapture()
    : callback([this](std::string_view s) {
          stream << s << std::endl;
      }) {
    ov::util::set_log_callback(callback);
}

InferWithHostCompileTests::ScopedLogCapture::~ScopedLogCapture() {
    ov::util::reset_log_callback();
}

void InferWithHostCompileTests::ScopedLogCapture::clear() {
    stream.str("");
    stream.clear();
}

std::string InferWithHostCompileTests::ScopedLogCapture::str() const {
    return stream.str();
}

void InferWithHostCompileTests::compareInferenceResult(const std::shared_ptr<ov::Model>& model,
                                                       ov::InferRequest& reqDynamic,
                                                       ov::InferRequest& reqReference,
                                                       size_t outputIndex) {
    const auto npuOutputTensor = reqDynamic.get_tensor(model->output(outputIndex));
    const auto referenceOutputTensor = reqReference.get_tensor(model->output(outputIndex));

    // NPU HostCompile runs in reduced (f16-class) precision while the TEMPLATE reference is f32, so a few
    // tenths of a percent of difference is expected. Use a tolerance that accepts that gap but stays far
    // tighter than any stale/garbage or cross-request difference.
    constexpr double absThreshold = 0.02;
    constexpr double relThreshold = 0.02;
    ov::test::utils::compare(referenceOutputTensor,
                             npuOutputTensor,
                             npuOutputTensor.get_element_type(),
                             absThreshold,
                             relThreshold);
}

void InferWithHostCompileTests::inferAndCompare(const std::shared_ptr<ov::Model>& model,
                                                ov::InferRequest& reqDynamic,
                                                ov::InferRequest& reqReference,
                                                const std::string& stage) {
    OV_ASSERT_NO_THROW(reqDynamic.infer());
    OV_ASSERT_NO_THROW(reqReference.infer());
    try {
        compareInferenceResult(model, reqDynamic, reqReference);
    } catch (const ov::Exception& e) {
        FAIL() << "Inference result comparison failed at stage " << stage << ": " << e.what();
    }
}

void InferWithHostCompileTests::setInputInferAndCompare(const std::shared_ptr<ov::Model>& model,
                                                        ov::InferRequest& reqDynamic,
                                                        ov::InferRequest& reqReference,
                                                        const ov::Tensor& inputTensor,
                                                        const std::string& stage) {
    OV_ASSERT_NO_THROW(reqDynamic.set_input_tensor(0, inputTensor));
    OV_ASSERT_NO_THROW(reqReference.set_input_tensor(0, inputTensor));
    inferAndCompare(model, reqDynamic, reqReference, stage);
}

std::shared_ptr<ov::Model> InferWithHostCompileTests::createModelByName(const std::string& modelName) {
    return createESPCNX2ModelByName(modelName);
}

InferWithHostCompileTests::RuntimeCompareSetupResult InferWithHostCompileTests::prepareRuntimeCompareContext(
    const std::shared_ptr<ov::Model>& model) {
    RuntimeCompareSetupResult result;
    result.context.model = model;

    try {
        result.context.compiledModel = core.compile_model(model, target_device, configuration);
    } catch (const ov::Exception& e) {
        result.status = RuntimeCompareStatus::fail;
        result.message = std::string("Failed to compile model for target device: ") + e.what();
        return result;
    }

    try {
        result.context.referenceCompiledModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        result.status = RuntimeCompareStatus::skip;
        result.message = std::string("TEMPLATE plugin is not available for reference comparison: ") + e.what();
        return result;
    }

    try {
        result.context.reqDynamic = result.context.compiledModel.create_infer_request();
    } catch (const ov::Exception& e) {
        result.status = RuntimeCompareStatus::fail;
        result.message = std::string("Failed to create dynamic infer request: ") + e.what();
        return result;
    }

    try {
        result.context.reqReference = result.context.referenceCompiledModel.create_infer_request();
    } catch (const ov::Exception& e) {
        result.status = RuntimeCompareStatus::fail;
        result.message = std::string("Failed to create reference infer request: ") + e.what();
        return result;
    }
    return result;
}

TEST_P(InferWithHostCompileTests, CompileAndImportAndInfer) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    auto model = createModelByName(selectedModelName);

    ov::CompiledModel compiledModel;

    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, configuration));

    std::stringstream modelStream;
    OV_ASSERT_NO_THROW(compiledModel.export_model(modelStream));

    ov::InferRequest reqDynamic;
    ov::CompiledModel importedModel;
    OV_ASSERT_NO_THROW(importedModel = core.import_model(modelStream, target_device));
    OV_ASSERT_NO_THROW(reqDynamic = importedModel.create_infer_request());
    OV_ASSERT_NO_THROW(reqDynamic.infer());
}

// Import from an ov::Tensor instead of a stream. The plugin then wraps the dynamic schedule into a read-only view
// tensor over the given blob, which must be accessed only through const accessors by the DynamicGraph.
TEST_P(InferWithHostCompileTests, CompileAndImportFromTensorAndInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    auto model = createModelByName(selectedModelName);

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, configuration));

    std::stringstream modelStream;
    OV_ASSERT_NO_THROW(compiledModel.export_model(modelStream));
    // Must outlive the imported model, the schedule is not copied
    const std::string blobStr = modelStream.str();
    const ov::Tensor blobTensor(ov::element::u8, ov::Shape{blobStr.size()}, blobStr.data());

    ov::InferRequest reqDynamic;
    ov::CompiledModel importedModel;
    OV_ASSERT_NO_THROW(importedModel = core.import_model(blobTensor, target_device));
    OV_ASSERT_NO_THROW(reqDynamic = importedModel.create_infer_request());
    OV_ASSERT_NO_THROW(reqDynamic.infer());
}

// Compile, infer with a large shape, then shrink the input shape and verify the dynamic v2 execution path still
// produces the expected outputs and runtime state transitions.
TEST_P(InferWithHostCompileTests, CompileAndInferWithDecreasedSize) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto model = createModelByName(selectedModelName);
    ScopedLogCapture logCapture;

    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& testContext = setupResult.context;

    // Start with the largest shape allowed by the model's declared bounds.
    const ov::Shape shape = makeInputShape(model, 1, true);

    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor,
                            "CompileAndInferWithDecreasedSize_first");

    logCapture.clear();
    inferAndCompare(model, testContext.reqDynamic, testContext.reqReference, "CompileAndInferWithDecreasedSize_second");

    ov::Tensor inTensor1 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor1,
                            "CompileAndInferWithDecreasedSize_third");

    logCapture.clear();

    const ov::Shape shape2 = makeInputShape(model, 1, false);

    ov::Tensor inTensor3 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor3,
                            "CompileAndInferWithDecreasedSize_fourth");
}

// Compile, infer with a small shape, then grow the input shape and verify the dynamic v2 execution path still
// produces the expected outputs and runtime state transitions.
TEST_P(InferWithHostCompileTests, CompileAndInferWithIncreasedSize) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto model = createModelByName(selectedModelName);
    ScopedLogCapture logCapture;

    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }

    auto& testContext = setupResult.context;

    // Start with the smallest shape allowed by the model's declared bounds.
    const ov::Shape shape = makeInputShape(model, 1, false);

    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor,
                            "CompileAndInferWithIncreasedSize_first");

    logCapture.clear();
    inferAndCompare(model, testContext.reqDynamic, testContext.reqReference, "CompileAndInferWithIncreasedSize_second");

    ov::Tensor inTensor1 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor1,
                            "CompileAndInferWithIncreasedSize_third");

    logCapture.clear();
    const ov::Shape shape2 = makeInputShape(model, 1, true);

    ov::Tensor inTensor3 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor3,
                            "CompileAndInferWithIncreasedSize_fourth");
}

// A fresh output tensor must be allocated from the shape predicted for the current (small) input, not from the
// compiler's absolute max output shape, and a later larger input must safely grow that allocation to match.
TEST_P(InferWithHostCompileTests, OutputAllocationUsesPredictedSizeThenGrowsForLargerInput) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (hasOnlyDynamicBatch(selectedModelName)) {
        GTEST_SKIP() << "Model only has a dynamic batch dimension; batch=1 small/max input shapes are identical";
    }

    auto model = createModelByName(selectedModelName);
    ScopedLogCapture logCapture;

    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& ctx = setupResult.context;

    const ov::Shape smallShape = makeInputShape(model, 1, false);
    const ov::Shape maxShape = makeInputShape(model, 1, true);
    const ov::Shape predictedOutputShape = makeOutputShape(selectedModelName, smallShape);
    const ov::Shape maxOutputShape = makeOutputShape(selectedModelName, maxShape);
    ASSERT_LT(ov::shape_size(predictedOutputShape), ov::shape_size(maxOutputShape))
        << "Test requires the small input's output to be strictly smaller than the compiler's max output";

    // First inference with the smallest declared input: the fresh output tensor must be allocated at the
    // predicted (small) size, not at the compiler's absolute max.
    ov::Tensor smallInTensor =
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), smallShape, 100, 0);
    OV_ASSERT_NO_THROW(setInputInferAndCompare(model,
                                               ctx.reqDynamic,
                                               ctx.reqReference,
                                               smallInTensor,
                                               "OutputAllocationUsesPredictedSizeForSmallInput_first"));

    const std::string firstInferenceLog = logCapture.str();
    EXPECT_NE(firstInferenceLog.find("allocate_tensor - update output descriptor with predicted shape"),
             std::string::npos)
        << "Expected the fresh output tensor to be allocated from the VM-predicted shape, not the compiler max "
           "shape:\n"
        << firstInferenceLog;
    ASSERT_EQ(ctx.reqDynamic.get_tensor(model->output()).get_shape(), predictedOutputShape);

    // A later, larger input must grow the output buffer to match, instead of being limited by the earlier
    // (smaller) allocation.
    logCapture.clear();
    ov::Tensor largeInTensor =
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), maxShape, 100, 50);
    OV_ASSERT_NO_THROW(setInputInferAndCompare(model,
                                               ctx.reqDynamic,
                                               ctx.reqReference,
                                               largeInTensor,
                                               "OutputAllocationUsesPredictedSizeForSmallInput_grow"));

    const std::string growInferenceLog = logCapture.str();
    EXPECT_NE(growInferenceLog.find("prepare_outputs - reshape output tensor"), std::string::npos)
        << "Expected the output buffer to be resized (grown) to the larger predicted shape:\n"
        << growInferenceLog;
    ASSERT_EQ(ctx.reqDynamic.get_tensor(model->output()).get_shape(), maxOutputShape);
}

// Exercise imported Level Zero tensors and verify output correctness and runtime state transitions for host-backed
// input/output tensors.
TEST_P(InferWithHostCompileTests, CompileAndInferWithZeroTensor) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto model = createModelByName(selectedModelName);
    ScopedLogCapture logCapture;

    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& testContext = setupResult.context;

    // Start from a regular host tensor sized to the model's upper bounds.
    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
    setInputInferAndCompare(model,
                            testContext.reqDynamic,
                            testContext.reqReference,
                            inTensor,
                            "CompileAndInferWithZeroTensor_first");

    logCapture.clear();
    ov::InferRequest reqDynamic1 = testContext.compiledModel.create_infer_request();
    ov::InferRequest reqReference1 = testContext.referenceCompiledModel.create_infer_request();
    setInputInferAndCompare(model, reqDynamic1, reqReference1, inTensor, "CompileAndInferWithZeroTensor_second");

    logCapture.clear();
    auto zeroContext = core.get_default_context(target_device);
    auto inputTensorForThirdInfer = zeroContext.create_host_tensor(model->input().get_element_type(), shape);
    auto inputSourceForThirdInfer =
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 50);
    ASSERT_EQ(inputSourceForThirdInfer.get_byte_size(), inputTensorForThirdInfer.get_byte_size());
    std::memcpy(inputTensorForThirdInfer.data(),
                inputSourceForThirdInfer.data(),
                inputSourceForThirdInfer.get_byte_size());
    setInputInferAndCompare(model,
                            reqDynamic1,
                            reqReference1,
                            inputTensorForThirdInfer,
                            "CompileAndInferWithZeroTensor_third");

    logCapture.clear();
    auto inputHostTensorForForthInfer = zeroContext.create_host_tensor(model->input().get_element_type(), shape);
    auto hostTensorSourceForForthInfer =
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
    ASSERT_EQ(hostTensorSourceForForthInfer.get_byte_size(), inputHostTensorForForthInfer.get_byte_size())
        << "Source and destination tensors must have identical byte sizes for copy";
    std::memcpy(inputHostTensorForForthInfer.data(),
                hostTensorSourceForForthInfer.data(),
                hostTensorSourceForForthInfer.get_byte_size());
    setInputInferAndCompare(model,
                            reqDynamic1,
                            reqReference1,
                            inputHostTensorForForthInfer,
                            "CompileAndInferWithZeroTensor_fourth");

    logCapture.clear();
    auto outputShape = reqDynamic1.get_tensor(model->output()).get_shape();
    auto zeroOutputTensorForFifthInfer =
        zeroContext.create_host_tensor(model->output().get_element_type(), outputShape);
    auto hostTensorSourceForOutputForFifthInfer =
        ov::test::utils::create_and_fill_tensor(model->output().get_element_type(), outputShape, 100, 0);
    ASSERT_EQ(hostTensorSourceForOutputForFifthInfer.get_byte_size(), zeroOutputTensorForFifthInfer.get_byte_size())
        << "Source and destination tensors must have identical byte sizes for copy";
    std::memcpy(zeroOutputTensorForFifthInfer.data(),
                hostTensorSourceForOutputForFifthInfer.data(),
                hostTensorSourceForOutputForFifthInfer.get_byte_size());
    OV_ASSERT_NO_THROW(reqDynamic1.set_tensor(model->output(), zeroOutputTensorForFifthInfer));
    inferAndCompare(model, reqDynamic1, reqReference1, "CompileAndInferWithZeroTensor_fifth");

    logCapture.clear();
    auto inputTensorForSixthInfer =
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(),
                                                reqDynamic1.get_tensor(model->input()).get_shape(),
                                                100,
                                                0);

    auto outputShapeForSixthInfer = reqDynamic1.get_tensor(model->output()).get_shape();
    auto zeroOutputTensorForSixthInfer =
        zeroContext.create_host_tensor(model->output().get_element_type(), outputShapeForSixthInfer);
    auto hostTensorSourceForOutputForSixthInfer =
        ov::test::utils::create_and_fill_tensor(model->output().get_element_type(), outputShapeForSixthInfer, 100, 0);
    ASSERT_EQ(hostTensorSourceForOutputForSixthInfer.get_byte_size(), zeroOutputTensorForSixthInfer.get_byte_size())
        << "Source and destination tensors must have identical byte sizes for copy";
    std::memcpy(zeroOutputTensorForSixthInfer.data(),
                hostTensorSourceForOutputForSixthInfer.data(),
                hostTensorSourceForOutputForSixthInfer.get_byte_size());
    OV_ASSERT_NO_THROW(reqDynamic1.set_tensor(model->output(), zeroOutputTensorForSixthInfer));
    setInputInferAndCompare(model,
                            reqDynamic1,
                            reqReference1,
                            inputTensorForSixthInfer,
                            "CompileAndInferWithZeroTensor_sixth");
}

TEST_P(InferWithHostCompileTests, DynamicBatchUsesOneVMExecution) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (!hasDynamicBatch(selectedModelName)) {
        GTEST_SKIP() << "Only applies to the dynamic-batch model";
    }

    auto model = createModelByName(selectedModelName);
    ScopedLogCapture logCapture;

    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& testContext = setupResult.context;

    ov::InferRequest reqDynamic1 = testContext.compiledModel.create_infer_request();
    ov::InferRequest reqReference1 = testContext.referenceCompiledModel.create_infer_request();

    // A single N=2 tensor must execute as one dynamic VM inference.
    const ov::Shape batchShape = makeInputShape(model, 2, false);
    auto fullBatchTensor =
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), batchShape, 100, 0);
    setInputInferAndCompare(model,
                            reqDynamic1,
                            reqReference1,
                            fullBatchTensor,
                            "DynamicBatchUsesOneVMExecution_full_batch");
    ASSERT_EQ(reqDynamic1.get_tensor(model->output()).get_shape(), makeOutputShape(selectedModelName, batchShape));

    const auto countMarker = [](const std::string& log, std::string_view marker) {
        size_t count = 0;
        size_t position = 0;
        while ((position = log.find(marker, position)) != std::string::npos) {
            ++count;
            position += marker.size();
        }
        return count;
    };
    const auto countVMExecutions = [&countMarker](const std::string& log) {
        return countMarker(log, "execute_vm_runtime - started");
    };
    ASSERT_EQ(countVMExecutions(logCapture.str()), 1u) << logCapture.str();

    logCapture.clear();
    // Two N=1 tensors must be aggregated into one N=2 inference rather than executed separately.
    const ov::Shape singleBatchShape = makeInputShape(model, 1, false);
    std::vector<ov::Tensor> tensorBatch;
    tensorBatch.push_back(
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), singleBatchShape, 100, 0));
    tensorBatch.push_back(
        ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), singleBatchShape, 100, 100));
    OV_ASSERT_NO_THROW(reqDynamic1.set_tensors(testContext.compiledModel.input(), tensorBatch));
    OV_ASSERT_NO_THROW(reqReference1.set_tensors(testContext.referenceCompiledModel.input(), tensorBatch));
    OV_ASSERT_NO_THROW(reqDynamic1.infer());
    OV_ASSERT_NO_THROW(reqReference1.infer());
    ASSERT_EQ(reqDynamic1.get_tensor(model->output()).get_shape(), makeOutputShape(selectedModelName, batchShape));
    compareInferenceResult(model, reqDynamic1, reqReference1);

    ASSERT_EQ(countVMExecutions(logCapture.str()), 1u) << logCapture.str();
}

// ── V2: NPU_SHARED_COMMON_QUEUE=YES and =NO baseline ─────────────────────────
//
// shared=YES → DynamicPipeline::DynamicPipeline() calls ensure(..., queue->handle(), ...)
// shared=NO  → ensure(..., nullptr, ...)  (vm_runtime owns the internal queue)
// Verifies first-infer, reuse (same ptr), new-ptr, and shape-change for both modes.
TEST_P(InferWithHostCompileTests, SharedCommonQueue_BasicInferAndReuse) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;

        auto model = createModelByName(selectedModelName);
        RuntimeCompareSetupResult setupResult;
        {
            auto savedCfg = configuration;
            configuration = cfg;
            setupResult = prepareRuntimeCompareContext(model);
            configuration = savedCfg;
        }
        if (setupResult.status == RuntimeCompareStatus::fail) {
            FAIL() << "shared=" << sharedQueue << ": " << setupResult.message;
        }
        if (setupResult.status == RuntimeCompareStatus::skip) {
            GTEST_SKIP() << setupResult.message;
        }
        auto& ctx = setupResult.context;
        const std::string tag = sharedQueue ? "shared" : "nonshared";

        const ov::Shape shape = makeInputShape(model, 1, true);
        ov::Tensor t0 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t0, tag + "_first"));
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_reuse"));

        ov::Tensor t1 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 200, 0);
        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t1, tag + "_new_ptr"));

        const ov::Shape shape2 = makeInputShape(model, 1, false);
        ov::Tensor t2 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 50, 0);
        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t2, tag + "_shape_change"));
    }
}

TEST_P(InferWithHostCompileTests, SharedCommonQueue_ZeroTensorInputOutputSet) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;

        auto model = createModelByName(selectedModelName);
        RuntimeCompareSetupResult setupResult;
        {
            auto savedCfg = configuration;
            configuration = cfg;
            setupResult = prepareRuntimeCompareContext(model);
            configuration = savedCfg;
        }
        if (setupResult.status == RuntimeCompareStatus::fail) {
            FAIL() << "shared=" << sharedQueue << ": " << setupResult.message;
        }
        if (setupResult.status == RuntimeCompareStatus::skip) {
            GTEST_SKIP() << setupResult.message;
        }
        auto& ctx = setupResult.context;
        const std::string tag = sharedQueue ? "shared" : "nonshared";

        auto zeroContext = core.get_default_context(target_device);
        const ov::Shape shape = makeInputShape(model, 1, true);
        ov::Tensor hostInput =
            ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, hostInput, tag + "_host_input_baseline"));

        auto zeroInput = zeroContext.create_host_tensor(model->input().get_element_type(), shape);
        auto zeroInputSource =
            ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 1);
        ASSERT_EQ(zeroInputSource.get_byte_size(), zeroInput.get_byte_size());
        std::memcpy(zeroInput.data(), zeroInputSource.data(), zeroInputSource.get_byte_size());
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, zeroInput, tag + "_zero_input"));

        const auto outputShape = ctx.reqDynamic.get_tensor(model->output()).get_shape();
        auto zeroOutput = zeroContext.create_host_tensor(model->output().get_element_type(), outputShape);
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), zeroOutput));
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_zero_output"));

        const ov::Shape shape2 = makeInputShape(model, 1, false);
        auto zeroInput2 = zeroContext.create_host_tensor(model->input().get_element_type(), shape2);
        auto zeroInputSource2 =
            ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 100, 2);
        ASSERT_EQ(zeroInputSource2.get_byte_size(), zeroInput2.get_byte_size());
        std::memcpy(zeroInput2.data(), zeroInputSource2.data(), zeroInputSource2.get_byte_size());
        auto zeroOutput2 = zeroContext.create_host_tensor(model->output().get_element_type(),
                                                          makeOutputShape(selectedModelName, shape2));
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), zeroOutput2));
        OV_ASSERT_NO_THROW(setInputInferAndCompare(model,
                                                   ctx.reqDynamic,
                                                   ctx.reqReference,
                                                   zeroInput2,
                                                   tag + "_zero_input_output_shape_change"));
    }
}

TEST_P(InferWithHostCompileTests, CompileTimeConfig_ModelPriority) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        for (auto priority : {ov::hint::Priority::LOW, ov::hint::Priority::MEDIUM, ov::hint::Priority::HIGH}) {
            ov::AnyMap cfg = configuration;
            cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
            cfg[ov::hint::model_priority.name()] = priority;

            auto model = createModelByName(selectedModelName);
            RuntimeCompareSetupResult setupResult;
            {
                auto savedCfg = configuration;
                configuration = cfg;
                setupResult = prepareRuntimeCompareContext(model);
                configuration = savedCfg;
            }
            if (setupResult.status == RuntimeCompareStatus::fail) {
                FAIL() << setupResult.message;
            }
            if (setupResult.status == RuntimeCompareStatus::skip) {
                GTEST_SKIP() << setupResult.message;
            }

            const ov::Shape shape = makeInputShape(model, 1, true);
            ov::Tensor inTensor =
                ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
            OV_ASSERT_NO_THROW(setInputInferAndCompare(model,
                                                       setupResult.context.reqDynamic,
                                                       setupResult.context.reqReference,
                                                       inTensor,
                                                       "CompileTimePriority"));
        }
    }
}

TEST_P(InferWithHostCompileTests, CompileTimeConfig_WorkloadType) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        for (auto workloadType : {ov::WorkloadType::DEFAULT, ov::WorkloadType::EFFICIENT}) {
            ov::AnyMap cfg = configuration;
            cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
            cfg[ov::workload_type.name()] = workloadType;

            auto model = createModelByName(selectedModelName);
            ov::CompiledModel compiledModel;
            try {
                auto savedCfg = configuration;
                configuration = cfg;
                compiledModel = core.compile_model(model, target_device, configuration);
                configuration = savedCfg;
            } catch (const ov::Exception& e) {
                GTEST_SKIP() << "workload_type compile-time config not supported: " << e.what();
            }
            ov::CompiledModel refModel;
            try {
                refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
            } catch (const ov::Exception&) {
                GTEST_SKIP() << "TEMPLATE plugin unavailable";
            }

            auto reqDynamic = compiledModel.create_infer_request();
            auto reqRef = refModel.create_infer_request();
            const ov::Shape shape = makeInputShape(model, 1, true);
            ov::Tensor inTensor =
                ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
            OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqDynamic, reqRef, inTensor, "CompileTimeWorkload"));
        }
    }
}

TEST_P(InferWithHostCompileTests, CompileTimeConfig_Turbo) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        for (bool turbo : {false, true}) {
            ov::AnyMap cfg = configuration;
            cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
            cfg[ov::intel_npu::turbo.name()] = turbo;

            auto model = createModelByName(selectedModelName);
            ov::CompiledModel compiledModel;
            try {
                auto savedCfg = configuration;
                configuration = cfg;
                compiledModel = core.compile_model(model, target_device, configuration);
                configuration = savedCfg;
            } catch (const ov::Exception& e) {
                GTEST_SKIP() << "turbo compile-time config not supported: " << e.what();
            }
            ov::CompiledModel refModel;
            try {
                refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
            } catch (const ov::Exception&) {
                GTEST_SKIP() << "TEMPLATE plugin unavailable";
            }

            auto reqDynamic = compiledModel.create_infer_request();
            auto reqRef = refModel.create_infer_request();
            const ov::Shape shape = makeInputShape(model, 1, true);
            ov::Tensor inTensor =
                ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
            OV_ASSERT_NO_THROW(reqDynamic.set_input_tensor(0, inTensor));
            OV_ASSERT_NO_THROW(reqRef.set_input_tensor(0, inTensor));
            try {
                reqDynamic.infer();
                OV_ASSERT_NO_THROW(reqRef.infer());
                OV_ASSERT_NO_THROW(compareInferenceResult(model, reqDynamic, reqRef));
            } catch (const ov::Exception& e) {
                if (!turbo) {
                    FAIL() << "Unexpected turbo=false compile-time failure: " << e.what();
                }
                const std::string errorMsg = e.what();
                const bool gotExpectedRuntimeError = errorMsg.find("QUEUE_OPTIONS") != std::string::npos ||
                                                     errorMsg.find("configCmdQueue") != std::string::npos ||
                                                     errorMsg.find("vm_runtime") != std::string::npos;
                ASSERT_TRUE(gotExpectedRuntimeError) << "Unexpected turbo compile-time failure reason: " << errorMsg;
            }
        }
    }
}

TEST_P(InferWithHostCompileTests, SetProperty_CombinedPriorityAndWorkload) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
        cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;
        cfg[ov::workload_type.name()] = ov::WorkloadType::DEFAULT;

        auto model = createModelByName(selectedModelName);
        ov::CompiledModel compiledModel;
        try {
            auto savedCfg = configuration;
            configuration = cfg;
            compiledModel = core.compile_model(model, target_device, configuration);
            configuration = savedCfg;
        } catch (const ov::Exception& e) {
            GTEST_SKIP() << "compile_model failed: " << e.what();
        }
        ov::CompiledModel refModel;
        try {
            refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
        } catch (const ov::Exception&) {
            GTEST_SKIP() << "TEMPLATE plugin unavailable";
        }

        try {
            compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::EFFICIENT}});
            compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::DEFAULT}});
        } catch (const ov::Exception& e) {
            GTEST_SKIP() << "workload_type not supported: " << e.what();
        }

        auto reqDynamic = compiledModel.create_infer_request();
        auto reqRef = refModel.create_infer_request();
        const ov::Shape shape = makeInputShape(model, 1, true);
        ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);
        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqDynamic, reqRef, inTensor, "CombinedConfig_baseline"));

        OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH},
                                                       {ov::workload_type.name(), ov::WorkloadType::EFFICIENT}}));
        OV_ASSERT_NO_THROW(
            inferAndCompare(model, reqDynamic, reqRef, "CombinedConfig_priority_high_workload_efficient"));

        const ov::Shape shape2 = makeInputShape(model, 1, false);
        ov::Tensor inTensor2 =
            ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 100, 1);
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, reqDynamic, reqRef, inTensor2, "CombinedConfig_shape_change"));

        OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::LOW},
                                                       {ov::workload_type.name(), ov::WorkloadType::DEFAULT}}));
        OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "CombinedConfig_restored"));
    }
}

// ── V2: compiledModel.set_property(model_priority) → priority change ──────────
//
// This is the primary missing scenario: a user calls set_property() on a single
// already-compiled model to change priority at runtime, then infers.
//
// Call chain:
//   compiledModel.set_property({model_priority, HIGH})
//   → DynamicGraph::set_model_priority(HIGH)
//     → _commandQueueDesc.set_priority(HIGH) → new key
//   reqDynamic.infer() → DynamicPipeline::push()
//     → command_queue_desc.key() != _command_queue->desc().key()   (changed)
//     → [shared=YES] _command_queue = ZeroCmdQueuePool::getCommandQueue(new_desc)
//     → update_runtime_config(prev_desc, curr_desc) → QUEUE_PRIORITY diff → pConfig
//     → execute_vm_runtime(..., pConfig) → npuVMRuntimeExecute2 with pConfig
//
// Transitions: LOW → HIGH → MEDIUM → LOW; also verifies a new InferRequest created
// after set_property picks up the updated CommandQueueDesc.
TEST_P(InferWithHostCompileTests, SetProperty_ModelPriority_SingleCompiledModel) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;
    cfg[ov::intel_npu::shared_common_queue.name()] = true;

    auto model = createModelByName(selectedModelName);
    RuntimeCompareSetupResult setupResult;
    {
        auto savedCfg = configuration;
        configuration = cfg;
        setupResult = prepareRuntimeCompareContext(model);
        configuration = savedCfg;
    }
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& ctx = setupResult.context;

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    // Baseline at LOW: command_queue_version_changed=false on first push().
    OV_ASSERT_NO_THROW(
        setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, inTensor, "Priority_low_baseline"));

    // LOW → HIGH: _commandQueueDesc.key() changes; push() detects it and replaces queue.
    // update_runtime_config produces QUEUE_PRIORITY diff in pConfig.
    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_LOW_to_HIGH"));

    // Reuse at HIGH: same shape, same ptr → no re-record, queue is now HIGH-priority.
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_HIGH_reuse"));

    // HIGH → MEDIUM.
    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::MEDIUM}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_HIGH_to_MEDIUM"));

    // MEDIUM → LOW: exercises roundtrip back to LOW-priority queue entry in pool.
    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::LOW}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_MEDIUM_to_LOW"));

    // New InferRequest after set_property: must use the updated CommandQueueDesc.
    ov::InferRequest reqNew = ctx.compiledModel.create_infer_request();
    ov::InferRequest reqRefNew = ctx.referenceCompiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqNew, reqRefNew, inTensor, "Priority_new_request_after_set"));
}

// ── V2: queue retained across a failed inference between two queue switches ───
//
// Regression for the queue-lifetime hazard across a failed inference and repeated priority changes:
//   1) set_property(HIGH) then an undersized user output tensor makes
//      check_tensor_and_predicted_shapes() throw before push()/Execute2 runs.
//   2) set_property(MEDIUM) changes the queue descriptor again before retrying.
// The queue the runtime's fence is bound to must survive until the retry's Execute2 migrates off it;
// otherwise the runtime destroys a fence on an already-freed queue (use-after-free).
TEST_P(InferWithHostCompileTests, SetProperty_Priority_RetryAfterUndersizedOutput) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;
    cfg[ov::intel_npu::shared_common_queue.name()] = true;

    auto model = createModelByName(selectedModelName);
    RuntimeCompareSetupResult setupResult;
    {
        auto savedCfg = configuration;
        configuration = cfg;
        setupResult = prepareRuntimeCompareContext(model);
        configuration = savedCfg;
    }
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& ctx = setupResult.context;

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    // Baseline at LOW establishes the initial VM-bound queue.
    OV_ASSERT_NO_THROW(
        setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, inTensor, "RetryUndersized_low_baseline"));

    // First switch LOW->HIGH, then feed an undersized user output tensor (shaped for the model's small bound)
    // together with the large input, so the output size check after shape prediction throws before Execute2 runs.
    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));
    const ov::Shape smallInputShape = makeInputShape(model, 1, false);
    ov::Tensor undersizedOutput =
        ov::test::utils::create_and_fill_tensor(model->output().get_element_type(),
                                                makeOutputShape(selectedModelName, smallInputShape),
                                                100,
                                                0);
    OV_ASSERT_NO_THROW(ctx.reqDynamic.set_input_tensor(0, inTensor));
    OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), undersizedOutput));
    ASSERT_ANY_THROW(ctx.reqDynamic.infer());

    // Second switch HIGH->MEDIUM, then retry with a correctly sized output tensor. The retry's Execute2
    // migrates the fence off the original queue, which must still be alive after both switches.
    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::MEDIUM}}));
    ov::Tensor validOutput = ov::test::utils::create_and_fill_tensor(model->output().get_element_type(),
                                                                     makeOutputShape(selectedModelName, shape),
                                                                     100,
                                                                     0);
    OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), validOutput));
    OV_ASSERT_NO_THROW(
        setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, inTensor, "RetryUndersized_retry_medium"));
}

// On a fresh infer request (no pipeline yet), an output tensor sized only for the model's smallest declared
// output must be rejected before the pipeline is constructed, when paired with the largest declared input (whose
// predicted output does not fit). A subsequent retry with a correctly sized output tensor must then succeed and
// construct the pipeline for the first time. Exercises a Priority change via set_property() at two points, in
// both shared and non-shared queue modes:
//   1. Between the rejected attempt and the retry, while the pipeline still does not exist. The rejected attempt's
//      shape prediction already created the VM execution context (and, in non-shared mode, the VM runtime's own
//      internal command queue) at the old (LOW) priority, before set_property(HIGH) runs. get_property() confirms
//      the OpenVINO-side descriptor change immediately, regardless of queue mode, but that alone does not prove the
//      already-created context/internal queue picked it up. DynamicPipeline's constructor must diff its first
//      push() against the descriptor that was actually applied when that context was created, not the current one,
//      so this retry's first push() still delivers the priority change via its runtime-config diff
//      (update_runtime_config()) even though the pipeline itself is being constructed for the first time now, for
//      both queue modes; this test asserts on that log directly.
//   2. After the retry, once the pipeline (and its command queue) exist. For the shared common queue, a further
//      change is picked up by DynamicPipeline::push()'s descriptor diff and logged explicitly via
//      update_runtime_config(), which this test asserts on directly; for the non-shared, graph-owned queue it is
//      still applied synchronously via zeCommandQueueSetPriorityExt with no push()-side log, so get_property() plus
//      a successful inference remain the only available confirmation there.
TEST_P(InferWithHostCompileTests, UndersizedOutputRejectedBeforePipelineCreationThenRetrySucceeds) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (hasOnlyDynamicBatch(selectedModelName)) {
        GTEST_SKIP() << "Model only has a dynamic batch dimension; batch=1 small/max input shapes are identical. "
                          "This test requires a model with at least one non-batch dimension that is dynamic.";
    }

    for (bool sharedQueue : {true, false}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
        cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;

        auto model = createModelByName(selectedModelName);
        ScopedLogCapture logCapture;

        core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
        RuntimeCompareSetupResult setupResult;
        {
            auto savedCfg = configuration;
            configuration = cfg;
            setupResult = prepareRuntimeCompareContext(model);
            configuration = savedCfg;
        }
        if (setupResult.status == RuntimeCompareStatus::fail) {
            FAIL() << "shared=" << sharedQueue << ": " << setupResult.message;
        }
        if (setupResult.status == RuntimeCompareStatus::skip) {
            GTEST_SKIP() << setupResult.message;
        }
        auto& ctx = setupResult.context;
        const std::string tag = sharedQueue ? "shared" : "nonshared";

        // Largest declared input, paired with an output tensor sized only for the smallest declared output: the
        // shape predicted for the large input does not fit, so inference must reject it up front.
        const ov::Shape largeShape = makeInputShape(model, 1, true);
        const ov::Shape smallShape = makeInputShape(model, 1, false);
        ov::Tensor largeInTensor =
            ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), largeShape, 100, 0);
        ov::Tensor undersizedOutput =
            ov::test::utils::create_and_fill_tensor(model->output().get_element_type(),
                                                    makeOutputShape(selectedModelName, smallShape),
                                                    100,
                                                    0);
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_input_tensor(0, largeInTensor));
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), undersizedOutput));
        ASSERT_ANY_THROW(ctx.reqDynamic.infer());

        const std::string rejectionLog = logCapture.str();
        EXPECT_NE(rejectionLog.find("can not run inference"), std::string::npos)
            << tag
            << ": Expected the rejection to be reported by check_tensor_and_predicted_shapes's undersized user "
               "output tensor error, not just any debug line from that function:\n"
            << rejectionLog;
        EXPECT_EQ(rejectionLog.find("setup_pipeline - started"), std::string::npos)
            << tag << ": Pipeline must not be constructed before the undersized output tensor is rejected:\n"
            << rejectionLog;
        EXPECT_EQ(rejectionLog.find("create_pipeline_impl - constructing pipeline"), std::string::npos)
            << tag << ": Pipeline must not be constructed before the undersized output tensor is rejected:\n"
            << rejectionLog;

        // Raise the Priority between the rejected attempt and the retry, while the pipeline still does not exist.
        // get_property() must reflect the change immediately, regardless of queue mode.
        OV_ASSERT_NO_THROW(
            ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));
        ASSERT_EQ(ctx.compiledModel.get_property(ov::hint::model_priority.name()).as<ov::hint::Priority>(),
                 ov::hint::Priority::HIGH)
            << tag << ": set_property(model_priority) must be reflected back by get_property before the retry";

        // Retry with a correctly sized output tensor: the same large input must now infer successfully, constructing
        // the pipeline for the first time on this retry, already at the raised priority.
        logCapture.clear();
        ov::Tensor validOutput = ov::test::utils::create_and_fill_tensor(model->output().get_element_type(),
                                                                         makeOutputShape(selectedModelName, largeShape),
                                                                         100,
                                                                         0);
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), validOutput));
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model,
                                   ctx.reqDynamic,
                                   ctx.reqReference,
                                   largeInTensor,
                                   tag + "_UndersizedOutputRejectedBeforePipelineCreationThenRetrySucceeds_retry"));

        const std::string retryLog = logCapture.str();
        EXPECT_NE(retryLog.find("create_pipeline_impl - constructing pipeline"), std::string::npos)
            << tag << ": Expected the retry to construct the pipeline for the first time:\n"
            << retryLog;
        EXPECT_NE(retryLog.find("update_runtime_config - priority changed"), std::string::npos)
            << tag
            << ": Expected the newly constructed pipeline's first push() to detect and redeliver the priority "
               "change that happened while the VM execution context already existed (created by the rejected "
               "attempt's shape prediction), instead of silently treating it as already applied:\n"
            << retryLog;

        // The pipeline (and its command queue) now exist. A further Priority change must be picked up by the next
        // push(): for the shared common queue, DynamicPipeline::update_runtime_config() diffs the descriptor and
        // logs the change explicitly; for the non-shared, graph-owned queue, the change is instead applied directly
        // via zeCommandQueueSetPriorityExt inside DynamicGraph::set_model_priority(), with no corresponding push()
        // diff, so a successful (non-throwing) inference together with get_property() is the available
        // confirmation there.
        logCapture.clear();
        OV_ASSERT_NO_THROW(
            ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::MEDIUM}}));
        ASSERT_EQ(ctx.compiledModel.get_property(ov::hint::model_priority.name()).as<ov::hint::Priority>(),
                 ov::hint::Priority::MEDIUM)
            << tag << ": set_property(model_priority) must be reflected back by get_property after the pipeline "
                      "already exists";
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_priority_after_retry"));

        if (sharedQueue) {
            const std::string postRetryLog = logCapture.str();
            EXPECT_NE(postRetryLog.find("update_runtime_config - priority changed"), std::string::npos)
                << tag
                << ": Expected the shared-queue priority change applied after the pipeline exists to be picked up "
                   "by the next push():\n"
                << postRetryLog;
        }
    }
}

// ── V2: compiledModel.set_property(workload_type) → workload change ───────────
//
// Call chain (shared=YES):
//   set_property(workload_type, EFFICIENT)
//   → DynamicGraph::set_workload_type()
//     → [_commandQueue not set yet] _commandQueueDesc.set_workload() → key changes
//   push(): command_queue_desc.key() changed → replace _command_queue from pool
//           update_runtime_config → WORKLOAD_TYPE diff → pConfig → configCmdQueue
//
// Skipped gracefully when the driver does not support workload_type.
TEST_P(InferWithHostCompileTests, SetProperty_WorkloadType_SingleCompiledModel) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::intel_npu::shared_common_queue.name()] = true;

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel compiledModel;
    try {
        auto savedCfg = configuration;
        configuration = cfg;
        compiledModel = core.compile_model(model, target_device, configuration);
        configuration = savedCfg;
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "compile_model failed: " << e.what();
    }
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception&) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable";
    }

    // Probe support before the actual test.
    try {
        compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::EFFICIENT}});
        compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::DEFAULT}});
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "workload_type not supported: " << e.what();
    }

    ov::InferRequest reqDynamic = compiledModel.create_infer_request();
    ov::InferRequest reqRef = refModel.create_infer_request();

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqDynamic, reqRef, inTensor, "Workload_default_baseline"));

    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::EFFICIENT}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "Workload_DEFAULT_to_EFFICIENT"));

    OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "Workload_EFFICIENT_reuse"));

    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::DEFAULT}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "Workload_EFFICIENT_to_DEFAULT"));
}

// TURBO is a compile-time command queue option. Verify both compile-time values
// for the shared common queue configuration.
TEST_P(InferWithHostCompileTests, CompileTimeConfig_Turbo_SharedCommonQueue) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception&) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable";
    }
    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    for (bool turbo : {false, true}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = true;
        cfg[ov::intel_npu::turbo.name()] = turbo;

        ov::CompiledModel compiledModel;
        try {
            compiledModel = core.compile_model(model, target_device, cfg);
        } catch (const ov::Exception& e) {
            GTEST_SKIP() << "turbo compile-time config not supported: " << e.what();
        }

        auto reqDynamic = compiledModel.create_infer_request();
        auto reqRef = refModel.create_infer_request();
        OV_ASSERT_NO_THROW(setInputInferAndCompare(model,
                                                   reqDynamic,
                                                   reqRef,
                                                   inTensor,
                                                   turbo ? "Turbo_ON_compile_time" : "Turbo_OFF_compile_time"));
    }
}

// ── V2: set_property between two InferRequests from the same CompiledModel ────
//
// Both InferRequests call _graph->get_command_queue_desc() on every push(), so
// after set_property() changes the priority, each request's next push() sees
// command_queue_version_changed=true and independently replaces its _command_queue.
//
// Sequence:
//   reqA.infer() at LOW  → establishes LOW queue in reqA's DynamicPipeline
//   reqB.infer() at LOW  → establishes LOW queue in reqB's DynamicPipeline
//   set_property(HIGH)   → _commandQueueDesc.key() changes for both pipelines
//   reqA.infer() at HIGH → push() detects change; QUEUE_PRIORITY diff in pConfig
//   reqB.infer() at HIGH → same
//   set_property(LOW)    → back to LOW
//   reqA.infer() at LOW  → second transition
//   reqB.infer() at LOW  → second transition
TEST_P(InferWithHostCompileTests, SetProperty_Priority_BetweenTwoRequests) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;
    cfg[ov::intel_npu::shared_common_queue.name()] = true;

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel compiledModel;
    try {
        auto savedCfg = configuration;
        configuration = cfg;
        compiledModel = core.compile_model(model, target_device, configuration);
        configuration = savedCfg;
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "compile_model failed: " << e.what();
    }
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception&) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable";
    }

    ov::InferRequest reqA = compiledModel.create_infer_request();
    ov::InferRequest reqB = compiledModel.create_infer_request();
    ov::InferRequest reqRef = refModel.create_infer_request();

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    // Warmup both at LOW.
    OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqA, reqRef, inTensor, "TwoReq_A_LOW"));
    OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqB, reqRef, inTensor, "TwoReq_B_LOW"));

    // Change to HIGH: both DynamicPipelines will see new CommandQueueDesc on next push().
    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqA, reqRef, "TwoReq_A_LOW_to_HIGH"));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqB, reqRef, "TwoReq_B_LOW_to_HIGH"));

    // Back to LOW: second transition for both.
    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::LOW}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqA, reqRef, "TwoReq_A_HIGH_to_LOW"));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqB, reqRef, "TwoReq_B_HIGH_to_LOW"));
}

TEST_P(InferWithHostCompileTests, SetProperty_ModelPriority_SingleCompiledModel_NonSharedCommonQueue) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;
    cfg[ov::intel_npu::shared_common_queue.name()] = false;

    auto model = createModelByName(selectedModelName);
    RuntimeCompareSetupResult setupResult;
    {
        auto savedCfg = configuration;
        configuration = cfg;
        setupResult = prepareRuntimeCompareContext(model);
        configuration = savedCfg;
    }
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& ctx = setupResult.context;

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    OV_ASSERT_NO_THROW(
        setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, inTensor, "Priority_nonshared_low_baseline"));

    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_nonshared_LOW_to_HIGH"));

    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_nonshared_HIGH_reuse"));

    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::MEDIUM}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_nonshared_HIGH_to_MEDIUM"));

    OV_ASSERT_NO_THROW(ctx.compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::LOW}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "Priority_nonshared_MEDIUM_to_LOW"));

    ov::InferRequest reqNew = ctx.compiledModel.create_infer_request();
    ov::InferRequest reqRefNew = ctx.referenceCompiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(
        setInputInferAndCompare(model, reqNew, reqRefNew, inTensor, "Priority_nonshared_new_request_after_set"));
}

TEST_P(InferWithHostCompileTests, SetProperty_WorkloadType_SingleCompiledModel_NonSharedCommonQueue) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::intel_npu::shared_common_queue.name()] = false;

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel compiledModel;
    try {
        auto savedCfg = configuration;
        configuration = cfg;
        compiledModel = core.compile_model(model, target_device, configuration);
        configuration = savedCfg;
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "compile_model failed: " << e.what();
    }
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception&) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable";
    }

    try {
        compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::EFFICIENT}});
        compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::DEFAULT}});
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "workload_type not supported in nonshared queue mode: " << e.what();
    }

    ov::InferRequest reqDynamic = compiledModel.create_infer_request();
    ov::InferRequest reqRef = refModel.create_infer_request();

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    OV_ASSERT_NO_THROW(
        setInputInferAndCompare(model, reqDynamic, reqRef, inTensor, "Workload_nonshared_default_baseline"));

    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::EFFICIENT}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "Workload_nonshared_DEFAULT_to_EFFICIENT"));

    OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "Workload_nonshared_EFFICIENT_reuse"));

    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::workload_type.name(), ov::WorkloadType::DEFAULT}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqDynamic, reqRef, "Workload_nonshared_EFFICIENT_to_DEFAULT"));
}

TEST_P(InferWithHostCompileTests, CompileTimeConfig_Turbo_NonSharedCommonQueue) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception&) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable";
    }
    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    for (bool turbo : {false, true}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = false;
        cfg[ov::intel_npu::turbo.name()] = turbo;

        ov::CompiledModel compiledModel;
        try {
            compiledModel = core.compile_model(model, target_device, cfg);
        } catch (const ov::Exception& e) {
            GTEST_SKIP() << "turbo compile-time config not supported in nonshared queue mode: " << e.what();
        }

        auto reqDynamic = compiledModel.create_infer_request();
        auto reqRef = refModel.create_infer_request();
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model,
                                    reqDynamic,
                                    reqRef,
                                    inTensor,
                                    turbo ? "Turbo_nonshared_ON_compile_time" : "Turbo_nonshared_OFF_compile_time"));
    }
}

TEST_P(InferWithHostCompileTests, SetProperty_Priority_BetweenTwoRequests_NonSharedCommonQueue) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    ov::AnyMap cfg = configuration;
    cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;
    cfg[ov::intel_npu::shared_common_queue.name()] = false;

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel compiledModel;
    try {
        auto savedCfg = configuration;
        configuration = cfg;
        compiledModel = core.compile_model(model, target_device, configuration);
        configuration = savedCfg;
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "compile_model failed: " << e.what();
    }
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception&) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable";
    }

    ov::InferRequest reqA = compiledModel.create_infer_request();
    ov::InferRequest reqB = compiledModel.create_infer_request();
    ov::InferRequest reqRef = refModel.create_infer_request();

    const ov::Shape shape = makeInputShape(model, 1, true);
    ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqA, reqRef, inTensor, "TwoReq_nonshared_A_LOW"));
    OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqB, reqRef, inTensor, "TwoReq_nonshared_B_LOW"));

    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqA, reqRef, "TwoReq_nonshared_A_LOW_to_HIGH"));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqB, reqRef, "TwoReq_nonshared_B_LOW_to_HIGH"));

    OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::LOW}}));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqA, reqRef, "TwoReq_nonshared_A_HIGH_to_LOW"));
    OV_ASSERT_NO_THROW(inferAndCompare(model, reqB, reqRef, "TwoReq_nonshared_B_HIGH_to_LOW"));
}

// ── V2 MemRef reuse: same-pointer / same-shape input ──────────────────────────
//
// Exercises the v2 execution path across repeated inferences with:
//  - same tensor pointer / same shape
//  - different tensor pointer / same shape
//  - different shape
// Validates output correctness for all cases (this test does not assert on specific log messages).
// The test is skipped when the v2 code path is not active (i.e., when
// "execute_vm_runtime - started" is absent from the first-inference logs).
TEST_P(InferWithHostCompileTests, MemRefReuse_SamePtrSameShape) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;

        auto model = createModelByName(selectedModelName);
        RuntimeCompareSetupResult setupResult;
        {
            auto savedCfg = configuration;
            configuration = cfg;
            setupResult = prepareRuntimeCompareContext(model);
            configuration = savedCfg;
        }
        if (setupResult.status == RuntimeCompareStatus::fail) {
            FAIL() << "shared=" << sharedQueue << ": " << setupResult.message;
        }
        if (setupResult.status == RuntimeCompareStatus::skip) {
            GTEST_SKIP() << setupResult.message;
        }
        auto& ctx = setupResult.context;
        const std::string tag = sharedQueue ? "shared" : "nonshared";

        const ov::Shape shape = makeInputShape(model, 1, true);
        ov::Tensor t0 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

        // 1st inference: recording expected
        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t0, tag + "_v2_first"));

        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2_same_reuse"));

        // 3rd inference: new tensor (different pointer, same shape) → recording
        ov::Tensor t1 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 200, 0);

        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t1, tag + "_v2_new_ptr"));

        // 4th inference: same new tensor again → reuse
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2_new_ptr_reuse"));

        // 5th inference: different shape → recording
        const ov::Shape shape2 = makeInputShape(model, 1, false);
        ov::Tensor t2 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 50, 0);
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t2, tag + "_v2_shape_change"));
    }
}

// ── V2 MemRef reuse: output pointer change ─────────────────────────────────────
//
// Verifies that changing the output tensor triggers re-recording (not reuse)
// even when the input tensor is unchanged.  This also exercises the code path
// where vm_runtime must correctly reset output dirty bits (as opposed to the
// known bug where it used pInputs instead of pOutputs for output dirty-bit
// reset — if that bug were present every inference would incorrectly re-record).
TEST_P(InferWithHostCompileTests, MemRefReuse_OutputPtrChange) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        ov::AnyMap cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;

        auto model = createModelByName(selectedModelName);
        RuntimeCompareSetupResult setupResult;
        {
            auto savedCfg = configuration;
            configuration = cfg;
            setupResult = prepareRuntimeCompareContext(model);
            configuration = savedCfg;
        }
        if (setupResult.status == RuntimeCompareStatus::fail) {
            FAIL() << "shared=" << sharedQueue << ": " << setupResult.message;
        }
        if (setupResult.status == RuntimeCompareStatus::skip) {
            GTEST_SKIP() << setupResult.message;
        }
        auto& ctx = setupResult.context;
        const std::string tag = sharedQueue ? "shared" : "nonshared";

        const ov::Shape shape = makeInputShape(model, 1, true);
        ov::Tensor inTensor = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

        // 1st inference: recording expected
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, inTensor, tag + "_v2out_first"));

        // 2nd inference: same input, no output change → reuse
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2out_input_reuse"));

        // 3rd inference: set a new output tensor (different pointer, same shape) → recording
        const auto outputShape = ctx.reqDynamic.get_tensor(model->output()).get_shape();
        auto zeroCtx = core.get_default_context(target_device);
        auto newOutputTensor = zeroCtx.create_host_tensor(model->output().get_element_type(), outputShape);
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), newOutputTensor));
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2out_output_ptr_change"));

        // 4th inference: same output tensor again → reuse (validates output dirty bits are cleared)
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2out_output_ptr_reuse"));
    }
}

using InferWithDefaultHostCompileTests = InferWithHostCompileTests;

namespace {

bool hasByteCodeBlob(std::istream& hsmContainer) {
    const std::optional<ov::Tensor> schedule = ov::test::utils::extractDynamicSchedule(hsmContainer);
    if (!schedule.has_value()) {
        return false;
    }

    const size_t headerSize = std::min(schedule->get_byte_size(), size_t{20});
    const std::string_view header(schedule->data<const char>(), headerSize);
    return header.find("NPUByte\x00") != std::string_view::npos;
};

bool hasElfBlob(std::istream& hsmContainer) {
    const std::optional<ov::Tensor> schedule = ov::test::utils::extractELFMainSchedule(hsmContainer);
    if (!schedule.has_value()) {
        return false;
    }

    const size_t headerSize = std::min(schedule->get_byte_size(), size_t{20});
    const std::string_view header(schedule->data<const char>(), headerSize);
    return header.find("ELF\x00") != std::string_view::npos;
};

}  // namespace

TEST_P(InferWithDefaultHostCompileTests, CompileDynamicModelWithNoHostCompileMode) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto model = createModelByName(selectedModelName);

    ov::CompiledModel compiledModel;
    // Compilation shall pass since load of openvino_intel_npu_mlir_runtime is deffered with NPU_CREATE_EXECUTOR=0
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, configuration));

    std::stringstream modelStream;
    OV_ASSERT_NO_THROW(compiledModel.export_model(modelStream));

    if (modelStream.str().empty()) {
        FAIL() << "Exported model stream is empty";
    }

    if (hasOnlyDynamicBatch(selectedModelName)) {
        ASSERT_TRUE(hasElfBlob(modelStream)) << "Expected exported model to be an ELF blob";
    } else {
        ASSERT_TRUE(hasByteCodeBlob(modelStream)) << "Expected exported model to be a bytecode";
    }

    ov::InferRequest reqDynamic;
    try {
        ov::CompiledModel importedModel = core.import_model(modelStream, target_device);
        reqDynamic = importedModel.create_infer_request();
    } catch (const ov::Exception& e) {
        if (std::string(e.what()).find("Cannot load library") == std::string::npos) {
            FAIL() << "Expected exception message to contain 'Cannot load library', but got: " << e.what();
        } else {
            GTEST_SKIP() << "Cannot load library, skip test.";
        }
    }

    OV_ASSERT_NO_THROW(reqDynamic.infer());
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

const std::vector<ov::AnyMap> configs = {
    {
        {"NPU_COMPILER_TYPE", "PLUGIN"},
        {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"},
        {"NPU_CREATE_EXECUTOR", "0"},
    },
    {
        {"NPU_COMPILER_TYPE", "PLUGIN"},
        {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"},
    },
};

const std::vector<std::string> modelNames = {
    "ESPCN_x2_DynHW_H504xW672",
    "ESPCN_x2_DynNHW_H504xW672",
};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         InferWithHostCompileTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configs),
                                            ::testing::ValuesIn(modelNames)),
                         ov::test::utils::appendPlatformTypeTestName<InferWithHostCompileTests>);

const std::vector<ov::AnyMap> defaultHostCompileconfigs = {
    {
        {"NPU_COMPILER_TYPE", "PLUGIN"},
        {"NPU_CREATE_EXECUTOR", "0"},
    },
};

const std::vector<std::string> defaultHCModelNames = {"ESPCN_x2_DynN_H504xW672_NCHW", "ESPCN_x2_DynNHW_H504xW672_NCHW"};
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         InferWithDefaultHostCompileTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(defaultHostCompileconfigs),
                                            ::testing::ValuesIn(defaultHCModelNames)),
                         ov::test::utils::appendPlatformTypeTestName<InferWithDefaultHostCompileTests>);

namespace ov {
namespace test {
namespace behavior {

using InferWithHostCompileUnboundedTests = InferWithHostCompileTests;

namespace {

// An unbounded dim has no upper bound in the model and runs at its size, then at half of it.
struct AttentionDim {
    size_t size;
    bool unbounded = false;
};

struct AttentionDims {
    AttentionDim batch;            // N
    AttentionDim heads;            // H
    AttentionDim sourceSeqLen;     // S
    AttentionDim targetSeqLen;     // L
    AttentionDim qkEmbeddingSize;  // E
    AttentionDim vEmbeddingSize;   // Ev
};

using ShapeDims = std::array<AttentionDim, 4>;

const AttentionDims& getAttentionDims(const std::string& modelName) {
    static const std::map<std::string, AttentionDims> models = {
        {"SDPA_UnboundedKV", {{1}, {4}, {128, true}, {32}, {64}, {32}}},
        {"SDPA_UnboundedQ", {{1}, {4}, {64}, {64, true}, {64}, {32}}},
    };
    return models.at(modelName);
}

std::array<ShapeDims, 3> makeQkvDims(const AttentionDims& dims) {
    return {{{dims.batch, dims.heads, dims.targetSeqLen, dims.qkEmbeddingSize},
             {dims.batch, dims.heads, dims.sourceSeqLen, dims.qkEmbeddingSize},
             {dims.batch, dims.heads, dims.vEmbeddingSize, dims.sourceSeqLen}}};
}

// SDPA over Q, K and V with the unbounded dims dynamic, and the scale as a network input of scaleShape. With
// returnDoubledScale the model also returns the scale times two as a second output.
std::shared_ptr<ov::Model> makeUnboundedAttentionModel(const AttentionDims& dims,
                                                       const ov::Shape& scaleShape,
                                                       bool returnDoubledScale) {
    ov::ParameterVector params;
    for (const auto& shapeDims : makeQkvDims(dims)) {
        ov::PartialShape shape;
        for (const auto& dim : shapeDims) {
            shape.push_back(dim.unbounded ? ov::Dimension::dynamic() : ov::Dimension(dim.size));
        }
        params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape));
    }
    params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f16, scaleShape));
    // SDPA takes the scale after the mask, so the mask slot gets a neutral constant.
    const auto mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.0f});
    // SDPA expects V as [N, H, S, Ev]. The compiler folds this Transpose into the attention kernel, so no unbounded
    // tensor has to be permuted.
    const auto v = std::make_shared<ov::op::v1::Transpose>(
        params[2],
        ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 1, 3, 2}));
    const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
        ov::OutputVector{params[0], params[1], v, mask, params[3]},
        false);
    ov::OutputVector outputs = sdpa->outputs();
    if (returnDoubledScale) {
        const auto two = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0f});
        outputs.push_back(std::make_shared<ov::op::v1::Multiply>(params[3], two));
    }
    return std::make_shared<ov::Model>(outputs, params, "UnboundedAttention");
}

// Q, K and V with every unbounded dim at its size shifted right by run, then the scale.
std::vector<ov::Tensor> makeAttentionInputs(const AttentionDims& dims,
                                            size_t run,
                                            const ov::Shape& scaleShape,
                                            float scaleValue) {
    std::vector<ov::Tensor> inputs;
    for (const auto& shapeDims : makeQkvDims(dims)) {
        ov::Shape shape;
        for (const auto& dim : shapeDims) {
            shape.push_back(dim.unbounded ? dim.size >> run : dim.size);
        }
        inputs.push_back(ov::test::utils::create_and_fill_tensor(ov::element::f16,
                                                                 shape,
                                                                 ov::test::utils::InputGenerateData(-1, 2, 32768)));
    }
    ov::Tensor scale(ov::element::f16, scaleShape);
    scale.data<ov::float16>()[0] = ov::float16(scaleValue);
    inputs.push_back(scale);
    return inputs;
}

}  // namespace

// An imported blob builds its ports from the Level Zero argument descriptors, not from the original ov::Model.
// A dimension without an upper bound must come back fully dynamic, so set_tensor accepts any extent and the
// imported model computes the same result as the one it was exported from.
TEST_P(InferWithHostCompileUnboundedTests, ImportAndInferWithUnboundedDimensions) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    const auto& dims = getAttentionDims(selectedModelName);
    const auto model = makeUnboundedAttentionModel(dims, ov::Shape{1}, false);

    // The decomposed MatMul-Softmax-MatMul chain does not support unbounded dims, only the fused attention kernel.
    configuration[ov::intel_npu::compilation_mode_params.name()] = "decompose-attention=false";

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, configuration));

    std::stringstream modelStream;
    OV_ASSERT_NO_THROW(compiledModel.export_model(modelStream));

    ov::CompiledModel importedModel;
    OV_ASSERT_NO_THROW(importedModel = core.import_model(modelStream, target_device, configuration));

    const auto expectUnboundedDimsKept =
        [](const ov::PartialShape& original, const ov::PartialShape& imported, const std::string& portName) {
            ASSERT_EQ(imported.rank(), original.rank()) << portName;
            for (size_t index = 0; index < original.size(); ++index) {
                if (original[index].get_max_length() == -1) {
                    EXPECT_EQ(imported[index], ov::Dimension::dynamic())
                        << "Dimension " << index << " of " << portName << " should stay unbounded, got " << imported;
                }
            }
        };
    ASSERT_EQ(importedModel.inputs().size(), model->inputs().size());
    ASSERT_EQ(importedModel.outputs().size(), model->outputs().size());
    for (size_t i = 0; i < model->inputs().size(); ++i) {
        expectUnboundedDimsKept(model->input(i).get_partial_shape(),
                                importedModel.input(i).get_partial_shape(),
                                "input " + std::to_string(i));
    }
    for (size_t i = 0; i < model->outputs().size(); ++i) {
        expectUnboundedDimsKept(model->output(i).get_partial_shape(),
                                importedModel.output(i).get_partial_shape(),
                                "output " + std::to_string(i));
    }

    ov::InferRequest reqCompiled;
    ov::InferRequest reqImported;
    OV_ASSERT_NO_THROW(reqCompiled = compiledModel.create_infer_request());
    OV_ASSERT_NO_THROW(reqImported = importedModel.create_infer_request());

    for (size_t run = 0; run < 2; ++run) {
        const auto inputs = makeAttentionInputs(dims, run, ov::Shape{1}, 0.125f);
        for (size_t i = 0; i < inputs.size(); ++i) {
            OV_ASSERT_NO_THROW(reqCompiled.set_input_tensor(i, inputs[i]));
            OV_ASSERT_NO_THROW(reqImported.set_input_tensor(i, inputs[i]));
        }
        OV_ASSERT_NO_THROW(reqCompiled.infer());
        OV_ASSERT_NO_THROW(reqImported.infer());

        const auto expected = reqCompiled.get_output_tensor();
        const auto actual = reqImported.get_output_tensor();
        ASSERT_EQ(actual.get_shape(), expected.get_shape());
        ASSERT_EQ(std::memcmp(actual.data(), expected.data(), expected.get_byte_size()), 0)
            << "Imported model output differs from the compiled model output for Q " << inputs[0].get_shape() << ", K "
            << inputs[1].get_shape() << ", V " << inputs[2].get_shape();
    }
}

// The compiler imports a rank-0 network input or output as a one-element buffer, while the plugin describes the user
// tensor with rank 0. The SDPA scale is a rank-0 input, and the model also returns it doubled as a rank-0 output. The
// unbounded SDPA output makes the plugin predict the shapes of all outputs, so the rank-0 output also goes through
// output shape prediction. Infer at two sizes of the unbounded dims and compare every output with the reference.
TEST_P(InferWithHostCompileUnboundedTests, CompileAndInferWithRankZeroScaleInputAndOutput) {
    // Skip test according to plugin specific disabledTestPatterns() (if any)
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    const auto& dims = getAttentionDims(selectedModelName);
    const auto model = makeUnboundedAttentionModel(dims, ov::Shape{}, true);

    // The decomposed MatMul-Softmax-MatMul chain does not support unbounded dims, only the fused attention kernel.
    configuration[ov::intel_npu::compilation_mode_params.name()] = "decompose-attention=false";

    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& testContext = setupResult.context;

    constexpr std::array<float, 2> scaleValues = {0.125f, 0.25f};
    for (size_t run = 0; run < scaleValues.size(); ++run) {
        const auto inputs = makeAttentionInputs(dims, run, ov::Shape{}, scaleValues[run]);
        for (auto* request : {&testContext.reqDynamic, &testContext.reqReference}) {
            for (size_t i = 0; i < inputs.size(); ++i) {
                OV_ASSERT_NO_THROW(request->set_input_tensor(i, inputs[i]));
            }
        }
        OV_ASSERT_NO_THROW(testContext.reqDynamic.infer());
        OV_ASSERT_NO_THROW(testContext.reqReference.infer());

        const auto doubledScaleOutput = testContext.reqDynamic.get_output_tensor(1);
        ASSERT_EQ(doubledScaleOutput.get_shape(), ov::Shape{}) << "run " << run;
        EXPECT_EQ(static_cast<float>(doubledScaleOutput.data<ov::float16>()[0]), 2.0f * scaleValues[run])
            << "run " << run;

        for (size_t i = 0; i < model->outputs().size(); ++i) {
            try {
                compareInferenceResult(model, testContext.reqDynamic, testContext.reqReference, i);
            } catch (const ov::Exception& e) {
                FAIL() << "Output " << i << " differs from the reference at run " << run << ": " << e.what();
            }
        }
    }
}

// On the first inference of a multi-input model, setting only some inputs (Q, K, V) and leaving another (the SDPA
// scale) at its default - never calling set_tensor()/set_input_tensor() for it - must not be rejected.
// predict_output_shapes() needs a valid buffer for every input, including ones left at their default, but the
// base class only allocates those lazily inside setup_pipeline(), which runs after the shape prediction call.
// Without allocating default inputs up front, the VM runtime would be handed a null buffer for the scale input
// and reject the prediction. Run twice, with different Q/K/V shapes, to also exercise the retry/reshape path
// while the scale input remains unset throughout.
TEST_P(InferWithHostCompileUnboundedTests, InferWithOneInputLeftAtDefaultSucceeds) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    const auto& dims = getAttentionDims(selectedModelName);
    const auto model = makeUnboundedAttentionModel(dims, ov::Shape{1}, false);

    // The decomposed MatMul-Softmax-MatMul chain does not support unbounded dims, only the fused attention kernel.
    configuration[ov::intel_npu::compilation_mode_params.name()] = "decompose-attention=false";

    ScopedLogCapture logCapture;
    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, configuration));

    ov::InferRequest request;
    OV_ASSERT_NO_THROW(request = compiledModel.create_infer_request());

    for (size_t run = 0; run < 2; ++run) {
        logCapture.clear();

        // makeAttentionInputs() returns Q, K, V, then the scale, in that order; only set Q, K and V here, leaving
        // the scale input (the last one) at its default on every run.
        const auto inputs = makeAttentionInputs(dims, run, ov::Shape{1}, 0.125f);
        for (size_t i = 0; i + 1 < inputs.size(); ++i) {
            OV_ASSERT_NO_THROW(request.set_input_tensor(i, inputs[i]));
        }

        OV_ASSERT_NO_THROW(request.infer());

        const std::string log = logCapture.str();
        EXPECT_EQ(log.find("can not run inference"), std::string::npos)
            << "The default (unset) scale input must not be rejected as an undersized/invalid tensor, run " << run
            << ":\n"
            << log;

        ov::Tensor output;
        OV_ASSERT_NO_THROW(output = request.get_output_tensor());
        EXPECT_GT(ov::shape_size(output.get_shape()), 0u) << "run " << run;
    }
}

}  // namespace behavior
}  // namespace test
}  // namespace ov


const std::vector<std::string> unboundedModelNames = {
    "SDPA_UnboundedKV",
    "SDPA_UnboundedQ",
};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         InferWithHostCompileUnboundedTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configs),
                                            ::testing::ValuesIn(unboundedModelNames)),
                         ov::test::utils::appendPlatformTypeTestName<InferWithHostCompileUnboundedTests>);
