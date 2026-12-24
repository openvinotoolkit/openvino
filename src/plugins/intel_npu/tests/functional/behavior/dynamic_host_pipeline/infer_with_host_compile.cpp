// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <common_test_utils/ov_tensor_utils.hpp>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "espcn_x2_model.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reduce_mean.hpp"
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
    void runDynamicShapeTransition(bool startLarge);
    void checkRankZeroScale(bool scalarFirst);
    void checkZeroIO(const std::shared_ptr<ov::Model>& model,
                     ov::InferRequest& request,
                     ov::InferRequest& reference,
                     bool replaceInput);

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

TEST_P(InferWithHostCompileTests, CompileAndInferWithDecreasedSize) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    runDynamicShapeTransition(true);
}

void InferWithHostCompileTests::runDynamicShapeTransition(bool startLarge) {
    auto model = createModelByName(selectedModelName);
    auto setupResult = prepareRuntimeCompareContext(model);
    if (setupResult.status == RuntimeCompareStatus::fail) {
        FAIL() << setupResult.message;
    }
    if (setupResult.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setupResult.message;
    }
    auto& testContext = setupResult.context;

    const auto initial = makeInputShape(model, 1, startLarge);
    const auto other = makeInputShape(model, 1, !startLarge);
    ASSERT_NE(initial, other);
    const auto type = model->input().get_element_type();
    const auto first = ov::test::utils::create_and_fill_tensor(type, initial, 100, 0);
    const auto replacement = ov::test::utils::create_and_fill_tensor(type, initial, 100, 0);
    const auto changed = ov::test::utils::create_and_fill_tensor(type, other, 100, 0);
    auto& request = testContext.reqDynamic;
    auto& reference = testContext.reqReference;
    const auto check = [&](const ov::Tensor& input, const std::string& stage) {
        SCOPED_TRACE(stage);
        ASSERT_NO_FATAL_FAILURE(setInputInferAndCompare(model, request, reference, input, stage));
        const auto output = request.get_output_tensor();
        const auto expected = reference.get_output_tensor();
        EXPECT_EQ(output.get_shape(), expected.get_shape());
        EXPECT_EQ(output.get_byte_size(), expected.get_byte_size());
    };
    ASSERT_NO_FATAL_FAILURE(check(first, "initial"));
    ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, request, reference, "reuse"));
    ASSERT_NO_FATAL_FAILURE(check(replacement, "replace"));
    ASSERT_NO_FATAL_FAILURE(check(changed, "resize"));
    ASSERT_NO_FATAL_FAILURE(check(first, "restore"));

    const auto minimum = model->input().get_partial_shape().get_min_shape();
    if (minimum != initial && minimum != other) {
        ASSERT_NO_FATAL_FAILURE(check(ov::test::utils::create_and_fill_tensor(type, minimum, 100, 0), "minimum"));
    }
    auto oversized = makeInputShape(model, 1, true);
    ++oversized.at(1);
    EXPECT_THROW(request.set_input_tensor(ov::Tensor(type, oversized)), ov::Exception);
    EXPECT_THROW(request.set_input_tensor(ov::Tensor(type, {1})), ov::Exception);
}

TEST_P(InferWithHostCompileTests, CompileAndInferWithIncreasedSize) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    runDynamicShapeTransition(false);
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
    ASSERT_NO_FATAL_FAILURE(setInputInferAndCompare(model, reqDynamic1, reqReference1, inTensor, "second_request"));
    testContext.reqDynamic = ov::InferRequest{};
    checkZeroIO(model, reqDynamic1, reqReference1, true);
}

void InferWithHostCompileTests::checkZeroIO(const std::shared_ptr<ov::Model>& model,
                                          ov::InferRequest& request,
                                          ov::InferRequest& reference,
                                          bool replaceInput) {
    auto context = core.get_default_context(target_device);
    const auto shape = makeInputShape(model, 1, true);
    const auto type = model->input().get_element_type();
    auto input = context.create_host_tensor(type, shape);
    ov::test::utils::create_and_fill_tensor(type, shape, 100, 50).copy_to(input);
    ASSERT_NO_FATAL_FAILURE(setInputInferAndCompare(model, request, reference, input, "zero_input"));
    auto host = ov::test::utils::create_and_fill_tensor(type, shape, 100, 0);
    if (replaceInput) {
        auto replacement = context.create_host_tensor(type, shape);
        ASSERT_NE(input.data(), replacement.data());
        host.copy_to(replacement);
        ASSERT_NO_FATAL_FAILURE(setInputInferAndCompare(model, request, reference, replacement, "replace_zero_input"));
    }
    const auto outputShape = request.get_output_tensor().get_shape();
    const auto outputType = model->output().get_element_type();
    auto output = context.create_host_tensor(outputType, outputShape);
    request.set_output_tensor(output);
    ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, request, reference, "zero_io"));
    auto replacement = context.create_host_tensor(outputType, outputShape);
    ASSERT_NE(output.data(), replacement.data());
    request.set_output_tensor(replacement);
    ASSERT_NO_FATAL_FAILURE(setInputInferAndCompare(model, request, reference, host, "host_input_zero_output"));
    EXPECT_EQ(request.get_output_tensor().data(), replacement.data());
}

TEST_P(InferWithHostCompileTests, DynamicInputStaticOutputSkipsPrediction) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ScopedLogCapture capture;
    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));
    auto original = createModelByName(selectedModelName);
    auto input = original->get_parameters().front();
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 1, 2});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(input, axes, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{input});
    ASSERT_TRUE(model->input().get_partial_shape().is_dynamic());
    ASSERT_TRUE(model->output().get_partial_shape().is_static());
    auto setup = prepareRuntimeCompareContext(model);
    if (setup.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setup.message;
    }
    ASSERT_NE(setup.status, RuntimeCompareStatus::fail) << setup.message;
    auto& ctx = setup.context;
    for (bool large : {false, true}) {
        auto tensor = ov::test::utils::create_and_fill_tensor(ov::element::f32, makeInputShape(original, 1, large), 2, 0);
        ctx.reqDynamic.set_input_tensor(tensor);
        ctx.reqReference.set_input_tensor(tensor);
        capture.clear();
        ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, "static_output"));
        const auto log = capture.str();
        ASSERT_NE(log.find("execute_vm_runtime - started"), std::string::npos);
        EXPECT_EQ(log.find("predict_output_shapes - started"), std::string::npos);
    }
}

TEST_P(InferWithHostCompileTests, DependentAndIndependentBranches) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    auto first = createModelByName(selectedModelName);
    auto second = createModelByName(selectedModelName);
    auto left = first->get_parameters().front();
    auto right = second->get_parameters().front();
    right->set_friendly_name("independent_input");
    right->output(0).get_tensor().set_names({"independent_input"});
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f});
    const auto dependent = std::make_shared<ov::op::v1::Multiply>(first->get_results().front()->input_value(0), scale);
    auto independent = second->get_results().front()->input_value(0);
    independent.get_tensor().set_names({"independent_output"});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dependent, independent}, ov::ParameterVector{left, right});
    auto setup = prepareRuntimeCompareContext(model);
    if (setup.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setup.message;
    }
    ASSERT_NE(setup.status, RuntimeCompareStatus::fail) << setup.message;
    auto& request = setup.context.reqDynamic;
    auto& reference = setup.context.reqReference;
    const auto shape = makeInputShape(first, 1, false);
    auto input = ov::test::utils::create_and_fill_tensor(ov::element::f32, shape, 100, 0);
    auto fixed = ov::test::utils::create_and_fill_tensor(ov::element::f32, shape, 100, 50);
    for (auto* current : {&request, &reference}) {
        current->set_input_tensor(0, input);
        current->set_input_tensor(1, fixed);
    }
    for (int round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        if (round == 1) {
            std::memset(input.data(), 0, input.get_byte_size());
        }
        request.infer();
        reference.infer();
        for (size_t port = 0; port < 2; ++port) {
            SCOPED_TRACE(port);
            compareInferenceResult(model, request, reference, port);
        }
    }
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

    auto& request = testContext.reqDynamic;
    auto& reference = testContext.reqReference;
    const auto type = model->input().get_element_type();
    const auto first = tensorBatch.front();
    const auto second = tensorBatch.back();
    const auto third = ov::test::utils::create_and_fill_tensor(type, singleBatchShape, 100, 200);
    const auto fourth = ov::test::utils::create_and_fill_tensor(type, singleBatchShape, 100, 300);
    const auto checkBatch = [&](const std::vector<ov::Tensor>& slices, bool packed, const char* stage) {
        SCOPED_TRACE(stage);
        const auto shape = makeInputShape(model, slices.size(), false);
        ov::Tensor contiguous(type, shape);
        auto* destination = static_cast<unsigned char*>(contiguous.data());
        for (const auto& slice : slices) {
            std::memcpy(destination, slice.data(), slice.get_byte_size());
            destination += slice.get_byte_size();
        }
        ov::Tensor expectedInput(type, shape);
        contiguous.copy_to(expectedInput);
        reference.set_input_tensor(expectedInput);
        if (packed) {
            request.set_input_tensor(contiguous);
        } else {
            request.set_tensors(testContext.compiledModel.input(), slices);
        }
        logCapture.clear();
        ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, request, reference, stage));
        ASSERT_EQ(countVMExecutions(logCapture.str()), 1u) << logCapture.str();
        EXPECT_EQ(request.get_output_tensor().get_shape(), makeOutputShape(selectedModelName, shape));
        EXPECT_EQ(request.get_output_tensor().get_byte_size(), reference.get_output_tensor().get_byte_size());
    };
    ASSERT_NO_FATAL_FAILURE(checkBatch({first, second}, false, "first_split"));
    ASSERT_NO_FATAL_FAILURE(checkBatch({first, third}, false, "replace_second"));
    ASSERT_NO_FATAL_FAILURE(checkBatch({fourth, third}, false, "replace_first"));
    ASSERT_NO_FATAL_FAILURE(checkBatch({fourth, third}, true, "equivalent_packed"));
    ASSERT_NO_FATAL_FAILURE(checkBatch({first, second, third}, false, "grow_split"));
    ASSERT_NO_FATAL_FAILURE(checkBatch({first, second}, false, "shrink_split"));
    ASSERT_NO_FATAL_FAILURE(checkBatch({first}, true, "single"));
}

TEST_P(InferWithHostCompileTests, SharedCommonQueue_ZeroTensorInputOutputSet) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    core.set_property("NPU", ov::log::level(ov::log::Level::DEBUG));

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

        SCOPED_TRACE(tag);
        auto paddedShape = shape;
        ++paddedShape.at(2);
        ov::Tensor storage(hostInput.get_element_type(), paddedShape);
        ov::Tensor strided(storage, ov::Coordinate(shape.size(), 0), ov::Coordinate(shape.begin(), shape.end()));
        ASSERT_FALSE(strided.is_continuous());
        hostInput.copy_to(strided);
        bool supported = true;
        try {
            ctx.reqDynamic.set_input_tensor(strided);
        } catch (const ov::Exception& error) {
            if (std::string_view(error.what()).find("non-contiguous memory layout (custom strides), which is not supported") ==
                std::string_view::npos) {
                throw;
            }
            supported = false;
            RecordProperty(tag + "_strided", "unsupported");
        }
        if (supported) {
            ScopedLogCapture capture;
            ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_strided"));
            const auto copied = capture.str().find("copy bytes from user tensor") != std::string::npos;
            RecordProperty(tag + "_strided", copied ? "copy observed" : "no copy marker observed");
        }
        ASSERT_NO_FATAL_FAILURE(checkZeroIO(model, ctx.reqDynamic, ctx.reqReference, false));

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

    auto model = createModelByName(selectedModelName);
    ov::CompiledModel refModel;
    try {
        refModel = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable: " << e.what();
    }
    const auto shape = makeInputShape(model, 1, true);
    const auto input = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 100, 0);

    for (bool turbo : {false, true}) {
        for (bool sharedQueue : {true, false}) {
            SCOPED_TRACE(::testing::Message() << "shared_common_queue=" << sharedQueue << ", turbo=" << turbo);
            ov::AnyMap cfg = configuration;
            cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
            cfg[ov::intel_npu::turbo.name()] = turbo;

            ov::CompiledModel compiledModel;
            try {
                compiledModel = core.compile_model(model, target_device, cfg);
            } catch (const ov::Exception& e) {
                constexpr std::string_view unsupported = "Turbo is not supported by the current driver";
                if (!turbo || std::string_view(e.what()).find(unsupported) == std::string_view::npos) {
                    throw;
                }
                const auto properties = core.get_property(target_device, ov::supported_properties);
                if (std::find(properties.begin(), properties.end(), ov::intel_npu::turbo) != properties.end()) {
                    throw;
                }
                RecordProperty(sharedQueue ? "shared_turbo_unsupported" : "nonshared_turbo_unsupported", e.what());
                continue;
            }

            auto reqDynamic = compiledModel.create_infer_request();
            auto reqRef = refModel.create_infer_request();
            OV_ASSERT_NO_THROW(setInputInferAndCompare(model, reqDynamic, reqRef, input, "CompileTimeConfig_Turbo"));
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

TEST_P(InferWithHostCompileTests, MemRefReuse_SamePtrSameShape) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    for (bool sharedQueue : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "shared_common_queue=" << sharedQueue);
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

        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t0, tag + "_v2_first"));

        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2_same_reuse"));

        const auto snapshotOutput = [](ov::InferRequest& request) {
            const auto output = request.get_output_tensor(0);
            ov::Tensor snapshot(output.get_element_type(), output.get_shape());
            output.copy_to(snapshot);
            return snapshot;
        };
        const auto previousReference = snapshotOutput(ctx.reqReference);
        const auto previousDynamic = snapshotOutput(ctx.reqDynamic);
        const auto inputPtr = t0.data();
        const auto strides = t0.get_strides();
        std::memset(inputPtr, 0, t0.get_byte_size());
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2_inplace_data_change"));
        ASSERT_EQ(t0.data(), inputPtr);
        ASSERT_EQ(t0.get_shape(), shape);
        ASSERT_EQ(t0.get_strides(), strides);

        const auto expectChanged = [](const ov::Tensor& previous, const ov::Tensor& current) {
            ASSERT_EQ(previous.get_shape(), current.get_shape());
            ASSERT_EQ(previous.get_element_type(), current.get_element_type());
            EXPECT_NE(std::memcmp(previous.data(), current.data(), previous.get_byte_size()), 0);
        };
        expectChanged(previousReference, ctx.reqReference.get_output_tensor(0));
        expectChanged(previousDynamic, ctx.reqDynamic.get_output_tensor(0));

        ov::Tensor t1 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape, 200, 0);
        ASSERT_NE(t1.data(), inputPtr);
        ASSERT_EQ(t1.get_shape(), shape);

        OV_ASSERT_NO_THROW(setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t1, tag + "_v2_new_ptr"));

        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2_new_ptr_reuse"));

        const ov::Shape shape2 = makeInputShape(model, 1, false);
        ASSERT_NE(shape2, shape);
        ov::Tensor t2 = ov::test::utils::create_and_fill_tensor(model->input().get_element_type(), shape2, 50, 0);
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t2, tag + "_v2_shape_change"));
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2_shape_reuse"));
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, t0, tag + "_v2_restore_original_shape"));
    }
}

// ── V2 MemRef reuse: output pointer change ─────────────────────────────────────
//
// Verifies that changing the output tensor triggers re-recording (not reuse)
// even when the input tensor is unchanged.  This also exercises the code path
// where vm_runtime must correctly reset output dirty bits (as opposed to the
// known bug where it used pInputs instead of pOutputs for output dirty-bit
// reset — if that bug were present every inference would incorrectly re-record).
TEST_P(InferWithHostCompileTests, RebindGrownInputAndCycleWorkingSizes) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    auto model = createModelByName(selectedModelName);
    auto setup = prepareRuntimeCompareContext(model);
    if (setup.status == RuntimeCompareStatus::skip) {
        GTEST_SKIP() << setup.message;
    }
    ASSERT_NE(setup.status, RuntimeCompareStatus::fail) << setup.message;
    auto& request = setup.context.reqDynamic;
    auto& reference = setup.context.reqReference;
    const auto small = model->input().get_partial_shape().get_min_shape();
    const auto medium = makeInputShape(model, 1, false);
    const auto large = makeInputShape(model, 1, true);
    const auto type = model->input().get_element_type();
    ov::Tensor input(type, small);
    auto check = [&](const ov::Shape& shape, int seed) {
        input.set_shape(shape);
        auto expected = ov::test::utils::create_and_fill_tensor(type, shape, 100, 0, 1, seed);
        expected.copy_to(input);
        request.set_input_tensor(input);
        reference.set_input_tensor(expected);
        const auto bound = request.get_input_tensor();
        ASSERT_EQ(bound.data(), input.data());
        ASSERT_EQ(bound.get_shape(), shape);
        ASSERT_EQ(bound.get_strides(), expected.get_strides());
        ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, request, reference, "cycle"));
        EXPECT_EQ(request.get_output_tensor().get_shape(), makeOutputShape(selectedModelName, shape));
    };
    ASSERT_NO_FATAL_FAILURE(check(small, 1));
    const auto initial = reinterpret_cast<uintptr_t>(input.data());
    ASSERT_NO_FATAL_FAILURE(check(large, 2));
    ASSERT_NE(reinterpret_cast<uintptr_t>(input.data()), initial);
    ASSERT_NO_FATAL_FAILURE(inferAndCompare(model, request, reference, "reuse_after_growth"));
    int seed = 3;
    for (int round = 0; round < 20; ++round) {
        SCOPED_TRACE(round);
        for (const auto& shape : {small, large, medium, small}) {
            ASSERT_NO_FATAL_FAILURE(check(shape, seed++));
        }
    }
}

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

        SCOPED_TRACE(tag);
        auto zeroCtx = core.get_default_context(target_device);
        const auto outputShape = makeOutputShape(selectedModelName, shape);
        auto original = zeroCtx.create_host_tensor(model->output().get_element_type(), outputShape);
        ctx.reqDynamic.set_output_tensor(original);
        OV_ASSERT_NO_THROW(
            setInputInferAndCompare(model, ctx.reqDynamic, ctx.reqReference, inTensor, tag + "_v2out_first"));

        // 2nd inference: same input, no output change → reuse
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2out_input_reuse"));

        // 3rd inference: set a new output tensor (different pointer, same shape) → recording
        auto newOutputTensor = zeroCtx.create_host_tensor(model->output().get_element_type(), outputShape);
        ASSERT_NE(original.data(), newOutputTensor.data());
        OV_ASSERT_NO_THROW(ctx.reqDynamic.set_tensor(model->output(), newOutputTensor));
        const std::vector<unsigned char> sentinel(original.get_byte_size(), 0xa5);
        std::memcpy(original.data(), sentinel.data(), sentinel.size());
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2out_output_ptr_change"));
        ASSERT_EQ(ctx.reqDynamic.get_output_tensor().data(), newOutputTensor.data());
        EXPECT_EQ(std::memcmp(original.data(), sentinel.data(), sentinel.size()), 0);

        std::memset(newOutputTensor.data(), 0xa5, newOutputTensor.get_byte_size());
        OV_ASSERT_NO_THROW(inferAndCompare(model, ctx.reqDynamic, ctx.reqReference, tag + "_v2out_output_ptr_reuse"));
        EXPECT_EQ(ctx.reqDynamic.get_output_tensor().data(), newOutputTensor.data());
        EXPECT_EQ(std::memcmp(original.data(), sentinel.data(), sentinel.size()), 0);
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
                                                       bool returnDoubledScale,
                                                       bool scalarFirst = false) {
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
        if (scalarFirst) {
            std::swap(outputs.front(), outputs.back());
        }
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
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    for (bool scalarFirst : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "scalarFirst=" << scalarFirst);
        ASSERT_NO_FATAL_FAILURE(checkRankZeroScale(scalarFirst));
        if (IsSkipped()) {
            return;
        }
    }
}

void InferWithHostCompileTests::checkRankZeroScale(bool scalarFirst) {
    const auto& dims = getAttentionDims(selectedModelName);
    const auto model = makeUnboundedAttentionModel(dims, ov::Shape{}, true, scalarFirst);
    const size_t scalarIndex = scalarFirst ? 0 : 1;
    ASSERT_EQ(model->output(scalarIndex).get_partial_shape(), ov::PartialShape(ov::Shape{}));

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

        const auto doubledScaleOutput = testContext.reqDynamic.get_output_tensor(scalarIndex);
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
