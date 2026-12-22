// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "compiled_model.hpp"
#include "compiler_impl.hpp"
#include "driver_compiler_adapter.hpp"
#include "graph.hpp"
#include "intel_npu/common/compiler_adapter_factory.hpp"
#include "intel_npu/common/device_helpers.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/vcl/vcl_api.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "plugin_compiler_adapter.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"
#include "zero_backend.hpp"
#include "zero_infer_request.hpp"

namespace {
[[maybe_unused]] std::shared_ptr<ov::Model> make_2_input_less_eq(const ov::Shape& input_shape = {2, 16, 16, 16}) {
    auto param0 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, input_shape);
    param0->get_output_tensor(0).set_names({"tensor_input_0"});
    param0->set_layout("N...");
    auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, input_shape);
    param1->get_output_tensor(0).set_names({"tensor_input_1"});
    param1->set_layout("N...");
    auto lessEqual = std::make_shared<ov::op::v1::LessEqual>(param0, param1);
    auto result = std::make_shared<ov::op::v0::Result>(lessEqual);
    result->get_output_tensor(0).set_names({"tensor_output"});

    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param0, param1});
    model->set_friendly_name("TwoInputLessEqual");
    return model;
}

std::shared_ptr<ov::Model> make_2_input_less_eq_non_zero(const ov::Shape& input_shape = {2, 16, 16, 16}) {
    auto param0 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, input_shape);
    param0->get_output_tensor(0).set_names({"tensor_input_0"});
    param0->set_layout("N...");
    auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, input_shape);
    param1->get_output_tensor(0).set_names({"tensor_input_1"});
    param1->set_layout("N...");
    auto nonZero0 = std::make_shared<ov::op::v3::NonZero>(param0);
    auto nonZero1 = std::make_shared<ov::op::v3::NonZero>(param1);
    // NonZero Op returns 2D tensor [rank(data), num_non_zero] where second value is dynamic depending on the input
    // need to workaround this for NPU_BATCH_MODE=PLUGIN using intermediary op e.g. ShapeOf
    auto shapeOf0 = std::make_shared<ov::op::v0::ShapeOf>(nonZero0);
    auto shapeOf1 = std::make_shared<ov::op::v0::ShapeOf>(nonZero1);
    auto add = std::make_shared<ov::op::v1::Add>(shapeOf0, shapeOf1);
    auto result = std::make_shared<ov::op::v0::Result>(add);
    result->get_output_tensor(0).set_names({"tensor_output"});

    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param0, param1});
    model->set_friendly_name("TwoTwoInputNonZeroAddModel");
    return model;
}

// Adds 1 to each input, giving one output per input
std::shared_ptr<ov::Model> make_add_one(const std::vector<ov::PartialShape>& input_shapes) {
    ov::ParameterVector params;
    ov::ResultVector results;
    for (size_t i = 0; i < input_shapes.size(); ++i) {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shapes[i]);
        param->set_friendly_name("input" + std::to_string(i));
        param->get_output_tensor(0).set_names({"tensor_input" + std::to_string(i)});
        param->set_layout("N...");
        auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {1.0f});
        auto add = std::make_shared<ov::op::v1::Add>(param, one);
        auto result = std::make_shared<ov::op::v0::Result>(add);
        result->set_friendly_name("output" + std::to_string(i));
        result->get_output_tensor(0).set_names({"tensor_output" + std::to_string(i)});
        params.push_back(param);
        results.push_back(result);
    }

    auto model = std::make_shared<ov::Model>(results, params);
    model->set_friendly_name("AddOne");
    return model;
}

// Values whose increment is exact in f16 as well
void fill(ov::Tensor& tensor) {
    auto* data = tensor.data<float>();
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        data[i] = static_cast<float>(i % 256);
    }
}

::testing::AssertionResult is_incremented(const float* in, const float* out, const size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (out[i] != in[i] + 1.0f) {
            return ::testing::AssertionFailure() << "at index " << i << ": " << out[i] << " != " << in[i] << " + 1";
        }
    }
    return ::testing::AssertionSuccess();
}

::testing::AssertionResult is_untouched(const ov::Tensor& allocation, const size_t from, const float guardValue) {
    const auto* data = allocation.data<float>();
    for (size_t i = from; i < allocation.get_size(); ++i) {
        if (data[i] != guardValue) {
            return ::testing::AssertionFailure() << "written past the user tensor at index " << i;
        }
    }
    return ::testing::AssertionSuccess();
}

// Exposes the Level Zero tensors, to tell whether a user tensor is used directly or backed up by a plugin allocation.
class ZeroInferRequestWithLevelZeroTensors : public ::intel_npu::ZeroInferRequest {
public:
    using ::intel_npu::ZeroInferRequest::ZeroInferRequest;

    const void* level_zero_input_data(size_t index, size_t tensorNo = 0) const {
        return get_level_zero_input(index, tensorNo)->data();
    }

    const void* level_zero_output_data(size_t index) const {
        return _levelZeroOutputTensors.at(index)->data();
    }
};

}  // namespace

namespace ov {
namespace test {
namespace behavior {
namespace {

using CompilationParamsAndTensorDataType =
    std::tuple<std::string,                     // Device name
               ov::AnyMap,                      // Config
               ov::element::Type,               // Tensor data type
               bool,                            // With warmup infer
               bool,                            // With reset infer request
               std::pair<uint32_t, uint32_t>>;  // Graph Ext Version and Mutable Command List Version
}  // namespace

class ZeroInferRequestTests : public ov::test::behavior::OVPluginTestBase,
                              public testing::WithParamInterface<CompilationParamsAndTensorDataType> {
protected:
    std::shared_ptr<ov::Core> core = utils::PluginCache::get().core();
    ov::AnyMap configuration;
    ov::element::Type element_type;
    bool withWarmUpInfer;
    bool withResetInferRequest;
    uint32_t zeGraphNpuExtVersion;
    uint32_t zeMutableCommandListExtVersion;
    std::unique_ptr<::intel_npu::Config> npu_config;
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> zeroInitStruct;
    std::shared_ptr<ov::Model> ov_model;

public:
    static std::string getTestCaseName(const testing::TestParamInfo<CompilationParamsAndTensorDataType>& obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        ov::element::Type type;
        bool withWarmUpInfer;
        bool withResetInferRequest;
        std::pair<uint32_t, uint32_t> graphExtMutableCommandListExtPair;

        std::tie(targetDevice,
                 configuration,
                 type,
                 withWarmUpInfer,
                 withResetInferRequest,
                 graphExtMutableCommandListExtPair) = obj.param;
        auto [zeGraphNpuExtVersion, zeMutableCommandListExtVersion] = graphExtMutableCommandListExtPair;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');

        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
                result << "_";
            }
        }
        if (!type.get_type_name().empty()) {
            result << "tensorDataType=" << type.get_type_name() << "_";
        }

        result << "withWarmUpInfer=" << withWarmUpInfer << "_" << "withResetInferRequest=" << withResetInferRequest
               << "_";
        result << "zeGraphNpuExtVersion=" + std::to_string(ZE_MAJOR_VERSION(zeGraphNpuExtVersion)) + "." +
                      std::to_string(ZE_MINOR_VERSION(zeGraphNpuExtVersion))
               << "_";
        result << "zeMutableCommandListExtVersion=" + std::to_string(ZE_MAJOR_VERSION(zeMutableCommandListExtVersion)) +
                      "." + std::to_string(ZE_MINOR_VERSION(zeMutableCommandListExtVersion));

        return result.str();
    }

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        std::pair<uint32_t, uint32_t> graphExtMutableCommandListExtPair;
        std::tie(target_device,
                 configuration,
                 element_type,
                 withWarmUpInfer,
                 withResetInferRequest,
                 graphExtMutableCommandListExtPair) = this->GetParam();
        zeGraphNpuExtVersion = graphExtMutableCommandListExtPair.first;
        zeMutableCommandListExtVersion = graphExtMutableCommandListExtPair.second;

        auto options = std::make_shared<::intel_npu::OptionsDesc>();
        options->add<::intel_npu::PLATFORM>();
        options->add<::intel_npu::COMPILER_TYPE>();
        options->add<::intel_npu::MODEL_SERIALIZER_VERSION>();
        npu_config = std::make_unique<::intel_npu::Config>(options);
        for (const auto& [propertyName, propertyValue] : configuration) {
            npu_config->update(propertyName, propertyValue.as<std::string>());
        }

        ::intel_npu::ZeroTargetVersions targets;
        targets.graphNpuExtVersion = zeGraphNpuExtVersion;
        targets.mutableCommandListExtVersion = zeMutableCommandListExtVersion;
        zeroInitStruct = std::make_shared<::intel_npu::ZeroInitStructsHolder>(targets);

        OVPluginTestBase::SetUp();
    }

    void TearDown() override {
        if (!configuration.empty()) {
            utils::PluginCache::get().reset();
        }

        APIBaseTest::TearDown();
    }
};

class ZeroInferRequestImportSizeTests : public ZeroInferRequestTests {
protected:
    std::shared_ptr<::intel_npu::CompiledModel> compiledModel;

    // Compiles "compiledShapeModel" but exposes the ports of "portModel". This gives ports (IR model shape) that differ
    // from the Level Zero arguments (compiler shape), as an inconsistent blob would report them.
    void compile(const std::shared_ptr<ov::Model>& compiledShapeModel, const std::shared_ptr<ov::Model>& portModel) {
        // Force loading compiler lib via core flow to avoid missing library in the current path
        core->set_property(target_device, ov::intel_npu::compiler_type(npu_config->get<::intel_npu::COMPILER_TYPE>()));
        (void)core->get_property(target_device, ov::supported_properties);

        auto zero_backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
        auto device =
            ::intel_npu::utils::getDeviceById(zero_backend,
                                              ov::test::utils::getDeviceNameID(ov::test::utils::getDeviceName()));

        std::shared_ptr<::intel_npu::ICompilerAdapter> compiler;
        try {
            if (npu_config->get<::intel_npu::COMPILER_TYPE>() == ov::intel_npu::CompilerType::DRIVER) {
                compiler = std::make_shared<::intel_npu::DriverCompilerAdapter>(zeroInitStruct);
            } else {
                compiler = std::make_shared<::intel_npu::PluginCompilerAdapter>(
                    zeroInitStruct,
                    std::make_shared<::intel_npu::VCLCompilerImpl>(
                        std::make_shared<::intel_npu::VCLLoader>()->sharedFunctions()));
            }
        } catch (...) {
            GTEST_SKIP() << "Couldn't load compiler library";
        }

        // WA for error `[NPU_VCL] Unsupported IR API version! Val: 48.0`
        if (compiler->is_option_supported(::intel_npu::MODEL_SERIALIZER_VERSION::key().data())) {
            npu_config->update(::intel_npu::MODEL_SERIALIZER_VERSION::key().data(),
                               ::intel_npu::MODEL_SERIALIZER_VERSION::toString(
                                   ov::intel_npu::ModelSerializerVersion::ALL_WEIGHTS_COPY));
        }

        auto graph = compiler->compile(compiledShapeModel, *npu_config, ::intel_npu::AdapterDescriptor{});

        ov_model = portModel;
        ov::AnyMap unknownProperties = ov::AnyMap{};
        compiledModel = std::make_shared<::intel_npu::CompiledModel>(
            portModel,
            std::make_shared<ov::test::utils::MockPlugin>(),  // MockPlugin needed only to avoid throw for nullptr
            device,
            graph,
            *npu_config,
            unknownProperties,
            std::nullopt);
    }
};

}  // namespace behavior
}  // namespace test
}  // namespace ov

TEST_P(ZeroInferRequestTests, BooleanSetTensorSetTensorsWork) {
    // TODO: Also test make_2_input_less_eq model when we have compiler support
    ov_model = make_2_input_less_eq_non_zero();

    // FIXME: OV needs to update ov::util::load_shared_object logic to check if certain module was already loaded in
    // memory
    // Force loading compiler lib via core flow to avoid missing library in the current path
    core->set_property(target_device, ov::intel_npu::compiler_type(npu_config->get<::intel_npu::COMPILER_TYPE>()));
    (void)core->get_property(target_device, ov::supported_properties);

    auto zero_backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
    auto device = intel_npu::utils::getDeviceById(zero_backend,
                                                  ov::test::utils::getDeviceNameID(ov::test::utils::getDeviceName()));

    std::shared_ptr<::intel_npu::ICompilerAdapter> compiler;
    try {
        if (npu_config->get<::intel_npu::COMPILER_TYPE>() == ov::intel_npu::CompilerType::DRIVER) {
            compiler = std::make_shared<::intel_npu::DriverCompilerAdapter>(zeroInitStruct);
        } else {
            compiler = std::make_shared<::intel_npu::PluginCompilerAdapter>(
                zeroInitStruct,
                std::make_shared<::intel_npu::VCLCompilerImpl>(
                    std::make_shared<::intel_npu::VCLLoader>()->sharedFunctions()));
        }
    } catch (...) {
        GTEST_SKIP() << "Couldn't load compiler library";
    }

    // WA for error `[NPU_VCL] Unsupported IR API version! Val: 48.0`
    if (compiler->is_option_supported(::intel_npu::MODEL_SERIALIZER_VERSION::key().data())) {
        npu_config->update(
            ::intel_npu::MODEL_SERIALIZER_VERSION::key().data(),
            ::intel_npu::MODEL_SERIALIZER_VERSION::toString(ov::intel_npu::ModelSerializerVersion::ALL_WEIGHTS_COPY));
    }

    auto graph = compiler->compile(ov_model, *npu_config, ::intel_npu::AdapterDescriptor{});

    ov::AnyMap unknownProperties = ov::AnyMap{};
    auto compiledModel = std::make_shared<intel_npu::CompiledModel>(
        ov_model,
        std::make_shared<ov::test::utils::MockPlugin>(),  // MockPlugin needed only to avoid throw for nullptr
        device,
        graph,
        *npu_config,
        unknownProperties,
        std::nullopt);
    OPENVINO_ASSERT(compiledModel->inputs()[0].get_element_type() == element_type);
    OPENVINO_ASSERT(compiledModel->inputs()[1].get_element_type() == element_type);

    auto zero_infer_request =
        std::make_shared<::intel_npu::ZeroInferRequest>(zeroInitStruct, compiledModel, *npu_config);
    auto [importMemoryBatchedTensor,
          importMemoryTensor_1,
          importMemoryTensor_2,
          unalignedBatchedTensor,
          unalignedTensor_1,
          unalignedTensor_2] = ov::test::utils::allocate_tensors(ov_model, ov::element::boolean);

    ov::Tensor ref_import_tensor(importMemoryBatchedTensor.get_element_type(), importMemoryBatchedTensor.get_shape());
    ov::Tensor ref_tensor_unaligned(unalignedBatchedTensor.get_element_type(), unalignedBatchedTensor.get_shape());
    importMemoryBatchedTensor.copy_to(ref_import_tensor);
    unalignedBatchedTensor.copy_to(ref_tensor_unaligned);

    auto reset_infer_cb = [this, &zero_infer_request, &compiledModel]() -> void {
        zero_infer_request =
            std::make_shared<::intel_npu::ZeroInferRequest>(zeroInitStruct, compiledModel, *npu_config);
    };

    if (withWarmUpInfer) {
        zero_infer_request->infer();
    }

    OV_ASSERT_NO_THROW(ov::test::utils::set_tensors_and_infer(
        zero_infer_request,
        /* should_infer = */ false,
        withResetInferRequest,
        compiledModel->inputs()[0],
        std::vector<ov::SoPtr<ov::ITensor>>{ov::get_tensor_impl(importMemoryTensor_1),
                                            ov::get_tensor_impl(unalignedTensor_2)},
        reset_infer_cb));
    OV_ASSERT_NO_THROW(ov::test::utils::set_tensors_and_infer(
        zero_infer_request,
        /* should_infer = */ true,
        withResetInferRequest,
        compiledModel->inputs()[1],
        std::vector<ov::SoPtr<ov::ITensor>>{ov::get_tensor_impl(importMemoryTensor_2),
                                            ov::get_tensor_impl(unalignedTensor_1)},
        reset_infer_cb));

    OV_ASSERT_NO_THROW(ov::test::utils::set_tensor_and_infer(zero_infer_request,
                                                             /* should_infer = */ false,
                                                             withResetInferRequest,
                                                             compiledModel->inputs()[0],
                                                             ov::get_tensor_impl(importMemoryBatchedTensor),
                                                             reset_infer_cb));
    OV_ASSERT_NO_THROW(ov::test::utils::set_tensor_and_infer(zero_infer_request,
                                                             /* should_infer = */ true,
                                                             withResetInferRequest,
                                                             compiledModel->inputs()[1],
                                                             ov::get_tensor_impl(unalignedBatchedTensor),
                                                             reset_infer_cb));

    OV_ASSERT_NO_THROW(ov::test::utils::set_tensors_and_infer(
        zero_infer_request,
        /* should_infer = */ false,
        withResetInferRequest,
        compiledModel->inputs()[0],
        std::vector<ov::SoPtr<ov::ITensor>>{ov::get_tensor_impl(unalignedTensor_1),
                                            ov::get_tensor_impl(importMemoryTensor_1)},
        reset_infer_cb));
    OV_ASSERT_NO_THROW(ov::test::utils::set_tensors_and_infer(
        zero_infer_request,
        /* should_infer = */ true,
        withResetInferRequest,
        compiledModel->inputs()[1],
        std::vector<ov::SoPtr<ov::ITensor>>{ov::get_tensor_impl(unalignedTensor_2),
                                            ov::get_tensor_impl(importMemoryTensor_2)},
        reset_infer_cb));

    // ensure user tensors don't get altered during tests
    OV_ASSERT_NO_THROW(ov::test::utils::compare(ref_import_tensor, importMemoryBatchedTensor, ov::element::boolean));
    OV_ASSERT_NO_THROW(ov::test::utils::compare(ref_tensor_unaligned, importMemoryBatchedTensor, ov::element::boolean));
}

TEST_P(ZeroInferRequestImportSizeTests, UndersizedUserTensorsAreNotBoundToLevelZeroArguments) {
    if (zeroInitStruct->getMutableCommandListExtVersion() < ZE_MAKE_VERSION(1, 0)) {
        GTEST_SKIP() << "User memory is never used directly without the mutable command list extension";
    }

    // The Level Zero arguments are [1, 4096] while the ports accept [1, 1..4096]. A [1, 1024] f32 tensor is exactly one
    // page, so its memory could be imported.
    constexpr size_t argumentSize = 4096;
    constexpr size_t undersizedSize = 1024;
    compile(make_add_one({ov::PartialShape{1, argumentSize}}),
            make_add_one({ov::PartialShape{1, ov::Dimension(1, argumentSize)}}));
    if (IsSkipped()) {
        return;
    }

    const auto& input = compiledModel->inputs()[0];
    const auto& output = compiledModel->outputs()[0];
    auto request = std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
    ov::Allocator pageAllocator{::intel_npu::utils::AlignedAllocator{::intel_npu::utils::STANDARD_PAGE_SIZE}};

    // Tensors of the argument size are still used directly.
    ov::Tensor fullInput(ov::element::f32, ov::Shape{1, argumentSize}, pageAllocator);
    ov::Tensor fullOutput(ov::element::f32, ov::Shape{1, argumentSize}, pageAllocator);
    fill(fullInput);
    request->set_tensor(input, ov::get_tensor_impl(fullInput));
    request->set_tensor(output, ov::get_tensor_impl(fullOutput));
    if (request->level_zero_input_data(0) != fullInput.data() ||
        request->level_zero_output_data(0) != fullOutput.data()) {
        GTEST_SKIP() << "The driver cannot import user memory";
    }
    OV_ASSERT_NO_THROW(request->infer());
    ASSERT_TRUE(is_incremented(fullInput.data<float>(), fullOutput.data<float>(), argumentSize));

    // An undersized input is copied into a plugin allocation of the argument size.
    ov::Tensor undersizedInput(ov::element::f32, ov::Shape{1, undersizedSize}, pageAllocator);
    fill(undersizedInput);
    request->set_tensor(input, ov::get_tensor_impl(undersizedInput));
    EXPECT_NE(request->level_zero_input_data(0), undersizedInput.data());
    OV_ASSERT_NO_THROW(request->infer());
    ASSERT_TRUE(is_incremented(undersizedInput.data<float>(), fullOutput.data<float>(), undersizedSize));

    // An undersized output is not written by the device. It is the first page of a larger allocation, the rest of which
    // must stay untouched.
    constexpr float guardValue = -1.0f;
    ov::Tensor outputAllocation(ov::element::f32, ov::Shape{1, 2 * argumentSize}, pageAllocator);
    std::fill_n(outputAllocation.data<float>(), outputAllocation.get_size(), guardValue);
    ov::Tensor undersizedOutput(ov::element::f32, ov::Shape{1, undersizedSize}, outputAllocation.data());
    request->set_tensor(input, ov::get_tensor_impl(fullInput));
    request->set_tensor(output, ov::get_tensor_impl(undersizedOutput));
    EXPECT_NE(request->level_zero_output_data(0), undersizedOutput.data());
    // The results of the argument size do not fit in the user tensor, which cannot grow
    OV_EXPECT_THROW(request->infer(), ov::Exception, ::testing::HasSubstr("set new shape"));
    EXPECT_TRUE(is_untouched(outputAllocation, undersizedSize, guardValue));
}

TEST_P(ZeroInferRequestImportSizeTests, UndersizedBatchItemsAreNotBoundToLevelZeroArguments) {
    if (zeroInitStruct->getMutableCommandListExtVersion() < ZE_MAKE_VERSION(1, 0)) {
        GTEST_SKIP() << "User memory is never used directly without the mutable command list extension";
    }

    // The Level Zero arguments are [1, 4096] while the ports accept [?, 1..4096], so each batch item set through
    // set_tensors gets its own command list.
    constexpr size_t argumentSize = 4096;
    constexpr size_t undersizedSize = 1024;
    constexpr size_t batchSize = 2;
    compile(make_add_one({ov::PartialShape{1, argumentSize}}),
            make_add_one({ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension(1, argumentSize)}}));
    if (IsSkipped()) {
        return;
    }

    const auto& input = compiledModel->inputs()[0];
    const auto& output = compiledModel->outputs()[0];
    auto request = std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
    ov::Allocator pageAllocator{::intel_npu::utils::AlignedAllocator{::intel_npu::utils::STANDARD_PAGE_SIZE}};

    // Items of the argument size are still used directly.
    std::vector<ov::Tensor> fullItems;
    std::vector<ov::SoPtr<ov::ITensor>> fullItemImpls;
    for (size_t i = 0; i < batchSize; ++i) {
        fullItems.emplace_back(ov::element::f32, ov::Shape{1, argumentSize}, pageAllocator);
        fill(fullItems.back());
        fullItemImpls.push_back(ov::get_tensor_impl(fullItems.back()));
    }
    request->set_tensors(input, fullItemImpls);
    for (size_t i = 0; i < batchSize; ++i) {
        if (request->level_zero_input_data(0, i) != fullItems[i].data()) {
            GTEST_SKIP() << "The driver cannot import user memory";
        }
    }

    // Undersized items are copied into plugin allocations of the argument size.
    std::vector<ov::Tensor> undersizedItems;
    std::vector<ov::SoPtr<ov::ITensor>> undersizedItemImpls;
    for (size_t i = 0; i < batchSize; ++i) {
        undersizedItems.emplace_back(ov::element::f32, ov::Shape{1, undersizedSize}, pageAllocator);
        fill(undersizedItems.back());
        undersizedItemImpls.push_back(ov::get_tensor_impl(undersizedItems.back()));
    }
    request->set_tensors(input, undersizedItemImpls);
    for (size_t i = 0; i < batchSize; ++i) {
        EXPECT_NE(request->level_zero_input_data(0, i), undersizedItems[i].data()) << "batch item " << i;
    }
    OV_ASSERT_NO_THROW(request->infer());

    // The output is allocated by the plugin, with the argument size for each batch item
    const auto outputTensor = request->get_tensor(output);
    ASSERT_GE(outputTensor->get_size(), batchSize * argumentSize);
    const auto* outputData = static_cast<const float*>(outputTensor->data());
    for (size_t i = 0; i < batchSize; ++i) {
        ASSERT_TRUE(is_incremented(undersizedItems[i].data<float>(), outputData + i * argumentSize, undersizedSize))
            << "batch item " << i;
    }
}

TEST_P(ZeroInferRequestImportSizeTests, FixedBatchTensorsAreRejectedForLargerBatches) {
    if (zeroInitStruct->getMutableCommandListExtVersion() < ZE_MAKE_VERSION(1, 0)) {
        GTEST_SKIP() << "User memory is never used directly without the mutable command list extension";
    }

    // The first input/output has a dynamic batch, the second ones have a fixed batch of 1. With a batch of 2, the
    // pipeline would give each of the 2 command lists a [1, 1024] item of the second input/output.
    constexpr size_t size = 1024;
    constexpr size_t batchSize = 2;
    compile(make_add_one({ov::PartialShape{1, size}, ov::PartialShape{1, size}}),
            make_add_one({ov::PartialShape{ov::Dimension::dynamic(), size}, ov::PartialShape{1, size}}));
    if (IsSkipped()) {
        return;
    }

    ov::Allocator pageAllocator{::intel_npu::utils::AlignedAllocator{::intel_npu::utils::STANDARD_PAGE_SIZE}};
    const auto& batchedPort = compiledModel->inputs()[0];
    const auto& fixedInputPort = compiledModel->inputs()[1];
    const auto& fixedOutputPort = compiledModel->outputs()[1];

    ov::Tensor fixedInput(ov::element::f32, ov::Shape{1, size}, pageAllocator);
    ov::Tensor fixedOutput(ov::element::f32, ov::Shape{1, size}, pageAllocator);
    fill(fixedInput);

    // With a batch of 1, the tensors of the fixed batch input/output are used as usual
    {
        auto request =
            std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
        ov::Tensor batchedInput(ov::element::f32, ov::Shape{1, size}, pageAllocator);
        fill(batchedInput);
        request->set_tensor(batchedPort, ov::get_tensor_impl(batchedInput));
        request->set_tensor(fixedInputPort, ov::get_tensor_impl(fixedInput));
        request->set_tensor(fixedOutputPort, ov::get_tensor_impl(fixedOutput));
        if (request->level_zero_input_data(1) != fixedInput.data() ||
            request->level_zero_output_data(1) != fixedOutput.data()) {
            GTEST_SKIP() << "The driver cannot import user memory";
        }
        OV_ASSERT_NO_THROW(request->infer());
        ASSERT_TRUE(is_incremented(fixedInput.data<float>(), fixedOutput.data<float>(), size));
    }

    ov::Tensor batchedInput(ov::element::f32, ov::Shape{batchSize, size}, pageAllocator);
    fill(batchedInput);

    // A fixed batch output used directly. It is the first page of a larger allocation, the rest of which must stay
    // untouched.
    {
        auto request =
            std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
        constexpr float guardValue = -1.0f;
        ov::Tensor outputAllocation(ov::element::f32, ov::Shape{1, 2 * batchSize * size}, pageAllocator);
        std::fill_n(outputAllocation.data<float>(), outputAllocation.get_size(), guardValue);
        ov::Tensor guardedOutput(ov::element::f32, ov::Shape{1, size}, outputAllocation.data());

        request->set_tensor(batchedPort, ov::get_tensor_impl(batchedInput));
        request->set_tensor(fixedOutputPort, ov::get_tensor_impl(guardedOutput));
        ASSERT_EQ(request->level_zero_output_data(1), guardedOutput.data());

        OV_EXPECT_THROW(request->infer(), ov::Exception, ::testing::HasSubstr("whose batch size is fixed"));
        EXPECT_TRUE(is_untouched(outputAllocation, size, guardValue));
    }

    // A fixed batch output allocated by the plugin before the batch size is known is reallocated for the batch size of
    // the request, as when it is obtained after setting the inputs
    {
        auto request =
            std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
        ASSERT_EQ(request->get_tensor(fixedOutputPort)->get_shape(), (ov::Shape{1, size}));
        request->set_tensor(batchedPort, ov::get_tensor_impl(batchedInput));

        OV_ASSERT_NO_THROW(request->infer());
        // Same shape as the one allocated when get_tensor is called after setting the inputs
        EXPECT_EQ(request->get_tensor(fixedOutputPort)->get_shape(), (ov::Shape{batchSize, size}));
    }

    // A fixed batch input allocated by the plugin before the batch size is known cannot be used for a larger batch
    {
        auto request =
            std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
        ASSERT_EQ(request->get_tensor(fixedInputPort)->get_shape(), (ov::Shape{1, size}));
        request->set_tensor(batchedPort, ov::get_tensor_impl(batchedInput));

        OV_EXPECT_THROW(request->infer(),
                        ov::Exception,
                        ::testing::HasSubstr("has different batch size than other tensors"));
    }

    // A fixed batch input used directly
    {
        auto request =
            std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
        request->set_tensor(batchedPort, ov::get_tensor_impl(batchedInput));
        request->set_tensor(fixedInputPort, ov::get_tensor_impl(fixedInput));
        ASSERT_EQ(request->level_zero_input_data(1), fixedInput.data());

        OV_EXPECT_THROW(request->infer(), ov::Exception, ::testing::HasSubstr("whose batch size is fixed"));
    }
}

TEST_P(ZeroInferRequestImportSizeTests, InputsAndOutputsWithoutBatchAxisAreRejectedForLargerBatches) {
    if (zeroInitStruct->getMutableCommandListExtVersion() < ZE_MAKE_VERSION(1, 0)) {
        GTEST_SKIP() << "The batch size cannot be changed after running without the mutable command list extension";
    }

    // The second input has no batch axis ([1024]), so it cannot be split between the command lists of a batch of 2
    constexpr size_t size = 1024;
    constexpr size_t batchSize = 2;
    compile(make_add_one({ov::PartialShape{1, size}, ov::PartialShape{size}}),
            make_add_one({ov::PartialShape{ov::Dimension::dynamic(), size}, ov::PartialShape{size}}));
    if (IsSkipped()) {
        return;
    }

    auto request = std::make_shared<ZeroInferRequestWithLevelZeroTensors>(zeroInitStruct, compiledModel, *npu_config);
    ov::Tensor singleInput(ov::element::f32, ov::Shape{1, size});
    ov::Tensor batchedInput(ov::element::f32, ov::Shape{batchSize, size});

    // A batch of 1 runs as usual, the input without batch axis is allocated by the plugin with its own shape
    request->set_tensor(compiledModel->inputs()[0], ov::get_tensor_impl(singleInput));
    OV_ASSERT_NO_THROW(request->infer());
    ASSERT_EQ(request->get_tensor(compiledModel->inputs()[1])->get_shape(), ov::Shape{size});

    request->set_tensor(compiledModel->inputs()[0], ov::get_tensor_impl(batchedInput));
    OV_EXPECT_THROW(request->infer(), ov::Exception, ::testing::HasSubstr("is not batched"));

    // The request can run again with a batch of 1
    request->set_tensor(compiledModel->inputs()[0], ov::get_tensor_impl(singleInput));
    OV_ASSERT_NO_THROW(request->infer());
}

using namespace ov::test::behavior;

const std::vector<ov::AnyMap> configs = {
    {{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN),
      // platform needed only for NPU_COMPILER_TYPE_PLUGIN
      ov::intel_npu::platform(ov::intel_npu::Platform::standardize(
          ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU)))}},
    {{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)}}};

const std::vector<ov::element::Type> specialTensorDataTypes = {ov::element::boolean};

INSTANTIATE_TEST_SUITE_P(
    smoke_BehaviorTest,
    ZeroInferRequestTests,
    ::testing::Combine(
        ::testing::Values(ov::test::utils::DEVICE_NPU),
        ::testing::ValuesIn(configs),
        ::testing::ValuesIn(specialTensorDataTypes),
        ::testing::ValuesIn(std::vector<bool>{true, false}),  // with warmup infer
        ::testing::ValuesIn(std::vector<bool>{true, false}),  // with reset infer request
        // Simulate PV driver having 1.5 graph extension version and no mutable command list extension version
        ::testing::ValuesIn(std::vector<std::pair<uint32_t, uint32_t>>{
            {ZE_GRAPH_EXT_VERSION_1_5, ZE_MAKE_VERSION(0, 0)},
            {::intel_npu::ZeroTargetVersions{}.graphNpuExtVersion,
             ::intel_npu::ZeroTargetVersions{}.mutableCommandListExtVersion}})),
    ZeroInferRequestTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ZeroInferRequestImportSizeTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configs),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(false),  // with warmup infer
                                            ::testing::Values(false),  // with reset infer request
                                            ::testing::Values(std::pair<uint32_t, uint32_t>{
                                                ::intel_npu::ZeroTargetVersions{}.graphNpuExtVersion,
                                                ::intel_npu::ZeroTargetVersions{}.mutableCommandListExtVersion})),
                         ZeroInferRequestImportSizeTests::getTestCaseName);
