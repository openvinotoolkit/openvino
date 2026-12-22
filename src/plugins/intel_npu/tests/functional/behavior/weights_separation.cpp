// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock-matchers.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

#include "behavior/ov_infer_request/inference.hpp"
#include "common/utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/op.hpp"
#include "openvino/opsets/opset8.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/core.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using CompilationParams = std::tuple<std::string,  // Device name
                                     ov::AnyMap    // Config
                                     >;

using testing::_;
using ::testing::AllOf;
using ::testing::HasSubstr;

namespace ov {
namespace test {
namespace behavior {

namespace {

// Stub providers must never hand out a valid handle (0 is stdin on Linux), as the library would take ownership of it
ov::FileHandle invalid_file_handle() {
#ifdef _WIN32
    return reinterpret_cast<ov::FileHandle>(static_cast<std::intptr_t>(-1));  // INVALID_HANDLE_VALUE
#else
    return -1;
#endif
}

}  // namespace

class WeightsSeparationTests : public ov::test::behavior::OVPluginTestBase,
                               public testing::WithParamInterface<CompilationParams> {
public:
    static std::string getTestCaseName(testing::TestParamInfo<CompilationParams> obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        std::tie(targetDevice, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');
        targetDevice = ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU);

        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }

        return result.str();
    }

    void SetUp() override {
        std::tie(target_device, configuration) = this->GetParam();

        SKIP_IF_CURRENT_TEST_IS_DISABLED()
        OVPluginTestBase::SetUp();
    }

    std::string generateCacheDirName(const std::string& test_name) {
        using namespace std::chrono;
        // Generate unique file names based on test name, thread id and timestamp
        // This allows execution of tests in parallel (stress mode)
        auto hash = std::to_string(std::hash<std::string>()(test_name));
        std::stringstream ss;
        auto ts = duration_cast<nanoseconds>(high_resolution_clock::now().time_since_epoch());
        ss << hash << "_" << "_" << ts.count();
        return ss.str();
    }

    void TearDown() override {
        if (!m_cache_dir.empty()) {
            core->set_property({ov::cache_dir()});
            core.reset();
            ov::test::utils::PluginCache::get().reset();
            ov::test::utils::removeFilesWithExt<opt::FORCE>(m_cache_dir, "blob");
            ov::test::utils::removeDir(m_cache_dir);
        }

        if (!model_path.empty()) {
            utils::removeFile(model_path + ".xml");
            utils::removeFile(model_path + ".bin");
        }

        if (!configuration.empty()) {
            utils::PluginCache::get().reset();
        }

        APIBaseTest::TearDown();
    }

    std::shared_ptr<ov::Model> createTestModel(const bool addWeightlessCacheAttribute = true,
                                               const bool alternativeWeights = false) {
        constexpr auto precision = element::f32;

        const float weightsValue = !alternativeWeights ? 1.0f : 2.0f;
        auto weights = std::make_shared<op::v0::Constant>(precision, Shape{5}, std::vector<float>{weightsValue});
        auto input = std::make_shared<op::v0::Parameter>(precision, Shape{1});
        auto add = std::make_shared<op::v1::Add>(input, weights);

        weights->set_friendly_name("weights");
        input->set_friendly_name("input");
        add->set_friendly_name("add");

        if (addWeightlessCacheAttribute) {
            weights->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
                ov::WeightlessCacheAttribute(weights->get_byte_size(), 0, weights->get_element_type());
        }

        auto model = std::make_shared<Model>(OutputVector{add}, ParameterVector{input}, "Simple with weights");
        ov::util::set_tensors_names(AUTO, *model, {}, {{0, {"add"}}});
        return model;
    }

    // This is a special model that has weightless constants that are guaranteed
    // to be skipped by weights schedule. This tests cases where compiler
    // produces "blob with weights" when "weightless blob" is requested: in
    // theory, this may happen, and must not cause any errors.
    std::shared_ptr<ov::Model> createTestModelWeightlessWithDummyConstants() {
        constexpr auto precision = element::f32;

        const auto reshapeWeights =
            std::make_shared<op::v0::Constant>(element::i64, Shape{3}, std::vector<int64_t>{1, 2, 3});

        const auto input1 = std::make_shared<op::v0::Parameter>(precision, Shape{6});
        const auto input2 = std::make_shared<op::v0::Parameter>(precision, Shape{1, 2, 3});
        const auto reshapedInput1 = std::make_shared<op::v1::Reshape>(input1, reshapeWeights, /*special_zero=*/false);
        auto add = std::make_shared<op::v1::Add>(reshapedInput1, input2);

        reshapeWeights->set_friendly_name("weights");
        input1->set_friendly_name("input1");
        input2->set_friendly_name("input2");
        reshapedInput1->set_friendly_name("reshapedInput1");
        add->set_friendly_name("add");

        // Note: Reshape weights with weightless cache attribute satisfy the
        // basic requirement to create weights schedule. However, since this is
        // a static reshape, these weights would "disappear" during compilation,
        // causing the compiler to put nothing into the weights schedule.
        reshapeWeights->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(reshapeWeights->get_byte_size(), 0, reshapeWeights->get_element_type());

        auto model =
            std::make_shared<Model>(OutputVector{add}, ParameterVector{input1, input2}, "Dummy weightless model");
        ov::util::set_tensors_names(AUTO, *model, {}, {{0, {"add"}}});
        return model;
    }

    /**
     * @brief This model was fine-tuned in order to compile fast and yield a light init schedule.
     */
    std::shared_ptr<ov::Model> createTestModelLightInitSchedule() {
        ov::ParameterVector parameter_vector;
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1});
        parameter_vector.push_back(data);
        auto add_constant = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{50}, {0.5});
        auto add = std::make_shared<ov::op::v1::Add>(data, add_constant);

        for (int i = 0; i < 10; i++) {
            auto intermediate_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1});
            parameter_vector.push_back(intermediate_input);
            add_constant = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{10, 10, 20, 50}, {i});
            add_constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
                ov::WeightlessCacheAttribute(add_constant->get_byte_size(), i, add_constant->get_element_type());
            add = std::make_shared<ov::op::v1::Add>(add, intermediate_input);
            add = std::make_shared<ov::op::v1::Add>(add, add_constant);
        }

        return std::make_shared<ov::Model>(ov::OutputVector{add}, parameter_vector);
    }

    // This is a special test model with multiple constants using the same weights buffer.
    std::shared_ptr<ov::Model> createTestModelWeightlessWithDuplicateConstants() {
        const std::vector<float> sharedData{1.0f, 2.0f, 3.0f, 4.0f};
        constexpr auto precision = element::f32;

        auto input1 = std::make_shared<op::v0::Parameter>(precision, Shape{1, 1, 4});
        auto input2 = std::make_shared<op::v0::Parameter>(precision, Shape{1, 4, 1});

        auto weights1 = std::make_shared<op::v0::Constant>(precision, Shape{1, 1, 4}, sharedData);
        auto multiply1 = std::make_shared<op::v1::Multiply>(input1, weights1);

        auto weights2 = std::make_shared<op::v0::Constant>(precision, Shape{1, 4, 1}, sharedData);
        auto multiply2 = std::make_shared<op::v1::Multiply>(input2, weights2);

        auto reshapeWeights = std::make_shared<op::v0::Constant>(element::i64, Shape{3}, std::vector<int64_t>{1, 4, 1});
        auto reshape = std::make_shared<op::v1::Reshape>(multiply1, reshapeWeights, false);

        auto add = std::make_shared<op::v1::Add>(reshape, multiply2);

        input1->set_friendly_name("input1");
        input2->set_friendly_name("input2");
        weights1->set_friendly_name("weights");
        multiply1->set_friendly_name("multiply1");
        weights2->set_friendly_name("weights_new_shape");
        multiply2->set_friendly_name("multiply2");
        reshapeWeights->set_friendly_name("reshapeWeights");
        reshape->set_friendly_name("reshape");
        add->set_friendly_name("add");

        // Note: if this offset is changed, compiled_model->export_model() =>
        // core->import_model() would fail as the weightless bin offset is
        // "reset" through this boundary; right now this is by design
        constexpr size_t theOnlyFunctioningBinOffset = 0;
        weights1->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(weights1->get_byte_size(),
                                         theOnlyFunctioningBinOffset,
                                         weights1->get_element_type());
        weights2->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(weights2->get_byte_size(),
                                         theOnlyFunctioningBinOffset,
                                         weights2->get_element_type());

        auto model =
            std::make_shared<Model>(OutputVector{add}, ParameterVector{input1, input2}, "duplicate_weights_model");
        ov::util::set_tensors_names(AUTO, *model, {}, {{0, {"add"}}});
        return model;
    }

    Tensor from_stream(std::istream& stream, const size_t size) {
        ov::Tensor t(element::from<char>(), Shape{size});
        stream.read(t.data<char>(), size);
        return t;
    }

    void create_infer_request_and_check_result() {
        const ov::Tensor expected =
            utils::create_tensor(element::f32, Shape{5}, std::vector<float>{3.0f, 3.0f, 3.0f, 3.0f, 3.0f});
        const ov::Tensor input = utils::create_tensor(element::f32, Shape{1}, std::vector<float>{2.0f});
        OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
        OV_ASSERT_NO_THROW(inference_request.set_tensor("input", input));
        OV_ASSERT_NO_THROW(inference_request.infer());

        const ov::Tensor output = inference_request.get_tensor("add");
        OV_ASSERT_NO_THROW(utils::compare(expected, output));
    }

    // This is a "template" of a test used in multiple configurations
    void runCorrectInferenceResultIfCannotCompileAsWeightless();

protected:
    std::shared_ptr<ov::Core> core = utils::PluginCache::get().core();
    ov::AnyMap configuration;
    std::shared_ptr<ov::Model> model;
    ov::CompiledModel compiled_model;
    ov::InferRequest inference_request;
    std::string m_cache_dir;
    std::string model_path;
};

/**
 * @brief The "one shot" implementation of the weights separation feature is not supported in the compiler-in-driver
 * case.
 */
TEST_P(WeightsSeparationTests, CheckOneShotVersionThrows) {
    model = createTestModel();
    configuration[ov::intel_npu::compiler_type.name()] = ov::intel_npu::CompilerType::DRIVER;
    configuration.insert(ov::enable_weightless(true));
    configuration.insert(ov::intel_npu::separate_weights_version(ov::intel_npu::WSVersion::ONE_SHOT));
    OV_EXPECT_THROW(compiled_model = core->compile_model(model, target_device, configuration), ov::Exception, _);
}

/**
 * @brief The current implementation requires the WeightlessCacheAttribute to be found within at least one ov::Constant
 * node.
 */
TEST_P(WeightsSeparationTests, CheckForFailureNoWeightlessCacheAttribute) {
    model = createTestModel(false);
    configuration.insert(ov::enable_weightless(true));
    OV_EXPECT_THROW(compiled_model = core->compile_model(model, target_device, configuration), ov::Exception, _);
}

/**
 * @brief compile -> import using OV caching -> create inference request -> run one inference and check the result
 */
TEST_P(WeightsSeparationTests, CorrectInferenceResultIfCachingUsed) {
    m_cache_dir = generateCacheDirName(GetTestName());
    core->set_property({ov::cache_dir(m_cache_dir)});

    model = createTestModel();
    configuration.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_TRUE(compiled_model.get_property(ov::loaded_from_cache));

    create_infer_request_and_check_result();
}

/**
 * @brief compile -> import the result, ov::hint::model provided -> create inference request -> run one inference and
 * check the result
 */
TEST_P(WeightsSeparationTests, CorrectInferenceResultIfModelHintUsed) {
    model = createTestModel();
    configuration.insert(ov::enable_weightless(true));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::hint::model(model));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief compile -> import the result, ov::weights_path provided -> create inference request -> run one inference and
 * check the result
 */
TEST_P(WeightsSeparationTests, CorrectInferenceResultIfWeightsPathUsed) {
    model = createTestModel();

    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(model, model_path + ".xml", model_path + ".bin");

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".bin"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief ov::weights_handle_provider is used only by NPUW blobs: compile and non-NPUW import ignore it and never call
 * it
 */
TEST_P(WeightsSeparationTests, WeightsHandleProviderIgnoredOutsideNpuwImport) {
    model = createTestModel();

    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(model, model_path + ".xml", model_path + ".bin");

    auto provider_calls = std::make_shared<std::atomic<int>>(0);
    const ov::FileHandleProvider provider = [provider_calls] {
        ++*provider_calls;
        return invalid_file_handle();
    };

    configuration.insert(ov::enable_weightless(true));
    configuration.insert(ov::weights_handle_provider(provider));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".bin"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
    EXPECT_EQ(*provider_calls, 0);
}

TEST_P(WeightsSeparationTests, WeightsHandleProviderIsWriteOnlyImportProperty) {
    std::vector<ov::PropertyName> supported_properties;
    OV_ASSERT_NO_THROW(supported_properties = core->get_property(target_device, ov::supported_properties));
    const auto it =
        std::find(supported_properties.begin(), supported_properties.end(), ov::weights_handle_provider.name());
    ASSERT_NE(it, supported_properties.end());
    EXPECT_EQ(it->get_mutability(), ov::PropertyMutability::WO);

    const ov::FileHandleProvider provider = [] {
        return invalid_file_handle();
    };
    OV_EXPECT_THROW(core->set_property(target_device, ov::weights_handle_provider(provider)),
                    ov::Exception,
                    HasSubstr("can only be provided when importing a compiled model"));
}

/**
 * @brief compile -> import the result, ov::weights_path with .data extension provided -> create inference request ->
 * run one inference and check the result
 */
TEST_P(WeightsSeparationTests, CorrectInferenceResultIfWeightsPathWithDataExtensionUsed) {
    model = createTestModel();

    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(model, model_path + ".xml", model_path + ".data");

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".data"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief Providing the wrong weights to a weightless compiled model should produce incorrect results.
 */
TEST_P(WeightsSeparationTests, WrongInferenceResultIfWrongWeightsProvided) {
    model = createTestModel();

    const std::shared_ptr<ov::Model> different_model = createTestModel(false, true);
    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(different_model, model_path + ".xml", model_path + ".bin");

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".bin"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    const ov::Tensor expected =
        utils::create_tensor(element::f32, Shape{5}, std::vector<float>{3.0f, 3.0f, 3.0f, 3.0f, 3.0f});
    const ov::Tensor input = utils::create_tensor(element::f32, Shape{1}, std::vector<float>{2.0f});
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.set_tensor("input", input));
    OV_ASSERT_NO_THROW(inference_request.infer());

    const ov::Tensor output = inference_request.get_tensor("add");
    OV_EXPECT_THROW(utils::compare(expected, output), std::runtime_error, _);
}

/**
 * @brief compile -> delete .xml file -> import the result, ov::weights_path provided -> create inference request -> run
 * one inference and check the result
 */
TEST_P(WeightsSeparationTests, CorrectInferenceResultIfWeightsPathUsedAndModelFileDeleted) {
    model = createTestModel();

    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(model, model_path + ".xml", model_path + ".bin");

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    utils::removeFile(model_path + ".xml");

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".bin"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief compile -> import the result shaped as a tensor, ov::hint::model provided -> create inference request -> run
 * one inference and check the result
 */
TEST_P(WeightsSeparationTests, CorrectInferenceResultIfTensorImported) {
    model = createTestModel();

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);
    ov::Tensor exported_model = from_stream(export_stream, export_stream.str().size());

    configuration.insert(ov::hint::model(model));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(exported_model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief compile -> attempt to import the result, failure is expected due to the missing weights
 */
TEST_P(WeightsSeparationTests, ImportFailureIfNoWeightsProvided) {
    model = createTestModel();

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_EXPECT_THROW(core->import_model(export_stream, target_device, configuration), ov::Exception, _);
}

/**
 * @brief A weightless compiled model is imported. Both ov::hint::model and ov::weights_path are provided.
 * ov::hint::model should have priority.
 */
TEST_P(WeightsSeparationTests, ModelHintHasPriorityOverWeightsPath) {
    model = createTestModel();

    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::hint::model(model));
    configuration.insert(ov::weights_path("this_file_does_not_exist"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief If OV caching is used, then ov::cache_mode tells the plugin whether or not the compiled model should be
 * weightless.
 */
TEST_P(WeightsSeparationTests, WeightfulIfCacheModeOptimizeSpeed) {
    m_cache_dir = generateCacheDirName(GetTestName());
    core->set_property({ov::cache_dir(m_cache_dir)});

    model = createTestModel();
    configuration.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief If OV caching is used, then ov::cache_mode tells the plugin whether or not the compiled model should be
 * weightless.
 */
TEST_P(WeightsSeparationTests, WeightlessIfCacheModeOptimizeSize) {
    m_cache_dir = generateCacheDirName(GetTestName());
    core->set_property({ov::cache_dir(m_cache_dir)});

    model = createTestModel();
    configuration.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_EXPECT_THROW(core->import_model(export_stream, target_device, configuration), ov::Exception, _);
}

/**
 * @brief ov::cache_mode is not taken into consideration if OV caching is disabled.
 */
TEST_P(WeightsSeparationTests, WeightfulIfCacheDirectoryNotProvided) {
    model = createTestModel();
    configuration.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief If OV caching is used, then ov::cache_mode tells the plugin whether or not the compiled model should be
 * weightless. Otherwise, ov::enable_weightless is this switch.
 */
TEST_P(WeightsSeparationTests, CacheModeHasPriorityOverWeightlessBlobIfCachingIsUsed) {
    m_cache_dir = generateCacheDirName(GetTestName());
    core->set_property({ov::cache_dir(m_cache_dir)});

    model = createTestModel();

    configuration.emplace(ov::enable_weightless(true));
    configuration.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief If OV caching is used, then ov::cache_mode tells the plugin whether or not the compiled model should be
 * weightless. Otherwise, ov::enable_weightless is this switch.
 */
TEST_P(WeightsSeparationTests, WeightlessBlobHasPriorityOverCacheModeIfCachingIsNotUsed) {
    model = createTestModel();

    configuration.emplace(ov::enable_weightless(false));
    configuration.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    create_infer_request_and_check_result();
}

/**
 * @brief The weightless blob should have a smaller size compared to the standard one.
 */
TEST_P(WeightsSeparationTests, WeightlessBlobIsSmaller) {
    model = createTestModelLightInitSchedule();
    std::ostringstream weightfullBlobStream;
    configuration.insert(ov::enable_weightless(false));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    OV_ASSERT_NO_THROW(compiled_model.export_model(weightfullBlobStream));

    std::ostringstream weightlessBlobStream;
    configuration.at(ov::enable_weightless.name()) = true;

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    OV_ASSERT_NO_THROW(compiled_model.export_model(weightlessBlobStream));

    // At the moment of creating this test, the sizes on platform 3720 are 2019328 vs. 331776
    ASSERT_TRUE(weightfullBlobStream.str().size() > weightlessBlobStream.str().size());
}

void WeightsSeparationTests::runCorrectInferenceResultIfCannotCompileAsWeightless() {
    model = createTestModelWeightlessWithDummyConstants();

    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(model, model_path + ".xml", model_path + ".bin");

    // compilation should succeed
    configuration.insert(ov::enable_weightless(true));
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".bin"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    // inference should also succeed
    const ov::Tensor input1 =
        utils::create_tensor(element::f32, Shape{6}, std::vector<float>{40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 40.0f});
    const ov::Tensor input2 =
        utils::create_tensor(element::f32, Shape{1, 2, 3}, std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.set_tensor("input1", input1));
    OV_ASSERT_NO_THROW(inference_request.set_tensor("input2", input2));
    OV_ASSERT_NO_THROW(inference_request.infer());

    const ov::Tensor expected = utils::create_tensor(element::f32,
                                                     Shape{1, 2, 3},
                                                     std::vector<float>{40.0f, 41.0f, 42.0f, 43.0f, 44.0f, 45.0f});
    const ov::Tensor output = inference_request.get_tensor("add");
    OV_ASSERT_NO_THROW(utils::compare(expected, output));
}

TEST_P(WeightsSeparationTests, CorrectInferenceResultWeightlessWithDuplicateConstants) {
    model = createTestModelWeightlessWithDuplicateConstants();
    configuration.insert(ov::enable_weightless(true));

    model_path = ov::util::path_join({utils::getCurrentWorkingDir(), utils::generateTestFilePrefix()}).string();
    ov::serialize(model, model_path + ".xml", model_path + ".bin");

    // compilation should succeed
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration.insert(ov::weights_path(model_path + ".bin"));
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));
    ASSERT_TRUE(compiled_model);

    // inference should also succeed
    const ov::Tensor input1 = utils::create_tensor(element::f32, Shape{1, 1, 4}, std::vector<float>(4, -2.0f));
    const ov::Tensor input2 = utils::create_tensor(element::f32, Shape{1, 4, 1}, std::vector<float>(4, 0.0f));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.set_tensor("input1", input1));
    OV_ASSERT_NO_THROW(inference_request.set_tensor("input2", input2));
    OV_ASSERT_NO_THROW(inference_request.infer());

    const ov::Tensor expected =
        utils::create_tensor(element::f32, Shape{1, 4, 1}, std::vector<float>{-2.0f, -4.0f, -6.0f, -8.0f});
    const ov::Tensor output = inference_request.get_tensor("add");
    OV_ASSERT_NO_THROW(utils::compare(expected, output));
}

using WeightsSeparationOneShotTests = WeightsSeparationTests;

/**
 * @brief The "one shot" implementation of the weights separation feature is supported in the compiler-in-plugin case.
 */
TEST_P(WeightsSeparationOneShotTests, CorrectInferenceResultNoImportOneShot) {
    model = createTestModel();
    configuration.insert(ov::enable_weightless(true));
    configuration.insert(ov::intel_npu::separate_weights_version(ov::intel_npu::WSVersion::ONE_SHOT));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    create_infer_request_and_check_result();
}

/**
 * @brief compile -> import the result, ov::weights_path provided -> create inference request -> run one inference and
 * check the result
 * compilation and inference must work even if the weightless model is not actually weightless
 * (compiler may not be able to find any "suitable" weights)
 */
TEST_P(WeightsSeparationOneShotTests, CorrectInferenceResultIfCannotCompileAsWeightlessOneShot) {
    configuration.insert(ov::intel_npu::separate_weights_version(ov::intel_npu::WSVersion::ONE_SHOT));
    runCorrectInferenceResultIfCannotCompileAsWeightless();
}

using WeightsSeparationIterativeTests = WeightsSeparationTests;

/**
 * @brief Compiles a basic model and checks if it produces correct results.
 */
TEST_P(WeightsSeparationIterativeTests, CorrectInferenceResultNoImportIterative) {
    model = createTestModel();
    configuration.insert(ov::enable_weightless(true));
    configuration.insert(ov::intel_npu::separate_weights_version(ov::intel_npu::WSVersion::ITERATIVE));

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(model, target_device, configuration));
    ASSERT_TRUE(compiled_model);
    EXPECT_FALSE(compiled_model.get_property(ov::loaded_from_cache));

    create_infer_request_and_check_result();
}

/**
 * @brief Compiles a special model in WeightsSeparation ITERATIVE mode to ensure
 * compilation succeeds. This is similar to the ONE_SHOT version test.
 */
TEST_P(WeightsSeparationIterativeTests, CorrectInferenceResultIfCannotCompileAsWeightlessIterative) {
    configuration.insert(ov::intel_npu::separate_weights_version(ov::intel_npu::WSVersion::ITERATIVE));
    runCorrectInferenceResultIfCannotCompileAsWeightless();
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

using namespace ov::test::behavior;

const std::vector<ov::AnyMap> cipConfig = {
    {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN),
     ov::intel_npu::platform(ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU))}};
const std::vector<ov::AnyMap> bothConfig = {
    {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)},
    {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN),
     ov::intel_npu::platform(ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU))}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         WeightsSeparationTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(cipConfig)),
                         WeightsSeparationTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         WeightsSeparationOneShotTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(cipConfig)),
                         WeightsSeparationOneShotTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         WeightsSeparationIterativeTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(bothConfig)),
                         WeightsSeparationIterativeTests::getTestCaseName);
