// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/node_builders/convolution.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/read_concat_split_assign.hpp"
#include "common_test_utils/subgraph_builders/single_concat_with_constant.hpp"
#include "common_test_utils/subgraph_builders/ti_with_lstm_cell.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "common_test_utils/test_common.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/weightless_properties_utils.hpp"
#include "openvino/util/codec_xor.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"
#include "shared_test_classes/subgraph/weights_decompression_params.hpp"
#ifndef _WIN32
#    include <unistd.h>
#endif

#ifdef _WIN32
#    define stat _stat
#endif

namespace {

#if GTEST_HAS_DEATH_TEST
void check_copied_gpu_ports() {
    const auto* device = ov::test::utils::DEVICE_GPU;
    const ov::Shape shape{1, 4};
    auto parameter = ov::as_type_ptr<ov::op::v0::Parameter>(ov::op::v0::Parameter(ov::element::f32, shape).clone_with_new_inputs({}));
    parameter->output(0).set_names({"input_tensor"});
    auto relu = std::make_shared<ov::op::v0::Relu>(parameter);
    relu->output(0).set_names({"output_tensor"});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{parameter});
    const auto cache = std::filesystem::path(ov::test::utils::generateTestFilePrefix() + "_port_lifetime");
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    const ov::AnyMap config{ov::cache_dir(cache.string()), ov::hint::inference_precision(ov::element::f32)};
    {
        ov::Core core;
        auto compiled = core.compile_model(model, device, config);
        ASSERT_FALSE(compiled.get_property(ov::loaded_from_cache));
        compiled.export_model(blob);
    }

    // The copied input is the only remaining handle to the imported parameter.
    {
        const auto port = [&] {
            ov::Core core;
            blob.seekg(0);
            auto imported = core.import_model(blob, device);
            return imported.input();
        }();
        EXPECT_EQ(port.get_partial_shape(), ov::PartialShape(shape));
        EXPECT_EQ(port.get_element_type(), ov::element::f32);
        EXPECT_EQ(port.get_names().count("input_tensor"), 1);
    }

    // Exercise the public cache lookup and inference, then keep only the output.
    {
        const auto port = [&] {
            ov::Core core;
            auto compiled = core.compile_model(model, device, config);
            EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
            auto request = compiled.create_infer_request();
            ov::Tensor input(ov::element::f32, shape);
            const std::vector<float> values{-2.f, -1.f, 1.f, 2.f};
            std::copy(values.begin(), values.end(), input.data<float>());
            request.set_input_tensor(input);
            request.infer();
            const auto output = request.get_output_tensor();
            const auto* data = output.data<const float>();
            EXPECT_EQ(std::vector<float>(data, data + output.get_size()), (std::vector<float>{0.f, 0.f, 1.f, 2.f}));
            return compiled.output();
        }();
        EXPECT_EQ(port.get_partial_shape(), ov::PartialShape(shape));
        EXPECT_EQ(port.get_element_type(), ov::element::f32);
        EXPECT_EQ(port.get_names().count("output_tensor"), 1);
    }

    std::filesystem::remove_all(cache);
}

TEST(smoke_ImportedGpuPortDeathTest, CopiedPortsSurviveCompiledModelAndCore) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    // Re-execute once so an unrelated Core in the test process cannot pin the plugin.
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    EXPECT_EXIT(
        {
            check_copied_gpu_ports();
            std::exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
        },
        ::testing::ExitedWithCode(EXIT_SUCCESS),
        "");
}
#endif

enum class Import_API {
    IMPORT_EXPORT,
    COMPILE_FILEPATH,
    COMPILE_MODEL,
    COMPILE_MODEL_WITH_MODEL_STR
};

std::string import_api_to_string(Import_API api) {
    switch (api) {
    case Import_API::IMPORT_EXPORT:
        return "import_export";
    case Import_API::COMPILE_FILEPATH:
        return "compile_filepath";
    case Import_API::COMPILE_MODEL:
        return "compile_model";
    case Import_API::COMPILE_MODEL_WITH_MODEL_STR:
        return "compile_model_with_model_str";
    default:
        return "";
    }
}

typedef std::tuple<Import_API, bool, ov::element::Type, ov::element::Type, ov::AnyMap> testParams;

class CheckWeightlessCacheAccuracy : public ::testing::Test, public ::testing::WithParamInterface<testParams> {
public:
    static std::string get_test_case_name(::testing::TestParamInfo<testParams> obj) {
        const auto& [import_api_, do_encryption_, inference_mode_, model_dtype_, config_] = obj.param;

        std::ostringstream result;
        const char separator = '_';
        result << "import_api=" << import_api_to_string(import_api_) << separator;
        result << "do_encryption=" << do_encryption_ << separator;
        result << "inference_mode=" << inference_mode_ << separator;
        result << "model_dtype=" << model_dtype_;
        result << "_config=";
        for (const auto& [name, value] : config_) {
            result << name << "[" << value.as<std::string>() << "]|";
        }
        return result.str();
    }

protected:
    std::shared_ptr<ov::Model> model;
    std::string xml_path;
    std::string bin_path;
    std::string cache_path;
    std::string cache_dir;
    Import_API import_api;
    bool do_encryption;
    ov::element::Type inference_mode;
    ov::element::Type model_dtype;

    void SetUp() override;
    void TearDown() override;
    void run();
};

void CheckWeightlessCacheAccuracy::SetUp() {
    std::string filePrefix = ov::test::utils::generateTestFilePrefix();
    xml_path = filePrefix + ".xml";
    bin_path = filePrefix + ".bin";
    cache_path = filePrefix + ".blob";
    cache_dir = filePrefix + "_cache_dir";

    std::tie(import_api, do_encryption, inference_mode, model_dtype, std::ignore) = GetParam();
}

void CheckWeightlessCacheAccuracy::TearDown() {
    std::remove(xml_path.c_str());
    std::remove(bin_path.c_str());
    std::remove(cache_path.c_str());

    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeFilesWithExt(cache_dir, "cl_cache");
    ov::test::utils::removeDir(cache_dir);
}

void CheckWeightlessCacheAccuracy::run() {
    ov::AnyMap config = {ov::cache_dir(cache_dir), ov::hint::inference_precision(inference_mode)};
    for (const auto& property : std::get<4>(GetParam())) {
        config.insert(property);
    }

    auto config_with_weights_path = config;
    if (ov::util::is_weightless_enabled(config).value_or(false)) {
        config_with_weights_path.insert(ov::weights_path(bin_path));
    }
    config_with_weights_path.erase(ov::cache_dir.name());

    if (do_encryption) {
        ov::EncryptionCallbacks encryption_callbacks;
        encryption_callbacks.encrypt = ov::util::codec_xor;
        encryption_callbacks.decrypt = ov::util::codec_xor;
        config.insert(ov::cache_encryption_callbacks(encryption_callbacks));
        config_with_weights_path.insert(ov::cache_encryption_callbacks(encryption_callbacks));
    }
    auto core = ov::test::utils::PluginCache::get().core();
    ov::pass::Serialize(xml_path, bin_path).run_on_model(model);

    ov::CompiledModel compiled_model;
    if (import_api == Import_API::IMPORT_EXPORT) {
        compiled_model = core->compile_model(xml_path, ov::test::utils::DEVICE_GPU, config);
        auto ofstr = std::ofstream(cache_path, std::ofstream::binary);
        compiled_model.export_model(ofstr);
        ofstr.close();
    } else if (import_api == Import_API::COMPILE_FILEPATH) {
        compiled_model = core->compile_model(xml_path, ov::test::utils::DEVICE_GPU, config);
    } else if (import_api == Import_API::COMPILE_MODEL) {
        auto model = core->read_model(xml_path);
        compiled_model = core->compile_model(model, ov::test::utils::DEVICE_GPU, config);
    } else if (import_api == Import_API::COMPILE_MODEL_WITH_MODEL_STR) {
        std::ifstream model_s(xml_path);
        std::string model_str((std::istreambuf_iterator<char>(model_s)), std::istreambuf_iterator<char>());
        auto model_weight = ov::read_tensor_data(bin_path);
        auto model = core->read_model(model_str, model_weight);
        compiled_model = core->compile_model(model, ov::test::utils::DEVICE_GPU, config);
    } else {
        OPENVINO_THROW("Unknown import API");
    }

    auto get_cache_path = [&]() {
        std::string path;
        if (import_api == Import_API::COMPILE_FILEPATH || import_api == Import_API::COMPILE_MODEL || import_api == Import_API::COMPILE_MODEL_WITH_MODEL_STR) {
            auto blobs = ov::test::utils::listFilesWithExt(cache_dir, "blob");
            EXPECT_EQ(blobs.size(), 1);
            path = blobs[0];
        } else {
            path = cache_path;
        }
        return path;
    };

    auto get_mod_time = [&](const std::string& path) {
        struct stat result;
        if (stat(path.c_str(), &result) == 0) {
            return result.st_mtime;
        }
        return static_cast<time_t>(0);
    };

    auto first_cache_path = get_cache_path();
    auto first_mod_time = get_mod_time(first_cache_path);
    ASSERT_NE(first_mod_time, static_cast<time_t>(0));

    ov::CompiledModel imported_model;
    if (import_api == Import_API::COMPILE_FILEPATH) {
        imported_model = core->compile_model(xml_path, ov::test::utils::DEVICE_GPU, config);
    } else if (import_api == Import_API::COMPILE_MODEL) {
        auto model = core->read_model(xml_path);
        imported_model = core->compile_model(model, ov::test::utils::DEVICE_GPU, config);
    } else if (import_api == Import_API::COMPILE_MODEL_WITH_MODEL_STR) {
        std::ifstream model_s(xml_path);
        std::string model_str((std::istreambuf_iterator<char>(model_s)), std::istreambuf_iterator<char>());
        auto model_weight = ov::read_tensor_data(bin_path);
        auto model = core->read_model(model_str, model_weight);
        imported_model = core->compile_model(model, ov::test::utils::DEVICE_GPU, config);
    } else if (import_api == Import_API::IMPORT_EXPORT) {
        auto ifstr = std::ifstream(cache_path, std::ifstream::binary);
        imported_model = core->import_model(ifstr, ov::test::utils::DEVICE_GPU, config_with_weights_path);
        ifstr.close();
    } else {
        OPENVINO_THROW("Unknown import API");
    }

    auto second_cache_path = get_cache_path();
    auto second_mod_time = get_mod_time(second_cache_path);

    // Something went wrong if a new cache is created during the second run.
    ASSERT_EQ(first_mod_time, second_mod_time);

    auto orig_req = compiled_model.create_infer_request();
    auto new_req = imported_model.create_infer_request();

    for (size_t param_idx = 0; param_idx < model->get_parameters().size(); ++param_idx) {
        auto input = model->get_parameters().at(param_idx);
        auto tensor = ov::test::utils::create_and_fill_tensor_real_distribution(input->get_element_type(),
                                                                                input->get_shape(),
                                                                                -100,
                                                                                100,
                                                                                param_idx);
        orig_req.set_tensor(input, tensor);
        new_req.set_tensor(input, tensor);
    }

    orig_req.infer();
    new_req.infer();

    auto result_vector = model->get_results();
    for (auto& res : result_vector) {
        auto orig_out = orig_req.get_tensor(res);
        auto new_out = new_req.get_tensor(res);
        ov::test::utils::compare(orig_out, new_out, inference_mode);
    }
}

class CheckWeightlessCacheAccuracyLargeConv : public CheckWeightlessCacheAccuracy {

};

TEST_P(CheckWeightlessCacheAccuracyLargeConv, smoke_CheckWeightlessCacheAccuracyForLargeConv) {
    //test large conv to meet custom reorder on BMG
    auto param0 = std::make_shared<ov::op::v0::Parameter>(model_dtype, ov::Shape({1, 256, 24, 24}));

    auto conv1 = ov::test::utils::make_convolution(param0,
                                                   model_dtype,
                                                   {3, 3},
                                                   {1, 1},
                                                   {1, 1},
                                                   {1, 1},
                                                   {1, 1},
                                                   ov::op::PadType::EXPLICIT,
                                                   512);
    auto result = std::make_shared<ov::op::v0::Result>(conv1);

    model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param0});
    model->set_friendly_name("SingleConv");
    OV_ASSERT_NO_THROW(run());
}

TEST_P(CheckWeightlessCacheAccuracy, ReadConcatSplitAssign) {
    OV_ASSERT_NO_THROW(model = ov::test::utils::make_read_concat_split_assign({1, 1, 2, 4}, model_dtype));
    OV_ASSERT_NO_THROW(run());
}

TEST_P(CheckWeightlessCacheAccuracy, SingleConcatWithConstant) {
    OV_ASSERT_NO_THROW(model = ov::test::utils::make_single_concat_with_constant({1, 1, 2, 4}, model_dtype));
    OV_ASSERT_NO_THROW(run());
}

TEST_P(CheckWeightlessCacheAccuracy, TiWithLstmCell) {
    OV_ASSERT_NO_THROW(model = ov::test::utils::make_ti_with_lstm_cell(model_dtype));
    OV_ASSERT_NO_THROW(run());
}

TEST_P(CheckWeightlessCacheAccuracy, ConvWithPaddedWeightsReorder) {
    // Channel counts not divisible by the blocked weights format pad the reorder destination beyond the source
    // constant, and the constant is the last one in the BIN file.
    auto param = std::make_shared<ov::op::v0::Parameter>(model_dtype, ov::Shape({1, 3, 8, 8}));
    auto conv = ov::test::utils::make_convolution(param,
                                                  model_dtype,
                                                  {3, 3},
                                                  {1, 1},
                                                  {1, 1},
                                                  {1, 1},
                                                  {1, 1},
                                                  ov::op::PadType::EXPLICIT,
                                                  5);
    auto result = std::make_shared<ov::op::v0::Result>(conv);
    model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param});
    model->set_friendly_name("ConvWithPaddedWeightsReorder");
    OV_ASSERT_NO_THROW(run());
}

TEST(smoke_GPUModelCache, ConvolutionWithRuntimeWeights) {
    // A parameter keeps the weights reorder in the compiled graph instead of folding it into a constant.
    const ov::Shape input_shape{1, 32, 1, 94};
    const ov::Shape weights_shape{1024, 32, 1, 1};
    const ov::Shape bias_shape{1, 1024, 1, 1};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, weights_shape);
    auto bias = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, bias_shape);
    auto conv = std::make_shared<ov::op::v1::Convolution>(input,
                                                          weights,
                                                          ov::Strides{1, 1},
                                                          ov::CoordinateDiff{0, 0},
                                                          ov::CoordinateDiff{0, 0},
                                                          ov::Strides{1, 1});
    auto add = std::make_shared<ov::op::v1::Add>(conv, bias);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input, weights, bias});
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32)};
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    {
        ov::Core core;
        auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU, config);
        compiled.export_model(blob);
    }

    ov::Core core;
    blob.seekg(0);
    auto imported = core.import_model(blob, ov::test::utils::DEVICE_GPU, config);
    auto request = imported.create_infer_request();
    auto x = request.get_input_tensor(0);
    auto w = request.get_input_tensor(1);
    auto b = request.get_input_tensor(2);
    // One nonzero tap per output channel gives an exact reference without a second backend.
    for (size_t i = 0; i < x.get_size(); ++i)
        x.data<float>()[i] = static_cast<float>(i % 251);
    std::fill_n(w.data<float>(), w.get_size(), 0.f);
    for (size_t oc = 0; oc < weights_shape[0]; ++oc) {
        w.data<float>()[oc * weights_shape[1] + oc % weights_shape[1]] = 1.f;
        b.data<float>()[oc] = static_cast<float>(oc % 17);
    }
    request.infer();
    auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), (ov::Shape{1, 1024, 1, 94}));
    const auto* values = output.data<float>();
    for (size_t i = 0; i < output.get_size(); ++i) {
        const auto oc = i / input_shape.back();
        const auto expected = static_cast<float>((i % x.get_size()) % 251 + oc % 17);
        ASSERT_EQ(values[i], expected) << i;
    }
}

class CheckWeightlessCacheAccuracyLowPrecision : public CheckWeightlessCacheAccuracy {};

class CheckModelCacheOnednnConvAZP : public ::testing::Test {
protected:
    std::string cache_dir;

    void SetUp() override {
        cache_dir = ov::test::utils::generateTestFilePrefix() + "_cache_dir";
    }

    void TearDown() override {
        ov::test::utils::removeFilesWithExt(cache_dir, "blob");
        ov::test::utils::removeFilesWithExt(cache_dir, "cl_cache");
        ov::test::utils::removeDir(cache_dir);
    }

    static std::shared_ptr<ov::Model> make_model() {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 2, 5, 4});
        auto azp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{1, 2, 1, 1}, {2, 5});
        auto activations = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Subtract>>(
            ov::element::TypeVector{ov::element::u8, ov::element::u8},
            ov::element::TypeVector{ov::element::f32},
            ov::op::TemporaryReplaceOutputType(input, ov::element::f32).get(),
            ov::op::TemporaryReplaceOutputType(azp_const, ov::element::f32).get());

        const std::vector<uint8_t> weights = {1, 2, 1, 2, 1, 2, 9, 7, 1,
                                              9, 0, 4, 1, 3, 2, 0, 2, 5,
                                              1, 2, 1, 2, 1, 2, 9, 7, 1,
                                              9, 0, 4, 1, 3, 2, 0, 2, 5,
                                              1, 2, 1, 2, 1, 2, 9, 7, 1,
                                              9, 0, 4, 1, 3, 2, 0, 2, 5};
        auto weights_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{3, 2, 3, 3}, weights);
        auto wzp_const = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{1}, {2});
        auto quantized_weights = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Subtract>>(
            ov::element::TypeVector{ov::element::u8, ov::element::u8},
            ov::element::TypeVector{ov::element::f32},
            ov::op::TemporaryReplaceOutputType(weights_const, ov::element::f32).get(),
            ov::op::TemporaryReplaceOutputType(wzp_const, ov::element::f32).get());

        auto conv = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Convolution>>(
            ov::element::TypeVector{ov::element::u8, ov::element::u8},
            ov::element::TypeVector{ov::element::f32},
            ov::op::TemporaryReplaceOutputType(activations, ov::element::f32).get(),
            ov::op::TemporaryReplaceOutputType(quantized_weights, ov::element::f32).get(),
            ov::Strides{2, 2},
            ov::CoordinateDiff{0, 0},
            ov::CoordinateDiff{1, 2},
            ov::Strides{1, 1},
            ov::op::PadType::EXPLICIT);
        conv->set_friendly_name("conv");
        auto result = std::make_shared<ov::op::v0::Result>(conv);
        return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "OnednnConvAZP");
    }

    static ov::Tensor make_input_tensor() {
        const std::vector<uint8_t> input_data = {1, 2, 3, 4, 5,
                                                 2, 2, 3, 4, 6,
                                                 3, 3, 3, 5, 1,
                                                 1, 1, 1, 1, 1,
                                                 1, 2, 3, 4, 5,
                                                 2, 2, 3, 4, 6,
                                                 3, 3, 3, 5, 1,
                                                 1, 1, 1, 1, 1};
        ov::Tensor tensor{ov::element::u8, ov::Shape{1, 2, 5, 4}};
        std::copy(input_data.begin(), input_data.end(), tensor.data<uint8_t>());
        return tensor;
    }
};

TEST_F(CheckModelCacheOnednnConvAZP, ActivationZeroPointRestoredFromCache) {
    ov::AnyMap config = {ov::cache_dir(cache_dir)};

    auto core = ov::test::utils::PluginCache::get().core();
    auto compiled_model = core->compile_model(make_model(), ov::test::utils::DEVICE_GPU, config);

    auto blobs = ov::test::utils::listFilesWithExt(cache_dir, "blob");
    ASSERT_EQ(blobs.size(), 1);

    struct stat result;
    ASSERT_EQ(stat(blobs[0].c_str(), &result), 0);
    const auto first_mod_time = result.st_mtime;

    auto imported_model = core->compile_model(make_model(), ov::test::utils::DEVICE_GPU, config);

    blobs = ov::test::utils::listFilesWithExt(cache_dir, "blob");
    ASSERT_EQ(blobs.size(), 1);
    ASSERT_EQ(stat(blobs[0].c_str(), &result), 0);
    ASSERT_EQ(first_mod_time, result.st_mtime);

    auto input_tensor = make_input_tensor();
    auto orig_req = compiled_model.create_infer_request();
    auto new_req = imported_model.create_infer_request();
    orig_req.set_input_tensor(input_tensor);
    new_req.set_input_tensor(input_tensor);

    orig_req.infer();
    new_req.infer();

    ov::test::utils::compare(orig_req.get_output_tensor(), new_req.get_output_tensor(), compiled_model.output().get_element_type());
}

TEST_P(CheckWeightlessCacheAccuracyLowPrecision, MatmulWeightsDecompression) {
    ov::test::MatMulDecompressionShapeParams shape_params{{{}, {{1, 4, 16}}}, {1, 16, 32}};
    auto dynShape = shape_params.data_shape.first;
    if (dynShape.rank() == 0) {
        dynShape = shape_params.data_shape.second.front();
    }
    ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(ov::element::f32, dynShape)};
    const auto weights_subgraph = ov::test::utils::initMatMulDecompressionSubgraph(shape_params.weights_shape,
                                                                                   shape_params.decompression_group_size,
                                                                                   ov::element::f32,
                                                                                   model_dtype,
                                                                                   ov::element::f32,
                                                                                   ov::element::dynamic,
                                                                                   true,
                                                                                   ov::test::utils::DecompressionType::full,
                                                                                   ov::test::utils::DecompressionType::full,
                                                                                   false);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(params[0], weights_subgraph);

    ov::ResultVector results;
    for (const auto& output : matmul->outputs()) {
        results.push_back(std::make_shared<ov::op::v0::Result>(output));
    }
    model = std::make_shared<ov::Model>(results, params, "MatmulWeightsDecompression");
    OV_ASSERT_NO_THROW(run());
}

const std::vector<Import_API> import_api_types = {
    Import_API::IMPORT_EXPORT,
    Import_API::COMPILE_FILEPATH,
    Import_API::COMPILE_MODEL,
    Import_API::COMPILE_MODEL_WITH_MODEL_STR,
};

const std::vector<ov::element::Type> inference_modes = {
    ov::element::f32,
    ov::element::f16,
};

const std::vector<ov::element::Type> model_dtypes = {
    ov::element::f32,
    ov::element::f16,
    ov::element::bf16,
};

const std::vector<ov::element::Type> low_precision_dtypes = {
    ov::element::u8,
    ov::element::u4,
    ov::element::i4,
};

INSTANTIATE_TEST_SUITE_P(smoke_CheckWeightlessCacheAccuracyForLargeConv,
                         CheckWeightlessCacheAccuracyLargeConv,
                         ::testing::Combine(::testing::ValuesIn(import_api_types),
                                            ::testing::Bool(),
                                            ::testing::ValuesIn(inference_modes),
                                            ::testing::ValuesIn({ov::element::f16}),
                                            ::testing::Values(ov::AnyMap{ov::enable_weightless("ON"), ov::cache_mode("OPTIMIZE_SPEED")},
                                                              ov::AnyMap{ov::cache_mode("OPTIMIZE_SIZE")},
                                                              ov::AnyMap{ov::enable_weightless("OFF"), ov::cache_mode("OPTIMIZE_SIZE")})),
                         CheckWeightlessCacheAccuracy::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_CheckWeightlessCacheAccuracy,
                         CheckWeightlessCacheAccuracy,
                         ::testing::Combine(::testing::ValuesIn(import_api_types),
                                            ::testing::Bool(),
                                            ::testing::ValuesIn(inference_modes),
                                            ::testing::ValuesIn(model_dtypes),
                                            ::testing::Values(ov::AnyMap{ov::enable_weightless("ON"), ov::cache_mode("OPTIMIZE_SPEED")},
                                                              ov::AnyMap{ov::cache_mode("OPTIMIZE_SIZE")},
                                                              ov::AnyMap{ov::enable_weightless("OFF"), ov::cache_mode("OPTIMIZE_SIZE")})),
                         CheckWeightlessCacheAccuracy::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_CheckWeightlessCacheAccuracyLowPrecision,
                         CheckWeightlessCacheAccuracyLowPrecision,
                         ::testing::Combine(::testing::ValuesIn(import_api_types),
                                            ::testing::Bool(),
                                            ::testing::ValuesIn(inference_modes),
                                            ::testing::ValuesIn(low_precision_dtypes),
                                            ::testing::Values(ov::AnyMap{ov::cache_mode("OPTIMIZE_SIZE")},
                                                              ov::AnyMap{ov::enable_weightless("OFF"), ov::cache_mode("OPTIMIZE_SIZE")})),
                         CheckWeightlessCacheAccuracy::get_test_case_name);

TEST(smoke_CheckWeightlessCacheAccuracy, ConstantFoldingAttrPropagation) {
    const auto num_elements = 4;
    std::vector<ov::float16> data(num_elements, 0.f);
    auto constant = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{num_elements}, data);
    auto attr = ov::WeightlessCacheAttribute(num_elements * sizeof(ov::float16), 0, ov::element::f16);
    constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] = attr;

    ov::ParameterVector inputParams;
    ov::ResultVector results;
    ov::pass::Manager manager("ConstantFoldingAttrPropagationTest");
    std::shared_ptr<ov::Model> model = nullptr;

    auto convert_op = std::make_shared<ov::op::v0::Convert>(constant, ov::element::f32);
    results.push_back(std::make_shared<ov::op::v0::Result>(convert_op->output(0)));
    model = std::make_shared<ov::Model>(results, inputParams, "aux");
    manager.register_pass<ov::pass::ConstantFolding>();
    manager.run_passes(model);

    const auto& ops = model->get_ops();
    auto constant_it = std::find_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& node) {
        return ov::op::util::is_constant(node);
    });
    ASSERT_NE(constant_it, ops.end());
    ASSERT_NE(constant, *constant_it);
    auto transformed_constant_rt_info = (*constant_it)->get_rt_info();
    auto attr_it = transformed_constant_rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
    ASSERT_NE(attr_it, transformed_constant_rt_info.end());
    ASSERT_EQ(attr_it->second.as<ov::WeightlessCacheAttribute>().original_size, num_elements * sizeof(ov::float16));
}

}  // namespace
