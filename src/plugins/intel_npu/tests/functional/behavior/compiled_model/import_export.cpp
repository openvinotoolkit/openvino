// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <behavior/compiled_model/import_export.hpp>
#include <chrono>
#include <openvino/runtime/intel_npu/properties.hpp>
#include <sstream>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/opsets/opset6.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/util/codec_xor.hpp"

namespace ov {

namespace test {

namespace behavior {

inline constexpr std::string_view HostCompile_Interpreter = "HostCompile_Interpreter";

inline std::shared_ptr<ov::Model> createCustomNetModel(bool dynamicBatch = false) {
    const ov::Dimension batchDimension = dynamicBatch ? ov::Dimension(1, 10) : ov::Dimension(1);
    const ov::PartialShape inputShape{batchDimension, 16, ov::Dimension(1, 1080), ov::Dimension(10, 1920)};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputShape);
    input->set_friendly_name("Parameter_59");

    auto make_conv_add = [](const ov::Output<ov::Node>& data,
                            const std::string& convName,
                            const std::string& addName,
                            float weightValue,
                            float biasValue) -> ov::Output<ov::Node> {
        const std::vector<float> weightValues(16 * 16, weightValue);
        const std::vector<float> biasValues(16, biasValue);

        auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 16, 1, 1}, weightValues);
        auto conv = std::make_shared<ov::op::v1::Convolution>(data,
                                                              weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1},
                                                              ov::op::PadType::EXPLICIT);
        conv->set_friendly_name(convName);

        auto bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 16, 1, 1}, biasValues);
        auto add = std::make_shared<ov::op::v1::Add>(conv, bias);
        add->set_friendly_name(addName);
        return add;
    };

    auto x = make_conv_add(input, "Convolution_61", "Add_63", 0.01f, 0.001f);
    x = make_conv_add(x, "Convolution_65", "Add_67", 0.011f, 0.001f);

    auto relu68 = std::make_shared<ov::op::v0::Relu>(x);
    relu68->set_friendly_name("Relu_68");
    x = relu68;

    x = make_conv_add(x, "Convolution_70", "Add_72", 0.012f, 0.001f);
    auto relu73 = std::make_shared<ov::op::v0::Relu>(x);
    relu73->set_friendly_name("Relu_73");
    x = relu73;

    x = make_conv_add(x, "Convolution_75", "Add_77", 0.013f, 0.001f);
    auto relu78 = std::make_shared<ov::op::v0::Relu>(x);
    relu78->set_friendly_name("Relu_78");
    x = relu78;

    x = make_conv_add(x, "Convolution_82", "Add_84", 0.014f, 0.001f);
    auto relu85 = std::make_shared<ov::op::v0::Relu>(x);
    relu85->set_friendly_name("Relu_85");
    x = relu85;

    x = make_conv_add(x, "Convolution_87", "Add_89", 0.015f, 0.001f);
    auto relu90 = std::make_shared<ov::op::v0::Relu>(x);
    relu90->set_friendly_name("Relu_90");
    x = relu90;

    x = make_conv_add(x, "Convolution_92", "Add_94", 0.016f, 0.001f);
    auto relu95 = std::make_shared<ov::op::v0::Relu>(x);
    relu95->set_friendly_name("Relu_95");
    x = relu95;

    auto multiplyScale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 16, 1, 1}, {0.5f});
    auto multiply97 = std::make_shared<ov::op::v1::Multiply>(x, multiplyScale);
    multiply97->set_friendly_name("Multiply_97");

    auto add98 = std::make_shared<ov::op::v1::Add>(multiply97, multiply97);
    add98->set_friendly_name("Add_98");

    x = make_conv_add(add98, "Convolution_100", "Add_102", 0.017f, 0.001f);

    auto result = std::make_shared<ov::op::v0::Result>(x);
    result->set_friendly_name("Result_104");

    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "CustomNet");

    // making input and output to be NHWC
    auto preProc = ov::preprocess::PrePostProcessor(model);
    preProc.input(0).tensor().set_layout("NHWC");
    preProc.input(0).model().set_layout("NCHW");
    preProc.output(0).tensor().set_layout("NHWC");
    preProc.output(0).model().set_layout("NCHW");

    model = preProc.build();

    return model;
}

// The tensors of the model intentionally have no names: the plugin batching must not depend on them
inline std::shared_ptr<ov::Model> createPluginBatchedModel(const ov::Dimension& batch) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{batch, 2, 2, 2});
    input->set_friendly_name("tensor_input");
    input->set_layout("N...");
    auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 2, 2}, {1.f});
    auto add = std::make_shared<ov::op::v1::Add>(input, bias);
    auto result = std::make_shared<ov::op::v0::Result>(add);
    result->set_friendly_name("tensor_output");
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

using OVCompiledGraphImportExportTestNPU = OVCompiledGraphImportExportTest;

TEST_P(OVCompiledGraphImportExportTestNPU, CanImportModelWithApplicationHeaderAndTensorAPI) {
    ov::Core core;
    const std::string_view headerView("<dummy_application_header>");
    const std::string_view suffixView("<dummy_application_suffix>");
    std::stringstream sstream;

    sstream.write(headerView.data(), headerView.size());
    {
        auto model = ov::test::utils::make_conv_pool_relu();
        core.compile_model(model, target_device, configuration).export_model(sstream);
    }

    // header tests, application correctly manages offsets
    {
        auto strSO = std::make_shared<std::string>(sstream.str());
        auto tensor = ov::Tensor(ov::element::u8,
                                 ov::Shape{strSO->size() - headerView.size()},
                                 strSO->data() + headerView.size());
        auto impl = ov::get_tensor_impl(tensor);
        impl._so = strSO;
        tensor = ov::make_tensor(impl);
        sstream.seekg(headerView.size(), std::ios::beg);  // skip header

        OV_ASSERT_NO_THROW(auto compiledModel = core.import_model(sstream, target_device, configuration));
        OV_ASSERT_NO_THROW(auto compiledModel = core.import_model(tensor, target_device, configuration));
    }

    // suffix tests, application correctly manages ov::Tensor offsets or disables metadata checking
    {
        sstream.write(suffixView.data(), suffixView.size());
        auto strSO = std::make_shared<std::string>(sstream.str());
        auto tensor = ov::Tensor(ov::element::u8,
                                 ov::Shape{strSO->size() - headerView.size() - suffixView.size()},
                                 strSO->data() + headerView.size());
        auto impl = ov::get_tensor_impl(tensor);
        impl._so = strSO;
        tensor = ov::make_tensor(impl);
        sstream.seekg(headerView.size(), std::ios::beg);

        OV_ASSERT_NO_THROW(auto compiledModel = core.import_model(sstream, target_device, configuration));
        OV_ASSERT_NO_THROW(auto compiledModel = core.import_model(tensor, target_device, configuration));
    }
}

TEST_P(OVCompiledGraphImportExportTestNPU, CheckSizeOfRawBlobIfMultipleOfPageSize) {
    ov::Core core;
    std::stringstream sstream;

    auto rawBlobConfig = configuration;
    rawBlobConfig.emplace(ov::intel_npu::export_raw_blob(true));

    auto model = ov::test::utils::make_conv_pool_relu();
    core.compile_model(model, target_device, rawBlobConfig).export_model(sstream);

    std::size_t size = sstream.str().size();

    ASSERT_TRUE(size != 0) << "Size of the blob should be different from 0";
    ASSERT_TRUE(size % 4096 == 0) << "Size of the blob should be multiple of 4096";
}

// NPU_EXPORT_RAW_BLOB passed at compilation time does not go through the compiled model property setter, so it is
// checked by the export. A weightless model needs metadata (e.g. the init blob sizes) to be imported, so it cannot be
// exported as a raw blob.
TEST_P(OVCompiledGraphImportExportTestNPU, ExportRawBlobSetAtCompilationOnWeightlessModelThrows) {
    ov::Core core;
    std::stringstream sstream;

    auto config = configuration;
    config.emplace(ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN));
    config.emplace(ov::enable_weightless(true));
    config.emplace(ov::intel_npu::export_raw_blob(true));

    std::stringstream modelIR, weights;
    ov::pass::Serialize serialzePass(
        modelIR,
        weights);  // serialization needed to re-read the model with WeightlessCacheAttribute set
    auto model = ov::test::utils::make_conv_pool_relu();
    serialzePass.run_on_model(model);
    const auto& weightsStr = weights.str();
    ov::Tensor weightsTensor(ov::element::u8, ov::Shape{weightsStr.size()}, weightsStr.c_str());
    model = core.read_model(modelIR.str(), weightsTensor);

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));
    ASSERT_TRUE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    OV_EXPECT_THROW(compiledModel.export_model(sstream),
                    ov::Exception,
                    testing::HasSubstr("requires an HSM container to be exported"));
}

// A HostCompile graph is not an ELF one, so it cannot be exported as a raw blob
TEST_P(OVCompiledGraphImportExportTestNPU, ExportRawBlobSetAtCompilationOnHostCompileModelThrows) {
    if (ov::intel_npu::Platform::standardize(ov::test::utils::getTestPlatform()) == ov::intel_npu::Platform::NPU3720) {
        GTEST_SKIP() << "HostCompile is not supported on NPU3720";
    }

    ov::Core core;
    std::stringstream sstream;

    auto config = configuration;
    config.emplace(ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN));
    config.emplace(ov::intel_npu::compilation_mode(HostCompile_Interpreter));
    config.emplace(ov::intel_npu::export_raw_blob(true));

    auto model = createCustomNetModel();

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));
    ASSERT_TRUE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    OV_EXPECT_THROW(compiledModel.export_model(sstream),
                    ov::Exception,
                    testing::HasSubstr("does not contain an ELF blob"));
}

// The batch size of a plugin batched model is stored in the metadata, so it cannot be exported as a raw blob
TEST_P(OVCompiledGraphImportExportTestNPU, ExportRawBlobSetAtCompilationOnPluginBatchedModelThrows) {
    ov::Core core;
    std::stringstream sstream;

    auto config = configuration;
    config.emplace(ov::intel_npu::batch_mode(ov::intel_npu::BatchMode::PLUGIN));
    config.emplace(ov::intel_npu::export_raw_blob(true));

    auto model = createPluginBatchedModel(ov::Dimension(4));

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));
    ASSERT_TRUE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    OV_EXPECT_THROW(compiledModel.export_model(sstream),
                    ov::Exception,
                    testing::HasSubstr("holds batch information that requires an HSM container to be exported"));
}

TEST_P(OVCompiledGraphImportExportTestNPU, SetExportRawBlobOnCompiledModel) {
    ov::Core core;
    std::stringstream rawBlobStream, setPropertyBlobStream;

    // The UMD cache key ignores node names, so a compilation can be served a blob compiled earlier (e.g. by another
    // test) with different embedded names. Bypass it so both compilations are done from scratch.
    configuration.insert_or_assign(ov::intel_npu::bypass_umd_caching.name(), true);

    auto model = ov::test::utils::make_conv_pool_relu();
    // The blob embeds the names of the model and of its nodes. Auto-generated names come from global counters and
    // differ between compilations, so explicit names are needed to get identical blobs from the two compilations
    model->set_friendly_name("conv_pool_relu");
    size_t opIndex = 0;
    for (const auto& op : model->get_ops()) {
        op->set_friendly_name("op_" + std::to_string(opIndex++));
    }

    auto rawBlobConfig = configuration;
    rawBlobConfig.emplace(ov::intel_npu::export_raw_blob(true));
    core.compile_model(model, target_device, rawBlobConfig).export_model(rawBlobStream);

    auto compiledModel = core.compile_model(model, target_device, configuration);
    ASSERT_FALSE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    OV_ASSERT_NO_THROW(compiledModel.set_property({ov::intel_npu::export_raw_blob(true)}));
    ASSERT_TRUE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    compiledModel.export_model(setPropertyBlobStream);

    ASSERT_EQ(rawBlobStream.str(), setPropertyBlobStream.str());

    OV_ASSERT_NO_THROW(compiledModel.set_property({ov::intel_npu::export_raw_blob(false)}));
    ASSERT_FALSE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
}

// Unlike SetExportRawBlobOnCompiledModel, this does not depend on two separate compilations producing identical blobs:
// both exports come from the same compiled model, the raw one being the regular one without the metadata
TEST_P(OVCompiledGraphImportExportTestNPU, SetExportRawBlobOnCompiledModelIsRegularBlobWithoutMetadata) {
    ov::Core core;
    std::stringstream fullBlobStream, rawBlobStream;

    auto model = ov::test::utils::make_conv_pool_relu();

    auto compiledModel = core.compile_model(model, target_device, configuration);
    ASSERT_FALSE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    compiledModel.export_model(fullBlobStream);

    OV_ASSERT_NO_THROW(compiledModel.set_property({ov::intel_npu::export_raw_blob(true)}));
    ASSERT_TRUE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
    compiledModel.export_model(rawBlobStream);

    const std::string fullBlob = fullBlobStream.str();
    const std::string rawBlob = rawBlobStream.str();

    ASSERT_NE(rawBlob.size(), 0u) << "Size of the raw blob should be different from 0";
    ASSERT_GT(fullBlob.size(), rawBlob.size()) << "The regular export should also contain metadata";

    const std::optional<ov::Tensor> extractedElfMainSchedule = ov::test::utils::extractELFMainSchedule(fullBlobStream);
    ASSERT_TRUE(extractedElfMainSchedule.has_value());
    ASSERT_EQ(rawBlob,
              std::string_view(extractedElfMainSchedule->data<char>(), extractedElfMainSchedule->get_byte_size()));
}

// A weightless graph needs metadata (e.g. the init blob sizes) to be imported, which a raw blob does not contain
TEST_P(OVCompiledGraphImportExportTestNPU, SetExportRawBlobOnWeightlessCompiledModelThrows) {
    ov::Core core;

    auto config = configuration;
    config.emplace(ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN));

    std::stringstream modelIR, weights;
    ov::pass::Serialize serialzePass(
        modelIR,
        weights);  // serialization needed to re-read the model with WeightlessCacheAttribute set
    auto model = ov::test::utils::make_conv_pool_relu();
    serialzePass.run_on_model(model);
    const auto& weightsStr = weights.str();
    ov::Tensor weightsTensor(ov::element::u8, ov::Shape{weightsStr.size()}, weightsStr.c_str());
    model = core.read_model(modelIR.str(), weightsTensor);

    config.emplace(ov::enable_weightless(true));
    auto compiledModel = core.compile_model(model, target_device, config);
    OV_EXPECT_THROW(compiledModel.set_property({ov::intel_npu::export_raw_blob(true)}),
                    ov::Exception,
                    testing::HasSubstr("requires an HSM container to be exported"));
    ASSERT_FALSE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
}

// A HostCompile graph cannot be exported as a raw blob
TEST_P(OVCompiledGraphImportExportTestNPU, SetExportRawBlobOnHostCompileCompiledModelThrows) {
    if (ov::intel_npu::Platform::standardize(ov::test::utils::getTestPlatform()) == ov::intel_npu::Platform::NPU3720) {
        GTEST_SKIP() << "HostCompile is not supported on NPU3720";
    }

    ov::Core core;

    auto config = configuration;
    config.emplace(ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN));

    auto model = createCustomNetModel();
    config.emplace(ov::intel_npu::compilation_mode(HostCompile_Interpreter));
    auto compiledModel = core.compile_model(model, target_device, config);
    OV_EXPECT_THROW(compiledModel.set_property({ov::intel_npu::export_raw_blob(true)}),
                    ov::Exception,
                    testing::HasSubstr("does not contain an ELF blob"));
    ASSERT_FALSE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
}

TEST_P(OVCompiledGraphImportExportTestNPU, SetExportRawBlobOnPluginBatchedCompiledModelThrows) {
    ov::Core core;

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 2, 2, 2});
    input->set_friendly_name("input");
    input->get_output_tensor(0).set_names({"tensor_input"});
    input->set_layout("N...");
    auto constant = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f});
    auto add = std::make_shared<ov::op::v1::Add>(input, constant);
    auto result = std::make_shared<ov::op::v0::Result>(add);
    result->set_friendly_name("result");
    result->get_output_tensor(0).set_names({"tensor_output"});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});

    auto config = configuration;
    config.emplace(ov::intel_npu::batch_mode(ov::intel_npu::BatchMode::PLUGIN));

    auto compiledModel = core.compile_model(model, target_device, config);
    OV_EXPECT_THROW(compiledModel.set_property({ov::intel_npu::export_raw_blob(true)}),
                    ov::Exception,
                    testing::HasSubstr("holds batch information that requires an HSM container to be exported"));
    ASSERT_FALSE(compiledModel.get_property(ov::intel_npu::export_raw_blob));
}

// The OV cache stores whatever the plugin exports and feeds it back to the plugin's import. With both raw blob flags
// set, the cache entry is a raw blob (no NPU metadata) and must be importable as such on the second compilation.
TEST_P(OVCompiledGraphImportExportTestNPU, RawBlobExportImportWorksWithOVCaching) {
    const auto testName = ::testing::UnitTest::GetInstance()->current_test_info()->name();
    const auto timestamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::string cacheDir =
        "raw_blob_cache_" + std::to_string(std::hash<std::string>()(testName)) + "_" + std::to_string(timestamp);

    // Removes the cache directory even if an assertion below fails
    std::shared_ptr<void> cleanup(nullptr, [&cacheDir](void*) {
        ov::test::utils::removeFilesWithExt<ov::test::opt::FORCE>(cacheDir, "blob");
        ov::test::utils::removeDir(cacheDir);
    });

    {
        ov::Core core;
        core.set_property(ov::cache_dir(cacheDir));

        auto config = configuration;
        config.emplace(ov::intel_npu::export_raw_blob(true));
        config.emplace(ov::intel_npu::import_raw_blob(true));

        auto model = ov::test::utils::make_conv_pool_relu();

        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));  // writes the cache entry
        ASSERT_FALSE(compiledModel.get_property(ov::loaded_from_cache));

        OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));  // expect a cache hit
        ASSERT_TRUE(compiledModel.get_property(ov::loaded_from_cache));

        // The imported raw blob must still be usable
        OV_ASSERT_NO_THROW(compiledModel.create_infer_request().infer());
    }
}

TEST_P(OVCompiledGraphImportExportTestNPU, SameBlobAfterImportExport) {
    ov::Core core;
    std::stringstream blob_stream, test_blob_stream_1, test_blob_stream_2;

    auto model = ov::test::utils::make_conv_pool_relu();
    core.compile_model(model, target_device, configuration).export_model(blob_stream);
    configuration.insert(ov::intel_npu::defer_weights_load(true));

    core.import_model(blob_stream, target_device, configuration).export_model(test_blob_stream_1);
    ASSERT_EQ(blob_stream.str(), test_blob_stream_1.str());

    auto blob_str = blob_stream.str();
    ov::Tensor blob_tensor(ov::element::u8, ov::Shape{blob_str.size()}, blob_str.c_str());
    core.import_model(blob_tensor, target_device, configuration).export_model(test_blob_stream_2);

    ASSERT_EQ(blob_stream.str(), test_blob_stream_2.str());
}

TEST_P(OVCompiledGraphImportExportTestNPU, BatchHandledByPluginIsKeptAfterImportExport) {
    ov::Core core;

    try {
        (void)core.get_property(target_device, ov::intel_npu::batch_mode);
    } catch (...) {
        GTEST_SKIP() << "The batch mode is not supported by the compiler";
    }
    configuration[ov::intel_npu::batch_mode.name()] = ov::intel_npu::BatchMode::PLUGIN;

    // A static batch is stored in the blob as it is, while a dynamic one is stored as "-1". Both of them must be
    // restored at import, which is checked through the shapes of the imported model.
    // The tensors of the model intentionally have no names: the plugin batching must not depend on them.
    for (const ov::Dimension& batch : {ov::Dimension(4), ov::Dimension(1, 10)}) {
        SCOPED_TRACE("batch: " + batch.to_string());

        auto model = createPluginBatchedModel(batch);

        std::stringstream blob_stream;
        ov::CompiledModel compiled_model, imported_model;
        OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, target_device, configuration));
        OV_ASSERT_NO_THROW(compiled_model.export_model(blob_stream));
        OV_ASSERT_NO_THROW(imported_model = core.import_model(blob_stream, target_device, configuration));

        // The blob keeps only "-1" for a dynamic batch, so its upper bound is not restored at import: both shapes must
        // have a dynamic batch dimension, while the rest of the dimensions must be the same
        const auto check_shapes = [&batch](const ov::PartialShape& expected, const ov::PartialShape& actual) {
            if (batch.is_static()) {
                ASSERT_EQ(expected, actual);
                return;
            }
            ASSERT_EQ(expected.size(), actual.size());
            ASSERT_TRUE(expected[0].is_dynamic());
            ASSERT_TRUE(actual[0].is_dynamic());
            for (size_t i = 1; i < expected.size(); ++i) {
                ASSERT_EQ(expected[i], actual[i]);
            }
        };
        check_shapes(compiled_model.input(0).get_partial_shape(), imported_model.input(0).get_partial_shape());
        check_shapes(compiled_model.output(0).get_partial_shape(), imported_model.output(0).get_partial_shape());
    }
}

// The I/O layouts are not part of the compiled schedule: they are stored by the plugin in the blob (IO_LAYOUTS HSM
// section / legacy metadata) and set back on the nodes of the dummy model built at import. A malformed layouts entry
// does not make the import fail, it only loses the layouts, so the values themselves have to be checked.
TEST_P(OVCompiledGraphImportExportTestNPU, IOLayoutsAreKeptAfterExportImport) {
    ov::Core core;

    // Distinct layouts on every I/O, so a mismatch between the indices of the layouts and those of the nodes is caught.
    // The last output intentionally has no layout set, the empty value must also be restored as such.
    const std::vector<ov::Layout> expectedInputLayouts = {ov::Layout("NCHW"), ov::Layout("NHWC")};
    const std::vector<ov::Layout> expectedOutputLayouts = {ov::Layout("N..."), ov::Layout("?C??"), ov::Layout()};

    // Build the model
    auto input0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 8, 8});
    input0->set_friendly_name("input0");
    input0->get_output_tensor(0).set_names({"tensor_input0"});
    input0->set_layout(expectedInputLayouts.at(0));
    auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 8, 8});
    input1->set_friendly_name("input1");
    input1->get_output_tensor(0).set_names({"tensor_input1"});
    input1->set_layout(expectedInputLayouts.at(1));

    auto add = std::make_shared<ov::op::v1::Add>(input0, input1);
    auto multiply = std::make_shared<ov::op::v1::Multiply>(input0, input1);
    auto relu = std::make_shared<ov::op::v0::Relu>(input1);

    ov::ResultVector results;
    size_t outputIndex = 0;
    for (const std::shared_ptr<ov::Node>& node : std::vector<std::shared_ptr<ov::Node>>{add, multiply, relu}) {
        auto result = std::make_shared<ov::op::v0::Result>(node);
        result->set_friendly_name("output" + std::to_string(outputIndex));
        result->get_output_tensor(0).set_names({"tensor_output" + std::to_string(outputIndex)});
        if (!expectedOutputLayouts.at(outputIndex).empty()) {
            result->set_layout(expectedOutputLayouts.at(outputIndex));
        }
        results.push_back(std::move(result));
        ++outputIndex;
    }
    auto model = std::make_shared<ov::Model>(results, ov::ParameterVector{input0, input1}, "IOLayoutsModel");

    const auto checkLayouts = [&](const ov::CompiledModel& compiledModel) {
        const auto inputs = compiledModel.inputs();
        const auto outputs = compiledModel.outputs();
        ASSERT_EQ(inputs.size(), expectedInputLayouts.size());
        ASSERT_EQ(outputs.size(), expectedOutputLayouts.size());

        for (size_t i = 0; i < inputs.size(); ++i) {
            SCOPED_TRACE("input index: " + std::to_string(i));
            const auto parameter =
                std::dynamic_pointer_cast<const ov::op::v0::Parameter>(inputs.at(i).get_node_shared_ptr());
            ASSERT_NE(parameter, nullptr);
            EXPECT_EQ(parameter->get_layout(), expectedInputLayouts.at(i))
                << "Actual: " << parameter->get_layout().to_string()
                << ", expected: " << expectedInputLayouts.at(i).to_string();
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            SCOPED_TRACE("output index: " + std::to_string(i));
            const auto result =
                std::dynamic_pointer_cast<const ov::op::v0::Result>(outputs.at(i).get_node_shared_ptr());
            ASSERT_NE(result, nullptr);
            EXPECT_EQ(result->get_layout(), expectedOutputLayouts.at(i))
                << "Actual: " << result->get_layout().to_string()
                << ", expected: " << expectedOutputLayouts.at(i).to_string();
        }
    };

    // Check the layouts of the compiled before export and after re-import (both stream and tensor paths)
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, configuration));
    {
        SCOPED_TRACE("compiled model");
        checkLayouts(compiledModel);
    }

    std::stringstream blobStream;
    OV_ASSERT_NO_THROW(compiledModel.export_model(blobStream));
    const std::string blobStr = blobStream.str();

    ov::CompiledModel importedModel;
    OV_ASSERT_NO_THROW(importedModel = core.import_model(blobStream, target_device, configuration));
    {
        SCOPED_TRACE("model imported from stream");
        checkLayouts(importedModel);
    }

    ov::Tensor blobTensor(ov::element::u8, ov::Shape{blobStr.size()}, blobStr.c_str());
    ov::CompiledModel importedFromTensorModel;
    OV_ASSERT_NO_THROW(importedFromTensorModel = core.import_model(blobTensor, target_device, configuration));
    {
        SCOPED_TRACE("model imported from tensor");
        checkLayouts(importedFromTensorModel);
    }

    // The layouts read at import must also be written back when the imported model is exported again
    std::stringstream reexportedBlobStream;
    OV_ASSERT_NO_THROW(importedModel.export_model(reexportedBlobStream));
    ov::CompiledModel reimportedModel;
    OV_ASSERT_NO_THROW(reimportedModel = core.import_model(reexportedBlobStream, target_device, configuration));
    {
        SCOPED_TRACE("model re-imported after re-export");
        checkLayouts(reimportedModel);
    }
}

TEST_P(OVCompiledGraphImportExportTestNPU, ImportingEncryptedBlobThrows) {
    // Encryption callbacks require L0 graph ext version >= 1.17
    NPU_SKIP_IF_GRAPH_EXT_LOWER_THAN(1, 17);

    ov::Core core;
    std::stringstream encrypted_blob_stream;

    auto model = ov::test::utils::make_conv_pool_relu();
    configuration.insert(ov::cache_encryption_callbacks(ov::EncryptionCallbacks{ov::util::codec_xor, nullptr}));
    core.compile_model(model, target_device, configuration).export_model(encrypted_blob_stream);
    auto encrypted_blob_str = encrypted_blob_stream.str();
    ov::Tensor encrypted_blob_tensor(ov::element::u8, ov::Shape{encrypted_blob_str.size()}, encrypted_blob_str.c_str());
    configuration.erase(ov::cache_encryption_callbacks.name());

    OV_EXPECT_THROW(core.import_model(encrypted_blob_stream, target_device, configuration),
                    ov::Exception,
                    ::testing::HasSubstr("Blob is encrypted, but no decryption callback was provided"));

    OV_EXPECT_THROW(core.import_model(encrypted_blob_tensor, target_device, configuration),
                    ov::Exception,
                    ::testing::HasSubstr("Blob is encrypted, but no decryption callback was provided"));

    encrypted_blob_stream.seekg(0, std::ios::beg);

    // Parsing corrupted blob on MTL will throw Access Violation 0xC0000005 SEH exceptions
    if (ov::intel_npu::Platform::standardize(ov::test::utils::getTestPlatform()) != ov::intel_npu::Platform::NPU3720) {
        configuration.insert(ov::intel_npu::import_raw_blob(true));
        OV_EXPECT_THROW(core.import_model(encrypted_blob_stream, target_device, configuration),
                        ov::Exception,
                        ::testing::HasSubstr("ZE_RESULT_ERROR_INVALID_NATIVE_BINARY"));

        OV_EXPECT_THROW(core.import_model(encrypted_blob_tensor, target_device, configuration),
                        ov::Exception,
                        ::testing::HasSubstr("ZE_RESULT_ERROR_INVALID_NATIVE_BINARY"));
    }
}

TEST_P(OVCompiledGraphImportExportTestNPU, SameUnencryptedBlobAfterDecryption) {
    ov::Core core;
    std::stringstream unencrypted_blob_stream, encrypted_blob_stream, decrypted_blob_stream;

    auto model = ov::test::utils::make_conv_pool_relu();
    core.compile_model(model, target_device, configuration).export_model(unencrypted_blob_stream);
    configuration.insert(
        ov::cache_encryption_callbacks(ov::EncryptionCallbacks{ov::util::codec_xor, ov::util::codec_xor}));
    configuration.insert(ov::intel_npu::defer_weights_load(true));
    core.import_model(unencrypted_blob_stream, target_device, configuration).export_model(encrypted_blob_stream);
    configuration.erase(ov::cache_encryption_callbacks.name());
    configuration.insert(ov::cache_encryption_callbacks(ov::EncryptionCallbacks{nullptr, ov::util::codec_xor}));

    core.import_model(encrypted_blob_stream, target_device, configuration).export_model(decrypted_blob_stream);
    ASSERT_EQ(unencrypted_blob_stream.str(), decrypted_blob_stream.str());

    decrypted_blob_stream.str(std::string());
    auto encrypted_blob_str = encrypted_blob_stream.str();
    ov::Tensor encrypted_blob_tensor(ov::element::u8, ov::Shape{encrypted_blob_str.size()}, encrypted_blob_str.c_str());
    core.import_model(encrypted_blob_tensor, target_device, configuration).export_model(decrypted_blob_stream);
    ASSERT_EQ(unencrypted_blob_stream.str(), decrypted_blob_stream.str());
}

TEST_P(OVCompiledGraphImportExportTestNPU, SameEncryptedBlobViaExportAndManualFunctionCall) {
    ov::Core core;
    std::stringstream plain_blob_stream, encrypted_blob_stream;

    auto model = ov::test::utils::make_conv_pool_relu();

    configuration.insert(ov::intel_npu::defer_weights_load(true));

    core.compile_model(model, target_device, configuration).export_model(plain_blob_stream);
    configuration.insert(ov::cache_encryption_callbacks(ov::EncryptionCallbacks{ov::util::codec_xor, nullptr}));
    core.import_model(plain_blob_stream, target_device, configuration).export_model(encrypted_blob_stream);

    plain_blob_stream.seekg(0, std::ios::beg);
    encrypted_blob_stream.seekg(0, std::ios::beg);

    // Only the main schedule should be encrypted. Extract, manually encrypt, and then compare
    const std::optional<ov::Tensor> plain_schedule = ov::test::utils::extractELFMainSchedule(plain_blob_stream);
    ASSERT_TRUE(plain_schedule.has_value());
    const std::optional<ov::Tensor> encrypted_schedule = ov::test::utils::extractELFMainSchedule(encrypted_blob_stream);
    ASSERT_TRUE(encrypted_schedule.has_value());

    std::string manually_encrypted_schedule(plain_schedule->data<const char>(), plain_schedule->get_byte_size());
    manually_encrypted_schedule = ov::util::codec_xor(manually_encrypted_schedule);

    ASSERT_EQ(encrypted_schedule->get_byte_size(), manually_encrypted_schedule.size());
    ASSERT_TRUE(std::memcmp(encrypted_schedule->data(),
                            manually_encrypted_schedule.data(),
                            manually_encrypted_schedule.size()) == 0);
}

TEST_P(OVCompiledGraphImportExportTestNPU, DifferentSizesOfEncryptedVsDecryptedBlobWorks) {
    // Encryption callbacks require L0 graph ext version >= 1.17
    NPU_SKIP_IF_GRAPH_EXT_LOWER_THAN(1, 17);

    ov::Core core;
    std::stringstream encrypted_blob_stream;

    std::stringstream model_xml, model_bin;
    {
        // Serialize generated model into stringstream to later populate `WeightlessCacheAttribute` runtime information
        // of constant nodes
        auto model = ov::test::utils::make_conv_pool_relu();
        ov::pass::Serialize serializer(model_xml, model_bin);
        serializer.run_on_model(model);
    }
    auto model_bin_str = model_bin.str();
    ov::Tensor model_weights(ov::element::u8, ov::Shape{model_bin_str.size()});
    std::memcpy(model_weights.data<char>(), model_bin_str.data(), model_bin_str.size());
    auto model = core.read_model(model_xml.str(), model_weights);

    configuration.insert(ov::cache_encryption_callbacks(
        ov::EncryptionCallbacks{[](const std::string& unencrypted_blob) {
                                    std::string copy_blob = unencrypted_blob;
                                    copy_blob += "<application_flag_to_mark_encryption>";
                                    return ov::util::codec_xor(copy_blob);
                                },
                                [](const std::string& encrypted_blob) {
                                    std::string decrypted_blob = ov::util::codec_xor(encrypted_blob);
                                    decrypted_blob += "<application_flag_to_mark_decryption>";
                                    return decrypted_blob;
                                }}));

    auto supported_properties = core.get_property(target_device, ov::supported_properties);
    if (std::find(supported_properties.begin(), supported_properties.end(), ov::enable_weightless.name()) !=
        supported_properties.end()) {
        configuration.insert(ov::enable_weightless(true));
    }
    OV_ASSERT_NO_THROW(core.compile_model(model, target_device, configuration).export_model(encrypted_blob_stream));

    auto encrypted_blob_str = encrypted_blob_stream.str();
    ov::Tensor encrypted_blob_tensor(ov::element::u8, ov::Shape{encrypted_blob_str.size()}, encrypted_blob_str.c_str());
    OV_ASSERT_NO_THROW(core.import_model(encrypted_blob_stream, target_device, configuration));
    OV_ASSERT_NO_THROW(core.import_model(encrypted_blob_tensor, target_device, configuration));
}

}  // namespace behavior

}  // namespace test

}  // namespace ov

using namespace ov::test::behavior;

const std::vector<ov::AnyMap> compiledModelConfigs = {{}};

INSTANTIATE_TEST_SUITE_P(
    smoke_Behavior_NPU,
    OVCompiledGraphImportExportTestNPU,
    ::testing::Combine(::testing::Values(ov::element::f16 /* not used in internal import_export tests so far */),
                       ::testing::Values(ov::test::utils::DEVICE_NPU),
                       ::testing::ValuesIn(compiledModelConfigs)),
    ov::test::utils::appendPlatformTypeTestName<OVCompiledGraphImportExportTestNPU>);
