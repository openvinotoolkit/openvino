// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/properties.hpp"

#include <algorithm>
#include <sstream>

#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "common_test_utils/subgraph_builders/llm_builders.hpp"
#include "intel_gpu/plugin/hsm_common.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/util/codec_xor.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"
namespace {

std::shared_ptr<ov::Model> make_4bit_pa_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{32, 16}, {1});
    auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
    auto zero_point = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {0});
    auto subtract = std::make_shared<ov::op::v1::Subtract>(convert, zero_point);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {1});
    auto multiply = std::make_shared<ov::op::v1::Multiply>(subtract, scale);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, multiply, false, true);

    const size_t hs = 64;
    auto parameter = [](const ov::element::Type& type, const ov::PartialShape& shape) {
        return std::make_shared<ov::op::v0::Parameter>(type, shape);
    };
    auto query = parameter(ov::element::f32, {-1, hs});
    auto key = parameter(ov::element::f32, {-1, hs});
    auto value = parameter(ov::element::f32, {-1, hs});
    auto key_cache = parameter(ov::element::f32, {-1, 1, 16, hs});
    auto value_cache = parameter(ov::element::f32, {-1, 1, 16, hs});
    auto past_lens = parameter(ov::element::i32, {-1});
    auto subsequence_begins = parameter(ov::element::i32, {-1});
    auto block_indices = parameter(ov::element::i32, {-1});
    auto block_indices_begins = parameter(ov::element::i32, {-1});
    auto max_context_len = parameter(ov::element::i32, {});
    auto score_aggregation_window = parameter(ov::element::i32, {-1});
    auto xattention_threshold = parameter(ov::element::f32, {-1});
    auto xattention_block_size = parameter(ov::element::i32, {});
    auto xattention_stride = parameter(ov::element::i32, {});
    auto adaptive_rkv_evict = parameter(ov::element::i32, {-1});
    auto adaptive_rkv_div_idx = parameter(ov::element::i32, {-1});
    auto adaptive_rkv_div_begins = parameter(ov::element::i32, {-1});
    auto token_type_ids = parameter(ov::element::i32, {0});
    auto qq_bias = parameter(ov::element::u8, {-1});
    auto qq_bias_begins = parameter(ov::element::i32, {-1});

    auto scalar = [](const ov::element::Type& type, const auto& value) {
        return ov::op::v0::Constant::create(type, ov::Shape{}, {value});
    };
    ov::OutputVector pa_inputs = {query,
                                  key,
                                  value,
                                  key_cache,
                                  value_cache,
                                  past_lens,
                                  subsequence_begins,
                                  block_indices,
                                  block_indices_begins,
                                  scalar(ov::element::f32, 1.0f),
                                  scalar(ov::element::i32, 0),
                                  ov::op::v0::Constant::create(ov::element::f32, {0}, {}),
                                  max_context_len,
                                  score_aggregation_window,
                                  ov::op::v0::Constant::create(ov::element::i32, {0}, {}),
                                  ov::op::v0::Constant::create(ov::element::i32, {0}, {}),
                                  ov::op::v0::Constant::create(ov::element::f32, {0}, {}),
                                  xattention_threshold,
                                  xattention_block_size,
                                  xattention_stride,
                                  ov::op::v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {0}),
                                  scalar(ov::element::i32, 0),
                                  adaptive_rkv_evict,
                                  adaptive_rkv_div_idx,
                                  adaptive_rkv_div_begins,
                                  token_type_ids,
                                  qq_bias,
                                  qq_bias_begins};
    auto paged_attention = std::make_shared<ov::op::PagedAttentionExtension>(pa_inputs);

    return std::make_shared<ov::Model>(ov::OutputVector{matmul, paged_attention->output(0)},
                                       ov::ParameterVector{input,
                                                           query,
                                                           key,
                                                           value,
                                                           key_cache,
                                                           value_cache,
                                                           past_lens,
                                                           subsequence_begins,
                                                           block_indices,
                                                           block_indices_begins,
                                                           max_context_len,
                                                           score_aggregation_window,
                                                           xattention_threshold,
                                                           xattention_block_size,
                                                           xattention_stride,
                                                           adaptive_rkv_evict,
                                                           adaptive_rkv_div_idx,
                                                           adaptive_rkv_div_begins,
                                                           token_type_ids,
                                                           qq_bias,
                                                           qq_bias_begins});
}

class TestPropertiesGPU : public ::testing::Test {
public:
    std::shared_ptr<ov::Model> model;

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        model = ov::test::utils::make_conv_pool_relu();
    }
};

TEST_F(TestPropertiesGPU, NoRTInfo) {
    ov::Core core;
    ov::Any type;
    ov::Any size;
    ov::Any scale;
    ov::CompiledModel compiled_model;

    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    OV_ASSERT_NO_THROW(type = compiled_model.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(size = compiled_model.get_property(ov::hint::dynamic_quantization_group_size));
    OV_ASSERT_NO_THROW(scale = compiled_model.get_property(ov::hint::activations_scale_factor));
}

TEST_F(TestPropertiesGPU, TraceModelInfoAcceptedBySetPropertyAndQueryModel) {
    ov::Core core;
    const auto trace_info = ov::trace_model_info(std::map<std::string, std::string>{{"model_name", "query_id"}});

    OV_ASSERT_NO_THROW(core.query_model(model, ov::test::utils::DEVICE_GPU, trace_info));
    OV_ASSERT_NO_THROW(core.set_property(ov::test::utils::DEVICE_GPU, trace_info));
    EXPECT_EQ(model->get_friendly_name(),
              core.compile_model(model, ov::test::utils::DEVICE_GPU).get_property(ov::model_name));
}

class ModelNameBlobTestGPU : public TestPropertiesGPU, public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(ModelNameBlobTestGPU, ModelNameIsKeptInExportedBlob) {
    const auto [use_hsm, encrypted] = GetParam();
    ov::Core core;
    const std::string name = "stored/model_name";
    const auto name_config = [](const std::string& value) {
        return ov::trace_model_info(std::map<std::string, std::string>{{"model_name", value}});
    };

    ov::AnyMap config;
    if (encrypted) {
        config.insert(ov::cache_encryption_callbacks(ov::EncryptionCallbacks{ov::util::codec_xor, ov::util::codec_xor}));
    }
    auto compile_config = config;
    compile_config.insert(name_config(name));
    compile_config.insert(ov::intel_gpu::export_hsm_format(use_hsm));
    std::stringstream blob;
    core.compile_model(model, ov::test::utils::DEVICE_GPU, compile_config).export_model(blob);
    const auto blob_str = blob.str();
    if (encrypted && !use_hsm) {
        EXPECT_EQ(blob_str.find(name), std::string::npos);
    }

    std::stringstream plain{blob_str};
    EXPECT_EQ(core.import_model(plain, ov::test::utils::DEVICE_GPU, config).get_property(ov::model_name), name);

    auto override_config = config;
    override_config.insert(name_config("other"));
    std::stringstream overridden{blob_str};
    EXPECT_EQ(core.import_model(overridden, ov::test::utils::DEVICE_GPU, override_config).get_property(ov::model_name), "other");
}

INSTANTIATE_TEST_SUITE_P(smoke_ModelName,
                         ModelNameBlobTestGPU,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()),
                         [](const ::testing::TestParamInfo<std::tuple<bool, bool>>& info) {
                             return std::string(std::get<0>(info.param) ? "Hsm" : "Legacy") + (std::get<1>(info.param) ? "Encrypted" : "Plain");
                         });

TEST_F(TestPropertiesGPU, LegacyBlobWithoutModelNameIsImported) {
    ov::Core core;
    // Removing exactly one page keeps the offset-dependent payload padding valid.
    model->set_friendly_name(std::string(4096 - sizeof(uint64_t), 'x'));
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::intel_gpu::export_hsm_format(false));
    const auto requirements = compiled.get_property(ov::runtime_requirements);
    std::stringstream stream;
    compiled.export_model(stream);
    auto blob = stream.str();

    // [uint32 version][uint64 size][requirements][uint64 size][name]
    const auto requirements_pos = blob.find(requirements);
    ASSERT_NE(requirements_pos, std::string::npos);
    const auto version_pos = requirements_pos - sizeof(uint64_t) - sizeof(uint32_t);
    uint32_t version = 0;
    std::memcpy(&version, &blob[version_pos], sizeof(version));
    ASSERT_EQ(version, 5u);
    --version;
    std::memcpy(&blob[version_pos], &version, sizeof(version));
    blob.erase(requirements_pos + requirements.size(), sizeof(uint64_t) + model->get_friendly_name().size());

    std::stringstream previous{blob};
    auto imported = core.import_model(previous, ov::test::utils::DEVICE_GPU);
    EXPECT_EQ(imported.get_property(ov::model_name), "");
    OV_ASSERT_NO_THROW(imported.create_infer_request().infer());
}

TEST_F(TestPropertiesGPU, LegacyBlobWithForgedModelNameLengthIsRejected) {
    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::intel_gpu::export_hsm_format(false));
    const auto requirements = compiled.get_property(ov::runtime_requirements);
    std::stringstream stream;
    compiled.export_model(stream);
    auto blob = stream.str();

    const auto requirements_pos = blob.find(requirements);
    ASSERT_NE(requirements_pos, std::string::npos);
    const uint64_t forged_size = uint64_t{1} << 40;
    std::memcpy(&blob[requirements_pos + requirements.size()], &forged_size, sizeof(forged_size));

    std::stringstream forged{blob};
    OV_EXPECT_THROW_HAS_SUBSTRING(core.import_model(forged, ov::test::utils::DEVICE_GPU), ov::Exception, "Failed to read");
}

TEST_F(TestPropertiesGPU, HsmBlobWithoutModelNameSectionIsImported) {
    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::intel_gpu::export_hsm_format(true));
    std::stringstream stream;
    compiled.export_model(stream);
    auto blob = stream.str();

    const auto& section = ov::intel_gpu::hsm::model_name;
    std::string entry(reinterpret_cast<const char*>(&section.device), sizeof(section.device));
    entry.append(reinterpret_cast<const char*>(&section.tag), sizeof(section.tag));
    const auto entry_pos = blob.rfind(entry);
    ASSERT_NE(entry_pos, std::string::npos);
    blob[entry_pos + entry.size() - 1] += 10;  // unknown tag, so the reader skips the section

    std::stringstream without_name{blob};
    auto imported = core.import_model(without_name, ov::test::utils::DEVICE_GPU);
    EXPECT_EQ(imported.get_property(ov::model_name), "");
    OV_ASSERT_NO_THROW(imported.create_infer_request().infer());
}

TEST_F(TestPropertiesGPU, AutoDynamicQuantizationGroupSizePreservedOnImport) {
    ov::Core core;
    auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU);
    const auto group_size = compiled_model.get_property(ov::hint::dynamic_quantization_group_size);
    ASSERT_NE(group_size, 0);

    std::stringstream blob;
    compiled_model.export_model(blob);
    auto imported_model = core.import_model(blob, ov::test::utils::DEVICE_GPU);
    ASSERT_EQ(imported_model.get_property(ov::hint::dynamic_quantization_group_size), group_size);
}

TEST_F(TestPropertiesGPU, RTInfoPropertiesWithDefault) {
    ov::Core core;
    ov::Any type;
    ov::Any size;
    ov::Any scale;
    ov::CompiledModel compiled_model;
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    model->set_rt_info("0", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    model->set_rt_info("8.0", "runtime_options", ov::hint::activations_scale_factor.name());

    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    OV_ASSERT_NO_THROW(size = compiled_model.get_property(ov::hint::dynamic_quantization_group_size));
    ASSERT_EQ(size.as<uint64_t>(), 0);

    // GPU with systolic does not support some of rt_info
    auto capabilities = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    if (find(capabilities.cbegin(), capabilities.cend(), ov::intel_gpu::capability::HW_MATMUL) != capabilities.cend())
        return;

    OV_ASSERT_NO_THROW(type = compiled_model.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(scale = compiled_model.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(type.as<ov::element::Type>(), ov::element::f16);
    ASSERT_EQ(scale.as<float>(), 8.0f);
}

TEST_F(TestPropertiesGPU, RTInfoPropertiesWithUserValuesFromCore) {
    ov::Core core;
    ov::Any type;
    ov::Any size;
    ov::Any scale;
    ov::CompiledModel compiled_model;
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    model->set_rt_info("0", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    model->set_rt_info("8.0", "runtime_options", ov::hint::activations_scale_factor.name());
    core.set_property(ov::hint::kv_cache_precision(ov::element::i8));
    core.set_property(ov::hint::dynamic_quantization_group_size(16));
    core.set_property(ov::hint::activations_scale_factor(4.0f));

    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    OV_ASSERT_NO_THROW(type = compiled_model.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(size = compiled_model.get_property(ov::hint::dynamic_quantization_group_size));
    OV_ASSERT_NO_THROW(scale = compiled_model.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(type.as<ov::element::Type>(), ov::element::i8);
    ASSERT_EQ(size.as<uint64_t>(), 16);
    ASSERT_EQ(scale.as<float>(), 4.0f);
}

TEST_F(TestPropertiesGPU, AccuracyModeDynamicQuantizationGroupSize) {
    ov::Core core;
    ov::CompiledModel compiled_model;
    const auto accuracy = ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY);

    // ACCURACY with no group size: dynamic quantization is off on every GPU
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, accuracy));
    ASSERT_EQ(compiled_model.get_property(ov::hint::dynamic_quantization_group_size), 0);

    // An explicit group size has higher priority than ACCURACY
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model,
                                                           ov::test::utils::DEVICE_GPU,
                                                           accuracy,
                                                           ov::hint::dynamic_quantization_group_size(32)));
    ASSERT_EQ(compiled_model.get_property(ov::hint::dynamic_quantization_group_size), 32);

    // ACCURACY has higher priority than the model rt_info
    model->set_rt_info("32", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, accuracy));
    ASSERT_EQ(compiled_model.get_property(ov::hint::dynamic_quantization_group_size), 0);
}

TEST_F(TestPropertiesGPU, RTInfoPropertiesWithUserValuesFromCompileModel) {
    ov::Core core;
    ov::Any type;
    ov::Any size;
    ov::Any scale;
    ov::CompiledModel compiled_model;
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    model->set_rt_info("0", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    model->set_rt_info("8.0", "runtime_options", ov::hint::activations_scale_factor.name());
    ov::AnyMap config;
    config[ov::hint::kv_cache_precision.name()] = "i8";
    config[ov::hint::dynamic_quantization_group_size.name()] = "16";
    config[ov::hint::activations_scale_factor.name()] = "4.0";

    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, config));
    OV_ASSERT_NO_THROW(type = compiled_model.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(size = compiled_model.get_property(ov::hint::dynamic_quantization_group_size));
    OV_ASSERT_NO_THROW(scale = compiled_model.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(type.as<ov::element::Type>(), ov::element::i8);
    ASSERT_EQ(size.as<uint64_t>(), 16);
    ASSERT_EQ(scale.as<float>(), 4.0f);
}

TEST(TestPropertiesGPULLM, RTInfoDefaultActivationsScaleFactorIgnoredForLLM) {
    auto model = ov::test::utils::make_llm_kv_cache_pattern(1, 4, 64, ov::element::f16, 2, true);
    model->set_rt_info("8.0", "runtime_options", ov::hint::activations_scale_factor.name());

    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    ASSERT_EQ(compiled_model.get_property(ov::hint::activations_scale_factor), -1.0f);
}

TEST(TestPropertiesGPULLM, RTInfoNonDefaultActivationsScaleFactorAppliedToLLM) {
    auto model = ov::test::utils::make_llm_kv_cache_pattern(1, 4, 64, ov::element::f16, 2, true);
    model->set_rt_info("4.0", "runtime_options", ov::hint::activations_scale_factor.name());

    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    ASSERT_EQ(compiled_model.get_property(ov::hint::activations_scale_factor), 4.0f);
}

// Test i4 -> u4 normalization in finalize_impl (no PA model required)
TEST(KVCachePrecisionAutoDetection, I4NormalizedToU4) {
    auto model = ov::test::utils::make_conv_pool_relu();

    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU,
                                                           ov::hint::kv_cache_precision(ov::element::i4)));

    auto kv_prec = compiled_model.get_property(ov::hint::kv_cache_precision);
    ASSERT_EQ(kv_prec, ov::element::u4);
}

TEST(KVCachePrecisionAutoDetection, ResolvedPrecisionPreservedOnImport) {
    auto model = ov::test::utils::make_conv_pool_relu();

    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::hint::kv_cache_precision(ov::element::i4)));
    auto kv_prec = compiled_model.get_property(ov::hint::kv_cache_precision);
    ASSERT_EQ(kv_prec, ov::element::u4);

    std::stringstream blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(blob));

    ov::CompiledModel imported_model;
    OV_ASSERT_NO_THROW(imported_model = core.import_model(blob, ov::test::utils::DEVICE_GPU));
    kv_prec = imported_model.get_property(ov::hint::kv_cache_precision);
    ASSERT_EQ(kv_prec, ov::element::u4);
}

TEST(KVCachePrecisionAutoDetection, DefaultPrecisionFor4BitModelIsU4) {
    ov::Core core;
    auto model = make_4bit_pa_model();

    auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU);
    ov::Any kv_prec = compiled_model.get_property(ov::hint::kv_cache_precision);
    ASSERT_EQ(kv_prec.as<ov::element::Type>(), ov::element::u4);

    std::stringstream blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(blob));

    auto imported_model = core.import_model(blob, ov::test::utils::DEVICE_GPU);
    kv_prec = imported_model.get_property(ov::hint::kv_cache_precision);
    ASSERT_EQ(kv_prec.as<ov::element::Type>(), ov::element::u4);
}

// Test u8 -> i8 normalization in finalize_impl
TEST(KVCachePrecisionAutoDetection, U8NormalizedToI8) {
    auto model = ov::test::utils::make_conv_pool_relu();

    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU,
                                                           ov::hint::kv_cache_precision(ov::element::u8)));

    auto kv_prec = compiled_model.get_property(ov::hint::kv_cache_precision);
    ASSERT_EQ(kv_prec, ov::element::i8);
}
} // namespace
